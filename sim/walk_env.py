"""
walk_env.py — environnement de marche pour proto_v3.xml (12 DDL), pour tester vite.

Principe (comme biped_env.py, adapté à proto_v3) :
  - action RÉSIDUELLE : consigne = POSE_MARCHE + ECHELLE * action   (action dans [-1, 1])
  - horloge de marche (sin/cos de la phase) dans l'observation
  - commande par épisode : vitesse avant vx [m/s] + vitesse de rotation wz [rad/s]
  - fin d'épisode sur chute (torse incliné > ~45° ou trop bas)

Usage (depuis sim/) :
  python walk_env.py                                   # vérifie que la pose de marche tient debout (viewer)
  python walk_env.py --run runs/walk_v3 --vx 0.2       # regarde le dernier checkpoint
  python walk_env.py --run runs/walk_v3 --vx 0.15 --wz 0.4
"""
import argparse
import glob
import os
import pickle
import re
import time
from collections import deque

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proto_v3.xml")
CTRL_DT = 0.02           # 50 Hz
MAX_STEPS = 500          # 10 s
GAIT_PERIOD = 0.6        # s : un pas gauche + un pas droit
CLEARANCE = 0.02         # m : hauteur visée du pied en l'air
MAX_DELTA = 0.09         # rad / pas : limite de vitesse servo (comme getup_env)
VX_MAX, WZ_MAX = 0.25, 0.6

# Pose de marche (degrés) : genoux un peu fléchis -> marge pour amortir et lever le pied
POSE_MARCHE = {"hanche_tangage": -20.0, "genou": 40.0, "cheville": -20.0}
# Amplitude de l'action résiduelle par type de joint (degrés)
ECHELLE = {"cou": 10.0, "hanche_lacet": 15.0, "hanche_roulis": 15.0,
           "hanche_tangage": 30.0, "genou": 35.0, "cheville": 30.0}


def _valeur_par_joint(nom, table, defaut=0.0):
    for k, v in table.items():
        if nom.startswith(k):
            return v
    return defaut


class WalkEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None, randomize=False):
        self.m = mujoco.MjModel.from_xml_path(XML)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.render_mode, self.viewer = render_mode, None
        self.randomize = randomize
        self.nu = m.nu
        self.n_sub = round(CTRL_DT / m.opt.timestep)
        self.noms = [m.actuator(i).name for i in range(self.nu)]

        jids = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[jids]
        self.dadr = m.jnt_dofadr[jids]
        self.lo = m.actuator_ctrlrange[:, 0].copy()
        self.hi = m.actuator_ctrlrange[:, 1].copy()
        self.default = np.radians([_valeur_par_joint(n, POSE_MARCHE) for n in self.noms])
        self.echelle = np.radians([_valeur_par_joint(n, ECHELLE, 10.0) for n in self.noms])

        self.torse = m.body("torse").id
        self.corps_pieds = [m.body("pied_G").id, m.body("pied_D").id]
        self.geoms_pieds = [m.geom("pied_G").id, m.geom("pied_D").id]
        self.sol = m.geom("sol").id

        n_obs = 3 + 3 + 12 + 12 + 12 + 2 + 2      # = 46
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)

        self.nom = dict(kp=m.actuator_gainprm[:, 0].copy(), damping=m.dof_damping.copy(),
                        frictionloss=m.dof_frictionloss.copy(), mass=m.body_mass.copy(),
                        inertia=m.body_inertia.copy(), ipos=m.body_ipos.copy(),
                        friction=m.geom_friction.copy())
        self.delay = 0
        self.cmd = np.zeros(2)
        self._poser()

    # ------------------------------------------------------------ départ
    def _poser(self):
        """Une fois : tenir la pose de marche 1 s pour que le robot se pose, puis mémoriser l'état."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.21
        d.qpos[self.qadr] = self.default
        d.ctrl[:] = self.default
        mujoco.mj_step(m, d, int(1.0 / m.opt.timestep))
        self.debout_ok = self._gravite()[2] < -0.95
        self.init_qpos = d.qpos.copy()
        self.init_qpos[0:2] = 0.0
        self.z0 = d.qpos[2]
        self.pied_z0 = d.xpos[self.corps_pieds, 2].copy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        if self.randomize:
            self._randomiser()
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.init_qpos
        d.qpos[self.qadr] += r.uniform(-0.03, 0.03, self.nu)
        d.ctrl[:] = self.default
        mujoco.mj_forward(m, d)
        self.target = self.default.copy()
        self.act_buf = deque([np.zeros(self.nu)] * 3, maxlen=3)
        self.last_action = np.zeros(self.nu)
        self.steps = 0
        options = options or {}
        if "vx" in options or "wz" in options:
            self.cmd = np.array([options.get("vx", 0.0), options.get("wz", 0.0)])
        elif r.random() < 0.1:
            self.cmd = np.zeros(2)                                   # 10 % : rester debout
        else:
            self.cmd = np.array([r.uniform(0.05, VX_MAX),
                                 r.uniform(-WZ_MAX, WZ_MAX) if r.random() < 0.5 else 0.0])
        return self._obs(), {}

    def _randomiser(self):
        r, m, n = self.np_random, self.m, self.nom
        kp = n["kp"] * r.uniform(0.8, 1.2, self.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.dof_damping[:] = n["damping"] * r.uniform(0.7, 1.3, m.nv)
        m.dof_frictionloss[:] = n["frictionloss"] * r.uniform(0.5, 1.5, m.nv)
        f = r.uniform(0.9, 1.1, m.nbody)
        m.body_mass[:] = n["mass"] * f
        m.body_inertia[:] = n["inertia"] * f[:, None]
        m.body_ipos[:] = n["ipos"]
        m.body_ipos[self.torse] += r.uniform(-0.01, 0.01, 3)
        m.geom_friction[:, 0] = n["friction"][:, 0] * r.uniform(0.5, 1.2)
        self.delay = int(r.integers(0, 3))                           # 0 à 40 ms

    # ------------------------------------------------------------ capteurs
    def _gravite(self):
        R = self.d.xmat[self.torse].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _phase(self):
        return (self.steps * CTRL_DT / GAIT_PERIOD) % 1.0

    def _obs(self):
        d = self.d
        ph = 2 * np.pi * self._phase()
        obs = np.concatenate([
            self._gravite(),                        # 3
            0.25 * d.qvel[3:6],                     # 3  gyro (repère torse)
            d.qpos[self.qadr] - self.default,       # 12
            0.05 * d.qvel[self.dadr],               # 12
            self.last_action,                       # 12
            [self.cmd[0] / VX_MAX, self.cmd[1] / WZ_MAX],   # 2  commande normalisée
            [np.sin(ph), np.cos(ph)],               # 2  horloge
        ])
        if self.randomize:
            obs[0:30] += self.np_random.normal(0, 0.02, 30)
        return obs.astype(np.float32)

    def _contacts_pieds(self):
        c = np.zeros(2, dtype=bool)
        for con in self.d.contact[:self.d.ncon]:
            if self.sol in (con.geom1, con.geom2):
                for k, g in enumerate(self.geoms_pieds):
                    if g in (con.geom1, con.geom2):
                        c[k] = True
        return c

    def _vitesses(self):
        """vx dans le cap du torse (horizontal) et vitesse de lacet wz (monde)."""
        d = self.d
        R = d.xmat[self.torse].reshape(3, 3)
        avant = R[:, 0].copy(); avant[2] = 0.0
        avant /= (np.linalg.norm(avant) + 1e-9)
        v = d.qvel[0:3]
        lateral = np.array([-avant[1], avant[0], 0.0])
        wz = (R @ d.qvel[3:6])[2]                    # vitesse angulaire torse -> monde, axe z
        return float(v @ avant), float(v @ lateral), float(wz)

    # ------------------------------------------------------------ pas
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.act_buf.append(a)
        applique = self.act_buf[-1 - self.delay]
        voulu = np.clip(self.default + self.echelle * applique, self.lo, self.hi)
        self.target = self.target + np.clip(voulu - self.target, -MAX_DELTA, MAX_DELTA)
        self.d.ctrl[:] = self.target
        mujoco.mj_step(self.m, self.d, self.n_sub)
        if self.randomize and self.np_random.random() < 0.01:
            self.d.qvel[0:2] += self.np_random.uniform(-0.2, 0.2, 2)   # poussée
        self.steps += 1

        reward, termes = self._recompense(a)
        self.last_action = a

        g = self._gravite()
        terminated = bool(g[2] > -0.7 or self.d.qpos[2] < 0.6 * self.z0)
        truncated = self.steps >= MAX_STEPS
        if terminated:
            reward -= 10.0
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, {"termes": termes}

    def _recompense(self, a):
        d = self.d
        vx, vy, wz = self._vitesses()
        g = self._gravite()
        plat = np.mean([np.clip(d.xmat[b].reshape(3, 3)[2, 2], 0, 1) for b in self.corps_pieds])
        termes = {
            "vx":      1.5 * np.exp(-(vx - self.cmd[0]) ** 2 / 0.002),
            "wz":      0.5 * np.exp(-(wz - self.cmd[1]) ** 2 / 0.05),
            "vy":     -1.0 * vy ** 2,
            "droit":  -2.0 * (g[0] ** 2 + g[1] ** 2),
            "hauteur": -10.0 * max(self.z0 - d.qpos[2] - 0.01, 0.0),        # ne pas s'affaisser (> 1 cm)
            "vivant":  0.2,
            "plat":    0.3 * (plat - 1.0),
            "smooth": -0.05 * np.sum((a - self.last_action) ** 2),
            "torque": -0.002 * np.sum(d.actuator_force ** 2),
        }
        ph = self._phase()
        en_l_air = np.array([ph < 0.5, ph >= 0.5]) if np.any(self.cmd != 0) else np.zeros(2, bool)
        contact = self._contacts_pieds()
        lev = d.xpos[self.corps_pieds, 2] - self.pied_z0
        termes["rythme"] = 0.5 * np.mean(contact != en_l_air)
        termes["levee"] = 0.5 * np.sum(en_l_air * np.clip(lev / CLEARANCE, 0, 1))
        return float(sum(termes.values())), termes

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
        self.viewer.sync()
        time.sleep(CTRL_DT)


# ====================================================================== outils
def dernier_checkpoint(run):
    zips = glob.glob(os.path.join(run, "ppo_*_steps.zip"))
    if zips:
        pas = lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1))
        z = max(zips, key=pas)
        return z, os.path.join(run, f"ppo_vecnormalize_{pas(z)}_steps.pkl")
    return os.path.join(run, "final.zip"), os.path.join(run, "vecnormalize.pkl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="dossier du run à regarder (sinon : test de la pose)")
    ap.add_argument("--vx", type=float, default=0.15)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--dr", action="store_true", help="avec randomisation")
    args = ap.parse_args()

    env = WalkEnv(render_mode="human", randomize=args.dr)
    print(f"pose de marche : debout_ok={env.debout_ok}  z0={env.z0:.3f}")

    if args.run is None:
        # test : tenir la pose de marche (action 0) pendant 10 s
        obs, _ = env.reset(options={"vx": 0.0, "wz": 0.0})
        for _ in range(MAX_STEPS):
            obs, r, term, trunc, _ = env.step(np.zeros(env.nu))
            if term:
                print("TOMBÉ : la pose de marche ne tient pas, corriger POSE_MARCHE"); break
        print(f"z = {env.d.qpos[2]:.3f}   gravité z = {env._gravite()[2]:+.2f}")
        while env.viewer is not None and env.viewer.is_running():
            env.viewer.sync(); time.sleep(0.05)
    else:
        from stable_baselines3 import PPO
        charge = None
        while env.viewer is None or env.viewer.is_running():
            z, pkl = dernier_checkpoint(args.run)
            if z != charge:
                model = PPO.load(z, device="cpu")
                with open(pkl, "rb") as f:
                    vn = pickle.load(f)
                norm = lambda o: np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon),
                                         -vn.clip_obs, vn.clip_obs).astype(np.float32)
                charge = z
                print(f"=== {os.path.basename(z)} ===")
            obs, _ = env.reset(options={"vx": args.vx, "wz": args.wz})
            fini, n, dist = False, 0, 0.0
            while not fini:
                action, _ = model.predict(norm(obs), deterministic=True)
                obs, r, term, trunc, _ = env.step(action)
                vx, _, wz = env._vitesses()
                dist += vx * CTRL_DT; n += 1
                fini = term or trunc
            print(f"cmd vx={args.vx:.2f} wz={args.wz:+.2f}  ->  vx moy={dist / (n * CTRL_DT):.3f} m/s  "
                  f"durée {n * CTRL_DT:.1f} s {'(chute)' if term else ''}")
