"""
ablation_dr.py — quel facteur de la randomisation empêche le pas AVANT ?

Pour un modèle d'équilibre (v7/v7b), on refait le test de poussée (1 s pour se poser, 0,1 s de poussée sur le
torse, 3 s d'observation ; réussi = pas de chute ET immobile < 5 cm/s à la fin) vers l'avant et l'arrière, avec :
  - nominal     : aucun facteur
  - complet     : tous les facteurs (= --dr de eval_equilibre)
  - seul_X      : uniquement le facteur X
  - sans_X      : tous sauf X
Facteurs : friction, masse, kp, amorti, couple (batterie/chauffe), retard (latence 0-40 ms), imu (montée de
travers), bruit (bruit des capteurs + décalage de calibration des servos).

Usage (depuis sim/) :
  python ablation_dr.py --zip runs/equilibre_v7b/best_model.zip --essais 12
"""
import argparse
import os
import pickle
import time

import numpy as np

import getup_env as G

FACTEURS = ["friction", "masse", "kp", "amorti", "couple", "retard", "imu", "bruit"]
BRUIT0 = dict(G.BRUIT)


def classe_env(M):
    class EnvAblation(M.MarcheEnv):
        actifs = set(FACTEURS)

        def tirer_dr(self, rng):
            super().tirer_dr(rng)
            if not self.dr:
                return
            m, n = self.m, self.nominal
            if "friction" not in self.actifs:
                m.geom_friction[:, 0] = n["friction"]
            if "masse" not in self.actifs:
                m.body_mass[:] = n["masse"]
                m.body_inertia[:] = n["inertie"]
            if "kp" not in self.actifs:
                m.actuator_gainprm[:, 0] = n["kp"]
                m.actuator_biasprm[:, 1] = -n["kp"]
            if "amorti" not in self.actifs:
                m.dof_damping[:] = n["amorti"]
            if "couple" not in self.actifs:
                self.tau_max = self.tau_nominal.copy()
            if "bruit" not in self.actifs:
                self.q_offset = np.zeros(self.nu)

        def reset(self, seed=None, options=None):
            for k in G.BRUIT:                                     # bruit des capteurs (lu à chaque _obs)
                G.BRUIT[k] = BRUIT0[k] if "bruit" in self.actifs else 0.0
            obs, info = super().reset(seed=seed, options=options)
            change = False
            if "retard" not in self.actifs and self.retard:
                self.retard, self.file_consignes, change = 0, [], True
            if "retard" not in self.actifs and hasattr(self, "k_delai"):      # v7c : latence fine
                self.k_delai, self.p_gigue = 0, 0.0
            if "imu" not in self.actifs:
                self.R_imu, change = np.eye(3), True
            if change:                                            # refaire l'historique avec les vraies valeurs
                self._hist, self._cle_hist = None, None
                obs = self._obs()
            return obs, info
    return EnvAblation


def essai(env, pol, F, angle_deg, seed):
    obs, _ = env.reset(seed=seed)
    term = False
    for t in range(50):
        obs, _, term, _, _ = env.step(pol(obs))
        if term:
            return False, True
    R = env.d.xmat[env.torse].reshape(3, 3)
    a = np.radians(angle_deg)
    f = R @ np.array([F * np.cos(a), F * np.sin(a), 0.0])
    f[2] = 0.0
    v = []
    for t in range(155):
        env.d.xfrc_applied[env.torse, :3] = f if t < 5 else 0.0
        obs, _, term, _, _ = env.step(pol(obs))
        if term:
            env.d.xfrc_applied[env.torse, :3] = 0.0
            return False, True
        v.append(float(np.linalg.norm(env.d.qvel[:2])))
    env.d.xfrc_applied[env.torse, :3] = 0.0
    return float(np.mean(v[-25:])) < 0.05, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="runs/equilibre_v7b/best_model.zip")
    ap.add_argument("--essais", type=int, default=12)
    ap.add_argument("--forces", default="4,5,6,7")
    ap.add_argument("--configs", default=None, help="liste séparée par des virgules (défaut : toutes)")
    args = ap.parse_args()
    import importlib
    from stable_baselines3 import PPO
    z = args.zip
    dossier = os.path.dirname(z)
    nom_env = open(os.path.join(dossier, "env.txt"), encoding="utf-8").read().strip()
    M = importlib.import_module(nom_env)
    pkl = (os.path.join(dossier, "best_vecnormalize.pkl") if z.endswith("best_model.zip")
           else z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"))
    m = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    vn = pickle.load(open(pkl, "rb"))
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
    pol = lambda o: m.predict(np.clip((o - mu) / sd, -10, 10).astype(np.float32), deterministic=True)[0]
    E = classe_env(M)
    configs = {"nominal": set(), "complet": set(FACTEURS)}
    configs.update({f"seul_{f}": {f} for f in FACTEURS})
    configs.update({f"sans_{f}": set(FACTEURS) - {f} for f in FACTEURS})
    if args.configs:
        configs = {k: v for k, v in configs.items() if k in args.configs.split(",")}
    forces = [float(x) for x in args.forces.split(",")]
    print(f"{z} ({nom_env}) — réussite % (chutes) sur {args.essais} essais")
    print(f"{'config':16s}" + "".join(f"  avant {F:.0f} N " for F in forces) + "".join(f" arrière {F:.0f} N" for F in forces))
    for nom, actifs in configs.items():
        env = E(dr=bool(actifs), pas_total=10 ** 9, poussees_auto=False, aide=0.0)
        env.actifs = actifs
        env.dr_force = bool(actifs)
        cases = []
        t0 = time.time()
        for ang in (0.0, 180.0):
            for F in forces:
                ok = ch = 0
                for s in range(args.essais):
                    r, c = essai(env, pol, F, ang, seed=1000 + 17 * s)
                    ok += r
                    ch += c
                cases.append(f"{100 * ok / args.essais:5.0f} ({ch:2d})")
        print(f"{nom:16s}" + " ".join(cases) + f"   [{time.time() - t0:.0f} s]", flush=True)
    for k in G.BRUIT:
        G.BRUIT[k] = BRUIT0[k]
