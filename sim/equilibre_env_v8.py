"""
equilibre_env_v8.py — v7c avec l'ACTIONNEUR STS3215 12 V MESURÉ (banc du 17/12) + modèle BAM (Rhoban).

Banc (IUT, 17/12) : en sortie d'usine le servo suit un profil d'accélération interne (temps mort 70-87 ms,
montée 220 ms). Réglage retenu sur TOUS les servos : registre 85 = 254, 86 = 0 (profil coupé), 41 = 0,
P (21) = 64, D (22) = 64 -> temps mort ~19 ms, montée ~55 ms (0,3 rad), dépassement 1,5-5 %, vmax ~5 rad/s.
Ces chiffres sont reproduits à ~10 % près par le modèle BAM « feetech_sts3215_12V » (M1, identifié profil
coupé : github.com/Rhoban/bam, bam/params/feetech_sts3215_12V/m1.json) :
    duty  = clip(kp_fw x 0,166 x 1,044 x erreur(rad), ±0,97)        (firmware)
    couple = kt/R x (duty x V - kt x w) - frottement                    (moteur DC + réducteur)
    kt 2,226 N·m/A, R 4,06 Ohm, armature 0,028 kg·m², frottement sec 0,2 N·m, visqueux 0,0385 N·m·s/rad,
    consigne limitée en vitesse par le firmware à 4,94 rad/s, délai firmware ~4 ms.

Traduction exacte en actionneur MuJoCo « position » (à 12 V, kp_fw 64) :
    kp          = V x kp_fw x 0,166 x 1,044 x kt/R   ~ 73 N·m/rad   (avant : 25)
    forcerange  = 0,97 x V x kt/R                     ~ ±6,4 N·m    (avant : ±2,2)
    damping     = kt²/R + visqueux (f.c.é.m.)         ~ 1,26        (avant : 0,62)
    armature    = 0,028                                              (avant : 0,01)
    frictionloss= 0,2                                                (avant : 0,05)
  + limiteur de vitesse de la consigne (4,94 rad/s, appliqué à chaque pas physique de 2 ms)
  + latence : 4 ms (firmware) au nominal ; 4 à 14 ms + gigue de v7c avec la randomisation.
Le gain D firmware (64) n'est pas modélisé : la simu dépasse un peu plus que le vrai servo (~10 % contre 1,5-5 %),
ce qui est du côté prudent.

Randomisation (par épisode, physique plutôt que facteurs arbitraires) :
  - tension batterie 10,5-12,6 V (commune)        -> kp et couple max proportionnels
  - résistance moteur x1,0-1,25 (chaud, par servo)  -> kp, couple max et f.c.é.m. / R
  - dispersion de fabrication ±8 % sur kp (par servo)
  - armature ±15 %, frottement sec x0,6-1,5, vitesse max x0,9-1,05 (par servo)
  (masse, frottement au sol, bruit des capteurs, IMU, poussées : inchangés.)

Usage (depuis sim/) — reprise du meilleur v7c (même observation, même politique) :
  python train_equilibre.py --envs 16 --env v8 --resume runs/equilibre_v7c/ppo_98000000_steps.zip --steps 30000000 --lr 2e-4 --out runs/equilibre_v8
"""
import numpy as np
import mujoco

import getup_env as G
import equilibre_env_v7c as V7C
from equilibre_env_v7c import *          # noqa: F401,F403  (constantes pour piloter/eval)

# ---------------------------------------------------------------- servo STS3215 12 V (BAM M1 + banc)
KT, R_MOT = 2.2261708626710552, 4.061801280762969
ARMATURE, FROTTEMENT, VISQUEUX = 0.027981751468093476, 0.2, 0.03853392354141533
VMAX_FW = 4.939844309274142          # rad/s : limiteur de vitesse de la consigne (firmware)
GAIN_ERREUR = 0.166 * 1.0438063094224284
KP_FW = 64                           # registre 21 (réglé au banc)
V_NOM = 12.0
DUTY_MAX = 0.97


def kp_mujoco(v=V_NOM, kp_fw=KP_FW, r=R_MOT):
    return v * kp_fw * GAIN_ERREUR * KT / r


def tau_max(v=V_NOM, r=R_MOT):
    return DUTY_MAX * v * KT / r


def fcem(r=R_MOT):
    return KT ** 2 / r + VISQUEUX


DELAI_FW = 2                         # pas physiques de 2 ms : délai firmware (~4 ms), toujours présent
DR_V8 = dict(tension=(10.5, 12.6), r_chaud=(1.0, 1.25), kp_disp=(0.92, 1.08), armature=(0.85, 1.15),
             frottement=(0.6, 1.5), vmax=(0.9, 1.05))


class MarcheEnv(V7C.MarcheEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        m = self.m
        self.dofs_act = m.jnt_dofadr[m.actuator_trnid[:, 0]].copy()
        kp = np.full(self.nu, kp_mujoco())
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.dof_damping[self.dofs_act] = fcem()
        m.dof_armature[self.dofs_act] = ARMATURE
        m.dof_frictionloss[self.dofs_act] = FROTTEMENT
        tau = np.full(self.nu, tau_max())
        m.actuator_forcerange[:, 0] = -tau
        m.actuator_forcerange[:, 1] = tau
        # nouvelles valeurs nominales (relues par tirer_dr / attenuer_dr / l'observation privilégiée)
        self.nominal["kp"] = kp.copy()
        self.nominal["amorti"] = m.dof_damping.copy()
        self.nominal["armature"] = m.dof_armature.copy()
        self.nominal["frottement"] = m.dof_frictionloss.copy()
        self.tau_nominal = tau.copy()
        self.tau_max = tau.copy()
        self.vmax = np.full(self.nu, VMAX_FW)
        self.ctrl_lisse = np.zeros(self.nu)

    # ------------------------------------------------------------------ randomisation
    def tirer_dr(self, rng):
        super().tirer_dr(rng)                      # friction sol, masses, retard... (kp / couple réécrits ici)
        m, n = self.m, self.nominal
        m.dof_armature[:] = n["armature"]
        m.dof_frictionloss[:] = n["frottement"]
        self.vmax = np.full(self.nu, VMAX_FW)
        if not self.dr:
            return
        P = DR_V8
        v = rng.uniform(*P["tension"])
        r = R_MOT * rng.uniform(*P["r_chaud"], self.nu)
        kp = kp_mujoco(v, KP_FW, r) * rng.uniform(*P["kp_disp"], self.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        self.tau_max = tau_max(v, r)
        amorti = n["amorti"].copy()
        amorti[self.dofs_act] = fcem(r)
        m.dof_damping[:] = amorti
        m.dof_armature[self.dofs_act] = ARMATURE * rng.uniform(*P["armature"], self.nu)
        m.dof_frictionloss[self.dofs_act] = FROTTEMENT * rng.uniform(*P["frottement"], self.nu)
        self.vmax = VMAX_FW * rng.uniform(*P["vmax"], self.nu)

    def attenuer_dr(self, k):
        super().attenuer_dr(k)                     # kp, amortissement, couple max, masses, sol
        m, n = self.m, self.nominal
        m.dof_armature[:] = n["armature"] + k * (m.dof_armature - n["armature"])
        m.dof_frictionloss[:] = n["frottement"] + k * (m.dof_frictionloss - n["frottement"])
        self.vmax = VMAX_FW + k * (self.vmax - VMAX_FW)

    # ------------------------------------------------------------------ reset / physique
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        r = self.np_random
        self.k_delai = int(r.integers(DELAI_FW, V7C.DELAI_BASE_MAX + 1)) if self.dr else DELAI_FW
        self.ctrl_lisse = self.d.ctrl.copy()
        return obs, info

    def physique(self):
        """Latence (v7c) puis limiteur de vitesse du firmware sur la consigne, à chaque pas de 2 ms."""
        nouvelle = self.d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, V7C.GIGUE_MAX + 1))
        k = min(k, V7C.DELAI_MAX)
        pas_max = self.vmax * self.m.opt.timestep
        self.f_choc = 0.0
        for j in range(G.DECIM):
            cible = self.ctrl_prec if j < k else nouvelle
            self.ctrl_lisse += np.clip(cible - self.ctrl_lisse, -pas_max, pas_max)
            self.d.ctrl[:] = self.ctrl_lisse
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())
        self.d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle


# ====================================================================== vérifications
def echelon(env, amp=0.3, i=4, duree=0.4):
    """Échelon sur un servo, robot suspendu (base fixée) : temps mort 3 %, montée 10-90 %, dépassement."""
    m, d = env.m, env.d
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0, 0, 1.0]
    d.qpos[3:7] = G.KEY_DROIT
    d.qpos[env.qadr] = env.q_repos
    d.ctrl[:] = env.q_repos
    env.ctrl_lisse = d.ctrl.copy()
    env.ctrl_prec = d.ctrl.copy()
    env.k_delai, env.p_gigue = DELAI_FW, 0.0
    base = d.qpos[0:7].copy()
    q0 = d.qpos[env.qadr[i]]
    t, x = [], []
    for s in range(int(duree / 0.02)):
        d.ctrl[i] = env.q_repos[i] + amp
        for _ in range(1):
            env.physique()
            d.qpos[0:7], d.qvel[0:6] = base, 0.0   # robot tenu en l'air
        t.append((s + 1) * 0.02)
        x.append((d.qpos[env.qadr[i]] - q0) / amp)
    return t, x


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape)
    print(f"kp {kp_mujoco():.1f} N·m/rad, couple max {tau_max():.2f} N·m, f.c.é.m. {fcem():.3f}, "
          f"armature {ARMATURE:.3f}, frottement {FROTTEMENT}, vmax {VMAX_FW:.2f} rad/s")
    e = MarcheEnv(dr=True, pas_total=10 ** 9, poussees_auto=False)
    kps, taus, ks = [], [], []
    for s in range(100):
        e.reset(seed=s)
        kps.append(e.m.actuator_gainprm[:, 0].mean())
        taus.append(e.tau_max.mean())
        ks.append(e.k_delai)
    print(f"DR : kp {min(kps):.0f}-{max(kps):.0f}, couple max {min(taus):.2f}-{max(taus):.2f} N·m, "
          f"délai {2 * min(ks)}-{2 * max(ks)} ms")
