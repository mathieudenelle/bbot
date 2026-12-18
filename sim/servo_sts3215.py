"""
servo_sts3215.py — modèle du servo STS3215 12 V réglé au banc (17/12/2026), partagé par les environnements.

Réglage firmware (tous les servos, banc_servo.py config) : registre 85 = 254, 86 = 0 (profil d'accélération
coupé), 41 = 0, P (21) = 64, D (22) = 64.
Modèle BAM « feetech_sts3215_12V » M1 (Rhoban, github.com/Rhoban/bam), vérifié au banc à ~10 % près :
    duty   = clip(kp_fw x 0,166 x 1,044 x erreur(rad), ±0,97)
    couple = kt/R x (duty x V - kt x w) - frottement
Équivalent MuJoCo (actionneur « position ») : voir appliquer() ; plus un limiteur de vitesse de la consigne
(firmware, 4,94 rad/s) et un délai firmware de ~4 ms, appliqués à chaque pas physique de 2 ms par
l'environnement.
"""
import numpy as np

KT, R_MOT = 2.2261708626710552, 4.061801280762969
ARMATURE, FROTTEMENT, VISQUEUX = 0.027981751468093476, 0.2, 0.03853392354141533
VMAX_FW = 4.939844309274142          # rad/s : limiteur de vitesse de la consigne (firmware)
GAIN_ERREUR = 0.166 * 1.0438063094224284
KP_FW = 64                           # registre 21
V_NOM = 12.0
DUTY_MAX = 0.97

DELAI_FW = 2                         # pas physiques de 2 ms : délai firmware (~4 ms), toujours présent
DELAI_BASE_MAX = 7                   # avec randomisation : 4 à 14 ms par épisode (Pi + bus + firmware)
P_GIGUE, GIGUE_MAX = 0.10, 3         # 10 % des pas : 0 à 6 ms de plus
DELAI_MAX = 10                       # plafond : un pas de contrôle (20 ms)

DR = dict(tension=(10.5, 12.6), r_chaud=(1.0, 1.25), kp_disp=(0.92, 1.08), armature=(0.85, 1.15),
          frottement=(0.6, 1.5), vmax=(0.9, 1.05))


def kp_mujoco(v=V_NOM, kp_fw=KP_FW, r=R_MOT):
    return v * kp_fw * GAIN_ERREUR * KT / r


def tau_max(v=V_NOM, r=R_MOT):
    return DUTY_MAX * v * KT / r


def fcem(r=R_MOT):
    return KT ** 2 / r + VISQUEUX


class ServoReel:
    """Mixin : à placer AVANT la classe d'environnement (class Env(ServoReel, Base)). La base doit fournir
    m, d, nu, nominal, tau_nominal, tau_max, dr, np_random, force_interdite(), tirer_dr(), attenuer_dr()."""

    def installer_servo(self):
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
        self.nominal["kp"] = kp.copy()
        self.nominal["amorti"] = m.dof_damping.copy()
        self.nominal["armature"] = m.dof_armature.copy()
        self.nominal["frottement"] = m.dof_frictionloss.copy()
        self.tau_nominal = tau.copy()
        self.tau_max = tau.copy()
        self.vmax = np.full(self.nu, VMAX_FW)
        self.ctrl_lisse = np.zeros(self.nu)
        self.ctrl_prec = np.zeros(self.nu)
        self.k_delai, self.p_gigue = DELAI_FW, 0.0

    def tirer_dr(self, rng):
        super().tirer_dr(rng)
        m, n = self.m, self.nominal
        m.dof_armature[:] = n["armature"]
        m.dof_frictionloss[:] = n["frottement"]
        self.vmax = np.full(self.nu, VMAX_FW)
        if not self.dr:
            return
        v = rng.uniform(*DR["tension"])
        r = R_MOT * rng.uniform(*DR["r_chaud"], self.nu)
        kp = kp_mujoco(v, KP_FW, r) * rng.uniform(*DR["kp_disp"], self.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        self.tau_max = tau_max(v, r)
        amorti = n["amorti"].copy()
        amorti[self.dofs_act] = fcem(r)
        m.dof_damping[:] = amorti
        m.dof_armature[self.dofs_act] = ARMATURE * rng.uniform(*DR["armature"], self.nu)
        m.dof_frictionloss[self.dofs_act] = FROTTEMENT * rng.uniform(*DR["frottement"], self.nu)
        self.vmax = VMAX_FW * rng.uniform(*DR["vmax"], self.nu)

    def attenuer_dr(self, k):
        super().attenuer_dr(k)
        m, n = self.m, self.nominal
        m.dof_armature[:] = n["armature"] + k * (m.dof_armature - n["armature"])
        m.dof_frictionloss[:] = n["frottement"] + k * (m.dof_frictionloss - n["frottement"])
        self.vmax = VMAX_FW + k * (self.vmax - VMAX_FW)

    def tirer_delai(self, actif):
        r = self.np_random
        self.k_delai = int(r.integers(DELAI_FW, DELAI_BASE_MAX + 1)) if actif else DELAI_FW
        self.p_gigue = P_GIGUE if actif else 0.0
        self.ctrl_lisse = self.d.ctrl.copy()
        self.ctrl_prec = self.d.ctrl.copy()

    def physique_servo(self, n_pas, mj_step):
        """Latence (délai firmware + Pi, gigue) puis limiteur de vitesse de la consigne, à chaque pas de 2 ms."""
        nouvelle = self.d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, GIGUE_MAX + 1))
        k = min(k, DELAI_MAX)
        pas_max = self.vmax * self.m.opt.timestep
        self.f_choc = 0.0
        for j in range(n_pas):
            cible = self.ctrl_prec if j < k else nouvelle
            self.ctrl_lisse += np.clip(cible - self.ctrl_lisse, -pas_max, pas_max)
            self.d.ctrl[:] = self.ctrl_lisse
            mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())
        self.d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle
