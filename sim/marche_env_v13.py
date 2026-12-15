"""
marche_env.py — marche commandée pour proto_v4 (géométrie CAO), pensée pour une politique UTILISABLE.

Commande (ce que la manette donnera) : vx avant/arrière [m/s], vy latéral [m/s], wz rotation [rad/s].
La commande change en cours d'épisode (toutes les 3-6 s), avec 15 % de « reste sur place ».

Reprend de getup_env.py (pour que relevage et marche soient compatibles sur le vrai robot) :
  - même modèle, même posture de repos POSE_REPOS (hanche -41 / genou 70 / cheville -29)
  - même filtre passe-bas sur les actions (ALPHA), même limite de vitesse servo (MAX_DELTA)
  - mêmes observations de base (42) + commande (3) + horloge de marche (2) = 47
  - même randomisation de domaine (masses, frottements, servos, latence, bruit capteurs, poussées)

Action RÉSIDUELLE autour d'une DÉMARCHE DE BASE (v2) :
  consigne = q_repos + amp * ref(phase, commande) + ECHELLE * action_filtrée
  ref = pied levé en sinus (hanche -A, genou +2A, cheville -A : semelle parallèle au sol), pas avant/arrière
  proportionnel à vx, lacet proportionnel à wz, roulis proportionnel à vy. amp passe en douceur de 0 (commande
  nulle : debout immobile) à 1. La politique corrige l'équilibre et ajuste le pas au lieu de le découvrir seule.
  -> À REPRODUIRE À L'IDENTIQUE SUR LE PI : ref_marche() + amp, mêmes constantes.

Pour ne pas rester coincé sans surveillance :
  - curriculum de commande PAR ENVIRONNEMENT : les plages de vitesse s'élargissent quand le suivi
    est bon, se resserrent après des chutes (niveau 0,3 -> 1)
  - randomisation de domaine OFF au début, montée progressive (DR_DEBUT -> DR_PLEIN pas par env)
  - fin d'épisode sur chute (pas d'optimum « ramper ») ; garde-fou NaN / instabilité
  - (train_marche.py) sauvegarde du MEILLEUR modèle sur un test fixe, LR décroissant, target_kl

Usage (depuis sim/) :
  python marche_env.py                 # tests : pose, stabilité, récompenses, vitesse
"""
import os

import mujoco
import numpy as np
from gymnasium import spaces

import getup_env as G
from getup_env import GetupEnv, KEY_DROIT

CTRL_DT = 0.02
EP_LEN = 1000                 # 20 s
# Cadence variable : cycle long (pas lents) à faible vitesse, court à vitesse max. La phase est intégrée
# (phase += dt / période) pour rester continue quand la période change. À reproduire sur le Pi.
PERIODE_LENTE = 0.42          # s, commande faible
PERIODE_RAPIDE = 0.32         # s, commande max
GAIT_PERIOD = 0.3             # s : un pas gauche + un pas droit (~3,3 Hz, petits pas rapides)
CLEARANCE = 0.015             # m : hauteur visée du pied en l'air
# Démarche de base (degrés)
REF_LEVE = 15.0               # amplitude du lever de pied (genou 2x)
REF_PAS = 60.0                # pas avant/arrière : deg par m/s de vx pour un cycle de 0,3 s (x période/0,3)
REF_LACET = 12.0              # lacet : deg par rad/s de wz           (0,6 rad/s -> 15°)
REF_ROULIS = 120.0            # pas chassé : deg par m/s de vy        (0,06 m/s -> 7°)
# Couple : en marche, des pics brefs jusqu'à 2,2 N·m sont normaux (servo réel : protection seulement si
# > 80 % du couple bloqué pendant 2 s). On ne pénalise que légèrement au-dessus de 1,8 N·m.
K_MOY = CTRL_DT / 0.4             # moyenne glissante des vitesses sur ~un cycle
# Semelle à plat : sans roulis de cheville, écarter les hanches met le pied sur sa tranche (moins stable,
# servos plus chargés). Pénalité sur les pieds POSÉS : K x (1 - cos inclinaison). Démarche de base ~0,07/pas,
# pieds sur la tranche (12-15°) ~0,4-0,7/pas.
K_PLAT = 10.0
# Symétrie : différence gauche/droite des angles MOYENNÉE sur ~1 s (roulis en miroir ; lacet exclu car un
# virage demande un lacet asymétrique). Empêche une jambe de rester en permanence devant l'autre.
K_SYM = 2.0
# Posture de repos à l'arrêt : sans ce terme, la politique se tient presque tendue (moins de couple aux
# genoux) au lieu de la posture accroupie. Écart aux angles de POSE_REPOS des jambes, commande nulle seulement.
K_REPOS = 0.3
# --- v12 --------------------------------------------------------------------------------------------------
# ARRÊT : l'horloge de marche est FIGÉE (plus de rythme à suivre) et le mouvement est pénalisé plus fort.
K_CALME_ARRET = 0.3
# RATTRAPAGE : à l'arrêt, si la centrale inertielle détecte un déséquilibre (inclinaison > 8° ou vitesse de
# basculement > 1,5 rad/s), l'horloge repart pendant 1 s pour que la politique puisse caler un pas (la démarche
# de base reste à zéro : c'est la politique qui décide de faire un pas). Seuils mesurés : repos < 4° / 0,5 rad/s, poussée 3 N -> 13° / 1,3 rad/s.
# -> À REPRODUIRE SUR LE PI (mêmes seuils, même durée).
SEUIL_INCL_RATTRAPAGE = np.radians(8.0)
SEUIL_GYRO_RATTRAPAGE = 1.5     # 0,8 se déclenchait sur la simple agitation de la politique (28 % du temps)
DUREE_RATTRAPAGE = 50
PROBA_POUSSEE_ARRET = 0.01      # poussées plus fréquentes à l'arrêt (par pas de 20 ms)
# --- v13 --------------------------------------------------------------------------------------------------
# SYMÉTRIE DYNAMIQUE : en marche droite, la jambe G à la phase φ doit refaire ce que la jambe D a fait à φ+0,5
# (en miroir). v12 : roulis 11° / 3°, cheville 17° / 7° (G / D), invisible pour la symétrie « moyenne ».
K_SYM_DYN = 3.0
NB_PHASE = 20                   # résolution de l'historique de la jambe D sur un cycle
# ÉNERGIE : puissance mécanique des servos Σ|couple x vitesse| (v12 : ~20 W à 0,15 m/s, très gourmand)
K_ENERGIE = 0.01
FORCE_POUSSEE_MIN = 0.5         # poussées entre 50 et 100 % de POUSSEE_MAX (pratiquer le pas de rattrapage)
K_PEN_RATTRAPAGE = 0.3          # part des pénalités de mouvement/posture appliquée pendant un rattrapage
K_RATTRAPAGE = 0.2              # coût par pas en rattrapage (sans bonus de pas) : revenir au repos dès que stable
# CAP : la politique n'a pas de mémoire et ne voit que le gyroscope instantané, qui oscille de ±0,5 rad/s à
# chaque pas : une dérive moyenne de 0,16 rad/s lui était invisible. On lui donne le gyro z MOYENNÉ (~0,4 s).
# -> À REPRODUIRE SUR LE PI (moyenne glissante du gyro z de l'IMU, même constante de temps, même échelle).
K_MOY_GYRO = CTRL_DT / 0.4
ECHELLE_GYRO_MOY = 2.0
BIAIS_GYRO = 0.02               # rad/s : biais aléatoire du gyro z par épisode (DR), comme une vraie IMU
# --- v12b (évaluation approfondie de v11) ----------------------------------------------------------------
RETARD_MAX = 2                  # pas de 20 ms : latence Pi + bus servos jusqu'à 40 ms (v11 : 40 ms -> suivi 0,85 -> 0,46)
INCL_IMU_MAX = np.radians(3.0)  # IMU montée de travers (v11 : 6° -> chute) ; à étalonner sur le vrai robot
K_GLISSE = 0.5                  # pénalité de glissement des pieds au sol, linéaire en m/s (v11 : 87-114 mm/s)
F_IMPACT = 16.0                 # N : au-delà (~1,4 x le poids), un appui est un choc (v11 : 22-37 N)
K_IMPACT = 0.03                 # par newton au-delà du seuil
P_LATERAL = 0.20                # part des commandes « pas chassé pur » (v11 faible en latéral)
P_RECUL = 0.15                  # part des commandes « recul »
K_MOY_SYM = CTRL_DT / 1.0
COUPLE_OK_MARCHE = 1.8
K_COUPLE_MARCHE = 0.3
REF_TAUX = 0.1                # vitesse de montée/descente de amp par pas de 20 ms
# Plages de commande à niveau 1 (petit robot de ~30 cm : Microduck ~0,2 m/s)
VX = (-0.10, 0.20)
VY = (-0.06, 0.06)
WZ = (-1.0, 1.0)
P_IMMOBILE = 0.15             # part des commandes « rester sur place »
CHANGE_CMD = (150, 300)       # nouvelle commande toutes les 3-6 s
SEUIL_CMD = 0.02              # en dessous : commande considérée comme nulle

# Amplitude de l'action résiduelle (degrés) par type de joint
ECHELLE = {"cou": 10.0, "hanche_lacet": 22.0, "hanche_roulis": 15.0,
           "hanche_tangage": 35.0, "genou": 40.0, "cheville": 30.0}

# Randomisation de domaine progressive (en pas de CET environnement ; x8 envs pour le total)
DR_AUTO = os.environ.get("MARCHE_DR", "1") == "1"
DR_DEBUT = 2_000_000          # ~16 M pas au total avec 8 envs
DR_PLEIN = 4_000_000          # ~32 M pas au total
POUSSEE_MAX = 5.0             # N (0,1 s) -> jusqu'à ~0,43 m/s : au-delà de ~4 N il faut faire un pas pour se rattraper

# Chute
Z_CHUTE = 0.10
INCLINAISON_CHUTE = -0.6      # composante z de la gravité projetée (> ~53° d'inclinaison)


def _par_joint(nom, table, defaut=0.0):
    for k, v in table.items():
        if nom.startswith(k):
            return v
    return defaut


class MarcheEnv(GetupEnv):
    def __init__(self, render_mode=None, dr=None, niveau=0.5, pas_total=0, n_envs=8):
        super().__init__(render_mode=render_mode, dr=False)
        m = self.m
        self.dr_force = dr                   # None = automatique (montée progressive)
        self.echelle = np.radians([_par_joint(n, ECHELLE, 10.0) for n in self.noms])
        self.geoms_pieds = [m.geom("pied_G").id, m.geom("pied_D").id]
        self.demi_semelle = m.geom_size[self.geoms_pieds[0]][2]

        n_obs = 42 + 3 + 2 + 1          # + gyro z moyenné (v12)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)

        self.cmd = np.zeros(3)
        self.niveau = niveau                 # curriculum de commande (0,3 -> 1)
        self.pas_total = pas_total           # pas vécus par cet env (montée de la DR)
        # seuils de DR exprimés en pas TOTAUX (16 M / 32 M) quel que soit le nombre d'environnements
        self.dr_debut = DR_DEBUT * 8 // n_envs
        self.dr_plein = DR_PLEIN * 8 // n_envs
        self.intensite = 0.0
        self.fixe = None                     # commande imposée (test / viewer)
        n = self.noms
        self.i_jambes = np.array([i for i, nom in enumerate(n) if not nom.startswith("cou")])
        self.i_ref = {c: [n.index(f"{c}_{j}") for j in "GD"]
                      for c in ("hanche_lacet", "hanche_roulis", "hanche_tangage", "genou", "cheville")}
        self.amp = 0.0
        self.v_moy = np.zeros(3)             # vx, vy, wz moyennées sur ~1 cycle de pas (récompense de suivi)
        self.R_imu = np.eye(3)
        self.file_consignes = []
        self.i_sym_G = [n.index(f"{j}_G") for j in ("hanche_roulis", "hanche_tangage", "genou", "cheville")]
        self.i_sym_D = [n.index(f"{j}_D") for j in ("hanche_roulis", "hanche_tangage", "genou", "cheville")]
        self.signe_sym = np.array([-1.0, 1.0, 1.0, 1.0])   # roulis en miroir
        self.asym = np.zeros(4)
        jd = ("hanche_lacet", "hanche_roulis", "hanche_tangage", "genou", "cheville")
        self.i_dyn_G = [n.index(f"{j}_G") for j in jd]
        self.i_dyn_D = [n.index(f"{j}_D") for j in jd]
        self.signe_dyn = np.array([-1.0, -1.0, 1.0, 1.0, 1.0])   # lacet et roulis en miroir
        self.hist_D = np.zeros((NB_PHASE, 5))
        self.hist_ok = np.zeros(NB_PHASE, bool)

    # ------------------------------------------------------------------ commande
    def tirer_commande(self):
        if self.fixe is not None:
            self.cmd = np.array(self.fixe, dtype=float)
            return
        r = self.np_random
        self.prochain_cmd = self.t + int(r.integers(*CHANGE_CMD))   # (bug v11 : oublié pour l'arrêt)
        if r.random() < P_IMMOBILE:
            self.cmd = np.zeros(3)
            return
        k = self.niveau
        mode = r.random()
        if mode < P_LATERAL:                                 # pas chassé pur
            vx, vy = 0.0, r.choice([-1, 1]) * r.uniform(min(0.02, 0.5 * VY[1] * k), VY[1] * k)
            wz = r.uniform(-0.2, 0.2) * k if r.random() < 0.3 else 0.0
        elif mode < P_LATERAL + P_RECUL:                     # recul
            vx, vy = r.uniform(VX[0] * k, min(-0.01, 0.5 * VX[0] * k)), 0.0
            wz = r.uniform(WZ[0] * k, WZ[1] * k) * 0.5 if r.random() < 0.3 else 0.0
        else:
            vx = r.uniform(VX[0] * k, VX[1] * k)
            vy = r.uniform(VY[0] * k, VY[1] * k) if r.random() < 0.5 else 0.0
            wz = r.uniform(WZ[0] * k, WZ[1] * k) if r.random() < 0.5 else 0.0
        self.cmd = np.array([vx, vy, wz])

    def ref_marche(self):
        """Décalage articulaire de la démarche de base (rad), pour amp = 1."""
        ph = self.phase()
        vx, vy, wz = self.cmd
        d = np.zeros(self.nu)
        for k in range(2):                                   # 0 = gauche (en l'air sur ph < 0,5), 1 = droite
            lp = (ph - 0.5 * k) % 1.0
            leve = np.sin(np.pi * lp / 0.5) if lp < 0.5 else 0.0
            c = np.cos(2 * np.pi * lp)                       # +1 début d'oscillation, -1 milieu d'appui
            pas = REF_PAS * (self.periode / 0.3) * vx * c
            d[self.i_ref["hanche_tangage"][k]] = -REF_LEVE * leve + pas
            d[self.i_ref["genou"][k]] = 2 * REF_LEVE * leve
            d[self.i_ref["cheville"][k]] = -REF_LEVE * leve - pas
            d[self.i_ref["hanche_lacet"][k]] = -REF_LACET * wz * c
            d[self.i_ref["hanche_roulis"][k]] = REF_ROULIS * vy * c
        return np.radians(d)

    def immobile(self):
        return np.abs(self.cmd[:2]).max() < SEUIL_CMD and abs(self.cmd[2]) < 2 * SEUIL_CMD

    def arret(self):
        """Vrai arrêt : commande nulle ET pas de rattrapage en cours (horloge figée, posture de repos)."""
        return self.immobile() and self.rattrapage == 0

    def imu(self):
        """Ce que mesure la centrale inertielle (bruitée si DR) : gravité projetée, gyro."""
        g, w = self.R_imu @ self.gravite_projetee(), self.R_imu @ self.gyro()
        if self.dr:
            r = self.np_random
            g = g + r.normal(0, G.BRUIT["gravite"], 3)
            w = w + r.normal(0, G.BRUIT["gyro"], 3)
            w[2] += self.biais_gyro
        return g, w

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super(GetupEnv, self).reset(seed=seed)           # gym.Env.reset (graine), pas celui du relevage
        options = options or {}
        r = self.np_random
        m, d = self.m, self.d

        # randomisation de domaine : forcée, ou montée progressive avec les pas vécus
        if self.dr_force is not None:
            self.intensite = 1.0 if self.dr_force else 0.0
        elif DR_AUTO:
            self.intensite = float(np.clip((self.pas_total - self.dr_debut) / (self.dr_plein - self.dr_debut), 0, 1))
        else:
            self.intensite = 0.0
        self.dr = self.intensite > 0
        self.tirer_dr(r)
        if self.dr and self.intensite < 1.0:              # ramener les tirages vers le nominal
            self.attenuer_dr(self.intensite)
        m.actuator_forcerange[:, 0] = -self.tau_max
        m.actuator_forcerange[:, 1] = self.tau_max

        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0, 0, self.z_repos + 0.003]
        d.qpos[3:7] = KEY_DROIT
        q0 = np.clip(self.q_repos + r.uniform(-0.03, 0.03, self.nu), self.lo, self.hi)
        d.qpos[self.qadr] = q0
        d.ctrl[:] = q0
        for _ in range(150):                             # 0,3 s pour se poser
            mujoco.mj_step(m, d)

        self.t = 0
        self.ph = 0.0
        self.periode = PERIODE_LENTE
        self.target = q0.copy()
        self.consigne_prec = q0.copy()
        self.last_action = np.zeros(self.nu)
        self.a_filtree = np.zeros(self.nu)
        self.poussee_pas = 0
        self.serie_debout = 0
        d.xfrc_applied[:] = 0.0
        self.suivi, self.n_suivi = 0.0, 0
        self.fixe = options.get("cmd", None)
        self.tirer_commande()
        self.amp = 0.0
        self.v_moy = np.zeros(3)
        self.asym = np.zeros(4)
        self.hist_ok[:] = False
        self.rattrapage = 0
        self.w_moy = 0.0
        if self.dr:
            self.retard = int(r.integers(0, RETARD_MAX + 1)) if r.random() < self.intensite else 0
            ax = r.normal(size=3)
            ax[2] = 0.0
            ax /= np.linalg.norm(ax) + 1e-9
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, ax, r.uniform(0, INCL_IMU_MAX * self.intensite))
            R9 = np.zeros(9)
            mujoco.mju_quat2Mat(R9, q)
            self.R_imu = R9.reshape(3, 3)
        else:
            self.retard = 0
            self.R_imu = np.eye(3)
        self.file_consignes = [self.target.copy() for _ in range(self.retard)]
        self.biais_gyro = r.uniform(-BIAIS_GYRO, BIAIS_GYRO) * self.intensite if self.dr else 0.0
        return self._obs(), {}

    def attenuer_dr(self, k):
        """Interpole le robot tiré au hasard vers le robot nominal (k = 0 nominal, 1 plein)."""
        m, n = self.m, self.nominal
        m.geom_friction[:, 0] = n["friction"] + k * (m.geom_friction[:, 0] - n["friction"])
        m.body_mass[:] = n["masse"] + k * (m.body_mass - n["masse"])
        m.body_inertia[:] = n["inertie"] + k * (m.body_inertia - n["inertie"])
        kp = n["kp"] + k * (m.actuator_gainprm[:, 0] - n["kp"])
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.dof_damping[:] = n["amorti"] + k * (m.dof_damping - n["amorti"])
        self.tau_max = self.tau_nominal + k * (self.tau_max - self.tau_nominal)
        self.q_offset = k * self.q_offset
        if self.np_random.random() > k:
            self.retard = 0

    # ------------------------------------------------------------------ obs
    def phase(self):
        return self.ph

    def periode_cible(self):
        """Cycle de marche selon la commande : PERIODE_LENTE à faible vitesse -> PERIODE_RAPIDE à vitesse max."""
        vx, vy, wz = self.cmd
        if self.rattrapage > 0:
            return PERIODE_RAPIDE                            # pas rapides pour se rattraper
        s = max(vx / VX[1] if vx > 0 else vx / VX[0], abs(vy) / VY[1], abs(wz) / WZ[1])
        s = float(np.clip(s, 0.0, 1.0))
        return PERIODE_LENTE - (PERIODE_LENTE - PERIODE_RAPIDE) * s

    def _obs(self):
        base = super()._obs()           # 42 (bruitées si DR, avec q en absolu, zéro = jambes tendues)
        base[0:3] = self.R_imu @ base[0:3]                   # IMU montée de travers (DR)
        base[3:6] = self.R_imu @ base[3:6]
        if self.dr and self.intensite < 1.0:
            pass                        # bruit déjà à pleine échelle dans GetupEnv : acceptable
        ph = 2 * np.pi * self.phase()
        extra = np.concatenate([self.cmd * np.array([5.0, 5.0, 1.0]),   # ~[-1, 1]
                                [np.sin(ph), np.cos(ph)],
                                [self.w_moy * ECHELLE_GYRO_MOY]])           # gyro z moyenné (v12)
        return np.concatenate([base, extra]).astype(np.float32)

    # ------------------------------------------------------------------ outils
    def vitesse_locale(self):
        """vx, vy dans le repère de cap du robot ; wz."""
        R = self.d.xmat[self.torse].reshape(3, 3)
        cap = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(cap), np.sin(cap)
        v = self.d.qvel[0:3]
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]]), self.d.qvel[5]

    def contacts_pieds(self):
        c = np.zeros(2, bool)
        n = self.d.ncon
        if n:
            geom = self.d.contact.geom[:n]
            for i, g in enumerate(self.geoms_pieds):
                c[i] = np.any(((geom[:, 0] == g) & (geom[:, 1] == self.sol)) |
                              ((geom[:, 1] == g) & (geom[:, 0] == self.sol)))
        return c

    def forces_pieds(self):
        """Force normale sol -> chaque pied (N)."""
        f = np.zeros(2)
        f6 = np.zeros(6)
        n = self.d.ncon
        if n:
            geom = self.d.contact.geom[:n]
            for i in range(n):
                g1, g2 = geom[i]
                if self.sol not in (g1, g2):
                    continue
                for k, gp in enumerate(self.geoms_pieds):
                    if gp == g1 or gp == g2:
                        mujoco.mj_contactForce(self.m, self.d, i, f6)
                        f[k] += f6[0]
        return f

    def hauteur_pieds(self):
        return np.array([self.d.geom_xpos[g][2] - self.demi_semelle for g in self.geoms_pieds])

    def vitesse_pieds(self):
        return np.array([np.linalg.norm(self.d.cvel[b][3:5]) for b in self.corps_pieds])

    def tombe(self):
        return self.d.qpos[2] < Z_CHUTE or self.gravite_projetee()[2] > INCLINAISON_CHUTE \
            or self.appui_interdit() > 0

    # ------------------------------------------------------------------ step
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # démarche de base seulement quand une vitesse est demandée ; en rattrapage, l'horloge tourne mais la
        # démarche de base ne force aucun pas (sinon marcher sur place redéclenche le rattrapage sans fin)
        self.amp = np.clip(self.amp + (-REF_TAUX if self.immobile() else REF_TAUX), 0.0, 1.0)
        base = self.q_repos + self.amp * self.ref_marche()
        if G.FILTRE:
            self.a_filtree = G.ALPHA * action + (1.0 - G.ALPHA) * self.a_filtree
            voulu = base + self.echelle * self.a_filtree
        else:
            voulu = base + self.echelle * action
        voulu = np.clip(voulu, self.lo, self.hi)
        self.target = self.target + np.clip(voulu - self.target, -G.MAX_DELTA, G.MAX_DELTA)

        if self.retard:                                      # latence de 0 à RETARD_MAX pas
            self.file_consignes.append(self.target.copy())
            self.d.ctrl[:] = self.file_consignes.pop(0)
        else:
            self.d.ctrl[:] = self.target
        self.consigne_prec = self.target.copy()

        if self.dr and self.t > 50:                       # poussées après 1 s
            r = self.np_random
            proba = PROBA_POUSSEE_ARRET if self.immobile() else G.POUSSEE["proba"]
            if self.poussee_pas == 0 and r.random() < proba:
                a = r.uniform(0, 2 * np.pi)
                f = r.uniform(FORCE_POUSSEE_MIN, 1.0) * POUSSEE_MAX * self.intensite
                self.poussee = np.array([f * np.cos(a), f * np.sin(a), 0.0])
                self.poussee_pas = G.POUSSEE["duree"]
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

        self.f_choc = 0.0
        for _ in range(G.DECIM):
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())
        self.t += 1
        g_imu, w_imu = self.imu()
        self.w_moy += K_MOY_GYRO * (w_imu[2] - self.w_moy)
        if self.immobile():
            desequilibre = (np.arcsin(min(1.0, float(np.hypot(g_imu[0], g_imu[1])))) > SEUIL_INCL_RATTRAPAGE
                            or float(np.hypot(w_imu[0], w_imu[1])) > SEUIL_GYRO_RATTRAPAGE)
            self.rattrapage = DUREE_RATTRAPAGE if desequilibre else max(0, self.rattrapage - 1)
        else:
            self.rattrapage = 0
        self.periode = self.periode_cible()
        if not self.arret():                                 # horloge figée à l'arrêt
            self.ph = (self.ph + CTRL_DT / self.periode) % 1.0
        self.pas_total += 1

        # garde-fou numérique : un état non fini ou explosif termine l'épisode proprement
        if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(self.d.qvel))) \
                or np.abs(self.d.qvel).max() > 200:
            mujoco.mj_resetData(self.m, self.d)
            mujoco.mj_forward(self.m, self.d)
            obs = np.nan_to_num(self._obs())
            return obs, -5.0, True, False, {"termes": {"instable": -5.0}}

        tombe = self.tombe()
        reward, termes = self._reward(action, tombe)
        self.last_action = action.copy()

        if self.fixe is None and self.t >= getattr(self, "prochain_cmd", 10 ** 9):
            self.tirer_commande()
        if not self.immobile():
            self.suivi += termes["suivi_vx_vy"] / 1.5
            self.n_suivi += 1

        terminated = bool(tombe)
        truncated = self.t >= EP_LEN
        if terminated or truncated:
            self.maj_curriculum(tombe)
        info = {"termes": termes, "niveau": self.niveau, "intensite_dr": self.intensite}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    def maj_curriculum(self, tombe):
        if self.fixe is not None:
            return
        score = self.suivi / max(self.n_suivi, 1)
        if tombe and self.t < EP_LEN // 2:
            self.niveau = max(0.3, self.niveau - 0.05)
        elif not tombe and score > 0.6:
            self.niveau = min(1.0, self.niveau + 0.05)

    # ------------------------------------------------------------------ reward
    def _reward(self, action, tombe):
        v, wz = self.vitesse_locale()
        # la vitesse oscille à chaque pas : on suit la vitesse moyenne sur ~1 cycle (EMA, constante ~0,3 s)
        self.v_moy += K_MOY * (np.array([v[0], v[1], wz]) - self.v_moy)
        v, wz = self.v_moy[:2], self.v_moy[2]
        g = self.gravite_projetee()
        contact = self.contacts_pieds()
        hp = self.hauteur_pieds()
        immobile = self.arret()                              # vrai arrêt (pas pendant un rattrapage)
        F = self.d.actuator_force

        # horloge : pied G en l'air sur la 1re moitié du cycle, D sur la 2e
        ph = self.phase()
        en_l_air = np.array([ph < 0.5, ph >= 0.5])
        if self.immobile():
            # arrêt ET rattrapage : même récompense d'arrêt. En rattrapage, mouvement et posture ne comptent
            # qu'à 30 % (faire un pas pour ne pas tomber reste rentable) et le mode coûte K_RATTRAPAGE :
            # rester en rattrapage sans raison est toujours perdant (v12b : +1,91 en rattrapage > +1,75 à l'arrêt)
            k = 1.0 if immobile else K_PEN_RATTRAPAGE
            pas = 0.3 * float(contact.all()) - (0.0 if immobile else K_RATTRAPAGE)
            hauteur = 0.0
            calme = -k * K_CALME_ARRET * min(np.sum(self.dq() ** 2), 100.0)
            ecart = self.d.qpos[self.qadr][self.i_jambes] - self.q_repos[self.i_jambes]
            repos = -k * K_REPOS * min(float(np.sum(ecart ** 2)), 5.0)
        else:
            pas = 0.6 * (float(np.mean(contact == ~en_l_air)) - 0.5)   # appuis au bon moment ; 2 pieds posés -> 0
            # pied en l'air : viser CLEARANCE, plafonné (ne pas récompenser les coups de pied)
            hauteur = 0.5 * float(np.sum(en_l_air * np.clip(hp, 0, CLEARANCE)) / CLEARANCE)
            calme = 0.0
            repos = 0.0
        glisse = -K_GLISSE * float(np.sum(contact * self.vitesse_pieds()))
        impact = -K_IMPACT * float(np.sum(np.maximum(self.forces_pieds() - F_IMPACT, 0.0)))
        zz = np.array([self.d.geom_xmat[gp][8] for gp in self.geoms_pieds])   # normale de la semelle . verticale
        plat = -K_PLAT * float(np.sum(contact * (1.0 - zz)))
        q = self.d.qpos[self.qadr]
        # symétrie dynamique (marche droite seulement : virage et pas chassé sont dissymétriques par nature)
        sym_dyn = 0.0
        if self.immobile():
            self.hist_ok[:] = False
        else:
            b = int(self.ph * NB_PHASE) % NB_PHASE
            b_oppose = (b + NB_PHASE // 2) % NB_PHASE
            droit = float(np.clip(1.0 - abs(self.cmd[1]) / VY[1] - abs(self.cmd[2]) / WZ[1], 0.0, 1.0))
            if self.hist_ok[b_oppose] and droit > 0:
                diff = q[self.i_dyn_G] - self.signe_dyn * self.hist_D[b_oppose]
                sym_dyn = -K_SYM_DYN * droit * float(np.sum(diff ** 2))
            self.hist_D[b] = q[self.i_dyn_D]
            self.hist_ok[b] = True
        energie = -K_ENERGIE * float(np.sum(np.abs(F * self.dq())))
        self.asym += K_MOY_SYM * (q[self.i_sym_G] - self.signe_sym * q[self.i_sym_D] - self.asym)

        termes = {
            "suivi_vx_vy": 1.5 * np.exp(-np.sum((self.cmd[:2] - v) ** 2) / 0.004),
            "suivi_wz": 0.8 * np.exp(-(self.cmd[2] - wz) ** 2 / 0.05),
            "vivant": 0.3,
            "pas": pas,
            "hauteur_pied": hauteur,
            "glisse": glisse,
            "pied_plat": plat,
            "impact": impact,
            "symetrie": -K_SYM * float(np.sum(self.asym ** 2)),
            "symetrie_dyn": sym_dyn,
            "energie": energie,
            "inclinaison": -2.0 * (g[0] ** 2 + g[1] ** 2),
            "hauteur_torse": -50.0 * (self.d.qpos[2] - self.z_repos) ** 2,
            "vz": -1.0 * self.d.qvel[2] ** 2,
            "roulis_tangage": -0.02 * (self.d.qvel[3] ** 2 + self.d.qvel[4] ** 2),
            "pose": -0.2 * np.sum((action * self.echelle)[self.idx_pose] ** 2),
            "calme": calme,
            "repos": repos,
            "smooth": -G.K_SMOOTH * 0.5 * np.sum((action - self.last_action) ** 2),
            "torque": -0.002 * np.sum(F ** 2),
            "couple": -K_COUPLE_MARCHE * np.sum(np.maximum(np.abs(F) - COUPLE_OK_MARCHE, 0.0) ** 2),
            "choc": -min(G.K_CHOC * max(0.0, self.f_choc - G.F_CHOC), G.CHOC_MAX),
            "chute": -5.0 * float(tombe),
        }
        return float(sum(termes.values())), termes

    @property
    def idx_pose(self):
        # garder la tête et l'écartement des hanches près du neutre (lacet, roulis, cou)
        if not hasattr(self, "_idx_pose"):
            self._idx_pose = np.array([i for i, n in enumerate(self.noms)
                                       if n.startswith(("cou", "hanche_lacet", "hanche_roulis"))])
        return self._idx_pose


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env

    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK, obs", env.observation_space.shape, "action", env.action_space.shape)

    # 1) action nulle = posture de repos : doit tenir debout sur place
    for cmd in ((0, 0, 0), (0.15, 0, 0)):
        tot, tomb = 0.0, 0
        for s in range(5):
            env.reset(seed=s, options={"cmd": cmd})
            for t in range(500):
                _, r, term, trunc, info = env.step(np.zeros(env.nu))
                tot += r
                if term:
                    tomb += 1
                    break
        print(f"action nulle, commande {cmd} : récompense moyenne/épisode {tot / 5:.0f}, chutes {tomb}/5")

    # 2) actions aléatoires : doit tomber et finir l'épisode
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for t in range(EP_LEN):
        _, r, term, trunc, info = env.step(rng.uniform(-1, 1, env.nu))
        if term or trunc:
            break
    print(f"actions aléatoires : fin à t = {t + 1} ({'chute' if term else 'troncature'})")

    # 3) randomisation forcée + vitesse
    env2 = MarcheEnv(dr=True)
    env2.reset(seed=1)
    t0 = time.time()
    for _ in range(2000):
        _, _, term, trunc, _ = env2.step(rng.uniform(-0.3, 0.3, env2.nu))
        if term or trunc:
            env2.reset()
    print("vitesse (DR) : %.0f pas/s" % (2000 / (time.time() - t0)))
