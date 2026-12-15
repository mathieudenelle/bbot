"""
getup_env.py — environnement Gymnasium : apprendre à se relever (leçon 7)

Modèle : proto_v4.xml par défaut (géométrie CAO), 12 actionneurs position, freejoint sur le torse.
        Revenir à l'ancien modèle : variable d'environnement GETUP_XML=proto_v3.xml
Boucle : 50 Hz  (timestep 2 ms x DECIM 10 = 20 ms par pas de politique)

Tests :  python getup_env.py   (test d'ordre des récompenses par état)
Entraînement : python train.py --task getup --resume runs/getup3/ppo_3000000_steps.zip --out runs/getup4
"""
import os
import time

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces

VITESSE = 1.0   # 0.25 = ralenti x4
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("GETUP_XML", "proto_v5.xml"))  # proto_v5 = jambes de la CAO
DECIM = 10                 # 10 x 2 ms = 20 ms
EP_LEN = 250               # 5 s
MAX_DELTA = 0.09           # rad / pas de 20 ms  (~4,5 rad/s, vitesse réelle STS3215 en charge)
# hauteur du torse debout = position du corps "torse" dans le XML (0.204 en v3, 0.19038 en v4)
Z_COUCHE = 0.05
Z_DEBOUT = float(mujoco.MjModel.from_xml_path(XML).body("torse").pos[2])
ECH = Z_DEBOUT / 0.204     # hauteurs de dépose de reset() mises à l'échelle de la v3
FRAC_PLAGE_INIT = 0.5       # angles initiaux tirés dans 50 % de la plage de chaque joint
BRUIT_POSE = 5.0            # ° de bruit sur les poses genoux / accroupi (diversité)

# Probabilités des départs (somme = 1). Curriculum : beaucoup de départs proches du but
# (debout / accroupi / demi-chevalier) pour que la politique découvre la valeur du bonus debout.
# "transition" = pose interpolée au hasard entre genoux et demi-chevalier (maillon bloqué)
DEPARTS = {"ventre": 0.15, "dos": 0.15, "aleatoire": 0.05, "replie": 0.05,
           "genoux": 0.15, "transition": 0.25, "demi_chevalier": 0.10,
           "accroupi": 0.05, "debout": 0.05}

# Mode LIBRE (variable d'environnement GETUP_LIBRE=1) : aucun départ sur le chemin trouvé à la main
# (pas de genoux / transition / demi-chevalier). Seulement des chutes réelles, plus quelques départs
# debout pour apprendre ce que vaut la posture de repos. La récompense est la même.
LIBRE = os.environ.get("GETUP_LIBRE", "0") == "1"
DEPARTS_LIBRE = {"ventre": 0.30, "dos": 0.30, "aleatoire": 0.30, "debout": 0.10}
if LIBRE:
    DEPARTS = DEPARTS_LIBRE
    EP_LEN = 350           # 7 s : sans guide, il faut plus de temps pour trouver un chemin

KEY_VENTRE = np.array([0.7071, 0, 0.7071, 0])
KEY_DOS = np.array([0.7071, 0, -0.7071, 0])
KEY_DROIT = np.array([1.0, 0, 0, 0])

# Poses des départs intermédiaires (degrés, symétriques)
POSE_REPLIE = dict(hanche=-110, genou=140, cheville=-30)   # sur le ventre, jambes repliées
POSE_GENOUX = dict(hanche=-53, genou=140, cheville=70)
POSE_DEMI_CHEVALIER = dict(perso={'cou_tangage': 1, 'cou_lacet': 3, 'hanche_lacet_G': 4, 'hanche_roulis_G': -1, 'hanche_tangage_G': 1, 'genou_G': 90, 'cheville_G': 44, 'hanche_lacet_D': 4, 'hanche_roulis_D': -1, 'hanche_tangage_D': -89, 'genou_D': 91, 'cheville_D': 0})
POSE_ACCROUPI = dict(hanche=-70, genou=140, cheville=-70)
POSE_ASSIS = dict(hanche=-90)
# Posture de repos accroupie (style Microduck) : c'est la pose « debout » visée par la récompense.
# Torse droit + pieds à plat <=> hanche + genou + cheville = 0. Zigzag symétrique : hanche = cheville = -genou/2
# Hanche un peu plus fléchie que la cheville : centre de gravité pile au-dessus des pieds (mesuré : -1 mm),
# donc pas besoin de pencher le torse pour tenir. (-35/70/-35 : CoM 8 mm devant les pieds -> torse penché)
POSE_REPOS = dict(hanche=-41, genou=70, cheville=-29, roulis=-12)   # roulis -12 : jambes inclinées vers l'intérieur

# Chocs : force de contact sol <-> tête/torse, mesurée à chaque sous-pas de 2 ms.
# Couché immobile : 5-7 N ; chute depuis debout : 40-100 N. Pénalité au-delà du seuil, plafonnée par pas.
F_CHOC = 15.0          # N
K_CHOC = 1.0           # par N au-dessus du seuil (30 N -> -15 ; chute à 90 N -> -50 plafonné)
CHOC_MAX = 50.0        # (v précédente : K = 0,1, plafond 10 -> ~-3 par épisode, sans effet)

# Couple : pénalité quadratique au-delà de 1,5 N·m (limite du modèle : 2,2 N·m dans proto_v4.xml)
COUPLE_OK = 1.5        # N·m
K_COUPLE = 1.0         # un servo à 2,2 N·m -> -0,49 par pas

K_SMOOTH = 0.1         # saccades d'action d'un pas à l'autre (0,05 avant)
K_CALME = 0.05         # debout : vitesse des articulations² -> anti-vibration au repos (0,02 avant)

# Filtre passe-bas sur les actions (GETUP_FILTRE=0 pour le couper) :
#   a_filtree = ALPHA * action + (1 - ALPHA) * a_filtree_precedente
# ALPHA 0,5 à 50 Hz -> coupure ~5 Hz : supprime les tremblements, garde le relevage (~1 Hz).
# À REPRODUIRE À L'IDENTIQUE SUR LE PI (même ALPHA, même initialisation sur la pose de départ).
FILTRE = os.environ.get("GETUP_FILTRE", "1") == "1"
ALPHA = 0.5

# Courbe couple-vitesse du servo : le couple disponible baisse avec la vitesse, nul à OMEGA_MAX.
# DÉSACTIVÉE par défaut : l'amortissement des joints (0,5 N·m·s/rad dans le XML) joue déjà ce rôle
# (2,2 N·m - 0,5 x 4,4 rad/s = 0 : même droite couple-vitesse). Les deux ensemble la comptent deux fois
# (genou à vide : 4,3 rad/s sans, 2,2 rad/s avec ; réel ~4,7). À réactiver si l'identification du servo
# donne un amortissement beaucoup plus faible.
COURBE_COUPLE = os.environ.get("GETUP_COURBE", "0") == "1"
OMEGA_MAX = 4.7        # rad/s : STS3215 12 V à vide (0,222 s / 60°)
COUPLE_MIN_FRAC = 0.15 # plancher (maintien / freinage)

# Randomisation de domaine (GETUP_DR=1) : le vrai robot ne sera jamais exactement le modèle.
DR = os.environ.get("GETUP_DR", "0") == "1"
DR_PLAGES = dict(
    friction=(0.4, 1.2),   # sol plus ou moins glissant (tous les geoms) ; 0,4 = carrelage lisse / parquet
    masse=(0.9, 1.1),      # chaque corps ±10 % (pièces imprimées, câbles)
    kp=(0.75, 1.3),        # raideur de chaque servo (kp 25 -> 19-33 : gain P firmware non mesuré)
    amorti=(0.85, 1.15),   # f.c.é.m. 0,62 (fiche technique) : peu incertain
    couple=(0.8, 1.0),     # batterie basse / servo chaud : 1,76 à 2,2 N·m
    retard=(0, 1),         # latence Pi + bus : 0 ou 1 pas de 20 ms
)
BRUIT = dict(gravite=0.02, gyro=0.05, q=np.radians(0.5), q_offset=np.radians(1.0), dq=0.3)
# Poussées rattrapables : sans faire de pas, un robot de 1,15 kg (CoM ~0,15 m, pied de 56 mm) absorbe
# ~0,23 m/s vers l'avant/l'arrière et ~0,8 m/s sur le côté. 1-2,5 N x 0,1 s -> 0,09-0,22 m/s.
# (3-8 N avant : 0,26-0,70 m/s, presque jamais rattrapable -> le robot tombait et était pénalisé.)
# Seulement après 1 s debout d'affilée, pour qu'il ait le temps de se stabiliser.
POUSSEE = dict(proba=0.005, force=(1.0, 2.5), duree=5, apres=50)           # pour le test uniquement (optimum local du run getup)

def miroir(perso):
        """Échange les jambes G <-> D ; roulis et lacet changent de signe (convention D = -G)."""
        out = {}
        for k, v in perso.items():
            if k.endswith("_G"):
                k2 = k[:-2] + "_D"
            elif k.endswith("_D"):
                k2 = k[:-2] + "_G"
            else:
                k2 = k
            if "roulis" in k or "lacet" in k:   # inclut cou_lacet
                v = -v
            out[k2] = v
        return out

P1 = dict(perso={'cou_tangage': 2, 'cou_lacet': 4, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -6, 'genou_G': 109, 'cheville_G': 68, 'hanche_lacet_D': -1, 'hanche_roulis_D': -3, 'hanche_tangage_D': -9, 'genou_D': 115, 'cheville_D': 69})
# v4 : genou limité à 140° (CAO) au lieu de 155° -> P2/P3 ramenés à 140
P2 = dict(perso={'cou_tangage': -70, 'cou_lacet': -1, 'hanche_lacet_G': -45, 'hanche_roulis_G': 1, 'hanche_tangage_G': -60, 'genou_G': 140, 'cheville_G': -70, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -1, 'genou_D': 114, 'cheville_D': 50})
P3 = dict(perso={'cou_tangage': 70, 'cou_lacet': -1, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -60, 'genou_G': 140, 'cheville_G': -70, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -1, 'genou_D': 114, 'cheville_D': 50})
P4 = dict(perso={'cou_tangage': 70, 'cou_lacet': -1, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -92, 'genou_G': 110, 'cheville_G': -9, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -15, 'genou_D': 114, 'cheville_D': 50})
CHAINE = [P1, P2, P3, P4]

ACTION_MAX = 3.0          # bornes vues par PPO ; le servo n'utilise que [-1, 1]
K_BORNE = 0.1

def miroir_pose(p):
    return dict(perso=miroir(p["perso"])) if "perso" in p else p

class GetupEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, xml=XML, render_mode=None, dr=None):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.render_mode = render_mode
        self.viewer = None

        m = self.m
        self.nu = m.nu
        self.torse = m.body("torse").id
        # joints pilotés, dans l'ordre des actionneurs
        jids = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[jids]
        self.dadr = m.jnt_dofadr[jids]
        # plages des consignes (= plages des joints grâce à inheritrange)
        self.lo = m.actuator_ctrlrange[:, 0].copy()
        self.hi = m.actuator_ctrlrange[:, 1].copy()
        self.noms = [m.actuator(i).name for i in range(m.nu)]

        self.sol = m.geom("sol").id
        self.interdits = {m.geom("torse").id, m.geom("tete").id}
        self.pieds = {m.geom("pied_G").id, m.geom("pied_D").id}

        n_obs = 3 + 3 + 12 + 12 + 12      # = 42
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)

        self.t = 0
        self.last_action = np.zeros(self.nu)
        self.target = np.zeros(self.nu)   # consigne envoyée aux servos (rad)
        self.q0 = np.zeros(self.nu)       # pose de départ de l'épisode (rad)

        self.action_space = spaces.Box(-ACTION_MAX, ACTION_MAX, (self.nu,), np.float32)
        self.exces = 0.0

        self.corps_pieds = [m.body("pied_G").id, m.body("pied_D").id]

        # posture de repos accroupie et hauteur du torse correspondante
        self.q_repos = self.pose(**POSE_REPOS)
        # hauteur du torse en posture de repos (torse droit, semelles posées) par cinématique directe
        d2 = mujoco.MjData(m)
        d2.qpos[0:3] = [0, 0, 1.0]
        d2.qpos[3:7] = KEY_DROIT
        d2.qpos[self.qadr] = self.q_repos
        mujoco.mj_kinematics(m, d2)
        bas = min(d2.geom_xpos[g][2] - m.geom_size[g][2] for g in self.pieds)
        self.z_repos = 1.0 - bas

        self.f6 = np.zeros(6)
        self.f_choc = 0.0                         # force de choc max du dernier pas (N)
        self.masque_interdit = np.zeros(m.ngeom, bool)
        self.masque_interdit[list(self.interdits)] = True
        self.masque_sol_ou_interdit = self.masque_interdit.copy()
        self.masque_sol_ou_interdit[self.sol] = True

        # randomisation de domaine : valeurs nominales du modèle, retirées à chaque reset
        self.dr = DR if dr is None else dr
        self.nominal = dict(friction=m.geom_friction[:, 0].copy(), masse=m.body_mass.copy(),
                            inertie=m.body_inertia.copy(), kp=m.actuator_gainprm[:, 0].copy(),
                            amorti=m.dof_damping.copy())
        self.tau_nominal = m.actuator_forcerange[:, 1].copy()
        self.tau_max = self.tau_nominal.copy()
        self.retard = 0
        self.consigne_prec = np.zeros(self.nu)
        self.q_offset = np.zeros(self.nu)
        self.poussee = np.zeros(3)
        self.poussee_pas = 0
        self.serie_debout = 0                     # pas debout d'affilée (condition des poussées)

    # ------------------------------------------------------------------ outils
    def q(self):
        return self.d.qpos[self.qadr].copy()

    def dq(self):
        return self.d.qvel[self.dadr].copy()

    def gravite_projetee(self):
        """Direction de la gravité dans le repère du torse (ce que mesure l'IMU).
        (0, 0, -1) quand le torse est droit."""
        R = self.d.xmat[self.torse].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def gyro(self):
        return self.d.sensor("gyro").data.copy()

    def hauteur(self):                     # privilégié : récompense uniquement
        return self.d.qpos[2]

    def verticalite(self):                 # 1 = droit, 0 = couché, <0 = à l'envers
        return -self.gravite_projetee()[2]

    def action_vers_consigne(self, a):
        """a ∈ [-1, 1]  ->  angle (rad) sur toute la plage du joint."""
        return self.lo + (np.asarray(a) + 1.0) * 0.5 * (self.hi - self.lo)

    def consigne_vers_action(self, angle):
        """Inverse de action_vers_consigne."""
        return 2.0 * (np.asarray(angle) - self.lo) / (self.hi - self.lo) - 1.0

    def pose(self, hanche=0.0, genou=0.0, cheville=0.0, cou=0.0,
             roulis=0.0, lacet=0.0, cou_lacet=0.0, perso=None):
        """Pose symétrique en DEGRÉS -> vecteur d'angles (rad) dans l'ordre des actionneurs.
        roulis > 0 = pieds vers l'extérieur (miroir automatique côté droit).
        perso = {"nom_actionneur": degrés} pour écraser un actionneur précis (asymétrie)."""
        valeurs = {"cou_tangage": cou, "cou_lacet": cou_lacet}
        for c, s in (("G", 1), ("D", -1)):
            valeurs.update({
                f"hanche_lacet_{c}": s * lacet,
                f"hanche_roulis_{c}": s * roulis,
                f"hanche_tangage_{c}": hanche,
                f"genou_{c}": genou,
                f"cheville_{c}": cheville,
            })
        if perso:
            valeurs.update(perso)
        return np.radians([valeurs[n] for n in self.noms])

    def pieds_au_sol(self):
        """Nombre de pieds en contact avec le sol (0, 1 ou 2)."""
        touches = set()
        for c in self.d.contact[:self.d.ncon]:
            for g in (c.geom1, c.geom2):
                if g in self.pieds and self.sol in (c.geom1, c.geom2):
                    touches.add(g)
        return len(touches)

    def pieds_a_plat(self):
        """Les deux semelles à moins de ~25° de l'horizontale."""
        return all(self.d.xmat[b].reshape(3, 3)[2, 2] > 0.9 for b in self.corps_pieds)


    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        """options={"depart": "ventre" | "dos" | "aleatoire" | "replie" | "genoux"
                              | "demi_chevalier" | "accroupi" | "assis" | "debout",
                    "jambes_tendues": True}   (jambes à zéro pour ventre/dos)"""
        super().reset(seed=seed)
        rng = self.np_random
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        options = options or {}

        # 0) tirage du type de départ
        depart = options.get("depart")
        if depart is None:
            noms, probas = zip(*DEPARTS.items())
            depart = noms[rng.choice(len(noms), p=np.array(probas) / sum(probas))]

        # angles aléatoires autour du milieu des plages (départs « chute »)
        milieu = (self.lo + self.hi) / 2
        demi = FRAC_PLAGE_INIT * (self.hi - self.lo) / 2
        q_alea = rng.uniform(milieu - demi, milieu + demi)
        bruit = lambda: np.radians(rng.uniform(-BRUIT_POSE, BRUIT_POSE, self.nu))

        # 1) orientation, hauteur et pose selon le départ
        z = 0.15 * ECH
        if depart == "ventre":
            quat = KEY_VENTRE.copy()
            q0 = np.zeros(self.nu) if options.get("jambes_tendues") else q_alea
        elif depart == "dos":
            quat = KEY_DOS.copy()
            q0 = np.zeros(self.nu) if options.get("jambes_tendues") else q_alea
        elif depart == "aleatoire":
            quat = np.zeros(4)
            axe = np.array([1.0, rng.uniform(-0.5, 0.5), 0.0])   # surtout sur le côté
            mujoco.mju_axisAngle2Quat(quat, axe / np.linalg.norm(axe), rng.uniform(-np.pi, np.pi))
            q0 = q_alea
        elif depart == "replie":
            quat = KEY_VENTRE.copy()
            q0 = self.pose(**POSE_REPLIE) + bruit()
        elif depart in ("demi_chevalier", "transition"):
            dc = dict(perso=miroir(POSE_DEMI_CHEVALIER["perso"]))     # pied avant G
            chaine = [POSE_GENOUX] + CHAINE + [dc]
            cote = options.get("cote")
            if cote == "D" or (cote is None and rng.random() < 0.5):
                chaine = [miroir_pose(p) for p in chaine]
            quat, z = KEY_DROIT.copy(), 0.15 * ECH
            if depart == "transition":
                i = rng.integers(len(chaine) - 1)                      # segment au hasard
                a = rng.uniform(0.0, 1.0)
                q0 = (1 - a) * self.pose(**chaine[i]) + a * self.pose(**chaine[i + 1]) + bruit()
            else:
                q0 = self.pose(**chaine[-1]) + bruit()
        elif depart == "genoux":
            quat, z = KEY_DROIT.copy(), 0.135 * ECH
            q0 = self.pose(**POSE_GENOUX) + bruit()
        elif depart == "accroupi":
            # torse droit, pieds à plat : axe de tangage hanche à ~0,069 m -> torse à ~0,13 m
            quat, z = KEY_DROIT.copy(), 0.13 * ECH
            q0 = self.pose(**POSE_ACCROUPI) + bruit()
        elif depart == "assis":
            quat, z = KEY_DROIT.copy(), 0.09 * ECH
            q0 = self.pose(**POSE_ASSIS)
        elif depart == "debout":
            quat, z = KEY_DROIT.copy(), self.z_repos
            q0 = self.q_repos + 0.5 * bruit()        # posture de repos accroupie, léger bruit
        elif depart == "pointes":
            # debout sur la pointe des pieds (test d'ordre uniquement)
            quat, z = KEY_DROIT.copy(), Z_DEBOUT + 0.02
            q0 = self.pose(cheville=70)
        else:
            raise ValueError(f"départ inconnu : {depart}")

        q0 = np.clip(q0, self.lo, self.hi)
        self.tirer_dr(rng)
        m.actuator_forcerange[:, 0] = -self.tau_max
        m.actuator_forcerange[:, 1] = self.tau_max
        d.xfrc_applied[:] = 0.0
        self.poussee_pas = 0
        self.serie_debout = 0
        d.qpos[0:3] = [0, 0, z]
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[self.qadr] = q0

        # 2) laisser se poser ~1 s, consignes figées sur q0
        d.ctrl[:] = q0
        for _ in range(500):
            mujoco.mj_step(m, d)

        self.t = 0
        self.q0 = q0.copy()
        self.target = q0.copy()
        self.consigne_prec = q0.copy()
        self.last_action = self.consigne_vers_action(q0)
        self.a_filtree = self.last_action.copy()
        return self._obs(), {"depart": depart}

    def tirer_dr(self, rng):
        """Remet le modèle nominal, puis (si DR) tire un robot au hasard pour cet épisode."""
        m, n = self.m, self.nominal
        m.geom_friction[:, 0] = n["friction"]
        m.body_mass[:] = n["masse"]
        m.body_inertia[:] = n["inertie"]
        m.actuator_gainprm[:, 0] = n["kp"]
        m.actuator_biasprm[:, 1] = -n["kp"]
        m.dof_damping[:] = n["amorti"]
        self.tau_max = self.tau_nominal.copy()
        self.retard = 0
        self.q_offset = np.zeros(self.nu)
        if not self.dr:
            return
        P = DR_PLAGES
        m.geom_friction[:, 0] = n["friction"] * rng.uniform(*P["friction"])
        s = rng.uniform(*P["masse"], m.nbody)
        s[0] = 1.0
        m.body_mass[:] = n["masse"] * s
        m.body_inertia[:] = n["inertie"] * s[:, None]
        kp = n["kp"] * rng.uniform(*P["kp"], self.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.dof_damping[:] = n["amorti"] * rng.uniform(*P["amorti"], m.nv)
        self.tau_max = self.tau_nominal * rng.uniform(*P["couple"])
        self.retard = int(rng.integers(P["retard"][0], P["retard"][1] + 1))
        self.q_offset = rng.uniform(-BRUIT["q_offset"], BRUIT["q_offset"], self.nu)   # calibration

    # ------------------------------------------------------------------ obs
    def _obs(self):
        # Ordre et échelles à reproduire EXACTEMENT sur le Pi
        g, w, q, dq = self.gravite_projetee(), self.gyro(), self.q(), self.dq()
        if self.dr:                    # capteurs réels : bruit + décalage de calibration des servos
            r = self.np_random
            g = g + r.normal(0, BRUIT["gravite"], 3)
            w = w + r.normal(0, BRUIT["gyro"], 3)
            q = q + self.q_offset + r.normal(0, BRUIT["q"], self.nu)
            dq = dq + r.normal(0, BRUIT["dq"], self.nu)
        return np.concatenate([
            g,                         # 3
            w * 0.25,                  # 3
            q,                         # 12  (zéro = debout jambes tendues)
            dq * 0.05,                 # 12
            self.last_action,          # 12
        ]).astype(np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action):
        brut = np.clip(np.asarray(action, dtype=np.float64), -ACTION_MAX, ACTION_MAX)
        action = np.clip(brut, -1, 1)                                  # ce que reçoit le servo
        self.exces = float(np.sum(np.maximum(np.abs(brut) - 1.0, 0.0) ** 2))
        if FILTRE:                     # l'observation garde l'action brute de la politique
            self.a_filtree = ALPHA * action + (1.0 - ALPHA) * self.a_filtree
            voulu = self.action_vers_consigne(self.a_filtree)
        else:
            voulu = self.action_vers_consigne(action)

        # limite de vitesse servo : la consigne suit l'action à ±MAX_DELTA par pas
        self.target = self.target + np.clip(voulu - self.target, -MAX_DELTA, MAX_DELTA)

        # latence : avec retard = 1, le servo reçoit la consigne du pas précédent
        self.d.ctrl[:] = self.consigne_prec if self.retard else self.target
        self.consigne_prec = self.target.copy()

        if self.dr:                    # poussées aléatoires sur le torse quand il est haut
            r = self.np_random
            if (self.poussee_pas == 0 and self.serie_debout >= POUSSEE["apres"]
                    and r.random() < POUSSEE["proba"]):
                a, f = r.uniform(0, 2 * np.pi), r.uniform(*POUSSEE["force"])
                self.poussee = np.array([f * np.cos(a), f * np.sin(a), 0.0])
                self.poussee_pas = POUSSEE["duree"]
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

        self.f_choc = 0.0
        for _ in range(DECIM):
            if COURBE_COUPLE:
                self.limiter_couple()
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())

        reward, termes = self._reward(action)
        self.serie_debout = self.serie_debout + 1 if termes["debout"] > 0 else 0
        self.last_action = action.copy()
        self.t += 1

        terminated = False                 # pas de fin sur chute : on part déjà couché
        truncated = self.t >= EP_LEN
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, {"termes": termes}

    def limiter_couple(self):
        """Couple dispo = couple max x (1 - |vitesse| / vitesse à vide), avec un plancher."""
        frac = np.clip(1.0 - np.abs(self.d.qvel[self.dadr]) / OMEGA_MAX, COUPLE_MIN_FRAC, 1.0)
        lim = self.tau_max * frac
        self.m.actuator_forcerange[:, 0] = -lim
        self.m.actuator_forcerange[:, 1] = lim

    def force_interdite(self):
        """Force normale max (N) entre le sol et la tête ou le torse, à cet instant."""
        n = self.d.ncon
        # la tête et le torse sont à moins de 0,16 m du centre du torse : plus haut, aucun contact possible
        if n == 0 or self.d.qpos[2] > 0.16:
            return 0.0
        geom = self.d.contact.geom[:n]               # (n, 2)
        cand = self.masque_interdit[geom].any(axis=1) & (geom == self.sol).any(axis=1)
        if not cand.any():
            return 0.0
        best = 0.0
        for i in np.flatnonzero(cand):
            mujoco.mj_contactForce(self.m, self.d, int(i), self.f6)
            best = max(best, self.f6[0])
        return best

    def appui_interdit(self):
        """1 si le torse ou la tête touche le sol (vectorisé ; impossible si le torse est haut)."""
        n = self.d.ncon
        if n == 0 or self.d.qpos[2] > 0.16:
            return 0.0
        geom = self.d.contact.geom[:n]
        return float((self.masque_interdit[geom].any(axis=1) & (geom == self.sol).any(axis=1)).any())

    # ------------------------------------------------------------------ reward
    def _reward(self, action):
        # hauteur normalisée sur la posture de repos accroupie (1 = torse à z_repos ou plus haut)
        h = np.clip((self.hauteur() - Z_COUCHE) / (self.z_repos - Z_COUCHE), 0.0, 1.0)
        vv = np.clip(self.verticalite(), 0.0, 1.0)
        vz = self.d.qvel[2]                        # vertical speed of the torso
        debout = float(h > 0.9 and vv > 0.9 and self.pieds_au_sol() == 2 and self.pieds_a_plat() and abs(vz) < 0.15)
        plat = np.mean([np.clip(self.d.xmat[b].reshape(3, 3)[2, 2], 0, 1) for b in self.corps_pieds])

        termes = {
            "progres": 2.0 * h * vv**2 + 0.3 * h,          # la hauteur domine (fix optimum « assis »)
            "contact": -0.3 * self.appui_interdit(),
            "choc": -min(K_CHOC * max(0.0, self.f_choc - F_CHOC), CHOC_MAX),   # impact tête/torse
            "debout":  2.0 * debout,
            "pose": -0.3 * min(np.sum((self.q() - self.q_repos) ** 2), 5.0) * debout,   # distance à la posture de repos
            "plat": 2.0 * h**2 * (plat - 1.0),   # 0 si semelles à plat ; ~-0,5 sur la pointe debout
            "smooth": -K_SMOOTH * np.sum((action - self.last_action) ** 2),
            "calme": -K_CALME * min(np.sum(self.dq() ** 2), 100.0) * debout,   # vibration au repos
            "torque": -0.002 * np.sum(self.d.actuator_force ** 2),
            "couple": -K_COUPLE * np.sum(np.maximum(np.abs(self.d.actuator_force) - COUPLE_OK, 0.0) ** 2),
            "borne": -K_BORNE * self.exces,
        }
        return float(sum(termes.values())), termes

    # ------------------------------------------------------------------ rendu
    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
        self.viewer.sync()
        time.sleep(DECIM * self.m.opt.timestep / VITESSE)   # 20 ms par pas en temps réel

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


# ====================================================================== tests
def retour_episode(env, politique, options=None, seed=0):
    """Somme des récompenses + somme par terme + hauteur/verticalité finales."""
    obs, _ = env.reset(seed=seed, options=options)
    total, fini, cumul = 0.0, False, {}
    while not fini:
        obs, r, term, trunc, info = env.step(politique(env, obs))
        total += r
        for k, v in info["termes"].items():
            cumul[k] = cumul.get(k, 0.0) + v
        fini = term or trunc
    return total, cumul, env.hauteur(), env.verticalite()


def politique_sequence(sequence):
    """Rejoue une séquence de poses en boucle ouverte (ignore l'observation)."""
    actions = []
    for p, n in sequence:
        actions += [p] * n
    etat = {"k": 0}

    def pol(env, obs):
        k = min(etat["k"], len(actions) - 1)
        etat["k"] += 1
        return env.consigne_vers_action(env.pose(**actions[k]))
    return pol


def recompense_etat(env, depart, seed=0):
    """Récompense moyenne / pas sur les 50 derniers pas en TENANT la pose de départ."""
    env.reset(seed=seed, options={"depart": depart, "jambes_tendues": True})
    tenir = env.consigne_vers_action(env.q0)
    rs = [env.step(tenir)[1] for _ in range(EP_LEN)]
    return sum(rs[-50:]) / 50, env.hauteur(), env.verticalite()

def recompense_statique(env, q, quat=None):
    """Récompense d'une pose figée, posée pile au sol (sans laisser la physique la faire tomber)."""
    m, d = env.m, env.d
    mujoco.mj_resetData(m, d)
    d.qpos[3:7] = KEY_DROIT if quat is None else quat
    d.qpos[env.qadr] = q
    d.ctrl[:] = q
    d.qpos[2] = 0.3
    mujoco.mj_forward(m, d)
    # point le plus bas des deux semelles -> on descend le robot pour qu'il touche le sol
    bas = min(
        (d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ (np.array([sx, sy, sz]) * m.geom_size[g]))[2]
        for g in env.pieds for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    d.qpos[2] -= bas + 0.0005          # 0,5 mm d'enfoncement pour que le contact existe
    mujoco.mj_forward(m, d)
    env.last_action = env.consigne_vers_action(q)
    r, termes = env._reward(env.last_action)
    return r, termes, env.hauteur()


def afficher(nom, res):
    total, cumul, z, v = res
    detail = "  ".join(f"{k}={x:+.1f}" for k, x in cumul.items())
    print(f"{nom:<12} retour={total:+7.1f}   z_fin={z:.3f}  vertical={v:+.2f}   [{detail}]")


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = GetupEnv()
    check_env(env, skip_render_check=True)

    print("Test d'ordre attendu : ventre ≈ dos < replie ≈ assis < genoux ≤ demi_chevalier ≤ accroupi < pointes < debout")
    print(f"  (posture de repos : z_repos = {env.z_repos:.3f} m, debout jambes tendues = {Z_DEBOUT:.3f} m)")
    for etat in ("ventre", "dos", "replie", "assis", "genoux", "transition", "demi_chevalier", "accroupi", "pointes", "debout"):
        r, z, v = recompense_etat(env, etat)
        print(f"  {etat:<9} récompense/pas = {r:+.2f}   z = {z:.3f}   vertical = {v:+.2f}")

    print("\nComparaison statique (pose figée) :")
    for nom, q in (("repos", env.q_repos), ("debout", env.pose()), ("pointes", env.pose(cheville=70)),
                   ("pointes 35", env.pose(cheville=35))):
        r, t, z = recompense_statique(env, q)
        print(f"  {nom:<11} r = {r:+.2f}   z = {z:.3f}   " + "  ".join(f"{k}={v:+.2f}" for k, v in t.items()))

    print("\nMoyenne sur 10 graines :")
    for etat in ("genoux", "transition"):
        rs = [recompense_etat(env, etat, seed=s)[0] for s in range(10)]
        print(f"  {etat:<11} moyenne = {np.mean(rs):+.2f}   min = {min(rs):+.2f}   max = {max(rs):+.2f}")