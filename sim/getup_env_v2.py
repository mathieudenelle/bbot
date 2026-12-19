"""
getup_env_v2.py — RELEVAGE v2, à entraîner DE ZÉRO avec le servo STS3215 réel (modèle BAM mesuré au banc).

Ce qui change par rapport à getup_env.py (relevage v1, ancien servo estimé) :

  Robot (leçons équilibre v8 / marche v16)
    - servo STS3215 12 V réglé au banc (servo_sts3215.py) : kp 73, ±6,4 N·m, f.c.é.m., armature, frottement,
      limiteur de vitesse firmware 4,94 rad/s ; latence 4 ms (firmware) + 0-10 ms (Pi, bus) + gigue ;
    - randomisation physique (tension, servo chaud, dispersion, masses, sol 0,4-1,2, calibration ±1°), introduite
      progressivement entre 15 et 30 M de pas (avant : robot nominal, le temps de découvrir le geste) ;
    - cou figé en posture de repos (décision du 14/12) : 10 actions, une par servo de jambe.

  Apprentissage (HoST, RSS 2025 ; HumanUP, RSS 2025 ; FRASA, Rhoban 2024)
    - ACTION = VITESSE des consignes (FRASA) : consigne += a x VMAX x beta x 20 ms, bornée à ±0,2 rad de la
      position mesurée. Mouvement lisse par construction, pas de saut de consigne.
    - curriculum d'AIDE (HoST, « petites roues » de l'équilibre) : force verticale sur le torse (60 % du poids au
      départ), seulement quand le torse est déjà assez droit ; -5 % à chaque relevage réussi, jusqu'à 0.
    - curriculum de VITESSE (HoST, borne implicite beta) : beta = 1 au départ (4 rad/s), -0,01 à chaque relevage
      réussi, jusqu'à 0,6 (2,4 rad/s) : gestes de plus en plus calmes, moins de chocs sur le vrai robot.
      beta est dans l'observation ; sur le Pi, on le fixe à sa valeur finale.
    - régularisation faible au début puis forte (HumanUP : découvrir d'abord, adoucir ensuite) : 0,3 -> 1
      entre 10 et 40 M de pas.
    - départs (FRASA, HoST) : sur le dos, sur le ventre, sur le côté, orientation quelconque, vraie chute depuis
      debout (poussée), et 10 % debout (apprendre que rester debout rapporte).
    - acteur-critique ASYMÉTRIQUE (équilibre v7) : l'acteur voit 3 trames bruitées (60 ms) ; le critique voit
      en plus l'état vrai (hauteur, vitesse du torse, pieds, contacts, aide, robot tiré).
    - préférence de SYMÉTRIE gauche/droite (politique_sym.py, FRASA : apprend plus vite).
    - sécurité du vrai robot : pénalité de choc tête/torse > 15 N, couple au-delà de 3 N·m (échauffement),
      puissance, hanches (lacet, roulis) près du neutre pendant la montée.

Réussite d'un épisode (8 s) : debout (torse à 90 % de la hauteur de repos, droit, deux pieds à plat, immobile)
pendant 0,5 s d'affilée. Le temps de relevage est le premier instant de cette série.

Tests rapides :  python getup_env_v2.py
Entraînement   :  python train_getup_v2.py --envs 8 --steps 100000000 --out runs/getup_v2
"""
import numpy as np
import mujoco
from gymnasium import spaces

import getup_env as G
import servo_sts3215 as S
import politique_sym as PS
from politique_sym import PERM_A, SIGNE_A

DT = G.DECIM * 0.002                 # 20 ms
EP_LEN = 400                         # 8 s
VMAX = 4.0                           # rad/s : vitesse max des consignes (beta = 1)
# ACTION (variable d'environnement GETUP2_ACTION) :
#   "vitesse" (défaut) : a = vitesse de la consigne (FRASA). Testé 1,2 M de pas (19/12) : meilleur retour et
#             chocs 5x plus faibles que « absolu »
#   "absolu" : a dans [-1, 1] = angle visé sur toute la plage du joint, filtré (passe-bas 0,5), la consigne le
#             rejoint à VMAX x beta au plus (comme le relevage v1)
import os
ACTION = os.environ.get("GETUP2_ACTION", "vitesse")
ALPHA = 0.5
ECART_MAX = 0.20                     # rad : consigne intégrée à moins de 0,2 rad de la position mesurée
                                     # (le servo sature dès ~0,09 rad d'écart : au-delà, seul le retour compte)
BETA_MIN, BETA_PAS = 0.6, 0.01
AIDE_FRAC, AIDE_PAS, AIDE_VERTICAL = 0.6, 0.05, 0.7   # aide propre à chaque type de départ (le ventre garde la sienne)
ECART_PIEDS_OK, K_ECART = 0.13, 3.0         # m ; debout ~0.095 : au-delà, grand écart pénalisé (surtout en se relevant)
LIMITE_DOUCE, K_LIMITE = 0.9, 2.0           # butées « douces » à 90 % de la plage : protège les vrais servos
SERIE_DEBOUT = 25                    # 0,5 s debout d'affilée = relevé
Z_COUCHE = G.Z_COUCHE

DEPARTS = {"dos": 0.28, "ventre": 0.28, "cote": 0.14, "aleatoire": 0.10, "chute": 0.10, "debout": 0.10}
FRAC_PLAGE = 0.5                     # angles des départs couchés : 50 % de la plage autour du milieu

# calendrier (pas TOTAUX, tous environnements confondus)
DR_DEBUT, DR_PLEIN = 15_000_000, 30_000_000
REGUL_DEBUT, REGUL_PLEIN, REGUL_MIN = 10_000_000, 40_000_000, 0.0   # testé : 0,3 dès le début -> il reste couché

# récompense
F_CHOC, K_CHOC, CHOC_MAX = 15.0, 1.0, 50.0
COUPLE_OK, K_COUPLE = 3.0, 0.1       # N·m : au-delà, le servo chauffe vite (blocage : 6,4 N·m -> -1,2 par servo)
BRUIT = G.BRUIT                       # gravité, gyro, q, offset, dq

# observation de l'acteur : une trame = gravité 3, gyro 3, q 10, dq 10, écart consigne-position 10, action 10
N_TRAME = 46
N_HIST = 3
N_ACTEUR = N_TRAME * N_HIST + 1      # + beta
PRIV = [("gravite", 3), ("gyro", 3), ("q", 10), ("dq", 10), ("ecart", 10), ("h_torse", 1), ("v_torse", 3),
        ("h_com", 1), ("h_pieds", 2), ("plat_pieds", 2), ("contacts_pieds", 2), ("contacts_corps", 2),
        ("aide", 2), ("beta", 1), ("robot", 5), ("temps", 1)]
N_PRIV = sum(n for _, n in PRIV)
N_TOTAL = N_ACTEUR + N_PRIV


def _tables_miroir():
    perm = np.arange(N_TOTAL)
    signe = np.ones(N_TOTAL, dtype=np.float32)

    def trame(a):
        signe[a:a + 3] = [1, -1, 1]                      # gravité (vecteur)
        signe[a + 3:a + 6] = [-1, 1, -1]                 # gyro (pseudo-vecteur)
        for b in (6, 16, 26, 36):                        # q, dq, écart, action
            perm[a + b:a + b + 10] = a + b + PERM_A
            signe[a + b:a + b + 10] = SIGNE_A
    for k in range(N_HIST):
        trame(k * N_TRAME)
    i = N_ACTEUR
    for nom, n in PRIV:
        if nom == "gravite" or nom == "v_torse":
            signe[i:i + 3] = [1, -1, 1]
        elif nom == "gyro":
            signe[i:i + 3] = [-1, 1, -1]
        elif nom in ("q", "dq", "ecart"):
            perm[i:i + 10] = i + PERM_A
            signe[i:i + 10] = SIGNE_A
        elif nom in ("h_pieds", "plat_pieds", "contacts_pieds"):
            perm[i:i + 2] = i + np.array([1, 0])
        i += n
    assert i == N_TOTAL
    return perm, signe


PS.TABLES_O[N_TOTAL] = _tables_miroir()


def quat_lacet(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class RelevageEnv(S.ServoReel, G.GetupEnv):
    def __init__(self, render_mode=None, dr=True, pas_total=0, n_envs=1, aide=1.0, beta=1.0,
                 calendrier=True):
        G.GetupEnv.__init__(self, render_mode=render_mode, dr=False)
        self.installer_servo()
        m = self.m
        self.i_jambes = np.array([i for i, n in enumerate(self.noms) if not n.startswith("cou")])
        self.i_cou = np.array([i for i, n in enumerate(self.noms) if n.startswith("cou")])
        assert len(self.i_jambes) == 10 and [self.noms[i] for i in self.i_jambes[:5]] == [
            "hanche_lacet_G", "hanche_roulis_G", "hanche_tangage_G", "genou_G", "cheville_G"]
        self.lo_j, self.hi_j = self.lo[self.i_jambes], self.hi[self.i_jambes]
        mil, dem = (self.lo_j + self.hi_j) / 2, LIMITE_DOUCE * (self.hi_j - self.lo_j) / 2
        self.lo_s, self.hi_s = mil - dem, mil + dem
        self.i_style = np.array([k for k, i in enumerate(self.i_jambes)
                                 if self.noms[i].startswith(("hanche_lacet", "hanche_roulis"))])
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_TOTAL,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (10,), np.float32)
        self.tete = m.geom("tete").id
        self.torse_geom = m.geom("torse").id
        self.pied_geoms = [m.geom("pied_G").id, m.geom("pied_D").id]
        self.masse_totale = float(m.body_subtreemass[self.torse])
        self.dr_config = bool(dr)
        self.pas_total, self.n_envs = int(pas_total), int(n_envs)
        self.calendrier = calendrier
        self.aide, self.beta = float(aide), float(beta)
        self.aides = {dp: float(aide) for dp in DEPARTS}
        self.depart_force = None
        self.q_des = np.zeros(10)
        self.a_prec = np.zeros(10)
        self._hist = None
        self.f_aide = 0.0
        self.choc_max = 0.0
        self.adr_gyro = int(m.sensor_adr[m.sensor("gyro").id])
        self.qadr_j, self.dadr_j = self.qadr[self.i_jambes], self.dadr[self.i_jambes]
        self.paire_interdite = np.zeros((m.ngeom, m.ngeom), bool)     # (sol, tête ou torse), dans les deux sens
        for gi in self.interdits:
            self.paire_interdite[self.sol, gi] = self.paire_interdite[gi, self.sol] = True
        self.q_repos_j = self.q_repos[self.i_jambes].copy()
        self._ct = None                                       # contacts du pas courant (cache)

    # ------------------------------------------------------------------ accès rapides (optimisation)
    def gyro(self):
        a = self.adr_gyro
        return self.d.sensordata[a:a + 3].copy()

    def contacts(self):
        """Contacts avec le sol du pas courant, calculés une fois : pied G, pied D, torse, tête, torse ou tête."""
        if self._ct is None:
            n = self.d.ncon
            if n == 0:
                self._ct = (0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                g = self.d.contact.geom[:n]
                sol = (g == self.sol).any(axis=1)
                autre = np.where(g[:, 0] == self.sol, g[:, 1], g[:, 0])[sol]
                pg, pd = self.pied_geoms
                self._ct = (float((autre == pg).any()), float((autre == pd).any()),
                            float((autre == self.torse_geom).any()), float((autre == self.tete).any()),
                            float(self.masque_interdit[autre].any()))
        return self._ct

    def contact_sol(self, geom):
        c = self.contacts()
        return {self.pied_geoms[0]: c[0], self.pied_geoms[1]: c[1], self.torse_geom: c[2], self.tete: c[3]}[geom]

    def pieds_au_sol(self):
        c = self.contacts()
        return int(c[0] + c[1])

    def appui_interdit(self):
        return self.contacts()[4] if self.d.qpos[2] <= 0.16 else 0.0

    def force_interdite_rapide(self):
        """= GetupEnv.force_interdite (force normale max sol <-> tête/torse), sans recopie des tableaux."""
        d = self.d
        n = d.ncon
        g = d.contact.geom[:n]
        cand = np.flatnonzero(self.paire_interdite[g[:, 0], g[:, 1]])
        best = 0.0
        for i in cand:
            mujoco.mj_contactForce(self.m, d, int(i), self.f6)
            if self.f6[0] > best:
                best = self.f6[0]
        return float(best)

    def physique_rapide(self):
        """= ServoReel.physique_servo (latence, gigue, limiteur de vitesse firmware), en moins d'appels numpy."""
        d, m = self.d, self.m
        nouvelle = d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, S.GIGUE_MAX + 1))
        k = min(k, S.DELAI_MAX)
        pas_max = self.vmax * m.opt.timestep
        lisse = self.ctrl_lisse
        self.f_choc = 0.0
        for j in range(G.DECIM):
            cible = self.ctrl_prec if j < k else nouvelle
            np.clip(cible - lisse, -pas_max, pas_max, out=self._tmp)
            lisse += self._tmp
            d.ctrl[:] = lisse
            mujoco.mj_step(m, d)
            if d.ncon and d.qpos[2] <= 0.16:                  # tête/torse ne peuvent toucher que torse bas
                f = self.force_interdite_rapide()
                if f > self.f_choc:
                    self.f_choc = f
        d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle
        self._ct = None

    # ------------------------------------------------------------------ calendrier
    def pas_global(self):
        return self.pas_total * self.n_envs

    def intensite_dr(self):
        if not self.dr_config:
            return 0.0
        if not self.calendrier:
            return 1.0
        return float(np.clip((self.pas_global() - DR_DEBUT) / (DR_PLEIN - DR_DEBUT), 0, 1))

    def k_regul(self):
        if not self.calendrier:
            return 1.0
        x = np.clip((self.pas_global() - REGUL_DEBUT) / (REGUL_PLEIN - REGUL_DEBUT), 0, 1)
        return float(REGUL_MIN + (1 - REGUL_MIN) * x)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super(G.GetupEnv, self).reset(seed=seed)               # gym.Env : graine du générateur
        rng = self.np_random
        m, d = self.m, self.d
        options = options or {}
        self.dr = bool(self.dr_config and rng.random() < self.intensite_dr())
        mujoco.mj_resetData(m, d)
        self.tirer_dr(rng)
        m.actuator_forcerange[:, 0] = -self.tau_max
        m.actuator_forcerange[:, 1] = self.tau_max
        d.xfrc_applied[:] = 0.0

        depart = options.get("depart") or self.depart_force
        if depart is None:
            noms, p = zip(*DEPARTS.items())
            depart = noms[rng.choice(len(noms), p=np.array(p) / sum(p))]
        self.depart = depart
        self.aide = self._aide_depart(depart)
        milieu, demi = (self.lo + self.hi) / 2, FRAC_PLAGE * (self.hi - self.lo) / 2
        q0 = rng.uniform(milieu - demi, milieu + demi)
        q0[self.i_cou] = self.q_repos[self.i_cou]
        lacet = quat_lacet(rng.uniform(-np.pi, np.pi))
        z = 0.15 * G.ECH
        if depart == "dos":
            quat = quat_mul(lacet, G.KEY_DOS)
        elif depart == "ventre":
            quat = quat_mul(lacet, G.KEY_VENTRE)
        elif depart == "cote":
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, np.array([1.0, 0, 0]), rng.choice([-1, 1]) * np.pi / 2)
            quat = quat_mul(lacet, quat)
        elif depart == "aleatoire":
            quat = rng.normal(size=4)
            z = 0.25 * G.ECH
        elif depart in ("debout", "chute"):
            quat, z = lacet, self.z_repos
            q0 = self.q_repos + np.radians(rng.uniform(-2, 2, self.nu))
            q0[self.i_cou] = self.q_repos[self.i_cou]
        else:
            raise ValueError(depart)
        q0 = np.clip(q0, self.lo, self.hi)
        d.qpos[0:3] = [0, 0, z]
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[self.qadr] = q0
        d.ctrl[:] = q0
        if depart == "chute":                    # vraie chute : poussée forte depuis la posture de repos
            a, f = rng.uniform(0, 2 * np.pi), rng.uniform(8.0, 20.0)
            for k in range(750):                 # 1,5 s
                d.xfrc_applied[self.torse, :3] = [f * np.cos(a), f * np.sin(a), 0.0] if k < 75 else 0.0
                mujoco.mj_step(m, d)
            d.xfrc_applied[:] = 0.0
        elif depart != "debout":
            for _ in range(500):                 # se poser ~1 s, servos tenant q0
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_forward(m, d)

        self.t = 0
        self.serie = 0
        self.releve, self.t_releve = False, None
        self.choc_max = 0.0
        self.q_des = self.q()[self.i_jambes].copy()
        if ACTION == "vitesse":
            self.a_prec = np.zeros(10)
        else:                                       # au départ, l'action « tenir la pose » est la pose actuelle
            self.a_prec = np.clip(2.0 * (self.q_des - self.lo_j) / (self.hi_j - self.lo_j) - 1.0, -1, 1)
            self.a_filtree = self.a_prec.copy()
        self.f_aide = 0.0
        self.tirer_delai(self.dr)
        self._robot = self._robot_tire()
        self._buf = np.zeros(N_TOTAL, np.float32)
        self._t_trame = np.zeros(N_TRAME)
        self._tmp = np.zeros(self.nu)
        self._ct = None
        self._hist = None
        self.q_offset_j = self.q_offset[self.i_jambes] if self.dr else np.zeros(10)
        return self._obs(), {"depart": depart}

    # ------------------------------------------------------------------ observation
    def _trame(self):
        d = self.d
        g = self.gravite_projetee()
        w = self.gyro()
        q, dq = d.qpos[self.qadr_j], d.qvel[self.dadr_j]
        if self.dr:
            r = self.np_random
            g = g + r.normal(0, BRUIT["gravite"], 3)
            w = w + r.normal(0, BRUIT["gyro"], 3)
            q = q + self.q_offset_j + r.normal(0, BRUIT["q"], 10)
            dq = dq + r.normal(0, BRUIT["dq"], 10)
        t = self._t_trame
        t[0:3], t[3:6], t[6:16], t[16:26] = g, 0.25 * w, q, 0.05 * dq
        t[26:36] = self.q_des - q
        t[36:46] = self.a_prec
        return t

    def _obs(self):
        """[ trame t | trame t-1 | trame t-2 | beta | privilégié ], dans un tampon préalloué."""
        o = self._buf
        trame = self._trame()
        if self._hist is None:
            for k in range(N_HIST):
                o[k * N_TRAME:(k + 1) * N_TRAME] = trame
            self._hist = True
        else:
            o[N_TRAME:N_HIST * N_TRAME] = o[0:(N_HIST - 1) * N_TRAME].copy()
            o[0:N_TRAME] = trame
        o[N_HIST * N_TRAME] = self.beta
        self.obs_privilegiee(o[N_ACTEUR:])
        return o.copy()

    def _robot_tire(self):
        m, n = self.m, self.nominal
        return np.array([np.mean(m.actuator_gainprm[:, 0]) / np.mean(n["kp"]) - 1,
                         np.mean(self.tau_max) / np.mean(self.tau_nominal) - 1,
                         m.geom_friction[self.sol, 0] / n["friction"][self.sol] - 1,
                         m.body_subtreemass[self.torse] / self.masse_totale - 1,
                         self.k_delai / 10.0])

    def obs_privilegiee(self, p=None):
        """Vrai état (critique seulement). Écrit dans p si fourni (tampon), sinon renvoie un tableau."""
        if p is None:
            p = np.empty(N_PRIV, np.float32)
        d = self.d
        R = d.xmat[self.torse]
        cap = np.arctan2(R[3], R[0])
        c, s = np.cos(cap), np.sin(cap)
        v = d.qvel
        q = d.qpos[self.qadr_j]
        p[0:3] = self.gravite_projetee()
        p[3:6] = 0.25 * self.gyro()
        p[6:16] = q
        p[16:26] = 0.05 * d.qvel[self.dadr_j]
        p[26:36] = self.q_des - q
        p[36] = d.qpos[2] / self.z_repos
        p[37:40] = (c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2])
        p[40] = d.subtree_com[self.torse][2] / self.z_repos
        pg, pd = self.pied_geoms
        p[41:43] = (d.geom_xpos[pg][2], d.geom_xpos[pd][2])
        b1, b2 = self.corps_pieds
        p[43:45] = (d.xmat[b1][8], d.xmat[b2][8])
        ct = self.contacts()
        p[45:49] = ct[0:4]
        p[49:51] = (self.aide, self.f_aide / (self.masse_totale * 9.81))
        p[51] = self.beta
        p[52:57] = self._robot
        p[57] = self.t / EP_LEN
        return p

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q_j = self.q()[self.i_jambes]
        if ACTION == "vitesse":
            self.q_des = np.clip(self.q_des + a * VMAX * self.beta * DT, self.lo_j, self.hi_j)
            self.q_des = np.clip(self.q_des, q_j - ECART_MAX, q_j + ECART_MAX)
        else:                                       # absolu : visée filtrée, consigne limitée en vitesse
            self.a_filtree = ALPHA * a + (1 - ALPHA) * self.a_filtree
            vise = self.lo_j + (self.a_filtree + 1.0) * 0.5 * (self.hi_j - self.lo_j)
            pas = VMAX * self.beta * DT
            self.q_des = self.q_des + np.clip(vise - self.q_des, -pas, pas)
        ctrl = self.q_repos.copy()
        ctrl[self.i_jambes] = self.q_des
        self.d.ctrl[:] = ctrl

        vv = self.verticalite()                     # aide verticale (HoST) : seulement torse déjà assez droit
        self.f_aide = (self.aide * AIDE_FRAC * self.masse_totale * 9.81 * np.clip((vv - AIDE_VERTICAL)
                       / (1 - AIDE_VERTICAL), 0, 1)) if self.aide > 0 else 0.0
        self.d.xfrc_applied[self.torse, 2] = self.f_aide

        self.physique_rapide()
        self.choc_max = max(self.choc_max, self.f_choc)
        reward, termes, debout = self._recompense(a)
        self.serie = self.serie + 1 if debout else 0
        if self.serie >= SERIE_DEBOUT and not self.releve:
            self.releve, self.t_releve = True, (self.t + 1 - SERIE_DEBOUT) * DT
        self.a_prec = a
        self.t += 1
        self.pas_total += 1
        truncated = self.t >= EP_LEN
        info = {"termes": termes}
        if truncated:
            info.update(releve=float(self.releve), t_releve=self.t_releve, choc_max=self.choc_max,
                        depart=self.depart, aide=self.aide, beta=self.beta, intensite_dr=self.intensite_dr(),
                        k_regul=self.k_regul())
            if self.releve and self.depart != "debout":    # curriculum (HoST) : moins d'aide, gestes plus lents
                self.aides[self.depart] = max(0.0, self.aides[self.depart] - AIDE_PAS)
                self.beta = max(BETA_MIN, self.beta - BETA_PAS)
        return self._obs(), reward, False, truncated, info

    # ------------------------------------------------------------------ curriculum (accès depuis le VecEnv)
    def _aide_depart(self, depart):
        if depart in self.aides and depart != "debout":
            return self.aides[depart]
        return float(np.mean([v for k, v in self.aides.items() if k != "debout"]))

    def regler_curriculum(self, aide, beta):
        """Via env_method : set_attr de SB3 écrirait sur le wrapper Monitor, pas sur cet environnement.
        aide : nombre (tous les départs) ou dict {départ: aide}."""
        if isinstance(aide, dict):
            self.aides.update({k: float(v) for k, v in aide.items() if k in self.aides})
        else:
            self.aides = {dp: float(aide) for dp in DEPARTS}
        self.aide, self.beta = self._aide_depart(getattr(self, "depart", None)), float(beta)

    def etat_curriculum(self):
        return dict(self.aides), self.beta

    # ------------------------------------------------------------------ récompense
    def _recompense(self, a):
        d = self.d
        h = min(max((float(d.qpos[2]) - Z_COUCHE) / (self.z_repos - Z_COUCHE), 0.0), 1.0)
        R = d.xmat[self.torse]
        vv = min(max(float(R[8]), 0.0), 1.0)                  # = verticalite() : -gravité projetée z
        q, dq = d.qpos[self.qadr_j], d.qvel[self.dadr_j]
        e = q - self.q_repos_j
        zp = [float(d.xmat[b][8]) for b in self.corps_pieds]  # semelles : composante zz
        pieds_plats = zp[0] > 0.9 and zp[1] > 0.9
        debout = bool(h > 0.9 and vv > 0.9 and pieds_plats and self.pieds_au_sol() == 2
                      and abs(d.qvel[2]) < 0.15)
        plat = 0.5 * (min(max(zp[0], 0.0), 1.0) + min(max(zp[1], 0.0), 1.0))
        pg, pd = d.geom_xpos[self.pied_geoms[0]], d.geom_xpos[self.pied_geoms[1]]
        ecart_pieds = float(np.hypot(pg[0] - pd[0], pg[1] - pd[1]))
        tau = d.actuator_force[self.i_jambes]
        k = self.k_regul()
        termes = {
            "progres": 2.0 * h * vv * vv + 0.3 * h,
            "debout": 2.0 * debout,
            "tenue": (-0.3 * min(float(e @ e), 5.0) - 0.05 * min(float(dq @ dq), 100.0)
                      - 2.0 * min(float(np.hypot(d.qvel[0], d.qvel[1])), 0.5)) if debout else 0.0,
            "plat": 2.0 * h * h * (plat - 1.0),
            "contact": -0.3 * self.appui_interdit(),
            "choc": -max(k, 0.1) * min(K_CHOC * max(0.0, self.f_choc - F_CHOC), CHOC_MAX),
            "style": -0.5 * h * float(e[self.i_style] @ e[self.i_style]),
            "ecart": -K_ECART * (0.25 + 0.75 * h) * (max(0.0, ecart_pieds - ECART_PIEDS_OK) / 0.05) ** 2,
            "limites": -K_LIMITE * float((np.maximum(q - self.hi_s, 0.0) + np.maximum(self.lo_s - q, 0.0)).sum()),
            "action": -0.05 * k * float((a - self.a_prec) @ (a - self.a_prec)),
            "couple": -k * (0.0005 * float(tau @ tau)
                            + K_COUPLE * float(np.square(np.maximum(np.abs(tau) - COUPLE_OK, 0.0)).sum())),
            "puissance": -0.005 * k * float(np.abs(tau * dq).sum()),
        }
        return float(sum(termes.values())), termes, debout


# ====================================================================== tests
def politique_nulle(env, obs):
    return np.zeros(10)


def politique_vers_repos(env, obs):
    """Ramène chaque articulation vers la posture de repos (sans viser l'équilibre) : borne basse naïve."""
    q = env.q()[env.i_jambes]
    return np.clip(3.0 * (env.q_repos[env.i_jambes] - q), -1, 1)


if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    env = RelevageEnv(dr=False)
    check_env(env, skip_render_check=True)
    print("check_env OK  obs", env.observation_space.shape, "(acteur", N_ACTEUR, ") action", env.action_space.shape)
    perm, signe = PS.TABLES_O[N_TOTAL]
    o, _ = env.reset(seed=0, options={"depart": "debout"})
    om = signe * o[perm]
    print(f"miroir de la pose de repos symétrique : écart max {np.abs(om - o)[:N_ACTEUR].max():.2e} (acteur)")
    for dep in ("debout", "dos", "ventre", "cote", "chute"):
        for nom, pol in (("immobile", politique_nulle), ("vers repos", politique_vers_repos)):
            obs, _ = env.reset(seed=1, options={"depart": dep})
            tot, cumul = 0.0, {}
            for _ in range(EP_LEN):
                obs, r, _, tr, info = env.step(pol(env, obs))
                tot += r
                for kk, v in info["termes"].items():
                    cumul[kk] = cumul.get(kk, 0) + v
            print(f"{dep:8s} {nom:10s} retour {tot:+8.1f}  relevé {info['releve']:.0f}  z {env.hauteur():.3f} "
                  f"choc max {info['choc_max']:5.1f} N | " + " ".join(f"{kk} {v:+.0f}" for kk, v in cumul.items()))
    e = RelevageEnv(dr=True, pas_total=10 ** 9)
    e.reset(seed=0)
    t0, n = time.perf_counter(), 0
    rng = np.random.default_rng(0)
    while n < 2000:
        _, _, _, tr, _ = e.step(rng.uniform(-1, 1, 10))
        n += 1
        if tr:
            e.reset()
    print(f"{n / (time.perf_counter() - t0):.0f} pas/s (1 environnement, randomisation pleine)")
