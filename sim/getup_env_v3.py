"""
getup_env_v3.py — RELEVAGE v3 : la recette « getup_filtre » (relevage v1, ~99 % de réussite), refaite DE ZÉRO avec le
servo STS3215 réel (modèle BAM mesuré au banc). Le relevage v2 (curriculum d'aide, action en vitesse, pénalités
anti-grand-écart) n'a rien appris en 60 M de pas : on repart de ce qui marchait et on change le minimum.

Gardé de getup_filtre (getup_env.py, GETUP_LIBRE=1 GETUP_DR=1)
  - action ABSOLUE : a dans [-3, 3], coupée à [-1, 1] = angle visé sur toute la plage du joint, FILTRÉE passe-bas
    (ALPHA 0,5, ~5 Hz), consigne limitée à MAX_DELTA par pas de 20 ms, pénalité `borne` au-delà de ±1 ;
  - départs libres (aucune pose guidée), épisode de 7 s, pas de fin sur chute ;
  - récompense v1 SIMPLE (getup_libre) : progrès 2·h·vv² + 0,3·h, bonus debout 2, pose, pieds à plat, contact
    tête/torse, saccades 0,1, calme (debout), couple² léger, borne (choc, couple > 3 N·m : SIMPLE = False, plus tard) ;
  - randomisation de domaine dès le début (+ petites poussées quand il tient debout) ;
  - observation de l'acteur sur une trame : gravité 3, gyro×0,25 3, q 12, dq×0,05 12, action précédente 12,
    + consigne envoyée - q 12 (= 54 ; le filtre a un état : la politique doit le voir) ;
  - 12 actions : le cou est piloté (contrepoids, indispensable pour se relever sans bras) ;
  - pas de préférence de symétrie (se relever est asymétrique par nature).

Changé
  - servo réel (servo_sts3215.py) : kp ≈ 73, ±6,4 N·m, f.c.é.m., armature, frottement, limiteur firmware
    4,94 rad/s, latence 4 ms + 0-10 ms (DR) + gigue ; randomisation tension / servo chaud / dispersion ;
  - filtre : retiré au 1er essai, REMIS. Sans lui (run du 20/12, 15 M) la politique se relevait mais vibrait :
    cycle limite consigne <-> servo (|Δa| 0,26 par pas, dq² 28 debout, servos à 6,4 N·m en permanence), 0 % avec DR ;
    filtrer après coup une politique apprise sans filtre l'aggrave (dq² 50) -> réapprendre avec ;
  - termes `torque` et `couple` remis à l'échelle du nouveau servo (même coût max par servo qu'en v1 : ~0,5 par
    pas au blocage) — leçon du v2 : une pénalité dense trop forte dès le pas 0 empêche toute découverte ;
  - debout exige en plus pieds à moins de 15 cm (repos : 9,5 cm) : le grand écart ne rapporte jamais le bonus,
    mais il n'est pas pénalisé pendant l'exploration ;
  - départs : + vraie chute depuis debout (poussée) et cap aléatoire ;
  - critique asymétrique (politique_asym.py) : le critique voit l'état vrai, l'acteur seulement les capteurs ;
  - mesure de réussite (relevé = 0,5 s debout d'affilée) et temps de relevage, pour les tests.

Tests rapides :  python getup_env_v3.py
Entraînement   :  python train_getup_v3.py --envs 8 --steps 60000000 --out runs/getup_v3
"""
import numpy as np
import mujoco
from gymnasium import spaces

import getup_env as G
import getup_env_v2 as E2
import servo_sts3215 as S

DT = G.DECIM * 0.002                 # 20 ms
EP_LEN = 350                         # 7 s (getup_filtre)
ACTION_MAX = G.ACTION_MAX            # 3 : bornes vues par PPO ; le servo n'utilise que [-1, 1]
ALPHA = G.ALPHA                      # 0,5 : filtre passe-bas des actions — À REPRODUIRE À L'IDENTIQUE SUR LE PI
MAX_DELTA = G.MAX_DELTA              # 0,09 rad / 20 ms (4,5 rad/s) ; le limiteur firmware (4,94 rad/s) s'ajoute
SERIE_DEBOUT = 25                    # 0,5 s debout d'affilée = relevé
ECART_PIEDS_MAX = 0.15               # m : condition du bonus debout (repos 0,095)
Z_COUCHE = G.Z_COUCHE

DEPARTS = {"ventre": 0.28, "dos": 0.28, "aleatoire": 0.24, "chute": 0.10, "debout": 0.10}
FRAC_PLAGE = G.FRAC_PLAGE_INIT       # 0,5 : angles des départs couchés autour du milieu des plages

# RÉCOMPENSE SIMPLE (getup_libre : seul run v1 appris proprement de zéro, 99 % à 15 M) : progrès, contact, debout,
# pose x2 (posture de repos, pieds joints), pieds à plat, saccades 0,1, couple² léger, borne, calme 0,01 (debout). PAS de choc / couple au-delà du
# seuil : ajoutés en
# v1 par reprises (affinage) ; getup_zero, de zéro avec tout, est resté à genoux. Le run v3 complet : progres 0,13 à
# 3 M (v1 : 1,3). SIMPLE = False remet le jeu complet (pour l'affinage par reprise, plus tard).
SIMPLE = True
# jeu complet (v1 ; torque/couple remis à l'échelle du servo réel)
F_CHOC, K_CHOC, CHOC_MAX = G.F_CHOC, G.K_CHOC, G.CHOC_MAX      # 15 N, 1,0, 50
K_SMOOTH, K_CALME, K_BORNE = G.K_SMOOTH, G.K_CALME, G.K_BORNE  # 0,1, 0,05, 0,1
# BUDGET DE COUPLE RÉALISTE (20/12). Le modèle BAM extrapole un couple de blocage de 6,38 N·m ; la fiche STS3215 12 V
# donne 30 kg·cm ≈ 2,9 N·m (jamais vérifié au-delà de 1,5 N·m au banc). La politique de 50 M passait 40-60 % du
# relevage à 6,38 N·m sur les 12 servos à la fois (~35 A crête, fusible prévu 15 A).
# -> moteur « affaibli » d'un facteur FORCE (couple max ET f.c.é.m. : même vitesse à vide ~5 rad/s, droite
#    couple-vitesse de 2,9 N·m à ~5 rad/s), tiré x0,8-1,0 avec randomisation ; kp (petits signaux, vérifié au banc)
#    inchangé. Montée progressive par regler_force() (callback de train_getup_v3.py --rampe_force).
TAU_BLOCAGE = 2.9                    # N·m, fiche technique
FORCE = TAU_BLOCAGE / S.tau_max()    # 0,45
FORCE_DR = (0.8, 1.0)
COURANT_MAX, K_COURANT = 15.0, 0.02  # A (fusible) ; courant total ≈ Σ|couple électromagnétique| / (≈1 N·m/A)
                                     # (0,005 : sans effet en 5 M, relevage encore à 22-25 A p95, 33 A max)
K_DROIT = 20.0                       # debout : -K x (tangage² + roulis²) du torse (rad). À 65 M : torse penché de 4° sur le
                                     # côté (roulis de hanche D à +20°, sa butée, au lieu de +12) -> -0,1 / pas ;
                                     # avant, seuls vv² et pose le voyaient : ~-0,02 / pas, noyé dans le bruit
K_BORNE_V3 = 1.0                     # 0,1 avant : action de roulis D à +1,12 (au-delà de ±1, coupée) = action « morte »,
                                     # aucun signal pour la faire revenir ; x10 pour la ramener dans la plage
K_INVERSION, INVERSION_MAX = 1.0, 3.0   # va-et-vient de la consigne : Σ max(0, -Δc(t)·Δc(t-1)) / MAX_DELTA²
                                     # ne coûte RIEN pour un geste rapide dans un sens, seulement l'oscillation à 25 Hz
                                     # (à 55 M debout : 1,2°/pas, 91 % d'inversions, ~9 A sans bouger)
COUPLE_OK_R, K_COUPLE_R = 2.0, 0.2   # par servo, au-delà de 2 N·m (chauffe) : max 0,16 / servo à 2,9 N·m
K_CONSIGNE = 0.1                     # vitesse de la consigne ENVOYÉE (après filtre et limiteur), en unités de MAX_DELTA :
                                     # 12 servos en va-et-vient à pleine vitesse -> -1,2 / pas. Ajouté au fine-tuning
                                     # (40 M) : 100 % de relevés, mais consigne en créneau ±5° à 25 Hz, ~2,8 N·m alternés
                                     # debout (le servo simulé lisse, le vrai chaufferait et grésillerait).
K_TORQUE = 0.0003                    # v1 : 0,002 avec ±2,2 N·m -> max 0,010 / servo ; ici max 0,012 à 6,4 N·m
COUPLE_OK, K_COUPLE = 3.0, 0.035     # v1 : 1,5 N·m / 1,0 -> max 0,49 / servo ; ici (6,4 - 3)² x 0,035 = 0,40
                                     # politique aléatoire : -0,11 / servo / pas (v1 : -0,11) -> même pression
BRUIT = G.BRUIT
POUSSEE = G.POUSSEE                  # 1-2,5 N, 0,1 s, après 1 s debout, avec randomisation

# observation : [ acteur 54 | privilégié (critique seulement) ]
N_ACTEUR = 54                        # gravité 3, gyro 3, q 12, dq 12, action précédente 12, consigne - q 12
N_ACTEUR_42 = 42                     # sans « consigne - q » (consigne=False) : compatible avec les politiques à 42 entrées
                                     # (run sans filtre du 20/12), pour les fine-tuner avec le filtre
PRIV = [("gravite", 3), ("gyro", 3), ("q", 12), ("dq", 12), ("ecart", 12), ("h_torse", 1), ("v_torse", 3),
        ("h_com", 1), ("h_pieds", 2), ("plat_pieds", 2), ("contacts_pieds", 2), ("contacts_corps", 2),
        ("ecart_pieds", 1), ("robot", 5), ("temps", 1)]
N_PRIV = sum(n for _, n in PRIV)
N_TOTAL = N_ACTEUR + N_PRIV


class RelevageEnvV3(E2.RelevageEnv):
    """Réutilise du v2 : servo réel, contacts en cache, physique rapide, chocs. Tout le reste est la recette v1.
    12 actionneurs (jambes + cou), dans l'ordre du XML."""

    def __init__(self, render_mode=None, dr=True, consigne=True, alpha=ALPHA):
        super().__init__(render_mode=render_mode, dr=dr, aide=0.0, beta=1.0, calendrier=False)
        self.consigne, self.alpha = bool(consigne), float(alpha)
        self.n_acteur = N_ACTEUR if self.consigne else N_ACTEUR_42
        self.n_total = self.n_acteur + N_PRIV
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.n_total,), np.float32)
        self.action_space = spaces.Box(-ACTION_MAX, ACTION_MAX, (self.nu,), np.float32)
        self.serie_debout_p = 0
        self.rampe_force = 1.0               # 0 = modèle BAM complet (6,38 N·m), 1 = budget réaliste
        self.courant = 0.0

    def physique_rapide(self):
        """= RelevageEnv.physique_rapide (v2), plus un rappel optionnel après chaque pas physique de 2 ms
        (self.rappel_sous_pas : viewer au ralenti fluide). Rien de changé pour l'entraînement."""
        d, m = self.d, self.m
        nouvelle = d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, S.GIGUE_MAX + 1))
        k = min(k, S.DELAI_MAX)
        pas_max = self.vmax * m.opt.timestep
        lisse = self.ctrl_lisse
        rappel = getattr(self, "rappel_sous_pas", None)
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
            if rappel is not None:
                rappel()
        d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle
        self._ct = None                                       # contacts en cache : à recalculer (oublié le 21/12)

    def regler_force(self, x):
        """Avancement du budget de couple réaliste (0 -> 1), appliqué au prochain reset."""
        self.rampe_force = float(np.clip(x, 0.0, 1.0))

    def tirer_dr(self, rng):
        super().tirer_dr(rng)
        cible = FORCE * (rng.uniform(*FORCE_DR) if self.dr else 1.0)
        f = 1.0 + self.rampe_force * (cible - 1.0)
        self.facteur_force = f
        self.tau_max = self.tau_max * f
        i = self.dofs_act
        self.m.dof_damping[i] = S.VISQUEUX + (self.m.dof_damping[i] - S.VISQUEUX) * f
        self.fcem_act = self.m.dof_damping[i] - S.VISQUEUX

    def inclinaison2(self):
        """Tangage² + roulis² du torse (rad²) : verticale du monde vue dans le repère du torse."""
        R = self.d.xmat[self.torse]
        gx, gy, gz = R[6], R[7], R[8]                         # 3e ligne de R = composantes de z monde dans le torse
        return float(np.arctan2(gx, gz) ** 2 + np.arctan2(gy, gz) ** 2)

    def courant_total(self):
        """Courant moteur total estimé (A) : couple électromagnétique (commande - f.c.é.m.) rapporté au couple de
        blocage, x courant de blocage (12 V x 0,97 / 4,06 Ω ≈ 2,9 A, cohérent avec la fiche : ~1 A par N·m)."""
        tau_em = self.d.actuator_force - self.fcem_act * self.d.qvel[self.dofs_act]
        i_blocage = S.DUTY_MAX * S.V_NOM / S.R_MOT
        return float((np.abs(tau_em) / self.tau_max).sum()) * i_blocage

    # ------------------------------------------------------------------ conversions (12 actionneurs)
    def action_vers_angle(self, a):
        return self.lo + (np.asarray(a) + 1.0) * 0.5 * (self.hi - self.lo)

    def angle_vers_action(self, q):
        return np.clip(2.0 * (np.asarray(q) - self.lo) / (self.hi - self.lo) - 1.0, -1.0, 1.0)

    def ecart_pieds(self):
        pg, pd = self.d.geom_xpos[self.pied_geoms[0]], self.d.geom_xpos[self.pied_geoms[1]]
        return float(np.hypot(pg[0] - pd[0], pg[1] - pd[1]))

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super(G.GetupEnv, self).reset(seed=seed)                # gym.Env : graine du générateur
        rng = self.np_random
        m, d = self.m, self.d
        options = options or {}
        self.dr = self.dr_config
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
        milieu, demi = (self.lo + self.hi) / 2, self.frac_plage(rng) * (self.hi - self.lo) / 2
        q0 = rng.uniform(milieu - demi, milieu + demi)
        lacet = E2.quat_lacet(rng.uniform(-np.pi, np.pi))
        z = 0.15 * G.ECH
        if depart == "ventre":
            quat = E2.quat_mul(lacet, G.KEY_VENTRE)
        elif depart == "dos":
            quat = E2.quat_mul(lacet, G.KEY_DOS)
        elif depart == "aleatoire":                 # comme v1 : rotation surtout autour de l'axe avant (côté)
            quat = np.zeros(4)
            axe = np.array([1.0, rng.uniform(-0.5, 0.5), 0.0])
            mujoco.mju_axisAngle2Quat(quat, axe / np.linalg.norm(axe), rng.uniform(-np.pi, np.pi))
            quat = E2.quat_mul(lacet, quat)
        elif depart in ("debout", "chute"):
            quat, z = lacet, self.z_repos
            q0 = self.q_repos + np.radians(rng.uniform(-2, 2, self.nu))
        else:
            raise ValueError(depart)
        q0 = np.clip(q0, self.lo, self.hi)
        d.qpos[0:3] = [0, 0, z]
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[self.qadr] = q0
        d.ctrl[:] = q0
        if depart == "chute":                       # vraie chute : poussée forte depuis la posture de repos
            a, f = rng.uniform(0, 2 * np.pi), rng.uniform(8.0, 20.0)
            for k in range(750):                    # 1,5 s
                d.xfrc_applied[self.torse, :3] = [f * np.cos(a), f * np.sin(a), 0.0] if k < 75 else 0.0
                mujoco.mj_step(m, d)
            d.xfrc_applied[:] = 0.0
        elif depart != "debout":
            for _ in range(500):                    # se poser ~1 s, servos tenant q0
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_forward(m, d)

        self.t = 0
        self.serie = 0
        self.serie_debout_p = 0
        self.releve, self.t_releve = False, None
        self.choc_max = 0.0
        self.poussee_pas = 0
        self.q_des = d.ctrl.copy()                  # consigne courante = pose tenue au départ
        self.a_prec = self.angle_vers_action(self.q_des)
        self.a_filtree = self.a_prec.copy()         # sur le Pi : même initialisation (pose mesurée au démarrage)
        self.exces = 0.0
        self.dq_des = np.zeros(self.nu)
        self.dq_des_prec = np.zeros(self.nu)
        self.tirer_delai(self.dr)
        self._robot = self._robot_tire()
        self._buf = np.zeros(self.n_total, np.float32)
        self._tmp = np.zeros(self.nu)
        self._ct = None
        self.q_off = self.q_offset.copy() if self.dr else np.zeros(self.nu)
        return self._obs(), {"depart": depart}

    # ------------------------------------------------------------------ observation
    def _obs(self):
        """[ acteur 54 (capteurs, bruités si DR) | privilégié ]. Sur le Pi : seulement les 54 premières."""
        o = self._buf
        d = self.d
        g, w = self.gravite_projetee(), self.gyro()
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        if self.dr:
            r = self.np_random
            g = g + r.normal(0, BRUIT["gravite"], 3)
            w = w + r.normal(0, BRUIT["gyro"], 3)
            q = q + self.q_off + r.normal(0, BRUIT["q"], self.nu)
            dq = dq + r.normal(0, BRUIT["dq"], self.nu)
        o[0:3], o[3:6], o[6:18], o[18:30], o[30:42] = g, 0.25 * w, q, 0.05 * dq, self.a_prec
        if self.consigne:
            o[42:54] = self.q_des - q               # consigne réellement envoyée (filtrée, limitée) - position lue
        self.obs_privilegiee(o[self.n_acteur:])
        return o.copy()

    def obs_privilegiee(self, p=None):
        if p is None:
            p = np.empty(N_PRIV, np.float32)
        d = self.d
        R = d.xmat[self.torse]
        cap = np.arctan2(R[3], R[0])
        c, s = np.cos(cap), np.sin(cap)
        v = d.qvel
        q = d.qpos[self.qadr]
        p[0:3] = self.gravite_projetee()
        p[3:6] = 0.25 * self.gyro()
        p[6:18] = q
        p[18:30] = 0.05 * d.qvel[self.dadr]
        p[30:42] = self.q_des - q
        p[42] = d.qpos[2] / self.z_repos
        p[43:46] = (c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2])
        p[46] = d.subtree_com[self.torse][2] / self.z_repos
        pg, pd = self.pied_geoms
        p[47:49] = (d.geom_xpos[pg][2], d.geom_xpos[pd][2])
        b1, b2 = self.corps_pieds
        p[49:51] = (d.xmat[b1][8], d.xmat[b2][8])
        ct = self.contacts()
        p[51:55] = ct[0:4]
        p[55] = self.ecart_pieds()
        p[56:61] = self._robot
        p[61] = self.t / EP_LEN
        return p

    def frac_plage(self, rng):
        return FRAC_PLAGE

    def poussees(self):
        if self.dr:                                 # petites poussées rattrapables, seulement debout depuis 1 s
            r = self.np_random
            if (self.poussee_pas == 0 and self.serie_debout_p >= POUSSEE["apres"]
                    and r.random() < POUSSEE["proba"]):
                ang, f = r.uniform(0, 2 * np.pi), r.uniform(*POUSSEE["force"])
                self.poussee = np.array([f * np.cos(ang), f * np.sin(ang), 0.0])
                self.poussee_pas = POUSSEE["duree"]
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

    # ------------------------------------------------------------------ step
    def step(self, action):
        brut = np.clip(np.asarray(action, dtype=np.float64), -ACTION_MAX, ACTION_MAX)
        a = np.clip(brut, -1.0, 1.0)
        self.exces = float(np.sum(np.maximum(np.abs(brut) - 1.0, 0.0) ** 2))
        self.a_filtree = self.alpha * a + (1.0 - self.alpha) * self.a_filtree
        vise = self.action_vers_angle(self.a_filtree)
        self.dq_des_prec = self.dq_des
        self.dq_des = np.clip(vise - self.q_des, -MAX_DELTA, MAX_DELTA)
        self.q_des = self.q_des + self.dq_des
        self.d.ctrl[:] = self.q_des

        self.poussees()

        self.physique_rapide()
        self.choc_max = max(self.choc_max, self.f_choc)
        reward, termes, debout = self._recompense(a)
        self.serie = self.serie + 1 if debout else 0
        self.serie_debout_p = self.serie
        if self.serie >= SERIE_DEBOUT and not self.releve:
            self.releve, self.t_releve = True, (self.t + 1 - SERIE_DEBOUT) * DT
        self.a_prec = a
        self.t += 1
        truncated = self.t >= EP_LEN
        info = {"termes": termes}
        if truncated:
            info.update(releve=float(self.releve), t_releve=self.t_releve, choc_max=self.choc_max,
                        depart=self.depart)
        return self._obs(), reward, False, truncated, info

    # ------------------------------------------------------------------ récompense (v1)
    def _recompense(self, a):
        d = self.d
        h = min(max((float(d.qpos[2]) - Z_COUCHE) / (self.z_repos - Z_COUCHE), 0.0), 1.0)
        vv = min(max(float(d.xmat[self.torse][8]), 0.0), 1.0)
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        e = q - self.q_repos
        zp = [float(d.xmat[b][8]) for b in self.corps_pieds]
        debout = bool(h > 0.9 and vv > 0.9 and zp[0] > 0.9 and zp[1] > 0.9 and self.pieds_au_sol() == 2
                      and abs(d.qvel[2]) < 0.15 and self.ecart_pieds() < ECART_PIEDS_MAX)
        plat = 0.5 * (min(max(zp[0], 0.0), 1.0) + min(max(zp[1], 0.0), 1.0))
        tau = d.actuator_force
        termes = {
            "progres": 2.0 * h * vv * vv + 0.3 * h,
            "contact": -0.3 * self.appui_interdit(),
            "choc": 0.0 if SIMPLE else -min(K_CHOC * max(0.0, self.f_choc - F_CHOC), CHOC_MAX),
            "debout": 2.0 * debout,
            "pose": -(0.6 * min(float(e @ e), 2.5) if SIMPLE else 0.3 * min(float(e @ e), 5.0)) * debout,  # max -1,5 < 2
            "plat": 2.0 * h * h * (plat - 1.0),
            "smooth": -K_SMOOTH * float((a - self.a_prec) @ (a - self.a_prec)),
            "calme": -(0.01 if SIMPLE else K_CALME) * min(float(dq @ dq), 100.0) * debout,   # SIMPLE : max -1 < bonus 2 ;
                                                                       # ne gêne pas la découverte ; v3 à 5 M : relevé mais
                                                                       # piétine (2 pieds au sol 35 % du temps)
            "torque": -K_TORQUE * float(tau @ tau),
            "couple": -self.rampe_force * K_COUPLE_R * float(np.square(np.maximum(np.abs(tau) - COUPLE_OK_R, 0.0)).sum())
            if SIMPLE else -K_COUPLE * float(np.square(np.maximum(np.abs(tau) - COUPLE_OK, 0.0)).sum()),
            "courant": -self.rampe_force * min(K_COURANT * max(0.0, self.courant_total() - COURANT_MAX) ** 2, 4.0),
            "borne": -K_BORNE_V3 * self.exces,
            "droit": -K_DROIT * self.inclinaison2() * debout,
            "consigne": -K_CONSIGNE * float(np.square(self.dq_des / MAX_DELTA).sum()),
            "inversion": -min(K_INVERSION * float(np.maximum(-self.dq_des * self.dq_des_prec, 0.0).sum())
                              / MAX_DELTA ** 2, INVERSION_MAX),
        }
        return float(sum(termes.values())), termes, debout


# ====================================================================== tests
def tenir(env, obs):
    """Garde la consigne de départ (ne fait rien)."""
    return env.angle_vers_action(env.q_des)


def vers_repos(env, obs):
    """Vise directement la posture de repos (geste naïf, sans équilibre)."""
    return env.angle_vers_action(env.q_repos)


if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    env = RelevageEnvV3(dr=False)
    check_env(env, skip_render_check=True)
    print("check_env OK  obs", env.observation_space.shape, "(acteur", env.n_acteur, ") action", env.action_space.shape)
    check_env(RelevageEnvV3(dr=True, consigne=False), skip_render_check=True)
    print("check_env OK aussi sans « consigne - q » (42 entrées)")
    for dep in ("debout", "dos", "ventre", "aleatoire", "chute"):
        for nom, pol in (("tenir", tenir), ("vers repos", vers_repos)):
            obs, _ = env.reset(seed=1, options={"depart": dep})
            tot, cumul = 0.0, {}
            for _ in range(EP_LEN):
                obs, r, _, tr, info = env.step(pol(env, obs))
                tot += r
                for kk, v in info["termes"].items():
                    cumul[kk] = cumul.get(kk, 0) + v
            print(f"{dep:9s} {nom:10s} retour {tot:+8.1f}  relevé {info['releve']:.0f}  z {env.hauteur():.3f} "
                  f"choc {info['choc_max']:5.1f} N | " + " ".join(f"{kk} {v:+.0f}" for kk, v in cumul.items()))
    e = RelevageEnvV3(dr=True)
    e.reset(seed=0)
    t0, n, tot, cumul = time.perf_counter(), 0, 0.0, {}
    rng = np.random.default_rng(0)
    while n < 3500:
        _, r, _, tr, info = e.step(rng.normal(0, 0.6, e.nu))
        tot += r
        for kk, v in info["termes"].items():
            cumul[kk] = cumul.get(kk, 0) + v
        n += 1
        if tr:
            e.reset()
    print(f"{n / (time.perf_counter() - t0):.0f} pas/s (1 env, DR) | politique aléatoire, par pas : "
          + " ".join(f"{kk} {v / n:+.3f}" for kk, v in cumul.items()))


def config_depuis_obs(n_obs):
    """Taille de l'observation d'un modèle / VecNormalize -> kwargs de l'environnement compatible."""
    if n_obs == N_ACTEUR + N_PRIV:
        return dict(consigne=True)
    if n_obs == N_ACTEUR_42 + N_PRIV:
        return dict(consigne=False)
    raise ValueError(f"observation de {n_obs} entrées : ni {N_ACTEUR + N_PRIV} ni {N_ACTEUR_42 + N_PRIV}")
