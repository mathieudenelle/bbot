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
AIDE_FRAC, AIDE_PAS, AIDE_VERTICAL = 0.6, 0.05, 0.7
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
        self.depart_force = None
        self.q_des = np.zeros(10)
        self.a_prec = np.zeros(10)
        self._hist = None
        self.f_aide = 0.0
        self.choc_max = 0.0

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
        self._hist = None
        self.q_offset_j = self.q_offset[self.i_jambes] if self.dr else np.zeros(10)
        return self._obs(), {"depart": depart}

    # ------------------------------------------------------------------ observation
    def _trame(self):
        g, w = self.gravite_projetee(), self.gyro()
        q, dq = self.q()[self.i_jambes], self.dq()[self.i_jambes]
        if self.dr:
            r = self.np_random
            g = g + r.normal(0, BRUIT["gravite"], 3)
            w = w + r.normal(0, BRUIT["gyro"], 3)
            q = q + self.q_offset_j + r.normal(0, BRUIT["q"], 10)
            dq = dq + r.normal(0, BRUIT["dq"], 10)
        return np.concatenate([g, 0.25 * w, q, 0.05 * dq, self.q_des - q, self.a_prec])

    def _obs(self):
        trame = self._trame()
        if self._hist is None:
            self._hist = [trame] * N_HIST
        else:
            self._hist = [trame] + self._hist[:-1]
        return np.concatenate(self._hist + [[self.beta], self.obs_privilegiee()]).astype(np.float32)

    def contact_sol(self, geom):
        n = self.d.ncon
        if n == 0:
            return 0.0
        gg = self.d.contact.geom[:n]
        return float((((gg[:, 0] == geom) & (gg[:, 1] == self.sol))
                      | ((gg[:, 1] == geom) & (gg[:, 0] == self.sol))).any())

    def obs_privilegiee(self):
        d, m = self.d, self.m
        R = d.xmat[self.torse].reshape(3, 3)
        cap = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(cap), np.sin(cap)
        v = d.qvel[0:3]
        v_cap = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])
        h_pieds = [d.geom_xpos[g][2] for g in self.pied_geoms]
        plat = [d.xmat[b].reshape(3, 3)[2, 2] for b in self.corps_pieds]
        n = self.nominal
        robot = [float(np.mean(m.actuator_gainprm[:, 0]) / np.mean(n["kp"]) - 1),
                 float(np.mean(self.tau_max) / np.mean(self.tau_nominal) - 1),
                 float(m.geom_friction[self.sol, 0] / n["friction"][self.sol] - 1),
                 float(m.body_subtreemass[self.torse] / self.masse_totale - 1),
                 self.k_delai / 10.0]
        return np.concatenate([
            self.gravite_projetee(), 0.25 * self.gyro(), self.q()[self.i_jambes], 0.05 * self.dq()[self.i_jambes],
            self.q_des - self.q()[self.i_jambes], [d.qpos[2] / self.z_repos], v_cap,
            [d.subtree_com[self.torse][2] / self.z_repos], h_pieds, plat,
            [self.contact_sol(g) for g in self.pied_geoms],
            [self.contact_sol(self.torse_geom), self.contact_sol(self.tete)],
            [self.aide, self.f_aide / (self.masse_totale * 9.81)], [self.beta], robot, [self.t / EP_LEN]])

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

        self.physique_servo(G.DECIM, mujoco.mj_step)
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
                self.aide = max(0.0, self.aide - AIDE_PAS)
                self.beta = max(BETA_MIN, self.beta - BETA_PAS)
        return self._obs(), reward, False, truncated, info

    # ------------------------------------------------------------------ récompense
    def _recompense(self, a):
        d = self.d
        h = float(np.clip((self.hauteur() - Z_COUCHE) / (self.z_repos - Z_COUCHE), 0.0, 1.0))
        vv = float(np.clip(self.verticalite(), 0.0, 1.0))
        q, dq = self.q()[self.i_jambes], self.dq()[self.i_jambes]
        q_repos = self.q_repos[self.i_jambes]
        debout = bool(h > 0.9 and vv > 0.9 and self.pieds_au_sol() == 2 and self.pieds_a_plat()
                      and abs(d.qvel[2]) < 0.15)
        plat = np.mean([np.clip(d.xmat[b].reshape(3, 3)[2, 2], 0, 1) for b in self.corps_pieds])
        tau = d.actuator_force[self.i_jambes]
        k = self.k_regul()
        termes = {
            "progres": 2.0 * h * vv ** 2 + 0.3 * h,
            "debout": 2.0 * debout,
            "tenue": debout * (-0.3 * min(float(np.sum((q - q_repos) ** 2)), 5.0)
                               - 0.05 * min(float(np.sum(dq ** 2)), 100.0)
                               - 2.0 * min(float(np.linalg.norm(d.qvel[0:2])), 0.5)),
            "plat": 2.0 * h ** 2 * (plat - 1.0),
            "contact": -0.3 * self.appui_interdit(),
            "choc": -max(k, 0.1) * min(K_CHOC * max(0.0, self.f_choc - F_CHOC), CHOC_MAX),
            "style": -0.5 * h * float(np.sum((q[self.i_style] - q_repos[self.i_style]) ** 2)),
            "action": -0.05 * k * float(np.sum((a - self.a_prec) ** 2)),
            "couple": -k * (0.0005 * float(np.sum(tau ** 2))
                            + K_COUPLE * float(np.sum(np.maximum(np.abs(tau) - COUPLE_OK, 0.0) ** 2))),
            "puissance": -0.005 * k * float(np.sum(np.abs(tau * dq))),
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
