"""
marche_env_v17.py — MARCHE TOUT TERRAIN, à l'aveugle (IMU + servos), à partir de la v16.

Constat : v16 suit bien ses commandes sur sol plat, mais tombe dès que le sol est irrégulier (elle n'en a jamais vu).

  - relief neuf à chaque épisode (terrain_marche.py), 7 types ; chaque robot garde un NIVEAU PAR TYPE qui monte quand il
    traverse et descend quand il tombe (curriculum « jeu vidéo », Rudin et al. 2021) ;
  - l'acteur reçoit un HISTORIQUE (5 trames sur 160 ms) et l'écart consigne - position : sans caméra, c'est ainsi qu'il sent
    un pied qui bute ou se pose trop tôt (Siekmann et al. 2021 : escaliers à l'aveugle avec un réseau à mémoire) ;
  - le critique (entraînement seulement) voit le relief autour du robot, sa vraie vitesse, les appuis ;
  - récompenses mesurées PAR RAPPORT AU SOL LOCAL ; pied levé plus haut (22 mm) ; buter contre une arête coûte ;
  - couple réaliste : blocage 2,9 N·m (v16 : 6,4), 1,8 à 3,5 avec randomisation ; CdG du torse ±1 cm, masse du torse
    x0,9-1,2, calibration ±2°, sol plus ou moins souple.
Les 42 premières entrées, l'action et la démarche de base sont celles de la v16.

Tests rapides :  python marche_env_v17.py
"""
import os
import sys

import terrain_marche as TM

if "getup_env" in sys.modules and not sys.modules["getup_env"].XML.endswith(TM.XML_TERRAIN):
    raise ImportError("importer marche_env_v17 avant tout autre environnement (il change le sol du modèle)")
os.environ["GETUP_XML"] = TM.ecrire_xml()

import mujoco                                                # noqa: E402
import numpy as np                                           # noqa: E402
from gymnasium import spaces                                 # noqa: E402

import getup_env as G                                        # noqa: E402
import marche_env_v13 as V13                                 # noqa: E402
import marche_env_v14 as V14                                 # noqa: E402
import marche_env_v15 as V15                                 # noqa: E402
import marche_env_v16 as V16                                 # noqa: E402
import politique_sym as PS                                   # noqa: E402
import servo_sts3215 as S                                    # noqa: E402
from marche_env_v16 import *                                 # noqa: F401,F403,E402
from politique_sym import PERM_A, SIGNE_A                    # noqa: E402

V14.CLEARANCE = 0.022                                        # m (v16 : 15 mm)
V14.K_PLAT = 0.4 * V13.K_PLAT                                # la semelle épouse le relief
FORCE = 2.9 / S.tau_max()
P_TYPES = {"plat": 0.10, "rugueux": 0.10, "pente_m": 0.10, "pente_d": 0.14, "marches_m": 0.12, "marches_d": 0.14, "blocs": 0.11,
           "vagues": 0.08, "mixte": 0.11}
BORD = TM.DEMI - 0.25
INV_RES = 1.0 / TM.RES
K_AVANCE = 0.6                                               # progression : pente constante même à l'arrêt, là où
                                                             # « suivi » (exponentielle) ne guide presque plus
K_BUTE = 0.03                                                # par N de choc horizontal du pied, au-delà de 3 N

# ---------------------------------------------------------------- observation
N_TRAME, PAS_HIST = 46, (2, 4, 6, 8)                         # trames passées (x 20 ms)
N_BASE = 42
N_ACTEUR = N_BASE + 10 + N_TRAME * len(PAS_HIST)             # 236
SX, SY = np.linspace(-0.10, 0.20, 7), np.linspace(-0.12, 0.12, 5)
PRIV = [("v", 3), ("h", 1), ("garde", 2), ("contact", 2), ("force", 2), ("relief", 35), ("robot", 5), ("diff", 1),
        ("poussee", 3)]
N_PRIV = sum(n for _, n in PRIV)
N_TOTAL = N_ACTEUR + N_PRIV


def _tables():
    perm, signe = np.arange(N_TOTAL), np.ones(N_TOTAL, np.float32)
    p42, s42 = PS.TABLES_O[42]
    perm[:42], signe[:42] = p42, s42

    def dix(a):
        perm[a:a + 10], signe[a:a + 10] = a + PERM_A, SIGNE_A
    dix(42)
    for k in range(len(PAS_HIST)):
        a = N_BASE + 10 + k * N_TRAME
        signe[a:a + 6] = [1, -1, 1, -1, 1, -1]
        for b in (6, 16, 26, 36):
            dix(a + b)
    i = N_ACTEUR
    for nom, n in PRIV:
        if nom in ("v", "poussee"):
            signe[i:i + 3] = [1, -1, 1]
        elif nom in ("garde", "contact", "force"):
            perm[i:i + 2] = [i + 1, i]
        elif nom == "relief":                                # [x, y] : y inversé
            perm[i:i + 35] = i + np.arange(35).reshape(7, 5)[:, ::-1].ravel()
        i += n
    assert i == N_TOTAL
    return perm, signe


PS.TABLES_O[N_TOTAL] = _tables()


class MarcheEnv(V16.MarcheEnv):
    masse_ref = 1.1

    def __init__(self, *args, **kwargs):
        self.niveaux = {t: 0.1 for t in TM.TYPES}
        self.typ, self.diff, self.compte = "plat", 0.0, False
        self.h = np.zeros((TM.N, TM.N), np.float32)
        self.hist, self._ct, self._f = None, None, None
        super().__init__(*args, **kwargs)
        m = self.m
        self.i_hf = int(m.hfield_adr[0])
        self.ipos_nom = m.body_ipos.copy()
        self.masse_ref = float(m.body_subtreemass[self.torse]) - 0.046     # 1,1 avec proto_v5 : même entrée du critique
        self.solref_nom = m.geom_solref.copy()
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_TOTAL,), np.float32)
        self._gx, self._gy = [a.ravel() for a in np.meshgrid(SX, SY, indexing="ij")]

    # ------------------------------------------------------------------ terrain
    def poser_terrain(self, typ, diff, r):
        self.typ, self.diff = typ, float(diff)
        self.h = TM.generer(typ, self.diff, r)
        m = self.m
        m.hfield_data[self.i_hf:self.i_hf + TM.N ** 2] = (self.h.ravel() + TM.ZMAX / 2) / TM.ZMAX
        # hauteur 0 du monde = centre du terrain : décalage du sol écrit dans le XML (changé après coup, MuJoCo l'ignore)

    def sol_sous(self, x, y):
        """Hauteur du sol (plus proche point de la grille ; x, y scalaires ou tableaux)."""
        i = ((np.asarray(x) + TM.DEMI) * INV_RES + 0.5).astype(int)
        j = ((np.asarray(y) + TM.DEMI) * INV_RES + 0.5).astype(int)
        i, j = np.minimum(np.maximum(i, 0), TM.N - 1), np.minimum(np.maximum(j, 0), TM.N - 1)
        return self.h[j, i]

    def z_rel(self):
        """Hauteur du torse au-dessus du sol moyen entre les deux pieds (calculée une fois par pas)."""
        if self._zr[0] == self.t_ct:
            return self._zr[1]
        p = self.d.geom_xpos[self.geoms_pieds]
        self._zr = (self.t_ct, float(self.d.qpos[2] - self.sol_sous(p[:, 0], p[:, 1]).mean()))
        return self._zr[1]

    def hauteur_pieds(self):
        """Garde de chaque pied au-dessus du point le plus haut sous sa longueur."""
        out = np.empty(2)
        for k, g in enumerate(self.geoms_pieds):
            p, R = self.d.geom_xpos[g], self.d.geom_xmat[g]
            dx, dy = 0.03 * R[0], 0.03 * R[3]
            s = self.sol_sous(np.array([p[0] - dx, p[0], p[0] + dx]), np.array([p[1] - dy, p[1], p[1] + dy]))
            out[k] = p[2] - self.demi_semelle - s.max()
        return out

    # ------------------------------------------------------------------ contacts (un seul passage par pas)
    def _contacts(self):
        if self._ct != self.t_ct:
            d, n = self.d, self.d.ncon
            f, bute, c = np.zeros(2), 0.0, np.zeros(2, bool)
            if n:
                geom = d.contact.geom[:n]
                for k, gp in enumerate(self.geoms_pieds):
                    ids = np.flatnonzero((geom == gp).any(axis=1) & (geom == self.sol).any(axis=1))
                    c[k] = len(ids) > 0
                    for i in ids:
                        mujoco.mj_contactForce(self.m, d, int(i), self.f6)
                        nz = abs(d.contact.frame[i][2])
                        f[k] += self.f6[0] * nz
                        bute += self.f6[0] * np.sqrt(max(0.0, 1.0 - nz * nz)) * (nz < 0.8)
            self._f, self._c, self._bute, self._ct = f, c, bute, self.t_ct
        return self._c, self._f, self._bute

    def contacts_pieds(self):
        return self._contacts()[0].copy()

    def forces_pieds(self):
        return self._contacts()[1]

    def physique(self):
        super().physique()
        self.t_ct += 1

    t_ct, _zr = 0, (-1, 0.0)

    def appui_interdit(self):
        """Tête ou torse au sol (la version d'origine suppose un sol plat à z = 0)."""
        n = self.d.ncon
        if n == 0 or self.d.qpos[2] - self.sol_sous(*self.d.qpos[:2]) > 0.20:
            return 0.0
        g = self.d.contact.geom[:n]
        return float((self.masque_interdit[g].any(axis=1) & (g == self.sol).any(axis=1)).any())

    def force_interdite(self):
        return 0.0                                           # torse au sol = chute = fin d'épisode

    def tombe(self):
        return bool(self.z_rel() < V13.Z_CHUTE or self.gravite_projetee()[2] > V13.INCLINAISON_CHUTE
                    or self.appui_interdit() > 0)

    # ------------------------------------------------------------------ robot tiré au hasard
    def tirer_dr(self, rng):
        super().tirer_dr(rng)
        m = self.m
        m.body_ipos[:] = self.ipos_nom
        m.geom_solref[:] = self.solref_nom
        f = FORCE
        if self.dr:
            f *= rng.uniform(0.75, 1.2)
            k = rng.uniform(0.9, 1.2)
            m.body_mass[self.torse] *= k
            m.body_inertia[self.torse] *= k
            m.body_ipos[self.torse] = self.ipos_nom[self.torse] + rng.uniform(-0.01, 0.01, 3)
            self.q_offset = self.q_offset * 2.0
            if rng.random() < 0.5:
                m.geom_solref[self.sol, 0] = rng.uniform(0.02, 0.06)
        self.tau_max = self.tau_max * f                      # moteur affaibli, même vitesse à vide (cf. relevage v3)
        i = self.dofs_act
        m.dof_damping[i] = S.VISQUEUX + (m.dof_damping[i] - S.VISQUEUX) * f

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        options = dict(options or {})
        super(G.GetupEnv, self).reset(seed=seed)
        r = self.np_random
        if "terrain" in options:
            typ, diff = options["terrain"]
            self.compte = False
        else:
            p = np.array([P_TYPES[t] * (1.0 + 1.5 * (1.0 - self.niveaux[t]) * (t != "plat")) for t in TM.TYPES])
            typ = TM.TYPES[r.choice(len(TM.TYPES), p=p / p.sum())]
            n = self.niveaux[typ]
            self.compte = r.random() < 0.75                  # épisode au niveau courant (compte) ou révision plus facile
            diff = n if self.compte else r.uniform(0.0, n)
        self.poser_terrain(typ, diff, r)
        self.hist = None
        self.demande = self.fait = 0.0
        self.t_ct += 1
        return super().reset(seed=None, options=options)

    # ------------------------------------------------------------------ observation
    def _obs(self):
        b = super()._obs()                                   # 42, bruitées
        err = (self.target[self.i_jambes] - b[6:16]).astype(np.float32)
        trame = np.concatenate([b[:36], err])
        if self.hist is None:
            self.hist = [trame] * (max(PAS_HIST) + 1)
        else:
            self.hist = [trame] + self.hist[:-1]
        d = self.d
        R = d.xmat[self.torse]
        cap = np.arctan2(R[3], R[0])
        c, s = np.cos(cap), np.sin(cap)
        x, y, z = d.qpos[:3]
        v = d.qvel
        ct, f, _ = self._contacts()
        rel = self.sol_sous(x + c * self._gx - s * self._gy, y + s * self._gx + c * self._gy)
        zs = z - self.z_repos
        px, py = self.poussee[:2] if self.poussee_pas > 0 else (0.0, 0.0)
        m, n = self.m, self.nominal
        priv = np.concatenate([
            [5 * (c * v[0] + s * v[1]), 5 * (-s * v[0] + c * v[1]), 5 * v[2], 10 * (self.z_rel() - self.z_repos)],
            20 * self.hauteur_pieds(), ct, 0.05 * f, 20 * (rel - zs),
            [np.mean(m.actuator_gainprm[:, 0]) / np.mean(n["kp"]) - 1, np.mean(self.tau_max) / 2.9 - 1,
             m.geom_friction[self.sol, 0] - 1, m.body_subtreemass[self.torse] - self.masse_ref, self.k_delai / 10.0],
            [self.diff], [0.2 * (c * px + s * py), 0.2 * (-s * px + c * py), 0.0]])
        return np.concatenate([b, err, *[self.hist[k] for k in PAS_HIST], priv]).astype(np.float32)

    # ------------------------------------------------------------------ récompense
    def _reward(self, action, tombe):
        total, T = super()._reward(action, tombe)
        z, zr = self.d.qpos[2], self.z_repos
        k = self.diff if self.typ != "plat" else 0.0
        T["torse"] += 50.0 * (z - zr) ** 2 - 50.0 * (1.0 - 0.6 * k) * min((self.z_rel() - zr) ** 2, 0.01)
        T["suivi_vx_vy"] = 1.5 * float(np.exp(-np.sum((self.cmd[:2] - self.v_moy[:2]) ** 2) / (0.004 + 0.006 * k)))
        T["bute"] = -K_BUTE * min(max(0.0, self._contacts()[2] - 3.0), 40.0)
        n = float(np.hypot(*self.cmd[:2]))
        if n > V13.SEUIL_CMD:
            v, _ = self.vitesse_locale()
            T["avance"] = K_AVANCE * min(max(float(self.v_moy[:2] @ self.cmd[:2]) / n ** 2, -1.0), 1.0)
            self.demande += n * V13.CTRL_DT
            self.fait += float(v @ self.cmd[:2]) / n * V13.CTRL_DT
        return float(sum(T.values())), T

    def step(self, action):
        o, r, term, tronque, info = super().step(action)
        if not (term or tronque) and np.abs(self.d.qpos[:2]).max() > BORD:
            tronque = True                                   # bout du terrain : fin sans pénalité
            self.maj_curriculum(False)
        if term or tronque:
            info["terrain"] = dict(typ=self.typ, diff=self.diff, tombe=bool(term),
                                   part=self.fait / self.demande if self.demande > 0.3 else np.nan)
        info["niveau_terrain"] = float(np.mean([self.niveaux[t] for t in TM.TYPES[1:]]))
        return o, r, term, tronque, info

    # ------------------------------------------------------------------ curriculum
    def maj_curriculum(self, tombe):
        super().maj_curriculum(tombe)
        self.niveau = max(self.niveau, 0.7)                  # une chute sur terrain n'interdit pas la vitesse
        if self.fixe is not None or not self.compte or self.typ == "plat":
            return
        poussee = tombe and self.t - self.t_poussee <= V15.DUREE_LIEN_POUSSEE
        part = self.fait / self.demande if self.demande > 0.3 else None
        n = self.niveaux[self.typ]
        if (tombe and not poussee) or (part is not None and part < 0.4):
            n -= 0.03
        elif not tombe and part is not None and part > 0.7:
            n += 0.05
        self.niveaux[self.typ] = float(np.clip(n, 0.05, 1.0))

    def lire_niveaux(self):
        return dict(self.niveaux), self.niveau, self.niveau_poussee

    def regler_niveaux(self, e):
        self.niveaux.update(e[0])
        self.niveau, self.niveau_poussee = float(e[1]), float(e[2])


# ====================================================================== mesures
COMMANDES = [(0.0, 0.0, 0.0), (0.08, 0.0, 0.0), (0.15, 0.0, 0.0), (-0.06, 0.0, 0.0), (0.0, 0.04, 0.0), (0.10, 0.0, 0.40),
             (0.0, 0.0, -0.80)]


def mesurer(agir, typ, diff, dr, essais, graine0, vx=0.12, duree=600):
    """Traversées en ligne droite. Renvoie (part sans chute, vitesse obtenue / demandée, distance moyenne m)."""
    env = MarcheEnv(dr=dr, niveau_poussee=0.0)
    env.lancer_poussee = lambda f, a: None                   # sans poussée : on mesure le terrain
    ok, part, dist = [], [], []
    for k in range(essais):
        o, _ = env.reset(seed=graine0 + k, options=dict(terrain=(typ, diff), cmd=(vx, 0.0, 0.0)))
        for _ in range(duree):
            o, _, term, tr, _ = env.step(agir(o))
            if term or tr:
                break
        ok.append(not term)
        part.append(max(0.0, env.fait) / (vx * V13.CTRL_DT * duree))
        dist.append(float(np.hypot(*env.d.qpos[:2])))
    return float(np.mean(ok)), float(np.mean(part)), float(np.mean(dist))


def mesurer_plat(agir, dr, graine0=10_000):
    """Même test que v14-v16 (7 commandes, 10 s, sol plat) : vérifie qu'on n'a rien perdu. Score 0-1, chutes."""
    env = MarcheEnv(dr=dr, niveau_poussee=0.0)
    env.lancer_poussee = lambda f, a: None
    sc, ch = [], 0
    for i, c in enumerate(COMMANDES):
        o, _ = env.reset(seed=graine0 + i, options=dict(terrain=("plat", 0.0), cmd=c))
        s = 0.0
        for _ in range(500):
            o, _, term, _, info = env.step(agir(o))
            T = info["termes"]
            s += 0.5 * (T.get("suivi_vx_vy", 0) / 1.5 + T.get("suivi_wz", 0) / 0.8)
            if term:
                ch += 1
                break
        sc.append(s / 500)
    return float(np.mean(sc)), ch


if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    p, s = PS.TABLES_O[N_TOTAL]
    assert (p[p] == np.arange(N_TOTAL)).all() and (s * s[p] == 1).all()
    print("check_env OK, miroir involutif, obs", N_TOTAL, "acteur", N_ACTEUR)
    for t in TM.TYPES:
        t0 = time.time()
        for k in range(10):
            TM.generer(t, 1.0, np.random.default_rng(k))
        tg = (time.time() - t0) / 10
        e = MarcheEnv(dr=True)
        e.reset(seed=1, options=dict(terrain=(t, 0.7), cmd=(0.1, 0, 0)))
        rng, t0, n, nc = np.random.default_rng(0), time.time(), 0, 0
        while n < 600:
            _, _, a, b, _ = e.step(rng.uniform(-0.1, 0.1, 10))
            n, nc = n + 1, nc + e.d.ncon
            if a or b:
                e.reset(options=dict(terrain=(t, 0.7), cmd=(0.1, 0, 0)))
        print(f"{t:8s} relief {1000 * tg:.0f} ms, h {TM.generer(t, 1.0, np.random.default_rng(0)).min():+.3f} à "
              f"{TM.generer(t, 1.0, np.random.default_rng(0)).max():+.3f} m, {600 / (time.time() - t0):.0f} pas/s, {nc / 600:.0f} contacts")
