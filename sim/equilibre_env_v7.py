"""
equilibre_env_v7.py — v6 (pas appris avec « petites roues » sur robot nominal, puis randomisation) + ce que font
les projets qui réussissent le rattrapage sous bruit réaliste (recherche du 16/12/2026).

Bilan v6 : le pas est appris sur le robot idéal (46 M) puis PERDU quand la randomisation revient ; le bruit des
capteurs seul divise par 2 les pas réussis. Trois changements, chacun repris d'un travail publié :

  1. CRITIQUE PRIVILÉGIÉ (acteur-critique asymétrique : Disney BDX 2024, Poddar et al. 2026, Ukemi-SafeFall) :
     l'acteur voit les capteurs bruités ; le critique voit en plus l'état VRAI (centre de masse, sa vitesse,
     point de capture, pieds, poussée en cours, robot tiré). Voir politique_asym.py. Seul l'acteur va sur le Pi.
  2. HISTORIQUE COURT pour l'acteur (Li et al. 2024 « Cassie », RecoverFormer 2026) : 3 trames (t, t-1, t-2).
     Avec un gyro bruité et sans vitesse mesurée, quelques trames suffisent à filtrer le bruit et à estimer
     vitesse et accélération du torse -> où va tomber le robot.
  3. PERTURBATIONS façon Disney BDX + Atalante :
       - impulsions 0,1 s sur le torse, 1 à 8 N, direction quelconque, toutes les 2 à 5 s, SANS curriculum
         (Atalante : faire monter la force pendant l'entraînement -> convergence prématurée ; notre v3 aussi :
         curriculum bloqué à 0,1) ;
       - petites forces CONTINUES (Disney : longues et faibles sur tête/bassin, courtes sur les pieds) :
         tête 0-0,5 N pendant 1-5 s, un pied 0-0,3 N pendant 0,25-2 s, pauses 1-3 s. Elles entraînent les
         stratégies cheville/hanche et rendent le pied en l'air moins « parfait ».
Récompense : identique à v4/v5/v6 (vivant, point de capture, repos, immobile, rapprochement, régularisations).

Calendrier (pas totaux depuis le début de CET entraînement, départ de zéro) :
   0 ->  6 M   aide 1,           robot nominal
   6 -> 18 M   aide 1 -> 0,      robot nominal
  18 -> 30 M   aide 0,           randomisation + bruit 0 -> 1
  30 M -> fin  aide 0,           randomisation complète

OBSERVATION (160) = acteur 108 [3 trames v3 de 36, la plus récente d'abord] + privilégié 52 (politique_asym.PRIV).
Sur le Pi : seulement les 108 premières, construites comme _obs() ici (trames bruitées réelles).

Usage (depuis sim/) :
  python equilibre_env_v7.py      # tests rapides
"""
import numpy as np
import mujoco
from gymnasium import spaces

import equilibre_env_v3 as V3
import equilibre_env_v6 as V6
from equilibre_env_v6 import *          # noqa: F401,F403  (constantes pour piloter/eval)
from equilibre_env_v5 import FENETRE
import politique_asym as PA

# --- perturbations
F_IMPULSION = (1.0, 8.0)                 # N, 0,1 s sur le torse
V3.INTERVALLE = (100, 250)               # 2 à 5 s entre impulsions (lu par equilibre_env_v3 ; ce processus seul)
PERT_CONTINUES = {                       # Fmax (N), durée (pas de 20 ms), pause (pas)
    "tete": (0.5, (50, 250), (50, 150)),
    "pied": (0.3, (12, 100), (50, 150)),
}
# --- calendrier
AIDE_PLEINE_V7 = 6_000_000
AIDE_BAISSE_V7 = 12_000_000
DR_DEBUT_V7 = 18_000_000
DR_DUREE_V7 = 12_000_000


class MarcheEnv(V6.MarcheEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n = self.n_envs_
        self.dr_debut = (self.pas_debut_aide + DR_DEBUT_V7) // n
        self.dr_plein = (self.pas_debut_aide + DR_DEBUT_V7 + DR_DUREE_V7) // n
        self.observation_space = spaces.Box(-np.inf, np.inf, (PA.N_TOTAL,), np.float32)
        m = self.m
        self.corps_tete = int(m.geom_bodyid[m.geom("tete").id])
        self.corps_pieds = [int(m.geom_bodyid[g]) for g in self.geoms_pieds]
        self.i_sol = m.geom("sol").id
        self._hist = None
        self._cle_hist = None
        self.pert = {}
        self._priv = np.zeros(PA.N_PRIV)
        self._cle_cp = None
        self._cp = (0.0, 0.0)
        self._masse_rel = self._kp_rel = self._tau_rel = 1.0

    def facteur_aide(self):
        if self.aide_fixe is not None:
            return float(self.aide_fixe)
        fait = self.pas_total * self.n_envs_ - self.pas_debut_aide
        return float(np.clip(1.0 - (fait - AIDE_PLEINE_V7) / AIDE_BAISSE_V7, 0.0, 1.0))

    def tirer_force(self, r):
        return r.uniform(*F_IMPULSION)

    # ------------------------------------------------------------------ reset / step
    def reset(self, seed=None, options=None):
        self._hist = None
        self._cle_hist = None
        self._cle_cp = None
        obs, info = super().reset(seed=seed, options=options)
        m, n = self.m, self.nominal
        self._masse_rel = float(np.sum(m.body_mass) / np.sum(n["masse"]))
        self._kp_rel = float(np.mean(m.actuator_gainprm[:, 0] / n["kp"]))
        self._tau_rel = float(np.mean(self.tau_max / self.tau_nominal))
        r = self.np_random
        self.pert = {k: dict(corps=None, f=np.zeros(3), fin=0, prochain=int(r.integers(*v[2])))
                     for k, v in PERT_CONTINUES.items()}
        return self._obs(), info

    def perturbations_continues(self):
        r, d = self.np_random, self.d
        for k, (fmax, duree, pause) in PERT_CONTINUES.items():
            p = self.pert[k]
            if p["corps"] is not None and self.t >= p["fin"]:          # fin de la force
                d.xfrc_applied[p["corps"], :3] = 0.0
                p["corps"] = None
                p["prochain"] = self.t + int(r.integers(*pause))
            if p["corps"] is None and self.t >= p["prochain"]:          # nouvelle force
                p["corps"] = self.corps_tete if k == "tete" else self.corps_pieds[int(r.integers(2))]
                ang = r.uniform(0, 2 * np.pi)
                p["f"] = r.uniform(0, fmax) * np.array([np.cos(ang), np.sin(ang), 0.0])
                p["fin"] = self.t + int(r.integers(*duree))
            if p["corps"] is not None:
                d.xfrc_applied[p["corps"], :3] = p["f"]

    def step(self, action):
        if self.poussees_auto:
            self.perturbations_continues()
        return super().step(action)

    # ------------------------------------------------------------------ observation
    def _obs(self):
        cle = (self.t, self.pas_total)
        if self._cle_hist != cle or self._hist is None:                 # une nouvelle trame par pas
            trame = super()._obs()                                      # 36, bruitée si DR (comme le Pi)
            if self._hist is None:
                self._hist = [trame] * PA.N_HIST
            else:
                self._hist = [trame] + self._hist[:-1]
            self._cle_hist = cle
        return np.concatenate(self._hist + [self.obs_privilegiee().astype(np.float32)])

    def point_capture(self):
        """Calculé une seule fois par pas (appelé par la récompense, le bonus de rapprochement et l'obs)."""
        cle = (self.t, self.pas_total)
        if self._cle_cp != cle:
            mujoco.mj_subtreeVel(self.m, self.d)
            com = self.d.subtree_com[self.racine_tronc]
            v = self.d.subtree_linvel[self.racine_tronc]
            h = max(float(com[2]), 0.05)
            k = 1.0 / np.sqrt(9.81 / h)
            self._cp = (float(com[0] + v[0] * k), float(com[1] + v[1] * k))
            self._cle_cp = cle
        return np.array(self._cp)

    def obs_privilegiee(self):
        m, d, n, p = self.m, self.d, self.nominal, self._priv
        R = d.xmat[self.torse]
        cn = np.hypot(R[0], R[3])
        c, s = R[0] / cn, R[3] / cn                                     # cap du torse
        cpx, cpy = self.point_capture()                                 # met aussi subtree_linvel à jour
        com = d.subtree_com[self.racine_tronc]
        vcom = d.subtree_linvel[self.racine_tronc]
        gG, gD = d.geom_xpos[self.geoms_pieds[0]], d.geom_xpos[self.geoms_pieds[1]]
        mx, my = 0.5 * (gG[0] + gD[0]), 0.5 * (gG[1] + gD[1])

        def rot(x, y):
            return c * x + s * y, -s * x + c * y
        p[0:3] = self.gravite_projetee()                                # 3  (vraie, sans IMU de travers)
        p[3:6] = self.gyro() * 0.25                                     # 3
        p[6:16] = (d.qpos[self.qadr] - self.q_repos)[self.i_jambes]     # 10
        p[16:26] = self.dq()[self.i_jambes] * 0.05                      # 10
        x, y = rot(com[0] - mx, com[1] - my)
        p[26], p[27], p[28] = 10.0 * x, 10.0 * y, 5.0 * com[2]          # 3  (dm -> ~1)
        x, y = rot(vcom[0], vcom[1])
        p[29], p[30], p[31] = 2.0 * x, 2.0 * y, 2.0 * vcom[2]           # 3
        x, y = rot(cpx - mx, cpy - my)
        p[32], p[33] = 10.0 * x, 10.0 * y                               # 2
        x, y = rot(gG[0] - com[0], gG[1] - com[1])
        p[34], p[35] = 10.0 * x, 10.0 * y                               # 4
        x, y = rot(gD[0] - com[0], gD[1] - com[1])
        p[36], p[37] = 10.0 * x, 10.0 * y
        p[38:40] = self.contacts_pieds()                                # 2
        p[40:42] = self.hauteur_pieds()
        p[40:42] *= 50.0                                                # 2  (2 cm -> 1)
        f = d.xfrc_applied[self.torse]
        x, y = rot(f[0], f[1])
        p[42], p[43], p[44] = x / 5.0, y / 5.0, f[2] / 5.0              # 3
        p[45] = m.geom_friction[self.i_sol, 0] / max(n["friction"][self.i_sol], 1e-6)
        p[46] = self._masse_rel                                         # 5 : robot tiré (fixe pendant l'épisode)
        p[47] = self._kp_rel
        p[48] = self._tau_rel
        p[49] = self.retard
        aide = self.facteur_aide()
        p[50] = aide                                                    # 2
        p[51] = aide * float(self.corr is not None and self.t_corr < FENETRE)
        return p

if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    from politique_sym import miroir_obs
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, "acteur", PA.N_ACTEUR, "privilégié", PA.N_PRIV)
    # 1) miroir : robot et monde symétriques -> l'obs privilégiée miroir doit correspondre
    e = MarcheEnv(dr=False, poussees_auto=False)
    o, _ = e.reset(seed=0)
    for t in range(30):
        o, *_ = e.step(np.zeros(10))
    om = miroir_obs(o)
    print(f"obs debout : |o - miroir(o)| max = {np.abs(o - om).max():.3f} (petit = posture symétrique)")
    # 2) action nulle avec perturbations, nominal puis randomisé
    for dr, pas in ((False, 0), (True, 10 ** 9)):
        e = MarcheEnv(dr=dr, pas_total=pas, aide=0.0)
        chutes, n_p = 0, 0
        t0 = time.time()
        for s in range(4):
            e.reset(seed=s)
            for t in range(1000):
                _, _, term, trunc, info = e.step(np.zeros(10))
                if term or trunc:
                    break
            chutes += term
            n_p += e.nb_poussees
        print(f"action nulle {'randomisé' if dr else 'nominal'} : {chutes}/4 chutes, {n_p} impulsions, "
              f"intensité {e.intensite:.2f}, {4000 / (time.time() - t0):.0f} pas/s max")
    # 3) calendrier
    n, debut = 16, 0
    for fait in (0, 6e6, 12e6, 18e6, 24e6, 30e6, 50e6):
        e = MarcheEnv(n_envs=n, pas_debut_aide=debut, pas_total=int((debut + fait) // n))
        e.reset(seed=0)
        print(f"+{fait / 1e6:4.0f} M : aide {e.facteur_aide():.2f}, randomisation {e.intensite:.2f}")
