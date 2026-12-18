"""
equilibre_env_v3.py — EXPÉRIENCE v3, DEPUIS ZÉRO : rester immobile en posture de repos, ne pas tomber quand on le
pousse. Environnement minimal : AUCUNE démarche de base, AUCUNE horloge, AUCUNE commande, AUCUN mode rattrapage.

Le robot (proto_v5, servos, randomisation, latence, IMU bruitée : identiques à la marche) commande seulement ses 10
articulations de jambes autour de la posture de repos : consigne = repos + ECHELLE x action (filtre, limite de
vitesse, butées comme la marche). Le cou reste figé.

OBSERVATIONS (36) : gravité projetée 0:3, gyro 3:6, angles des jambes 6:16, vitesses 16:26, action précédente 26:36.

POUSSÉES : une toutes les 1 à 3 s, direction au hasard, 0,1 s ; force entre 50 et 100 % d'un maximum qui suit un
curriculum par environnement (3 -> 10 N ; +0,05 après 20 s sans chute, -0,05 après une chute).

RÉCOMPENSE (positive, pour ne jamais rendre la chute rentable) :
  vivant     +1      tant qu'il est debout
  capture    +1  x exp(-(d / 5 cm)²)   GUIDE vers le pas : d = distance entre le POINT DE CAPTURE (là où il faut
                     poser le pied pour arrêter la chute : centre de masse + vitesse / omega, omega = racine(g / h))
                     et la zone d'appui (segment entre les pieds au sol, élargi de 3 cm ~ demi-pied). Debout, le point
                     est entre les pieds : +1. Après une poussée, il sort ; amener un pied vers lui (= faire le pas)
                     fait remonter la récompense. Désactivable : K_CAPTURE = 0 (train_equilibre.py --sans_guide).
  repos      +0,5 x exp(-écart à la posture de repos² / 0,05 rad²)
  immobile   +0,5 x exp(-vitesse du torse² / (5 cm/s)²)
  pénalités  rotation (lacet), douceur, effort, énergie (comme la marche) ; somme hors chute bornée à >= 0
  chute      -10
Debout immobile en posture de repos : ~+3/pas.

Usage (depuis sim/) :
  python equilibre_env_v3.py      # tests rapides
"""
import numpy as np
import mujoco
from gymnasium import spaces

import getup_env as G
import marche_env_v14 as V14
from marche_env_v14 import *            # noqa: F401,F403  (constantes pour piloter/eval)

N_OBS_V3 = 36
# poussées
F_MIN_EQ, F_MAX_EQ = 3.0, 10.0
INTERVALLE = (50, 150)
NIV_INIT_EQ = 0.0
# récompense
K_VIVANT, K_CHUTE = 1.0, 10.0
K_CAPTURE, SIGMA_CAPTURE, RAYON_APPUI = 1.0, 0.05, 0.03
K_REPOS_V3, SIGMA2_REPOS = 0.5, 0.05
K_IMMOBILE, SIGMA2_VIT = 0.5, 0.05 ** 2
K_LACET = 0.5


def distance_segment(p, a, b):
    ab = b - a
    n2 = float(ab @ ab)
    u = 0.0 if n2 < 1e-12 else float(np.clip((p - a) @ ab / n2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


class MarcheEnv(V14.MarcheEnv):
    def __init__(self, render_mode=None, dr=None, niveau=1.0, pas_total=0, n_envs=8,
                 niveau_poussee=NIV_INIT_EQ, poussees_auto=True, guide=True):
        super().__init__(render_mode=render_mode, dr=dr, niveau=niveau, pas_total=pas_total, n_envs=n_envs)
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_OBS_V3,), np.float32)
        self.dr_debut = 250_000 * 8 // n_envs      # randomisation : 2 -> 6 M pas au total
        self.dr_plein = 750_000 * 8 // n_envs
        self.niveau_poussee = float(niveau_poussee)
        self.poussees_auto = poussees_auto
        self.k_capture = K_CAPTURE if guide else 0.0
        self.prochaine_poussee = 10 ** 9
        self.nb_poussees = 0
        self.racine_tronc = 1                      # corps libre (torse) : centre de masse de tout le robot

    # ------------------------------------------------------------------ bases
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.cmd = np.zeros(3)
        self.prochain_cmd = 10 ** 9
        self.amp = 0.0
        self.nb_poussees = 0
        self.prochaine_poussee = 50 + int(self.np_random.integers(*INTERVALLE))
        return self._obs(), info

    def tirer_commande(self):
        self.cmd = np.zeros(3)
        self.prochain_cmd = 10 ** 9

    def _obs(self):
        return super()._obs()[:N_OBS_V3]

    def force_poussee_max(self):
        return F_MIN_EQ + self.niveau_poussee * (F_MAX_EQ - F_MIN_EQ)

    def tirer_force(self, r):
        return r.uniform(0.5, 1.0) * self.force_poussee_max()

    def point_capture(self):
        mujoco.mj_subtreeVel(self.m, self.d)          # vitesse du centre de masse (pas seulement du torse)
        com = self.d.subtree_com[self.racine_tronc]
        v = self.d.subtree_linvel[self.racine_tronc][:2]
        h = max(float(com[2]) - 0.0, 0.05)
        return com[:2] + v / np.sqrt(9.81 / h)

    def distance_capture(self):
        cp = self.point_capture()
        pieds = [self.d.geom_xpos[g][:2] for g in self.geoms_pieds]
        contact = self.contacts_pieds()
        if contact.sum() == 1:
            a = b = pieds[int(np.argmax(contact))]
        else:                                      # deux pieds au sol, ou aucun (pied en train de se poser)
            a, b = pieds
        return max(0.0, distance_segment(cp, a, b) - RAYON_APPUI)

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.zeros(self.nu)
        a[self.i_jambes] = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if G.FILTRE:
            self.a_filtree = G.ALPHA * a + (1.0 - G.ALPHA) * self.a_filtree
            voulu = self.q_repos + self.echelle * self.a_filtree
        else:
            voulu = self.q_repos + self.echelle * a
        voulu = np.clip(voulu, self.lo, self.hi)
        self.target = self.target + np.clip(voulu - self.target, -G.MAX_DELTA, G.MAX_DELTA)
        if self.retard:
            self.file_consignes.append(self.target.copy())
            self.d.ctrl[:] = self.file_consignes.pop(0)
        else:
            self.d.ctrl[:] = self.target
        self.consigne_prec = self.target.copy()

        r = self.np_random
        if self.poussees_auto:
            if self.poussee_pas == 0 and self.t >= self.prochaine_poussee:
                f, ang = self.tirer_force(r), r.uniform(0, 2 * np.pi)
                self.poussee = np.array([f * np.cos(ang), f * np.sin(ang), 0.0])
                self.poussee_pas = G.POUSSEE["duree"]
                self.nb_poussees += 1
                self.prochaine_poussee = self.t + G.POUSSEE["duree"] + int(r.integers(*INTERVALLE))
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

        self.physique()
        self.t += 1
        self.pas_total += 1

        if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(self.d.qvel))) \
                or np.abs(self.d.qvel).max() > 200:
            mujoco.mj_resetData(self.m, self.d)
            mujoco.mj_forward(self.m, self.d)
            return np.nan_to_num(self._obs()), -K_CHUTE, True, False, {"termes": {"instable": -K_CHUTE}}

        tombe = self.tombe()
        reward, termes = self._reward(a, tombe)
        self.last_action = a.copy()
        terminated = bool(tombe)
        truncated = self.t >= EP_LEN
        if terminated or truncated:
            self.maj_curriculum(tombe)
        info = {"termes": termes, "intensite_dr": self.intensite, "niveau_poussee": self.niveau_poussee}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    def physique(self):
        """Les G.DECIM pas physiques de 2 ms d'un pas de commande (remplacé en v7c pour la latence fine)."""
        self.f_choc = 0.0
        for _ in range(G.DECIM):
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())

    def maj_curriculum(self, tombe):
        if self.fixe is not None:
            return
        self.niveau_poussee = (max(0.0, self.niveau_poussee - 0.05) if tombe
                               else min(1.0, self.niveau_poussee + 0.05))

    # ------------------------------------------------------------------ reward
    def _reward(self, action, tombe):
        v = self.d.qvel[0:2]
        dq = self.dq()
        ecart = (self.d.qpos[self.qadr] - self.q_repos)[self.i_jambes]
        F = self.d.actuator_force
        termes = {
            "vivant": K_VIVANT,
            "capture": self.k_capture * float(np.exp(-(self.distance_capture() / SIGMA_CAPTURE) ** 2)),
            "repos": K_REPOS_V3 * float(np.exp(-float(np.sum(ecart ** 2)) / SIGMA2_REPOS)),
            "immobile": K_IMMOBILE * float(np.exp(-float(v @ v) / SIGMA2_VIT)),
            "rotation": -K_LACET * min(float(self.d.qvel[5] ** 2), 4.0),
            "smooth": -G.K_SMOOTH * 0.5 * float(np.sum((action - self.last_action) ** 2)),
            "torque": -0.002 * float(np.sum(F ** 2)),
            "energie": -K_ENERGIE * float(np.sum(np.abs(F * dq))),
            "chute": -K_CHUTE * float(tombe),
        }
        hors_chute = sum(val for k, val in termes.items() if k != "chute")
        return max(0.0, hors_chute) + termes["chute"], termes


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
    e = MarcheEnv(dr=False, poussees_auto=False)
    e.reset(seed=0)
    for t in range(100):
        _, rr, term, _, info = e.step(np.zeros(10))
    print(f"action nulle, debout : {rr:+.2f}/pas  " + "  ".join(f"{k} {v:+.3f}" for k, v in info["termes"].items()))
