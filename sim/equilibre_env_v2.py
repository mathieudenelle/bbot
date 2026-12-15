"""
equilibre_env_v2.py — EXPÉRIENCE v2 : rester IMMOBILE et ne pas tomber quand on le pousse.

v1 (récompense = seulement ne pas tomber) : le robot a appris à reculer en permanence (0,15 m/s, un pied en
l'air 92 % du temps, 1,6 m en 10 s sans aucune poussée). Rien ne lui demandait de rester sur place.

Même environnement que equilibre_env.py (commande nulle, poussées toutes les 1 à 3 s de 3 -> 10 N avec
curriculum, randomisation, pas de rattrapage), mais la récompense demande d'être immobile :
  vivant    +1 par pas debout
  pieds     +0,5 quand les deux pieds sont au sol (un pas reste permis, mais ne doit pas durer)
  immobile  -20 x vitesse horizontale² du torse (bornée) : 0,15 m/s en continu coûte 0,45/pas ; un pas de
            rattrapage après une poussée (~0,3 m/s pendant 0,3 s) coûte ~27 au total, bien moins qu'une chute
            (-10 et la perte de tous les +1,5/pas suivants)
  rotation  -0,5 x vitesse de lacet²
  calme     -0,02 x vitesses articulaires² (bornée)
  posture   -0,1 x écart à la posture de repos² (bornée) : reste accroupi
  smooth, torque, energie : comme v14 (douceur et effort, pour les vrais servos)
  chute     -10
Debout immobile : +1,5/pas. La politique v1 (recule et tourne sans fin) : -4,1/pas -> ramené à 0. Tomber :
-10 puis plus rien. La somme hors chute est bornée à 0 par le bas : rester debout bat toujours la chute.

Usage (depuis sim/) :
  python equilibre_env_v2.py      # tests rapides
"""
import numpy as np

import getup_env as G
import equilibre_env as E1
from equilibre_env import *             # noqa: F401,F403  (constantes pour piloter/eval)

K_PIEDS = 0.5
K_VIT = 20.0
VIT2_MAX = 0.25         # (m/s)²
K_LACET = 0.5
K_CALME_EQ = 0.02
K_POSTURE_EQ = 0.1


class MarcheEnv(E1.MarcheEnv):
    def __init__(self, render_mode=None, dr=None, niveau=1.0, pas_total=0, n_envs=8,
                 niveau_poussee=E1.NIV_INIT_EQ, poussees_auto=True, regul=True):
        super().__init__(render_mode=render_mode, dr=dr, niveau=niveau, pas_total=pas_total, n_envs=n_envs,
                         niveau_poussee=niveau_poussee, poussees_auto=poussees_auto, regul=regul)

    def _reward(self, action, tombe):
        v = self.d.qvel[0:2]                                   # vitesse horizontale du torse (repère monde)
        dq = self.dq()
        ecart = (self.d.qpos[self.qadr] - self.q_repos)[self.i_jambes]
        F = self.d.actuator_force
        termes = {
            "vivant": K_VIVANT,
            "pieds": K_PIEDS * float(self.contacts_pieds().all()),
            "immobile": -K_VIT * min(float(v @ v), VIT2_MAX),
            "rotation": -K_LACET * min(float(self.d.qvel[5] ** 2), 4.0),
            "calme": -K_CALME_EQ * min(float(np.sum(dq ** 2)), 100.0),
            "posture": -K_POSTURE_EQ * min(float(np.sum(ecart ** 2)), 5.0),
            "chute": -K_CHUTE * float(tombe),
        }
        if self.regul:
            termes["smooth"] = -G.K_SMOOTH * 0.5 * float(np.sum((action - self.last_action) ** 2))
            termes["torque"] = -0.002 * float(np.sum(F ** 2))
            termes["energie"] = -K_ENERGIE * float(np.sum(np.abs(F * dq)))
        # Rester debout ne doit JAMAIS rapporter moins que tomber : sinon, quand il gigote beaucoup (pénalités
        # > +1,5), se laisser tomber pour arrêter les pénalités deviendrait rentable. Somme hors chute >= 0.
        hors_chute = sum(v for k, v in termes.items() if k != "chute")
        return max(0.0, hors_chute) + termes["chute"], termes


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
    e = MarcheEnv(dr=False, poussees_auto=False)
    e.reset(seed=0)
    tot = 0.0
    for t in range(500):
        _, r, term, _, info = e.step(np.zeros(10))
        tot += r
    print(f"action nulle, sans poussée : {tot / 500:+.2f}/pas  " +
          "  ".join(f"{k} {v:+.3f}" for k, v in info["termes"].items()))
