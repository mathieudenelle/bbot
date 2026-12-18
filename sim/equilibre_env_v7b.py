"""
equilibre_env_v7b.py — v7, mais les impulsions visent surtout l'AVANT et l'ARRIÈRE (reprise d'un modèle v7).

Bilan v7 à 50-52 M (robot réaliste) : côtés et diagonales tenus jusqu'à 7-8 N avec un pas, arrière ~6 N, mais
AVANT seulement ~4 N alors que les démonstrations CMA tiennent ~7 N. Avec des directions uniformes sur 360°, à
peine 1/6 des impulsions sont dans l'axe avant/arrière, et l'exploration est presque éteinte (std 0,09).

Changements :
  - DIRECTION des impulsions dans le repère du ROBOT (et non du monde) : P_SAGITTAL = 60 % dans l'axe
    avant/arrière (0° ou 180°, ±30°, moitié-moitié : symétrique), le reste uniforme sur 360° (ne pas oublier
    les côtés). Force inchangée : 1 à 8 N, 0,1 s, toutes les 2 à 5 s.
  - Pas d'aide (« petites roues ») et randomisation complète dès le départ : c'est une reprise.
Tout le reste (observations 160, critique privilégié, forces continues, récompense) est identique à v7 :
un modèle v7 se reprend tel quel.

Usage (depuis sim/) :
  python train_equilibre.py --envs 16 --env v7b --resume runs/equilibre_v7/ppo_52000000_steps.zip --steps 30000000 --lr 1e-4 --std 0.15 --out runs/equilibre_v7b
  python equilibre_env_v7b.py      # tests rapides
"""
import numpy as np

import getup_env as G
import equilibre_env_v3 as V3
import equilibre_env_v7 as V7
from equilibre_env_v7 import *          # noqa: F401,F403  (constantes pour piloter/eval)

P_SAGITTAL = 0.6
CONE_SAGITTAL = np.radians(30.0)


class MarcheEnv(V7.MarcheEnv):
    def angle_impulsion(self, r):
        """Direction (monde) d'une impulsion : 60 % dans l'axe avant/arrière du robot, sinon au hasard."""
        R = self.d.xmat[self.torse].reshape(3, 3)
        cap = np.arctan2(R[1, 0], R[0, 0])
        if r.random() < P_SAGITTAL:
            return cap + (0.0 if r.random() < 0.5 else np.pi) + r.uniform(-CONE_SAGITTAL, CONE_SAGITTAL)
        return r.uniform(0, 2 * np.pi)

    def step(self, action):
        # on déclenche l'impulsion ICI (avant equilibre_env_v3.step, qui ne tire alors plus la sienne)
        if self.poussees_auto and self.poussee_pas == 0 and self.t >= self.prochaine_poussee:
            r = self.np_random
            f, ang = self.tirer_force(r), self.angle_impulsion(r)
            self.poussee = np.array([f * np.cos(ang), f * np.sin(ang), 0.0])
            self.poussee_pas = G.POUSSEE["duree"]
            self.nb_poussees += 1
            self.prochaine_poussee = self.t + G.POUSSEE["duree"] + int(r.integers(*V3.INTERVALLE))
        return super().step(action)


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape)
    # répartition des directions (repère du robot) et calendrier en reprise
    e = MarcheEnv(n_envs=16, pas_debut_aide=0, pas_total=52_000_000 // 16)
    e.reset(seed=0)
    print(f"reprise à 52 M : aide {e.facteur_aide():.2f}, randomisation {e.intensite:.2f}")
    angs = []
    for s in range(30):
        e.reset(seed=s)
        n0 = 0
        for t in range(1000):
            e.step(np.zeros(10))
            if e.nb_poussees > n0 and e.poussee_pas == G.POUSSEE["duree"] - 1:
                R = e.d.xmat[e.torse].reshape(3, 3)
                fb = R.T @ e.poussee
                angs.append(np.degrees(np.arctan2(fb[1], fb[0])) % 360)
                n0 = e.nb_poussees
            if e.t >= 1000 or e.tombe():
                break
    a = np.array(angs)
    sag = np.mean((np.minimum(a, 360 - a) <= 30) | (np.abs(a - 180) <= 30))
    print(f"{len(a)} impulsions : {100 * sag:.0f} % à ±30° de l'axe avant/arrière (attendu ~{100 * (0.6 + 0.4 / 3):.0f} %)")
