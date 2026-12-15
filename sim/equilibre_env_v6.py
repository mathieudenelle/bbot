"""
equilibre_env_v6.py — v5 (« petites roues ») mais en apprenant d'abord SANS randomisation, puis en la rajoutant.

Pourquoi : en v5, l'aide (correction d'une démonstration de pas) ne sauvait le robot que dans 5 à 17 % des
poussées avant/arrière sous randomisation complète (servos, latence, masse, IMU), contre 33 à 50 % sur le robot
nominal. Trop rare pour que PPO apprenne le geste. Ici le pas est d'abord appris sur le robot nominal, là où
l'aide réussit souvent, puis on rend le robot de plus en plus variable.

Calendrier (pas totaux depuis le début de CET entraînement) :
   0 ->  4 M   aide 1,           robot nominal
   4 -> 16 M   aide 1 -> 0,      robot nominal
  16 -> 28 M   aide 0,           randomisation 0 -> 1
  28 M -> fin  aide 0,           randomisation complète
Le test de train_equilibre.py mesure toujours le robot seul, nominal puis randomisé ; le « meilleur modèle »
n'est retenu qu'à randomisation complète (après 28 M).

Usage (depuis sim/) :
  python equilibre_env_v6.py      # tests rapides
"""
import numpy as np

import equilibre_env_v5 as V5
from equilibre_env_v5 import *          # noqa: F401,F403  (constantes pour piloter/eval)

AIDE_PLEINE_V6 = 4_000_000
AIDE_BAISSE_V6 = 12_000_000
DR_DEBUT_V6 = 16_000_000
DR_DUREE_V6 = 12_000_000


class MarcheEnv(V5.MarcheEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n = self.n_envs_
        self.dr_debut = (self.pas_debut_aide + DR_DEBUT_V6) // n          # en pas par environnement
        self.dr_plein = (self.pas_debut_aide + DR_DEBUT_V6 + DR_DUREE_V6) // n

    def facteur_aide(self):
        if self.aide_fixe is not None:
            return float(self.aide_fixe)
        fait = self.pas_total * self.n_envs_ - self.pas_debut_aide
        return float(np.clip(1.0 - (fait - AIDE_PLEINE_V6) / AIDE_BAISSE_V6, 0.0, 1.0))


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK")
    n, debut = 16, 30_000_000
    for fait in (0, 4e6, 10e6, 16e6, 22e6, 28e6, 40e6):
        e = MarcheEnv(n_envs=n, pas_debut_aide=debut, pas_total=int((debut + fait) // n))
        e.reset(seed=0)
        print(f"+{fait / 1e6:4.0f} M : aide {e.facteur_aide():.2f}, randomisation {e.intensite:.2f}")
