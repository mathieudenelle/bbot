"""
equilibre_env_v4.py — EXPÉRIENCE v4 : même but que v3 (immobile en posture de repos, ne pas tomber quand on le
pousse, environnement minimal depuis zéro), avec deux défauts de v3 corrigés.

Bilan de v3 (30 M pas) : immobile parfait sans poussée, encaisse ~3,5-4 N de face par les chevilles, mais n'a
JAMAIS fait de pas (5 N de face -> chute en 0,4 s, pied levé 25 mm, déplacé 17 mm). Deux causes :
  1. LE CURRICULUM NE MONTRAIT JAMAIS DE POUSSÉE QUI DEMANDE UN PAS : il baisse à chaque chute et s'est stabilisé
     au niveau ~0,1, soit des poussées de 1,9 à 3,8 N à l'entraînement, toutes encaissables sans pas.
  2. LE GUIDE PUNISSAIT LE FAIT DE LEVER UN PIED : la zone d'appui ne comptait que les pieds au sol ; lever un
     pied la réduisait à l'autre pied (-0,13/pas debout, bien plus après une poussée).

Corrections :
  1. POUSSÉES DURES : 30 % des poussées tirées entre 4 et 8 N quel que soit le niveau (le reste suit le
     curriculum comme en v3). Le robot rencontre donc régulièrement des situations où seul un pas le sauve.
  2. GUIDE : zone d'appui = segment entre les DEUX pieds, au sol ou en l'air. Lever un pied ne coûte plus rien ;
     amener le pied en l'air vers le point de capture fait remonter la récompense.
  3. BONUS DE RAPPROCHEMENT : + K_RAPPROCHE x (d_avant - d_après) à chaque pas (d en m), soit +1 pour 2 cm
     gagnés. Contrairement à exp(-(d/5 cm)²), qui vaut ~0 dès que le point de capture est à 10 cm, il récompense
     tout pas qui va dans le bon sens, même s'il ne suffit pas encore. Façonnage « par potentiel » : il ne change
     pas la meilleure stratégie, il aide seulement à la trouver.

Usage (depuis sim/) :
  python equilibre_env_v4.py      # tests rapides
"""
import numpy as np

import equilibre_env_v3 as V3
from equilibre_env_v3 import *          # noqa: F401,F403  (constantes pour piloter/eval)

P_DURE = 0.3
F_DURE = (4.0, 8.0)
K_RAPPROCHE = 50.0
D_MAX = 0.2             # m : au-delà, la chute est faite, plus de bonus à gagner


class MarcheEnv(V3.MarcheEnv):
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.d_prec = self.distance_capture()
        return obs, info

    def tirer_force(self, r):
        if r.random() < P_DURE:
            return r.uniform(*F_DURE)
        return super().tirer_force(r)

    def distance_capture(self):
        cp = self.point_capture()
        a, b = (self.d.geom_xpos[g][:2] for g in self.geoms_pieds)
        return max(0.0, V3.distance_segment(cp, a, b) - V3.RAYON_APPUI)

    def _reward(self, action, tombe):
        total, termes = super()._reward(action, tombe)
        d = self.distance_capture()
        bonus = 0.0 if tombe else K_RAPPROCHE * (min(self.d_prec, D_MAX) - min(d, D_MAX)) * (self.k_capture > 0)
        self.d_prec = d
        termes["rapproche"] = bonus
        hors_chute = sum(v for k, v in termes.items() if k != "chute")
        return max(0.0, hors_chute) + termes["chute"], termes


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
    e = MarcheEnv(dr=False, poussees_auto=False)
    e.reset(seed=0)
    for t in range(60):
        e.step(np.zeros(10))
    d0 = e.distance_capture()
    e.contacts_pieds = lambda: np.array([True, False])
    print(f"debout : {1000 * d0:.0f} mm ; pied droit levé : {1000 * e.distance_capture():.0f} mm (v3 : 18 mm)")
    r = np.random.default_rng(0)
    f = [MarcheEnv.tirer_force(e, r) for _ in range(10000)]
    print(f"forces au niveau 0 : {np.mean(np.array(f) >= 4.0) * 100:.0f} % >= 4 N, max {max(f):.1f} N")
