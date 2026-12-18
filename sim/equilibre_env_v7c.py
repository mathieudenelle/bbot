"""
equilibre_env_v7c.py — v7b avec une LATENCE RÉALISTE, au pas physique (2 ms) au lieu de pas entiers de 20 ms.

Pourquoi (ablation_dr.py du 16/12 sur v7b 76 M) : la latence était le facteur qui cassait le pas avant/arrière.
Elle était modélisée par 0, 1 ou 2 pas ENTIERS de commande (0 / 20 / 40 ms, moyenne 20 ms), trop pessimiste.

Estimation de la vraie chaîne (Pi Zero 2W, FE-URT-2, 12 STS3215 à 1 Mbit/s, boucle lire -> décider -> écrire
à 50 Hz, comme le runtime Microduck) :
  - lecture groupée position + vitesse (12 servos) : ~0,2 ms de requête + 12 x ~0,1 ms de réponses = ~1,4 ms
    de bus (avec un « return delay » à 0 ; au défaut de 500 µs par servo ce serait +6 ms)
  - écriture groupée des consignes : 44 octets = ~0,45 ms
  - USB série (trames USB de 1 ms, aller + retour) : ~1 à 3 ms ; Python + SDK sur un Cortex-A53 : ~1-2 ms
  - IMU I2C (~1 ms), politique en numpy (< 0,5 ms)
  => entre la lecture des capteurs et l'application de la consigne : ~4 à 10 ms typique, avec des pics
     (Linux non temps réel, ramasse-miettes Python) jusqu'à ~15-20 ms.
  À mesurer demain : python banc_servo.py latence --port COM7 (sur PC ; à refaire sur le Pi).

Modèle v7c : à chaque pas de 20 ms, la nouvelle consigne n'est appliquée qu'après k pas physiques de 2 ms
(l'ancienne reste active avant) :
  - k de base tiré par épisode : 0 à 14 ms (uniforme) ;
  - gigue : à chaque pas, 10 % de chances d'ajouter 0 à 6 ms (plafond 20 ms) ;
  - l'ancien retard par pas entiers est désactivé.
Robot nominal (sans randomisation) : k = 0. Tout le reste = v7b (impulsions surtout avant/arrière, etc.).
Un modèle v7/v7b se reprend tel quel (même observation).

Usage (depuis sim/) :
  python train_equilibre.py --envs 16 --env v7c --resume runs/equilibre_v7b/best_model.zip --steps 30000000 --lr 2e-4 --out runs/equilibre_v7c
"""
import numpy as np
import mujoco

import getup_env as G
import equilibre_env_v7b as V7B
from equilibre_env_v7b import *          # noqa: F401,F403  (constantes pour piloter/eval)

DELAI_BASE_MAX = 7          # pas physiques de 2 ms : 0 à 14 ms par épisode
P_GIGUE = 0.10              # probabilité d'un retard supplémentaire à un pas
GIGUE_MAX = 3               # 0 à 6 ms en plus
DELAI_MAX = G.DECIM         # plafond : un pas complet (20 ms)


class MarcheEnv(V7B.MarcheEnv):
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.retard, self.file_consignes = 0, []          # l'ancien modèle (pas entiers) est remplacé
        r = self.np_random
        self.k_delai = int(r.integers(0, DELAI_BASE_MAX + 1)) if self.dr else 0
        self.p_gigue = P_GIGUE if self.dr else 0.0
        self.ctrl_prec = self.d.ctrl.copy()
        return obs, info

    def physique(self):
        nouvelle = self.d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, GIGUE_MAX + 1))
        k = min(k, DELAI_MAX)
        self.f_choc = 0.0
        for j in range(G.DECIM):
            self.d.ctrl[:] = self.ctrl_prec if j < k else nouvelle
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())
        self.d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape)
    e = MarcheEnv(dr=True, pas_total=10 ** 9, poussees_auto=False)
    ks = []
    for s in range(200):
        e.reset(seed=s)
        ks.append(e.k_delai)
    print(f"retard de base : {2 * np.mean(ks):.1f} ms en moyenne, de {2 * min(ks)} à {2 * max(ks)} ms ; "
          f"ancien retard (pas entiers) : {e.retard}")
    # la consigne arrive bien k pas physiques plus tard
    e.reset(seed=1)
    e.k_delai, e.p_gigue = 5, 0.0
    vu = []
    e.ctrl_prec = e.d.ctrl.copy()
    e.d.ctrl[:] += 0.1
    nouvelle = e.d.ctrl.copy()
    orig = mujoco.mj_step
    mujoco.mj_step = lambda m, d: (vu.append(float(d.ctrl[0])), orig(m, d))
    e.physique()
    mujoco.mj_step = orig
    print("consigne vue à chaque pas de 2 ms :", np.round(np.array(vu) - vu[0], 2).tolist(), "(5 anciennes puis nouvelles)")
