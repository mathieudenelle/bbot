"""
marche_env_v16.py — marche v15 avec l'ACTIONNEUR STS3215 12 V MESURÉ au banc (servo_sts3215.py, modèle BAM).

Seul changement par rapport à v15 (mêmes observations, mêmes actions, même récompense -> reprise depuis v15) :
  - actionneur : kp 73 N·m/rad (avant 25), couple max ±6,4 N·m (2,2), amortissement f.c.é.m. 1,26 (0,62),
    armature 0,028 (0,01), frottement 0,2 (0,05) ;
  - consigne limitée en vitesse par le firmware (4,94 rad/s), appliquée à chaque pas physique de 2 ms ;
  - latence au pas physique : 4 ms (firmware) au nominal ; avec la randomisation 4-14 ms + gigue (comme
    equilibre v8), à la place de l'ancien retard de 0/20/40 ms ;
  - randomisation physique du servo : tension 10,5-12,6 V, résistance x1-1,25 (chaud), kp ±8 %,
    armature ±15 %, frottement x0,6-1,5, vitesse max x0,9-1,05.

Usage (depuis sim/) :
  python marche_env_v16.py        # tests rapides
  python train_marche_v15.py --env v16 --envs 16 --resume runs/marche_v15/ppo_90000000_steps.zip --steps 30000000 --lr 1e-4 --out runs/marche_v16
"""
import numpy as np
import mujoco

import getup_env as G
import marche_env_v15 as V15
from marche_env_v15 import *            # noqa: F401,F403  (constantes pour piloter/eval)
import servo_sts3215 as S


class MarcheEnv(S.ServoReel, V15.MarcheEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.installer_servo()

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.retard = 0                              # l'ancien retard par pas entiers est remplacé
        self.file_consignes = []
        self.tirer_delai(self.dr and self.np_random.random() < self.intensite)
        return obs, info

    def physique(self):
        self.physique_servo(G.DECIM, mujoco.mj_step)


if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
    print(f"kp {S.kp_mujoco():.1f} N·m/rad, couple max {S.tau_max():.2f} N·m, f.c.é.m. {S.fcem():.3f}")
    e = MarcheEnv(dr=True, pas_total=10 ** 9, niveau=1.0)
    kps, ks = [], []
    for s in range(50):
        e.reset(seed=s)
        kps.append(e.m.actuator_gainprm[:, 0].mean())
        ks.append(e.k_delai)
    print(f"DR : kp {min(kps):.0f}-{max(kps):.0f}, délai {2 * min(ks)}-{2 * max(ks)} ms, intensité {e.intensite}")
    e.reset(seed=0)
    t, n = time.perf_counter(), 0
    rng = np.random.default_rng(0)
    while n < 2000:
        _, _, term, trunc, _ = e.step(rng.uniform(-0.3, 0.3, e.action_space.shape))
        n += 1
        if term or trunc:
            e.reset()
    print(f"{n / (time.perf_counter() - t):.0f} pas/s (1 env)")
