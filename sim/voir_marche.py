"""
voir_marche.py — regarder la marche avec une commande choisie (recharge le dernier checkpoint
entre deux épisodes, ou le meilleur avec --meilleur).

Usage (depuis sim/) :
  python voir_marche.py --vx 0.15                       # avancer
  python voir_marche.py --vx 0.1 --wz 0.4               # virage
  python voir_marche.py --vy 0.04                       # pas chassés
  python voir_marche.py --meilleur --vx -0.06           # meilleur modèle, marche arrière
  python voir_marche.py --dr                            # robots randomisés + poussées
"""
import argparse
import glob
import os
import pickle
import re
import time

import numpy as np
from stable_baselines3 import PPO

import choix_env
MarcheEnv = choix_env.module_depuis_argv().MarcheEnv     # marche_env ou marche_env_v14 selon le run


def choisir(run, meilleur):
    if meilleur and os.path.exists(os.path.join(run, "best_model.zip")):
        return os.path.join(run, "best_model.zip"), os.path.join(run, "best_vecnormalize.pkl")
    zips = glob.glob(os.path.join(run, "ppo_*_steps.zip"))
    if zips:
        z = max(zips, key=lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1)))
        return z, z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
    if os.path.exists(os.path.join(run, "final.zip")):
        return os.path.join(run, "final.zip"), os.path.join(run, "vecnormalize.pkl")
    return None, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/marche_v12")
    ap.add_argument("--vx", type=float, default=0.12)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--meilleur", action="store_true")
    ap.add_argument("--dr", action="store_true")
    args = ap.parse_args()

    env = MarcheEnv(render_mode="human", dr=args.dr)
    charge = None
    while True:
        z, pkl = choisir(args.run, args.meilleur)
        if z is None:
            print("Aucun checkpoint dans", args.run, "— nouvel essai dans 30 s")
            time.sleep(30)
            continue
        if z != charge:
            model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
            with open(pkl, "rb") as f:
                vn = pickle.load(f)
            charge = z
            print("politique :", z)
        obs, _ = env.reset(options={"cmd": (args.vx, args.vy, args.wz)})
        x0 = env.d.qpos[0:2].copy()
        for t in range(500):
            o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
            a, _ = model.predict(o.astype(np.float32), deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if env.viewer is not None and not env.viewer.is_running():
                raise SystemExit
            if term:
                break
        d = env.d.qpos[0:2] - x0
        print(f"  {t + 1} pas ({(t + 1) * 0.02:.1f} s){' CHUTE' if term else ''} — déplacement "
              f"{np.linalg.norm(d):.2f} m, vitesse moyenne {np.linalg.norm(d) / ((t + 1) * 0.02):.3f} m/s")
