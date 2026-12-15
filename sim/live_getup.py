"""
live_getup.py — regarder la politique de relevage PENDANT l'entraînement.
Recharge automatiquement le dernier checkpoint de runs/getup entre deux épisodes.
 
Usage (depuis sim/) :
  python live_getup.py                    # départs aléatoires (comme à l'entraînement)
  python live_getup.py --depart ventre    # ou dos / aleatoire
  python live_getup.py --vitesse 0.5      # ralenti x2
"""
import argparse
import glob
import os
import pickle
import re
import time
 
import numpy as np
from stable_baselines3 import PPO
 
import getup_env
from getup_env import GetupEnv

import torch
IDX_CHEV = None
 
 
def dernier_checkpoint(run):
    """(chemin politique, chemin stats VecNormalize, nb de pas) du checkpoint le plus récent."""
    zips = glob.glob(os.path.join(run, "ppo_*_steps.zip"))
    if zips:
        pas = lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1))
        z = max(zips, key=pas)
        n = pas(z)
        return z, os.path.join(run, f"ppo_vecnormalize_{n}_steps.pkl"), n
    final = os.path.join(run, "final.zip")
    if os.path.exists(final):
        return final, os.path.join(run, "vecnormalize.pkl"), -1
    return None, None, None
 
 
def charger(zip_path, pkl_path):
    model = PPO.load(zip_path, device="cpu")
    with open(pkl_path, "rb") as f:
        vn = pickle.load(f)                       # VecNormalize sauvegardé (sans son venv)
    mean, var = vn.obs_rms.mean, vn.obs_rms.var
    eps, clip = vn.epsilon, vn.clip_obs
    normaliser = lambda o: np.clip((o - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
    return model, normaliser
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/getup")
    ap.add_argument("--depart", choices=["ventre", "dos", "aleatoire", "replie", "genoux", "transition", "accroupi", "demi_chevalier", "debout"], default=None)
    ap.add_argument("--vitesse", type=float, default=1.0)
    args = ap.parse_args()
 
    getup_env.VITESSE = args.vitesse              # utilisé par render() pour le temps réel
    env = GetupEnv(render_mode="human")
    options = {"depart": args.depart} if args.depart else None
 
    charge, model, normaliser, ep = None, None, None, 0
    while True:
        z, pkl, n = dernier_checkpoint(args.run)
        if z is None:
            print("Aucun checkpoint encore dans", args.run, "— nouvel essai dans 30 s")
            time.sleep(30)
            continue
        if z != charge:
            model, normaliser = charger(z, pkl)
            charge = z
            print(f"\n=== politique chargée : {os.path.basename(z)} ({n:,} pas) ===")
 
        obs, info = env.reset(options=options)
        pas_debout, fini = 0, False
        moyennes, qs = [], []
        idx = [env.noms.index("cheville_G"), env.noms.index("cheville_D")]
        while not fini:
            o = normaliser(obs)
            with torch.no_grad():
                mu = model.policy.get_distribution(torch.as_tensor(o[None])).distribution.mean[0].numpy()
            moyennes.append(mu[idx]); qs.append(np.degrees(env.q()[idx]))
            action, _ = model.predict(o, deterministic=True)
            obs, r, term, trunc, inf = env.step(action)
            pas_debout += inf["termes"]["debout"] > 0
            fini = term or trunc
            if env.viewer is not None and not env.viewer.is_running():
                raise SystemExit
        moyennes, qs = np.array(moyennes), np.array(qs)
        print("  cheville G/D  moyenne brute min/max :", moyennes.min(0).round(2), moyennes.max(0).round(2),
              "  angle min/max (°) :", qs.min(0).round(0), qs.max(0).round(0))