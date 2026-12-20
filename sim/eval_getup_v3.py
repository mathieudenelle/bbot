"""
eval_getup_v3.py — test long du relevage v3, sans fenêtre (serveur ou PC).

  python eval_getup_v3.py --zip runs/getup_v3/best_model.zip
  python eval_getup_v3.py --run runs/getup_v3 --tous 10          # chaque checkpoint >= 10 M de pas (choix du final)

Pour chaque type de départ : --graines essais sur le robot nominal puis sur des robots randomisés.
Imprime réussite, temps de relevage et choc max moyen.
"""
import argparse
import glob
import os
import pickle
import re

import numpy as np
from stable_baselines3 import PPO

import getup_env_v3 as E


def dernier(run):
    zips = glob.glob(os.path.join(run, "ppo_*_steps.zip"))
    if not zips:
        return os.path.join(run, "best_model.zip")
    return max(zips, key=lambda z: int(re.search(r"ppo_(\d+)_steps", z).group(1)))


def vecnorm(z):
    base = os.path.dirname(z)
    if z.endswith("best_model.zip"):
        return os.path.join(base, "best_vecnormalize.pkl")
    if z.endswith("final.zip"):
        return os.path.join(base, "vecnormalize.pkl")
    return z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")


DEPARTS = ["dos", "ventre", "aleatoire", "chute", "debout"]


def tester(z, graines):
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, clip = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs
    res = {}
    for reel in (False, True):
        env = E.RelevageEnvV3(dr=reel, **E.config_depuis_obs(mu.shape[0]))
        for i, dep in enumerate(DEPARTS):
            ok, temps, chocs = 0, [], []
            for k in range(graines):
                obs, _ = env.reset(seed=90_000 + 1000 * i + k, options={"depart": dep})
                for _ in range(E.EP_LEN):
                    o = np.clip((obs - mu) / sd, -clip, clip).astype(np.float32)
                    obs, _, _, _, info = env.step(model.predict(o, deterministic=True)[0])
                ok += env.releve
                chocs.append(info["choc_max"])
                if env.releve:
                    temps.append(info["t_releve"])
            res[(reel, dep)] = (ok / graines, np.mean(temps) if temps else float("nan"), np.mean(chocs))
    return res


def afficher(z, res):
    print(f"\n{z}")
    print(f"  {'départ':10s} {'nominal':>24s}   {'randomisé':>24s}")
    for dep in DEPARTS:
        a, b = res[(False, dep)], res[(True, dep)]
        print(f"  {dep:10s} {a[0]:5.0%} en {a[1]:4.2f} s, choc {a[2]:3.0f} N   "
              f"{b[0]:5.0%} en {b[1]:4.2f} s, choc {b[2]:3.0f} N")
    for reel in (False, True):
        tot = np.mean([res[(reel, d)][0] for d in DEPARTS[:-1]])
        print(f"  {'randomisé' if reel else 'nominal':10s} réussite moyenne (hors « debout ») : {tot:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    ap.add_argument("--run", default="runs/getup_v3")
    ap.add_argument("--tous", type=float, default=None, help="tester chaque checkpoint à partir de N millions de pas")
    ap.add_argument("--graines", type=int, default=10)
    args = ap.parse_args()
    if args.tous is not None:
        zips = sorted(glob.glob(os.path.join(args.run, "ppo_*_steps.zip")),
                      key=lambda z: int(re.search(r"ppo_(\d+)_steps", z).group(1)))
        zips = [z for z in zips if int(re.search(r"ppo_(\d+)_steps", z).group(1)) >= args.tous * 1e6]
    else:
        zips = [args.zip or os.path.join(args.run, "best_model.zip")]
    for z in zips:
        afficher(z, tester(z, args.graines))
