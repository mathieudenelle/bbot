"""
eval_equilibre.py — batterie de poussées pour les politiques d'équilibre (equilibre_env_v3/v4).

Robot à l'arrêt ; 1 s pour se poser ; poussée de 0,1 s sur le torse ; réussi si pas de chute ET de nouveau immobile
(< 5 cm/s) 3 s après. Affiche la réussite par force et par direction, et les pas faits (pied levé > 2 cm).

Usage (depuis sim/) :
  python eval_equilibre.py --run runs/equilibre_v5          # dernier checkpoint du dossier
  python eval_equilibre.py --zip runs/equilibre_v3/ppo_30000000_steps.zip --dr
"""
import argparse
import glob
import importlib
import os
import pickle
import re

import numpy as np
from stable_baselines3 import PPO

FORCES = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
DIRECTIONS = 8

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--zip", default=None)
    ap.add_argument("--dr", action="store_true", help="robot randomisé (masse, servos, latence, IMU)")
    ap.add_argument("--essais", type=int, default=2, help="départs par direction et par force")
    args = ap.parse_args()
    z = args.zip
    if z is None:
        zips = glob.glob(os.path.join(args.run, "ppo_*_steps.zip"))
        z = max(zips, key=lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1)))
    dossier = os.path.dirname(z)
    try:
        nom_env = open(os.path.join(dossier, "env.txt"), encoding="utf-8").read().strip()
    except OSError:
        nom_env = "equilibre_env_v4"
    M = importlib.import_module(nom_env)
    m = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    vn = pickle.load(open(z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"), "rb"))
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
    pol = lambda o: m.predict(np.clip((o - mu) / sd, -10, 10).astype(np.float32), deterministic=True)[0]
    print(f"{z}  ({nom_env}, {'randomisé' if args.dr else 'nominal'})")
    print("force  réussite  par direction (0° = devant, sens trigo)          chutes  avec pas")
    for F in FORCES:
        par_dir, chutes, pas = [], 0, 0
        for k in range(DIRECTIONS):
            ok = 0
            for s in range(args.essais):
                e = M.MarcheEnv(dr=args.dr, pas_total=10 ** 9, poussees_auto=False)
                obs, _ = e.reset(seed=500 + 37 * k + s)
                for t in range(50):
                    obs, _, term, _, _ = e.step(pol(obs))
                R = e.d.xmat[e.torse].reshape(3, 3)
                ang = 2 * np.pi * k / DIRECTIONS
                f = R @ np.array([F * np.cos(ang), F * np.sin(ang), 0.0])
                f[2] = 0.0
                tombe, v, h = bool(term), [], 0.0
                for t in range(155):
                    if tombe:
                        break
                    e.d.xfrc_applied[e.torse, :3] = f if t < 5 else 0.0
                    obs, _, term, _, _ = e.step(pol(obs))
                    tombe = bool(term)
                    v.append(float(np.linalg.norm(e.d.qvel[:2])))
                    h = max(h, float(e.hauteur_pieds().max()))
                chutes += tombe
                pas += h > 0.02
                ok += (not tombe) and float(np.mean(v[-25:])) < 0.05
            par_dir.append(ok / args.essais)
        n = DIRECTIONS * args.essais
        print(f"{F:4.1f} N   {100 * np.mean(par_dir):4.0f} %    " + " ".join(f"{100 * p:4.0f}" for p in par_dir)
              + f"     {chutes:3d}/{n}   {pas:3d}/{n}", flush=True)
