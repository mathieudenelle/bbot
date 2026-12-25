"""
exam_saut.py — examen final du saut : derniers checkpoints + best_model sur les MÊMES essais, puis les 3 premiers sur de
nouveaux essais. Écrit rapport.txt, copie le gagnant dans <run>/robot/.   python exam_saut.py --run runs/saut_v3
"""
import argparse
import glob
import os
import pickle
import re
import shutil
from multiprocessing import Pool

import numpy as np
import torch
from stable_baselines3 import PPO

from eval_getup_v3 import vecnorm
from saut_env import mesurer, note, phrase

BLOC = 10


def un(j):
    torch.set_num_threads(1)
    z, dr, g0 = j
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, c = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs
    return z, dr, mesurer(lambda o: model.predict(np.clip((o - mu) / sd, -c, c).astype(np.float32), deterministic=True)[0],
                          dr, BLOC, g0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/saut_v3")
    ap.add_argument("--candidats", type=int, default=8)
    ap.add_argument("--blocs", type=int, nargs=2, default=(8, 40), help="blocs de 10 essais (20 sauts) randomisés par tour")
    args = ap.parse_args()
    zips = sorted(glob.glob(os.path.join(args.run, "ppo_*_steps.zip")),
                  key=lambda z: int(re.search(r"ppo_(\d+)_", z).group(1)))[-args.candidats:]
    zips += [z for z in [os.path.join(args.run, "best_model.zip")] if os.path.exists(z)]
    L = []

    def dire(t):
        print(t, flush=True)
        L.append(t)
        with open(os.path.join(args.run, "rapport.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")

    with Pool(os.cpu_count()) as pool:
        for titre, nb, g0 in (("1er tour", args.blocs[0], 1_000_000), ("finale, essais jamais vus", args.blocs[1], 5_000_000)):
            jobs = [(z, dr, g0 + 1000 * b) for z in zips for dr, k in ((False, max(1, nb // 4)), (True, nb)) for b in range(k)]
            acc = {}
            for z, dr, s in pool.imap_unordered(un, jobs):
                acc.setdefault((z, dr), []).append(s)
            res = {k: {c: float(np.mean([s[c] for s in v])) for c in v[0]} for k, v in acc.items()}
            zips = sorted(zips, key=lambda z: -note(res[z, False], res[z, True]))
            dire(f"\n=== {titre} ({20 * nb} sauts randomisés chacun) ===")
            for z in zips:
                n, d = res[z, False], res[z, True]
                dire(f"\n{z}   note {note(n, d):.1f}\n  nominal   {phrase(n)}\n  randomisé {phrase(d)}")
            gagnant, zips = zips[0], zips[:3]
    robot = os.path.join(args.run, "robot")
    os.makedirs(robot, exist_ok=True)
    shutil.copy(gagnant, os.path.join(robot, "best_model.zip"))
    shutil.copy(vecnorm(gagnant), os.path.join(robot, "best_vecnormalize.pkl"))
    dire(f"\nMODÈLE RETENU : {gagnant}  ->  {robot}/best_model.zip")
