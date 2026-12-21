"""
exam_getup_v4.py — examen final : rejoue les meilleurs candidats d'un run v4 sur les MÊMES départs, randomisation
élargie, puis départage les 3 premiers sur 1000 NOUVEAUX départs. Écrit rapport.txt et copie le gagnant dans <run>/robot/.

  python exam_getup_v4.py --run runs/getup_v4 --ref runs/getup_v3_ft4/ppo_65000000_steps.zip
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

import getup_env_v4 as V
from eval_getup_v3 import vecnorm


def un(j):
    torch.set_num_threads(1)
    z, dr, dep, g, g0 = j
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    return z, dr, dep, V.mesurer(model, vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs, dr, g, g0,
                                 None, 600, (dep,))


def examen(pool, zips, g_nom, g_dr, g0):
    jobs = [(z, dr, dep, g, g0 + 100_000 * i) for z in zips for dr, g in ((False, g_nom), (True, g_dr))
            for i, dep in enumerate(V.DEPARTS_TEST)]
    acc = {}
    for z, dr, dep, s in pool.imap_unordered(un, jobs):
        acc.setdefault((z, dr), {})[dep] = s
    res = {}
    for z in zips:
        r = []
        for dr in (False, True):
            p = acc[(z, dr)]
            s = {k: float(np.nanmean([p[d][k] for d in p])) if not np.all(np.isnan([p[d][k] for d in p])) else float("nan")
                 for k in p["dos"] if k not in ("par", "n")}
            s["par"], s["n"] = {d: p[d]["tient"] for d in V.DEPARTS_TEST}, sum(p[d]["n"] for d in p)
            r.append(s)
        res[z] = r
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/getup_v4")
    ap.add_argument("--ref", nargs="*", default=[])
    ap.add_argument("--candidats", type=int, default=8)
    ap.add_argument("--graines", type=int, nargs=2, default=(40, 250), help="par départ : 1er tour, finale")
    args = ap.parse_args()
    zips = sorted(glob.glob(os.path.join(args.run, "ppo_*_steps.zip")),
                  key=lambda z: int(re.search(r"ppo_(\d+)_", z).group(1)))[-args.candidats:]
    zips += [z for z in (os.path.join(args.run, "best_model.zip"), *args.ref) if os.path.exists(z)]
    L = []

    def dire(t):
        print(t, flush=True)
        L.append(t)
        with open(os.path.join(args.run, "rapport.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")

    with Pool(os.cpu_count()) as pool:
        for titre, g, g0 in (("1er tour", args.graines[0], 1_000_000), ("finale, départs jamais vus", args.graines[1], 5_000_000)):
            res = examen(pool, zips, max(5, g // 4), g, g0)
            ordre = sorted(zips, key=lambda z: -V.note(*res[z]))
            dire(f"\n=== {titre} ===")
            for z in ordre:
                n, d = res[z]
                dire(f"\n{z}   note {V.note(n, d):.1f}\n  nominal   ({n['n']}) {V.phrase(n)}\n  randomisé ({d['n']}) {V.phrase(d)}")
            refs = [z for z in args.ref if z in zips]
            zips = [z for z in ordre if z not in refs][:3] + refs
    gagnant = next(z for z in ordre if z not in args.ref)
    robot = os.path.join(args.run, "robot")
    os.makedirs(robot, exist_ok=True)
    shutil.copy(gagnant, os.path.join(robot, "best_model.zip"))
    shutil.copy(vecnorm(gagnant), os.path.join(robot, "best_vecnormalize.pkl"))
    dire(f"\nMODÈLE RETENU : {gagnant}  ->  {robot}/best_model.zip")
    if ordre[0] in args.ref:
        dire(f"ATTENTION : la référence {ordre[0]} est mieux notée que tous les modèles de ce run.")
