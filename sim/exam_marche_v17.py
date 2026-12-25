"""
exam_marche_v17.py — examen final : derniers checkpoints + meilleur, sur des terrains jamais vus, comparés à la v16.
Écrit rapport.txt et copie le gagnant dans <run>/robot/.      python exam_marche_v17.py --run runs/marche_v17
"""
import argparse
import glob
import os
import re
import shutil

from train_marche_v17 import phrase, tester, vecnorm

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/marche_v17")
    ap.add_argument("--ref", default="modeles/marche_v16_106M.zip")
    ap.add_argument("--candidats", type=int, default=5)
    ap.add_argument("--blocs", type=int, nargs=2, default=(2, 6))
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

    dire("par terrain : sans chute / part de la vitesse demandée, à mi-difficulté puis à difficulté max")
    for titre, b, g0 in (("1er tour", args.blocs[0], 1_000_000), ("finale, terrains jamais vus", args.blocs[1], 5_000_000)):
        res = tester(zips + [args.ref], 6, b, g0)
        zips = sorted(zips, key=lambda z: -res[z]["note"])
        dire(f"\n=== {titre} ===")
        for z in zips + [args.ref]:
            dire(f"{z}\n   {phrase(res[z])}")
        gagnant, zips = zips[0], zips[:2]
    robot = os.path.join(args.run, "robot")
    os.makedirs(robot, exist_ok=True)
    shutil.copy(gagnant, os.path.join(robot, "best_model.zip"))
    shutil.copy(vecnorm(gagnant), os.path.join(robot, "best_vecnormalize.pkl"))
    dire(f"\nMODÈLE RETENU : {gagnant}  ->  {robot}/best_model.zip")
