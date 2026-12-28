"""
exporter_marche.py — (sur le PC, depuis sim/) convertit une politique de marche v17 en pi/marche.npz, avec une marche de référence.

  python ../pi/exporter_marche.py --zip runs_serveur/sim/runs/postures/best_model.zip
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import marche_env_v17 as V
from stable_baselines3 import PPO
from train_marche_v17 import SANS_LR, agent, vecnorm

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--sortie", default="../pi/marche.npz")
args = ap.parse_args()
p = {k: v.numpy() for k, v in PPO.load(args.zip, device="cpu", custom_objects=SANS_LR).policy.state_dict().items()}
with open(vecnorm(args.zip), "rb") as f:
    vn = pickle.load(f)
n = V.N_ACTEUR
noms = sorted((k for k in p if "policy_net" in k and k.endswith("weight")), key=lambda k: int(k.split(".")[-2])) + ["action_net.weight"]
couches = {}
for i, k in enumerate(noms):
    couches[f"W{i}"], couches[f"b{i}"] = p[k], p[k.replace("weight", "bias")]

agir, env, cmd = agent(args.zip), V.MarcheEnv(dr=False), (0.12, 0.0, 0.2)
o, _ = env.reset(seed=3, options=dict(terrain=("rugueux", 0.5), cmd=cmd))
q0, C, Q = env.target.copy(), [], []
for _ in range(200):
    C.append(np.concatenate([env.gravite_projetee(), env.gyro(), env.q(), env.dq()]))
    o, _, fin, _, _ = env.step(agir(o))
    Q.append(env.target.copy())
    assert not fin
np.savez(args.sortie, n_couches=len(noms), **couches, mu=vn.obs_rms.mean[:n], sd=np.sqrt(vn.obs_rms.var[:n] + vn.epsilon),
         clip=vn.clip_obs, lo=env.lo, hi=env.hi, q_repos=env.q_repos, echelle=env.echelle, alpha=V.G.ALPHA, max_delta=V.G.MAX_DELTA,
         noms=np.array(env.noms), test_q0=q0, test_cmd=np.array(cmd), test_capteurs=np.array(C), test_consigne=np.array(Q))
print("écrit :", args.sortie, f"({os.path.getsize(args.sortie) / 1024:.0f} Ko)")
