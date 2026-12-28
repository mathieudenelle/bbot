"""
exporter.py — (sur le PC, depuis sim/) convertit une politique de relevage SB3 en un fichier .npz lisible sur le Pi.

  python ../pi/exporter.py --zip runs_serveur/sim/runs/getup_v5/robot/best_model.zip --sortie ../pi/relevage.npz

Le .npz contient les poids, la normalisation, les plages des joints, ET un relevage de référence simulé pas à pas :
politique.py le rejoue sur le Pi et compare chaque consigne à celle de la sim.
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
os.environ.setdefault("GETUP_XML", "proto_v6.xml")       # corps de la CAO (relevage v5) ; plages des joints lues dedans
import getup_env_v3 as E3
import getup_env_v4 as V
from eval_getup_v3 import vecnorm
from stable_baselines3 import PPO

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--sortie", default="../pi/relevage.npz")
args = ap.parse_args()

model = PPO.load(args.zip, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
with open(vecnorm(args.zip), "rb") as f:
    vn = pickle.load(f)
n = V.N_ACTEUR
mu, var = vn.obs_rms.mean, vn.obs_rms.var
sd = np.sqrt(var + vn.epsilon)
p = {k: v.numpy() for k, v in model.policy.state_dict().items()}

env = V.RelevageEnvV4(dr=True)                            # avec bruit et défauts : une trajectoire réaliste
obs, _ = env.reset(seed=3, options={"depart": "dos"})
q0, O, A, Q = env.q_des.copy(), [], [], []
for _ in range(150):
    a = model.predict(np.clip((obs - mu) / sd, -vn.clip_obs, vn.clip_obs).astype(np.float32), deterministic=True)[0]
    O.append(obs[:n].copy())
    obs, *_ = env.step(a)
    A.append(a)
    Q.append(env.q_des.copy())
assert env.releve, "la trajectoire de référence doit se relever"

np.savez(args.sortie,
         W0=p["mlp_extractor.policy_net.0.weight"], b0=p["mlp_extractor.policy_net.0.bias"],
         W1=p["mlp_extractor.policy_net.2.weight"], b1=p["mlp_extractor.policy_net.2.bias"],
         W2=p["action_net.weight"], b2=p["action_net.bias"],
         mu=mu[:n], sd=sd[:n], clip=vn.clip_obs, lo=env.lo, hi=env.hi, q_repos=env.q_repos,
         alpha=env.alpha, max_delta=E3.MAX_DELTA, dt=E3.DT, noms=np.array(env.noms),
         test_q0=q0, test_obs=np.array(O), test_action=np.array(A), test_consigne=np.array(Q))
print("écrit :", args.sortie, f"({os.path.getsize(args.sortie) / 1024:.0f} Ko)", list(env.noms))
