"""
imitation_pas.py — PRÉ-ENTRAÎNEMENT PAR IMITATION : apprend au réseau de la politique d'équilibre les pas de
rattrapage générés par demos_pas.py, sans lui faire oublier sa tenue debout.

Données :
  - démonstrations (runs/demos_pas/*.npz) + leurs copies en MIROIR (directions 180 -> 360°) ;
  - états visités par la politique de base (robot randomisé, poussées automatiques), avec SES propres actions
    comme cible : garde le comportement debout et face aux petites poussées.
Perte = K_DEMO x écart² aux démonstrations + écart² au comportement de base (sur l'action moyenne de la politique).
Seul l'« acteur » est entraîné ; le « critique » sera réappris par PPO à l'affinage.

Sortie : un checkpoint reprenable par train_equilibre.py (même nom de fichier que la base, même normalisation).

Usage (depuis sim/) :
  python imitation_pas.py --base runs/equilibre_v3/ppo_30000000_steps.zip --demos runs/demos_pas --out runs/equilibre_v5_imitation
"""
import argparse
import glob
import os
import pickle
import shutil

import numpy as np
import torch as th
from stable_baselines3 import PPO

import equilibre_env_v4 as E
from politique_sym import miroir_obs, miroir_action

K_DEMO = 3.0
N_BASE = 60_000          # pas de données de la politique de base
ITER = 4000
LOT = 256

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/equilibre_v3/ppo_30000000_steps.zip")
    ap.add_argument("--demos", default="runs/demos_pas")
    ap.add_argument("--out", default="runs/equilibre_v5_imitation")
    args = ap.parse_args()
    th.manual_seed(0)
    rng = np.random.default_rng(0)

    model = PPO.load(args.base, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    pkl = args.base.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
    vn = pickle.load(open(pkl, "rb"))
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
    norm = lambda o: np.clip((o - mu) / sd, -10, 10).astype(np.float32)
    pol = model.policy

    # --- démonstrations (+ miroir)
    O, A = [], []
    for f in sorted(glob.glob(os.path.join(args.demos, "*.npz"))):
        z = np.load(f)
        if len(z["obs"]):
            O.append(z["obs"]); A.append(z["act"])
    O, A = np.concatenate(O), np.concatenate(A)
    O = np.concatenate([O, miroir_obs(O)]).astype(np.float32)
    A = np.concatenate([A, miroir_action(A)]).astype(np.float32)
    print(f"démonstrations : {len(O)} exemples (miroir compris)")

    # --- comportement de base
    env = E.MarcheEnv(dr=True, pas_total=10 ** 9, niveau_poussee=0.3)
    Ob, Ab = [], []
    obs, _ = env.reset(seed=1000)
    while len(Ob) < N_BASE:
        a = model.predict(norm(obs), deterministic=True)[0]
        Ob.append(obs.copy()); Ab.append(a.copy())
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(10 ** 6)))
    Ob, Ab = np.array(Ob, np.float32), np.array(Ab, np.float32)
    print(f"comportement de base : {len(Ob)} exemples")

    Od, Ad = th.as_tensor(norm(O)), th.as_tensor(A)
    Obt, Abt = th.as_tensor(norm(Ob)), th.as_tensor(Ab)

    def moyenne(o):
        return pol.get_distribution(o).distribution.mean

    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = th.optim.Adam(params, lr=3e-4)

    def erreurs():
        with th.no_grad():
            return (float(((moyenne(Od) - Ad) ** 2).mean()), float(((moyenne(Obt) - Abt) ** 2).mean()))
    e0 = erreurs()
    for it in range(ITER):
        i = th.as_tensor(rng.integers(len(Od), size=LOT))
        j = th.as_tensor(rng.integers(len(Obt), size=LOT))
        perte = K_DEMO * ((moyenne(Od[i]) - Ad[i]) ** 2).mean() + ((moyenne(Obt[j]) - Abt[j]) ** 2).mean()
        opt.zero_grad()
        perte.backward()
        opt.step()
    e1 = erreurs()
    print(f"écart² aux démonstrations : {e0[0]:.4f} -> {e1[0]:.4f} | au comportement de base : {e0[1]:.5f} -> {e1[1]:.5f}")

    os.makedirs(args.out, exist_ok=True)
    nom = os.path.basename(args.base)
    model.save(os.path.join(args.out, nom))
    shutil.copy(pkl, os.path.join(args.out, os.path.basename(pkl)))
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("equilibre_env_v4\n")
    print("->", os.path.join(args.out, nom))
