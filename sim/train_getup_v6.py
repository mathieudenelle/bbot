"""
train_getup_v6.py — RELEVAGE v6 : la v5 apprend à se relever sur terrain. Pilote de train_getup_v4/v5.
  terrain     relief de plus en plus dur, par type et par environnement ; std 0,12, pénalités allégées
  calme       toutes les pénalités ; std 0,06
  robustesse  randomisation complète jusqu'à l'heure de fin ; std et lr baissent à la fin
Tests : « nominal » = sol plat (vérifie qu'on ne perd rien) ; « randomisé » = 8 terrains, difficultés 0,5 et 0,9.

  python train_getup_v6.py --base modeles/getup_v5_80M.zip --out runs/getup_v6 --fin 2026-12-30T18:00             # PARIS
"""
import argparse
import datetime
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import getup_env_v6 as V6                                    # en premier : sol en relief + proto_v6
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import train_getup_v3 as T3
import train_getup_v4 as T
from getup_env_v4 import FINAL, melange

M = T.M
T.mesurer = V6.mesurer
_t = dict(FINAL, smooth=0.05, pose=1.0, droit=10.0, limites=0.15, borne=0.5, consigne=0.05, couple=0.1, courant=0.01,
          inversion=0.3, choc=0.0, dr=0.5)
_k = dict(FINAL, choc=0.0, dr=0.5)
T.ETAPES[:] = [("terrain",    _t,    0.12, 0,      15 * M,  50 * M, lambda n, d: n["haut"] >= 0.95 and d["haut"] >= 0.95),
               ("calme",      _k,    0.06, 4 * M,  7.5 * M, 15 * M, lambda n, d: n["tient"] >= 0.95 and d["tient"] >= 0.85),
               ("robustesse", FINAL, 0.05, 10 * M, 0,       0,      lambda n, d: False)]


class Pilote(T.Pilote):
    def _on_rollout_start(self):
        cfg, std = self.reglages()
        doux = float(np.clip((self.fin - time.time()) / T.FIN_DOUCE, 0.0, 1.0)) if T.ETAPES[self.e["i"]][0] == "robustesse" else 1.0
        std = melange(T.STD_FIN, std, doux)
        # pas adapté au changement de politique mesuré : à pas fixe, KL ~0,04 et le run du 29/12 s'est dégradé (94 % -> 86 %)
        kl = self.model.logger.name_to_value.get("train/approx_kl")
        x = self.e.get("lr_mult", 1.0)
        if kl is not None:
            x = x / 1.15 if kl > 0.013 else x * 1.05 if kl < 0.007 else x
        self.e["lr_mult"] = float(np.clip(x, 0.02, 1.0))
        lr = self.model.lr_v6 * self.e["lr_mult"] * (0.25 + 0.75 * doux)
        self.model.lr_schedule = lambda _, v=lr: v
        with torch.no_grad():
            self.model.policy.log_std.clamp_(min=float(np.log(std)), max=float(np.log(1.3 * std)))
        self.training_env.env_method("regler", cfg)
        for k, v in self.niveaux().items():
            self.logger.record("terrain/" + k, v)
        self.logger.record("curriculum/etape", self.e["i"] + self.avance())
        self.logger.record("train/std_plancher", std)
        self.logger.record("train/lr_mult", self.e["lr_mult"])

    def niveaux(self):
        n = self.training_env.env_method("etat_niveaux")
        return {k: float(np.mean([x[k] for x in n])) for k in n[0]}

    def sauver(self):
        self.e["niveaux"] = self.training_env.env_method("etat_niveaux")
        return super().sauver()

    def tester(self):
        self.ecrire("niveaux : " + " ".join(f"{k} {v:.2f}" for k, v in self.niveaux().items()))
        return super().tester()


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--base", default="modeles/getup_v5_80M.zip")
    ap.add_argument("--out", default="runs/getup_v6")
    ap.add_argument("--fin", required=True, help="heure de Paris : 2026-12-30T18:00")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--threads_maj", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--test_tous_les", type=float, default=2.5 * M)
    args = ap.parse_args()
    fin = datetime.datetime.fromisoformat(args.fin).replace(tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    if fin - time.time() < 60:
        print("heure de fin déjà passée")
        sys.exit(0)
    print(f"fin dans {(fin - time.time()) / 3600:.1f} h", flush=True)
    T3.THREADS_MAJ = args.threads_maj
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("getup_env_v6 (proto_v6, terrain)\n")

    venv = make_vec_env(V6.RelevageEnvV6, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv, env_kwargs=dict(dr=True, cfg=dict(_t)))
    reprise = T.dernier_complet(args.out) if args.auto else None
    z = reprise or args.base
    venv = VecNormalize.load(T.vecnorm_de(z) if reprise else V6.vecnorm(z), venv)
    venv.training = True
    model = PPO.load(z, env=venv, device="cpu", tensorboard_log="runs",
                     custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
    model.lr_v6 = args.lr
    etat = None
    if reprise:
        with open(T.etat_de(z), encoding="utf-8") as f:
            etat = json.load(f)
        for i, n in enumerate(etat.get("niveaux", [])[:args.envs]):
            venv.env_method("regler_niveaux", n, indices=[i])
    elif os.path.exists(T.etat_de(z)) and "ppo_" in z:          # --base = checkpoint d'un autre run v6 : même étape, mêmes niveaux
        with open(T.etat_de(z), encoding="utf-8") as f:
            etat = json.load(f)
        etat.update(meilleur=-1e9, bon=None, chutes=0, retours=0)
        for i, n in enumerate(etat.get("niveaux", [])[:args.envs]):
            venv.env_method("regler_niveaux", n, indices=[i])
    else:
        model.num_timesteps = 0
        with torch.no_grad():
            model.policy.log_std.fill_(float(np.log(0.14)))
    print(f"départ : {z} ({model.num_timesteps:,} pas, étape {T.ETAPES[(etat or dict(i=0))['i']][0]})", flush=True)
    pilote = Pilote(args.out, fin, args.lr, args.test_tous_les, etat, graines=(3, 16), graines_fin=(3, 32))
    model.learn(total_timesteps=1_000 * M, callback=[T.Journal(), pilote],
                tb_log_name=os.path.basename(os.path.normpath(args.out)), reset_num_timesteps=False)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out, flush=True)
    venv.close()
