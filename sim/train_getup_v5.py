"""
train_getup_v5.py — RELEVAGE v5 : adapte la v4 (99,5 % sur l'ancien corps) à proto_v6. Même pilote que train_getup_v4.py
(tests tous les 2,5 M de pas, retour en arrière si effondrement, reprise --auto), autres étapes :

  corps       ancien corps -> nouveau, par départ et par environnement, au rythme des réussites ; std 0,15, peu de pénalités
  calme       toutes les pénalités de la v4 ; std 0,06
  robustesse  randomisation v4 complète jusqu'à l'heure de fin ; std et lr baissent à la fin

  python train_getup_v5.py --base runs/getup_v4/robot/best_model.zip --out runs/getup_v5 --fin 2026-12-28T12:00    # PARIS
"""
import argparse
import datetime
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import getup_env_v5 as V5                                    # en premier : fixe proto_v6
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import train_getup_v3 as T3
import train_getup_v4 as T
from eval_getup_v3 import vecnorm
from getup_env_v4 import FINAL, melange

M = T.M
_a = dict(FINAL, smooth=0.05, pose=0.6, droit=5.0, limites=0.1, borne=0.3, consigne=0.03, couple=0.05, courant=0.005,
          inversion=0.0, choc=0.0, dr=0.3)
_k = dict(FINAL, choc=0.0, dr=0.3)
T.ETAPES[:] = [("corps",      _a,    0.15, 0,      5 * M,   40 * M, lambda n, d: n["haut"] >= 0.9 and d["haut"] >= 0.8),
               ("calme",      _k,    0.06, 4 * M,  7.5 * M, 15 * M, lambda n, d: n["tient"] >= 0.95 and d["tient"] >= 0.9),
               ("robustesse", FINAL, 0.05, 10 * M, 0,       0,      lambda n, d: False)]


class Pilote(T.Pilote):
    def _on_rollout_start(self):
        cfg, std = self.reglages()
        reste = self.fin - time.time()
        doux = float(np.clip(reste / T.FIN_DOUCE, 0.0, 1.0)) if T.ETAPES[self.e["i"]][0] == "robustesse" else 1.0
        std = melange(T.STD_FIN, std, doux)
        lr = self.model.lr_v5 * (0.25 + 0.75 * doux)
        self.model.lr_schedule = lambda _, v=lr: v
        with torch.no_grad():
            self.model.policy.log_std.clamp_(min=float(np.log(std)), max=float(np.log(1.3 * std)))
        self.training_env.env_method("regler", cfg)
        niv = self.training_env.env_method("etat_corps")
        for k in niv[0]:
            self.logger.record("corps/" + k, float(np.mean([x[k] for x in niv])))
        self.logger.record("curriculum/etape", self.e["i"] + self.avance())
        self.logger.record("train/std_plancher", std)

    def sauver(self):
        self.e["corps"] = self.training_env.env_method("etat_corps")
        return super().sauver()

    def tester(self):
        niv = self.training_env.env_method("etat_corps")
        self.ecrire("niveau du corps (1 = proto_v6) : " + " ".join(f"{k} {np.mean([x[k] for x in niv]):.2f}" for k in niv[0]))
        return super().tester()


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--base", default="runs/getup_v4/robot/best_model.zip")
    ap.add_argument("--out", default="runs/getup_v5")
    ap.add_argument("--fin", required=True, help="heure de Paris : 2026-12-28T12:00")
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
        f.write("getup_env_v5 (proto_v6)\n")

    venv = make_vec_env(V5.RelevageEnvV5, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv, env_kwargs=dict(dr=True, cfg=dict(_a)))
    reprise = T.dernier_complet(args.out) if args.auto else None
    z = reprise or args.base
    venv = VecNormalize.load(T.vecnorm_de(z) if reprise else vecnorm(z), venv)
    venv.training = True
    model = PPO.load(z, env=venv, device="cpu", tensorboard_log="runs",
                     custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
    model.lr_v5 = args.lr
    etat = None
    if reprise:
        with open(T.etat_de(z), encoding="utf-8") as f:
            etat = json.load(f)
        for i, n in enumerate(etat.get("corps", [])[:args.envs]):
            venv.env_method("regler_corps", n, indices=[i])
    else:
        model.num_timesteps = 0
        with torch.no_grad():
            model.policy.log_std.fill_(float(np.log(0.18)))
    print(f"départ : {z} ({model.num_timesteps:,} pas, étape {T.ETAPES[(etat or dict(i=0))['i']][0]})", flush=True)
    pilote = Pilote(args.out, fin, args.lr, args.test_tous_les, etat)
    model.learn(total_timesteps=1_000 * M, callback=[T.Journal(), pilote],
                tb_log_name=os.path.basename(os.path.normpath(args.out)), reset_num_timesteps=False)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out, flush=True)
    venv.close()
