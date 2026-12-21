"""
train_getup_v4.py — RELEVAGE v4 : un seul run DE ZÉRO, sans surveillance, qui enchaîne les étapes validées en v3.

  étape       ce qui change                                              leçon (20-22/12)
  decouverte  sans filtre, couple BAM, récompense minimale, std 0,25      avec filtre ou pénalités dès le début : à genoux
  tenue       + calme debout                                             sinon il piétine
  filtre      + filtre 0,5, posture, torse droit, butées ; std 0,12       ajouté APRÈS le relevage ; droit tard = hanche coincée
  couple      + moteur réaliste 2,9 N·m, vitesse de consigne              6,4 N·m n'existe sans doute pas
  calme       + anti va-et-vient, courant ; std 0,06                      9 A -> 1 A debout
  robustesse  + randomisation élargie (getup_env_v4), chocs               jusqu'à l'heure de fin ; lr et std baissent à la fin

Passage à l'étape suivante : sur TEST sans bruit d'exploration (tous les 2,5 M de pas), jamais sur un simple compteur.
Sécurités : effondrement -> retour au dernier bon modèle ; plantage -> --auto reprend au dernier checkpoint ;
découverte ratée -> code de sortie 3 (lancer_nuit_v4.sh repart alors du run sans filtre connu, --plan_b).

  python train_getup_v4.py --envs 16 --out runs/getup_v4 --fin 2026-12-22T11:35      # heure de PARIS (le serveur est en UTC)
"""
import argparse
import datetime
import glob
import json
import os
import pickle
import re
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import getup_env_v4 as V
from getup_env_v4 import DEPART, FINAL, RelevageEnvV4, mesurer, note, phrase
from politique_asym import PolitiqueAsym
from train_getup_v3 import Journal
import train_getup_v3 as T3

M = 1_000_000
_t = dict(DEPART, calme=0.01)
_f = dict(_t, alpha=0.5, smooth=0.1, pose=0.6, droit=5.0, limites=0.1, borne=0.3, bruit=1.0)
_c = dict(_f, force=1.0, consigne=0.1, couple=0.2, courant=0.005)
_k = dict(_c, inversion=1.0, courant=0.02, droit=20.0, limites=0.3, borne=1.0, pose=2.0)
#        nom           réglages  plancher std  rampe   min     max     condition de passage (sur test)
ETAPES = [("decouverte", DEPART, 0.25,         0,      5 * M,  20 * M, lambda n, d: n["haut"] >= 0.9),
          ("tenue",      _t,     0.25,         0,      2.5 * M, 7.5 * M, lambda n, d: n["haut"] >= 0.95 and d["haut"] >= 0.8),
          ("filtre",     _f,     0.12,         2 * M,  7.5 * M, 20 * M, lambda n, d: n["releve"] >= 0.95 and d["releve"] >= 0.85),
          ("couple",     _c,     0.09,         4 * M,  7.5 * M, 17.5 * M, lambda n, d: n["tient"] >= 0.95 and d["tient"] >= 0.9),
          ("calme",      _k,     0.06,         4 * M,  7.5 * M, 15 * M, lambda n, d: n["tient"] >= 0.95 and d["tient"] >= 0.95),
          ("robustesse", FINAL,  0.05,         10 * M, 0,      0,      lambda n, d: False)]
STD_FIN, FIN_DOUCE = 0.03, 90 * 60           # 90 dernières minutes : std -> 0,03, lr -> 25 %


def etat_de(z):
    return re.sub(r"ppo_(\d+)_steps\.zip$", r"etat_\1.json", z)


def vecnorm_de(z):
    return re.sub(r"ppo_(\d+)_steps\.zip$", r"ppo_vecnormalize_\1_steps.pkl", z)


class Pilote(BaseCallback):
    def __init__(self, out, fin, lr, tous_les, etat=None, graines=(5, 5), graines_fin=(5, 20)):
        super().__init__()
        self.out, self.fin, self.lr0, self.tous_les = out, fin, lr, int(tous_les)
        self.graines, self.graines_fin = graines, graines_fin
        self.e = dict(i=0, debut=0, lenteur=1.0, bon=None, bon_i=0, bon_avance=0.0, chutes=0, retours=0, meilleur=-1e9)
        self.e.update(etat or {})
        self.code = 0
        self.prochain = None

    # ------------------------------------------------------------- réglages courants
    def avance(self):
        r = ETAPES[self.e["i"]][3] * self.e["lenteur"]
        return 1.0 if r <= 0 else min(1.0, max(0.0, (self.num_timesteps - self.e["debut"]) / r))

    def reglages(self):
        i, x = self.e["i"], self.avance()
        a, b = ETAPES[max(i - 1, 0)], ETAPES[i]
        return {k: V.melange(a[1][k], b[1][k], x) for k in FINAL}, V.melange(a[2], b[2], x)

    def _on_rollout_start(self):
        cfg, std = self.reglages()
        reste = self.fin - time.time()
        doux = float(np.clip(reste / FIN_DOUCE, 0.0, 1.0)) if ETAPES[self.e["i"]][0] == "robustesse" else 1.0
        std = V.melange(STD_FIN, std, doux)
        lr = self.lr0 * (0.25 + 0.75 * doux)
        self.model.lr_schedule = lambda _, v=lr: v
        with torch.no_grad():
            haut = 10.0 if self.e["i"] < 2 else 1.3 * std           # après la découverte, std suit le programme
            self.model.policy.log_std.clamp_(min=float(np.log(std)), max=float(np.log(haut)))
        self.training_env.env_method("regler", cfg)
        for k in ("alpha", "force", "inversion", "dr"):
            self.logger.record("curriculum/" + k, cfg[k])
        self.logger.record("curriculum/etape", self.e["i"] + self.avance())
        self.logger.record("train/std_plancher", std)

    # ------------------------------------------------------------- tests, passages, retours
    def _on_step(self):
        if self.prochain is None:
            self.prochain = self.num_timesteps + self.tous_les
        if time.time() >= self.fin:
            print("heure de fin atteinte", flush=True)
            self.tester()
            return False
        if self.num_timesteps >= self.prochain:
            self.prochain += self.tous_les
            return self.tester()
        return True

    def ecrire(self, txt):
        ligne = f"{datetime.datetime.now(ZoneInfo('Europe/Paris')):%d/%m %H:%M} {self.num_timesteps / M:6.1f} M [{ETAPES[self.e['i']][0]}] {txt}"
        print("TEST " + ligne, flush=True)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")

    def sauver(self):
        n = self.num_timesteps
        z = os.path.join(self.out, f"ppo_{n}_steps.zip")
        self.model.save(z)
        self.model.get_env().save(vecnorm_de(z))
        tmp = etat_de(z) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.e, f)
        os.replace(tmp, etat_de(z))                                  # écrit en dernier : checkpoint complet
        return z

    def passer(self, i, debut=None):
        self.e.update(i=i, debut=self.num_timesteps if debut is None else int(debut), chutes=0)
        self.ecrire(f"=== étape « {ETAPES[i][0]} » ===")

    def tester(self):
        venv, e = self.model.get_env(), self.e
        nom, _, _, _, mini, maxi, ok = ETAPES[e["i"]]
        dernier = nom == "robustesse"
        cfg = dict(FINAL) if dernier else self.reglages()[0]        # dernière étape : toujours le même examen
        rms = venv.obs_rms
        g = self.graines_fin if dernier else self.graines
        t0 = time.time()
        res = [mesurer(self.model, rms.mean, np.sqrt(rms.var + venv.epsilon), venv.clip_obs, dr, gg, 31_000, cfg)
               for dr, gg in zip((False, True), g)]
        n, d = res
        for pre, s in (("nominal", n), ("dr", d)):
            for k in ("tient", "releve", "haut", "temps", "choc30", "I", "incl"):
                if not np.isnan(s[k]):
                    self.logger.record(f"test_{pre}/{k}", s[k])
        std = float(torch.exp(self.model.policy.log_std.detach()).mean())
        self.ecrire(f"nominal : {phrase(n)}")
        self.ecrire(f"randomisé : {phrase(d)} | std {std:.3f} [{time.time() - t0:.0f} s]")
        fait = self.num_timesteps - e["debut"]

        # effondrement (après la découverte) : 3 tests ratés de suite -> dernier bon modèle, rampe 2x plus lente
        if e["i"] >= 1 and (n["haut"] < 0.6 or d["haut"] < 0.5):
            e["chutes"] += 1
            if e["chutes"] >= 3 and e["bon"] and e["retours"] < 4:
                self.ecrire(f"!!! effondrement : retour à {e['bon']}")
                self.model.set_parameters(e["bon"], device="cpu")
                with open(vecnorm_de(e["bon"]), "rb") as f:
                    vn = pickle.load(f)
                venv.obs_rms, venv.ret_rms = vn.obs_rms, vn.ret_rms
                e["retours"] += 1
                e["lenteur"] = 2.0 ** e["retours"]
                r = ETAPES[e["bon_i"]][3] * e["lenteur"]
                self.passer(e["bon_i"], self.num_timesteps - e["bon_avance"] * r)
                self.sauver()
                return True
        else:
            e["chutes"] = 0

        passe = None
        if not dernier and fait >= mini and self.avance() >= 1.0:
            if ok(n, d):
                passe = "test réussi"
            elif fait >= maxi and n["haut"] >= 0.8 and d["haut"] >= 0.8:
                passe = "durée max, il se relève quand même"
        if nom == "decouverte" and fait >= maxi and n["haut"] < 0.5:
            self.ecrire("!!! découverte ratée -> plan B")
            self.code = 3
            return False
        if passe:
            self.ecrire(passe)
            self.passer(e["i"] + 1)
        sain = n["haut"] >= 0.8 and d["haut"] >= 0.7
        meilleur = dernier and note(n, d) > e["meilleur"]
        if meilleur:
            e["meilleur"] = note(n, d)
        if sain:
            e.update(bon=os.path.join(self.out, f"ppo_{self.num_timesteps}_steps.zip"), bon_i=e["i"], bon_avance=self.avance())
        self.sauver()
        if meilleur:
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            self.ecrire(f"-> meilleur modèle (note {e['meilleur']:.1f})")
        return True


def dernier_complet(out):
    c = [z for z in glob.glob(os.path.join(out, "ppo_*_steps.zip")) if os.path.exists(etat_de(z))
         and os.path.exists(vecnorm_de(z))]
    return max(c, key=lambda z: int(re.search(r"ppo_(\d+)_", z).group(1))) if c else None


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--out", default="runs/getup_v4")
    ap.add_argument("--fin", required=True, help="heure de fin, heure de Paris : 2026-12-22T11:35")
    ap.add_argument("--auto", action="store_true", help="reprendre au dernier checkpoint complet s'il y en a un")
    ap.add_argument("--plan_b", default=None, help="partir de ce modèle (42 entrées) à l'étape « tenue »")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--graine", type=int, default=0)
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
        f.write("getup_env_v4\n")

    venv = make_vec_env(RelevageEnvV4, n_envs=args.envs, seed=args.graine, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(dr=True, cfg=dict(DEPART)))
    reprise = dernier_complet(args.out) if args.auto else None
    etat = None
    if reprise or args.plan_b:
        z = reprise or args.plan_b
        venv = VecNormalize.load(vecnorm_de(z), venv)
        venv.training = True
        model = PPO.load(z, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
        if reprise:
            with open(etat_de(z), encoding="utf-8") as f:
                etat = json.load(f)
        else:
            etat = dict(i=1, debut=int(model.num_timesteps))
        print(f"reprise : {z} ({model.num_timesteps:,} pas, étape {ETAPES[etat['i']][0]})", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(PolitiqueAsym, venv, n_steps=512, batch_size=128 * args.envs, n_epochs=5, learning_rate=args.lr,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, seed=args.graine,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[512, 256]), n_acteur=V.N_ACTEUR,
                                       activation_fn=torch.nn.ELU, log_std_init=-0.5, lambda_sym=0.0, lambda_sym_v=0.0),
                    tensorboard_log="runs", verbose=1, device="cpu")

    pilote = Pilote(args.out, fin, args.lr, args.test_tous_les, etat)
    model.learn(total_timesteps=1_000 * M, callback=[Journal(), pilote],
                tb_log_name=os.path.basename(os.path.normpath(args.out)), reset_num_timesteps=not (reprise or args.plan_b))
    if pilote.code == 0:
        model.save(f"{args.out}/final")
        venv.save(f"{args.out}/vecnormalize.pkl")
        print("terminé ->", args.out, flush=True)
    venv.close()
    sys.exit(pilote.code)
