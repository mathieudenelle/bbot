"""
train_saut.py — SAUT v3 : checkpoint 27,5 M de la v2 + geste de référence (saut_ref.csv).

  étape        ce qui change                                            pourquoi
  reference    couple réaliste, petite randomisation                     la référence décolle déjà : apprendre à la réussir
  hauteur      randomisation à 50 %                                      sauter plus haut et retomber à sa place
  propre       + réception douce, symétrie, effort                       pénalités seulement quand le saut est acquis
  robustesse   randomisation v4 complète, jusqu'à l'heure de fin         (Li et al. : randomisation en dernier)

Passage sur TEST sans bruit d'exploration ; robot qui ne tient plus debout OU NE DÉCOLLE PLUS -> retour au dernier bon modèle ; plantage ->
--auto ; aucun saut réussi -> code 3 (lancer_saut.sh relance avec un peu d'aide).
  python train_saut.py --envs 16 --out runs/saut_v3 --fin 2026-12-26T18:00      # heure de PARIS
Arrêt propre avant l'heure (test final + examen) :  touch runs/saut_v3/STOP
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

import saut_env as V
from saut_env import DEPART, FINAL, SautEnv, mesurer, note, phrase
from politique_asym import PolitiqueAsym
from train_getup_v3 import Journal, vecnorm_de as vecnorm_src
from train_getup_v4 import dernier_complet, etat_de, vecnorm_de
import train_getup_v3 as T3

M = 1_000_000
_h = dict(DEPART, dr=0.5)
_p = dict(_h, propre=1.0)
saute = lambda s, x: s["reussi"] >= x
#        nom           réglages  std   rampe   min      max     condition de passage
ETAPES = [("reference",  DEPART, 0.12, 0,      5 * M,   15 * M, lambda n, d: saute(n, 0.9) and saute(d, 0.6)),
          ("hauteur",    _h,     0.12, 5 * M,  10 * M,  25 * M, lambda n, d: saute(n, 0.9) and saute(d, 0.6)),
          ("propre",     _p,     0.08, 7.5 * M, 10 * M, 25 * M, lambda n, d: saute(n, 0.9) and saute(d, 0.7)),
          ("robustesse", FINAL,  0.06, 10 * M, 0,       0,      lambda n, d: False)]
STD_FIN, FIN_DOUCE, CHAUFFE = 0.03, 90 * 60, int(os.environ.get("CHAUFFE", 300_000))


def greffer(z, model, venv):
    """Copie le relevage v4 (42 | 62 privilégiées) dans le réseau du saut ; nouvelles entrées : poids nuls."""
    src = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    if src.observation_space.shape == model.observation_space.shape:      # modèle de saut : copie complète
        model.policy.load_state_dict(src.policy.state_dict())
        with open(vecnorm_src(z), "rb") as f:
            vn = pickle.load(f)
        venv.obs_rms, venv.ret_rms = vn.obs_rms, vn.ret_rms
        venv.ret_rms.count = 1e5
        return
    n_priv = V.E3.N_PRIV
    pi, vf = np.arange(V.N_BASE), np.r_[np.arange(V.N_BASE), V.N_ACTEUR + np.arange(n_priv)]
    a, b = src.policy.state_dict(), model.policy.state_dict()
    for k in b:
        if a[k].shape == b[k].shape:
            b[k] = a[k].clone()
        else:
            w = torch.zeros_like(b[k])
            w[:, pi if "policy_net" in k else vf] = a[k]
            b[k] = w
    model.policy.load_state_dict(b)
    with open(vecnorm_src(z), "rb") as f:
        vn = pickle.load(f)
    r = venv.obs_rms
    r.mean, r.var, r.count = np.zeros(V.N_TOTAL), np.full(V.N_TOTAL, 0.25), 2e6
    r.mean[vf], r.var[vf] = vn.obs_rms.mean, vn.obs_rms.var
    venv.ret_rms = vn.ret_rms
    venv.ret_rms.count = 1e5                                   # les retours changent d'échelle : se réadapte vite


def agent(model, venv):
    rms, eps, clip = venv.obs_rms, venv.epsilon, venv.clip_obs
    mu, sd = rms.mean.copy(), np.sqrt(rms.var + eps)
    return lambda o: model.predict(np.clip((o - mu) / sd, -clip, clip).astype(np.float32), deterministic=True)[0]


class JournalSaut(Journal):
    def _on_step(self):
        for i in self.locals["infos"]:
            if "saut" in i:
                for k, x in zip(("garde_mm", "vol_ms", "apogee_mm", "reception_N", "deplacement_mm", "lacet_deg", "deux_pieds"), i["saut"]):
                    self._ajouter("saut/" + k, x)
                self._ajouter("saut/decolle", i["saut"][0] > 1000 * V.SEUIL)
        return super()._on_step()


class Pilote(BaseCallback):
    def __init__(self, out, fin, lr, tous_les, aide, etat=None):
        super().__init__()
        self.out, self.fin, self.lr0, self.tous_les = out, fin, lr, int(tous_les)
        self.e = dict(i=0, debut=0, t0=0, aide=aide, lenteur=1.0, bon=None, bon_i=0, bon_avance=0.0, chutes=0,
                      retours=0, meilleur=-1e9)
        self.e.update(etat or {})
        self.code, self.prochain, self.gele = 0, None, None

    def cfg(self, i):
        c = dict(ETAPES[i][1])
        return dict(c, aide=self.e["aide"]) if i == 0 else c

    def avance(self):
        r = ETAPES[self.e["i"]][3] * self.e["lenteur"]
        return 1.0 if r <= 0 else min(1.0, max(0.0, (self.num_timesteps - self.e["debut"]) / r))

    def reglages(self):
        i, x = self.e["i"], self.avance()
        j = max(i - 1, 0)
        a, b = self.cfg(j), self.cfg(i)
        return {k: V.melange(a[k], b[k], x) for k in FINAL}, V.melange(ETAPES[j][2], ETAPES[i][2], x)

    def _on_rollout_start(self):
        cfg, std = self.reglages()
        dernier = self.e["i"] == len(ETAPES) - 1
        doux = float(np.clip((self.fin - time.time()) / FIN_DOUCE, 0.0, 1.0)) if dernier else 1.0
        std, lr = V.melange(STD_FIN, std, doux), self.lr0 * (0.25 + 0.75 * doux)
        self.model.lr_schedule = lambda _, v=lr: v
        gele = self.num_timesteps - self.e["t0"] < CHAUFFE      # d'abord le critique seul : nouvelle récompense
        pol = self.model.policy
        if gele != self.gele:
            for p in (*pol.mlp_extractor.policy_net.parameters(), *pol.action_net.parameters(), pol.log_std):
                p.requires_grad_(not gele)
            self.gele = gele
        with torch.no_grad():
            pol.log_std.clamp_(min=float(np.log(std)), max=float(np.log(1.3 * std)))
        self.training_env.env_method("regler", cfg)
        for k in ("aide", "force", "propre", "dr"):
            self.logger.record("curriculum/" + k, cfg[k])
        self.logger.record("curriculum/etape", self.e["i"] + self.avance())

    def _on_step(self):
        if self.prochain is None:
            self.prochain = self.num_timesteps + self.tous_les
        stop = os.path.join(self.out, "STOP")
        if time.time() >= self.fin or (self.n_calls % 500 == 0 and os.path.exists(stop)):
            self.ecrire("fin demandée ou heure de fin atteinte")
            self.tester()
            self.code = 0
            return False
        if self.num_timesteps >= self.prochain:
            self.prochain += self.tous_les
            return self.tester()
        return True

    def ecrire(self, txt):
        ligne = (f"{datetime.datetime.now(ZoneInfo('Europe/Paris')):%d/%m %H:%M} {self.num_timesteps / M:6.1f} M "
                 f"[{ETAPES[self.e['i']][0]}] {txt}")
        print("TEST " + ligne, flush=True)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")

    def sauver(self):
        z = os.path.join(self.out, f"ppo_{self.num_timesteps}_steps.zip")
        self.model.save(z)
        self.model.get_env().save(vecnorm_de(z))
        with open(etat_de(z) + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.e, f)
        os.replace(etat_de(z) + ".tmp", etat_de(z))              # écrit en dernier : checkpoint complet

    def passer(self, i, debut=None):
        self.e.update(i=i, debut=self.num_timesteps if debut is None else int(debut), chutes=0)
        self.ecrire(f"=== étape « {ETAPES[i][0]} » ===")

    def tester(self):
        venv, e = self.model.get_env(), self.e
        nom, _, _, _, mini, maxi, ok = ETAPES[e["i"]]
        dernier = nom == "robustesse"
        cfg = dict(FINAL) if dernier else self.reglages()[0]
        t0, ag = time.time(), agent(self.model, venv)
        n, d = mesurer(ag, False, 5, 31_000, cfg), mesurer(ag, True, 30 if dernier else 12, 41_000, cfg)
        for pre, s in (("nominal", n), ("dr", d)):
            for k, v in s.items():
                self.logger.record(f"test_{pre}/{k}", v)
        std = float(torch.exp(self.model.policy.log_std.detach()).mean())
        self.ecrire(f"nominal : {phrase(n)}")
        self.ecrire(f"randomisé : {phrase(d)} | aide {cfg['aide']:.2f} force {cfg['force']:.2f} std {std:.3f} [{time.time() - t0:.0f} s]")
        fait = self.num_timesteps - e["debut"]

        if n["debout"] < 0.5 or d["debout"] < 0.4 or n["garde"] < 1000 * V.SEUIL:   # tombe, ou ne décolle plus (v2)
            e["chutes"] += 1
            if e["chutes"] >= 3 and e["bon"] and e["retours"] < 4:
                self.ecrire(f"!!! effondrement : retour à {e['bon']}")
                self.model.set_parameters(e["bon"], device="cpu")
                with open(vecnorm_de(e["bon"]), "rb") as f:
                    vn = pickle.load(f)
                venv.obs_rms, venv.ret_rms = vn.obs_rms, vn.ret_rms
                e["retours"] += 1
                e["lenteur"] = 2.0 ** e["retours"]
                self.passer(e["bon_i"], self.num_timesteps - e["bon_avance"] * ETAPES[e["bon_i"]][3] * e["lenteur"])
                self.sauver()
                return True
        else:
            e["chutes"] = 0
        if nom == "reference" and fait >= maxi and n["reussi"] < 0.3:
            self.ecrire("!!! aucun saut réussi -> relance avec un peu d'aide")
            self.code = 3
            return False
        i, av = e["i"], self.avance()
        sain = n["reussi"] >= 0.7 and d["debout"] >= 0.6
        if sain:
            e.update(bon=os.path.join(self.out, f"ppo_{self.num_timesteps}_steps.zip"), bon_i=i, bon_avance=av)
        if not dernier and fait >= mini and av >= 1.0:
            if ok(n, d):
                self.ecrire("test réussi")
                self.passer(i + 1)
            elif fait >= maxi and n["reussi"] >= 0.5:
                self.ecrire("durée max, on continue quand même")
                self.passer(i + 1)
        meilleur = dernier and note(n, d) > e["meilleur"]
        if meilleur:
            e["meilleur"] = note(n, d)
        self.sauver()
        if meilleur:
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            self.ecrire(f"-> meilleur modèle (note {e['meilleur']:.1f})")
        return True


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--out", default="runs/saut_v3")
    ap.add_argument("--fin", required=True, help="heure de Paris : 2026-12-26T18:00")
    ap.add_argument("--base", default="runs/saut_v2/ppo_27500016_steps.zip")
    ap.add_argument("--auto", action="store_true", help="reprendre au dernier checkpoint complet")
    ap.add_argument("--aide", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--threads_maj", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--test_tous_les", type=float, default=2.5 * M)
    ap.add_argument("--max_pas", type=float, default=2_000 * M)
    args = ap.parse_args()
    fin = datetime.datetime.fromisoformat(args.fin).replace(tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    if fin - time.time() < 60:
        print("heure de fin déjà passée")
        sys.exit(0)
    print(f"fin dans {(fin - time.time()) / 3600:.1f} h", flush=True)
    T3.THREADS_MAJ = args.threads_maj
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("saut_env\n")
    venv = make_vec_env(SautEnv, n_envs=args.envs, seed=args.graine, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(dr=True, cfg=dict(DEPART, aide=args.aide)))
    reprise, etat = (dernier_complet(args.out) if args.auto else None), None
    if reprise:
        venv = VecNormalize.load(vecnorm_de(reprise), venv)
        venv.training = True
        model = PPO.load(reprise, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
        with open(etat_de(reprise), encoding="utf-8") as f:
            etat = json.load(f)
        print(f"reprise : {reprise}, étape {ETAPES[etat['i']][0]}", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(PolitiqueAsym, venv, n_steps=512, batch_size=128 * args.envs, n_epochs=5, learning_rate=args.lr,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, seed=args.graine,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[512, 256]), n_acteur=V.N_ACTEUR,
                                       activation_fn=torch.nn.ELU, log_std_init=-2.0, lambda_sym=0.0, lambda_sym_v=0.0),
                    tensorboard_log="runs", verbose=1, device="cpu")
        greffer(args.base, model, venv)
        print("greffé depuis", args.base, flush=True)
    pilote = Pilote(args.out, fin, args.lr, args.test_tous_les, args.aide, etat)
    if not reprise:
        s = mesurer(agent(model, venv), False, 2, 1, dict(FINAL))
        pilote.model = model
        print("contrôle, avant entraînement :", phrase(s), flush=True)
        assert s["debout"] > 0.9, "la politique greffée ne tient pas debout : base ou versions incompatibles"
    model.learn(total_timesteps=int(args.max_pas), callback=[JournalSaut(), pilote],
                tb_log_name=os.path.basename(os.path.normpath(args.out)), reset_num_timesteps=not reprise)
    if pilote.code == 0:
        model.save(f"{args.out}/final")
        venv.save(f"{args.out}/vecnormalize.pkl")
        print("terminé ->", args.out, flush=True)
    venv.close()
    sys.exit(pilote.code)
