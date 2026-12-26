"""
train_marche_v17.py — MARCHE TOUT TERRAIN, long run sans surveillance à partir de la v16 (modeles/marche_v16_106M).

  python train_marche_v17.py --envs 16 --out runs/marche_v17 --fin 2026-12-29T08:00       # heure de PARIS
  touch runs/marche_v17/STOP                                                              # finir avant l'heure

Difficulté : montée automatique par type de terrain et par robot (marche_env_v17.maj_curriculum). Tests sans bruit
d'exploration à 0 (= v16), 1, 2,5, 5 M puis tous les 5 M : sol plat (7 commandes) + 8 types de terrain à mi-difficulté et à
difficulté max, robots randomisés. Meilleur modèle selon ces tests, jamais selon la récompense.
Sécurités : reprise au dernier checkpoint (--auto) ; si le sol plat se dégrade 3 tests de suite, retour au meilleur modèle.
Les 3 dernières heures : lr et exploration baissent.
"""
import argparse
import datetime
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool
from zoneinfo import ZoneInfo

import marche_env_v17 as V                      # en premier : fixe le modèle à sol en relief
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from politique_asym import PolitiqueAsym
from politique_sym import symetriser_normalisation
from ppo_parallele import PPOParallele, VecOuvriers
from train_getup_v4 import dernier_complet, etat_de, vecnorm_de

M = 1_000_000
TYPES = V.TM.TYPES[1:]
STD, STD_FIN, FIN_DOUCE, CHAUFFE = 0.10, 0.04, 3 * 3600, int(os.environ.get("CHAUFFE", 500_000))
SANS_LR = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0}


def vecnorm(z):
    if z.endswith("best_model.zip"):
        return z.replace("best_model.zip", "best_vecnormalize.pkl")
    return vecnorm_de(z) if "ppo_" in os.path.basename(z) else z.replace(".zip", ".pkl")


def agent(z):
    """Politique déterministe d'un fichier (v16 : 42 entrées, v17 : 290)."""
    torch.set_num_threads(1)
    model = PPO.load(z, device="cpu", custom_objects=SANS_LR)
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, c = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs
    n = len(mu)
    return lambda o: model.predict(np.clip((o[:n] - mu) / sd, -c, c).astype(np.float32), deterministic=True)[0]


_ag = {}


def _un(j):
    z, quoi, essais, g0 = j
    if z not in _ag:
        _ag.clear()
        _ag[z] = agent(z)
    if quoi[0] == "plat7":
        return z, quoi, V.mesurer_plat(_ag[z], quoi[1], g0)
    return z, quoi, V.mesurer(_ag[z], quoi[0], quoi[1], True, essais, g0)


def tester(zips, essais=6, blocs=1, g0=50_000, procs=None, pool=None):
    """{modèle: dict(plat, plat_dr, chutes, (type, diff): (sans chute, part, distance), note)}"""
    jobs = [(z, q, essais, g0 + 1000 * b) for z in zips for b in range(blocs)
            for q in [("plat7", False), ("plat7", True)] + [(t, d) for t in TYPES for d in (0.5, 1.0)]]
    acc = {z: {} for z in zips}
    p = pool or Pool(procs or os.cpu_count())
    for z, q, r in p.imap(_un, jobs):
        acc[z].setdefault(q, []).append(r)
    if pool is None:
        p.terminate()
    out = {}
    for z, a in acc.items():
        s = {q: tuple(np.mean(r, axis=0)) for q, r in a.items()}
        terrain = np.mean([0.5 * s[(t, d)][0] + 0.5 * min(1.0, s[(t, d)][1]) for t in TYPES for d in (0.5, 1.0)])
        s["note"] = 100 * (0.1 * s[("plat7", False)][0] + 0.3 * s[("plat7", True)][0] + 0.6 * terrain)
        out[z] = s
    return out


def phrase(s):
    a, b = s[("plat7", False)], s[("plat7", True)]
    t = " | ".join(f"{t} " + " ".join(f"{100 * s[(t, d)][0]:.0f}%/{100 * s[(t, d)][1]:.0f}%" for d in (0.5, 1.0)) for t in TYPES)
    return f"note {s['note']:.1f} | plat {a[0]:.2f} ({a[1]:.0f} ch.) randomisé {b[0]:.2f} ({b[1]:.0f} ch.) | {t}"


def greffer(base, model, venv):
    """Relevé des poids de la v16 : acteur identique au départ (nouvelles entrées à 0) ; critique neuf."""
    src = PPO.load(base, device="cpu", custom_objects=SANS_LR)
    a, b = src.policy.state_dict(), model.policy.state_dict()
    for k in b:
        if k == "log_std" or "policy_net" in k or "action_net" in k:
            if a[k].shape == b[k].shape:
                b[k] = a[k].clone()
            else:
                b[k] = torch.zeros_like(b[k])
                b[k][:, :V.N_BASE] = a[k]
    model.policy.load_state_dict(b)
    with open(vecnorm(base), "rb") as f:
        vn = pickle.load(f)
    r, m, v = venv.obs_rms, vn.obs_rms.mean, vn.obs_rms.var
    r.mean, r.var, r.count = np.zeros(V.N_TOTAL), np.ones(V.N_TOTAL), 1e6
    r.mean[:42], r.var[:42] = m, v
    r.var[42:52] = 0.003
    for k in range(len(V.PAS_HIST)):
        i = V.N_BASE + 10 + k * V.N_TRAME
        r.mean[i:i + 36], r.var[i:i + 36], r.var[i + 36:i + 46] = m[:36], v[:36], 0.003
    venv.ret_rms = vn.ret_rms
    venv.ret_rms.count = 1e5


class Journal(BaseCallback):
    def __init__(self):
        super().__init__()
        self.s = {}

    def _aj(self, k, v):
        if np.isfinite(v):
            a = self.s.setdefault(k, [0.0, 0])
            a[0] += float(v)
            a[1] += 1

    def _on_step(self):
        for k, (v, n) in self.locals["stats"].items():           # un appel par collecte (ppo_parallele.py)
            self.s["rew/" + k] = [v, n]
        for i in self.locals["infos"]:                            # épisodes terminés pendant la collecte
            self._aj("curriculum/terrain", i.get("niveau_terrain", np.nan))
            self._aj("curriculum/poussee", i.get("niveau_poussee", np.nan))
            t = i.get("terrain")
            if t:
                self._aj(f"terrain/sans_chute_{t['typ']}", 1.0 - t["tombe"])
                self._aj(f"terrain/part_{t['typ']}", t["part"])
                self._aj(f"terrain/difficulte_{t['typ']}", t["diff"])
        return True

    def _on_rollout_end(self):
        for k, (a, n) in self.s.items():
            self.logger.record(k, a / n)
        self.s = {}


class Pilote(BaseCallback):
    def __init__(self, out, fin, lr, etat, base, essais):
        super().__init__()
        self.out, self.fin, self.lr0, self.base, self.essais = out, fin, lr, base, essais
        self.e = dict(tests=0, meilleur=-1.0, bon=None, plat_ref=None, mauvais=0, retours=0, niveaux=None)
        self.e.update(etat or {})
        self.gele = None

    def _on_training_start(self):
        if self.e["niveaux"] and "pente_m" not in self.e["niveaux"][0][0]:      # run d'avant le 26/12 8 h : montée/descente
            for n in self.e["niveaux"]:                                         # partageaient un niveau, notes non comparables
                for t in ("pente", "marches"):
                    n[0][t + "_m"], n[0][t + "_d"] = n[0].pop(t), 0.25
            self.e.update(meilleur=-1.0, mauvais=0)
            self.training_env.obs_rms.count = 5e6                               # corps v6 : la normalisation doit suivre
            for a, b in (("best_model.zip", "best_model_v5.zip"), ("best_vecnormalize.pkl", "best_vecnormalize_v5.pkl")):
                if os.path.exists(os.path.join(self.out, a)):
                    shutil.copy(os.path.join(self.out, a), os.path.join(self.out, b))
            self.ecrire("=== corps proto_v6 (1,50 kg), montées et descentes séparées, pas adaptatif : notes NON comparables aux précédentes ===")
        if self.e["niveaux"]:
            for k in range(self.training_env.num_envs):
                self.training_env.env_method("regler_niveaux", self.e["niveaux"][k % len(self.e["niveaux"])], indices=[k])
        if self.e["tests"] == 0:
            s = tester([self.base], self.essais)[self.base]
            self.e.update(tests=1, plat_ref=float(s[("plat7", True)][0]))
            self.ecrire("RÉFÉRENCE v16 : " + phrase(s))

    def _on_rollout_start(self):
        doux = float(np.clip((self.fin - time.time()) / FIN_DOUCE, 0.0, 1.0))
        lr, std = self.lr0 * (0.2 + 0.8 * doux), STD_FIN + (STD - STD_FIN) * doux
        self.model.lr_schedule = lambda _, v=lr: v
        gele, pol = self.num_timesteps < CHAUFFE, self.model.policy     # d'abord le critique seul (il est neuf)
        if gele != self.gele:
            for p in (*pol.mlp_extractor.policy_net.parameters(), *pol.action_net.parameters(), pol.log_std):
                p.requires_grad_(not gele)
            pol.lambda_sym = 0.0 if gele else 1.0
            self.gele = gele
        with torch.no_grad():
            pol.log_std.clamp_(min=float(np.log(std)), max=float(np.log(2.5 * std)))
        self.logger.record("train/lr_pilote", lr)

    def prochain(self):
        t = [0, 1 * M, 2.5 * M, 5 * M]
        k = self.e["tests"]
        return t[k] if k < len(t) else (k - 2) * 5 * M

    def _on_step(self):
        if time.time() >= self.fin or os.path.exists(os.path.join(self.out, "STOP")):
            self.ecrire("fin demandée ou heure de fin atteinte")
            self.test()
            return False
        if self.num_timesteps >= self.prochain():
            self.test()
        return True

    def ecrire(self, txt):
        ligne = f"{datetime.datetime.now(ZoneInfo('Europe/Paris')):%d/%m %H:%M} {self.num_timesteps / M:6.1f} M {txt}"
        print("TEST " + ligne, flush=True)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")

    def test(self):
        venv, e, t0 = self.model.get_env(), self.e, time.time()
        z = os.path.join(self.out, f"ppo_{self.num_timesteps}_steps.zip")
        self.model.save(z)
        venv.save(vecnorm_de(z))
        s = tester([z], self.essais)[z]
        niv = venv.env_method("lire_niveaux")
        e["niveaux"], e["tests"] = niv, e["tests"] + 1
        moy = " ".join(f"{t} {np.mean([n[0][t] for n in niv]):.2f}" for t in TYPES)
        self.ecrire(phrase(s))
        self.ecrire(f"   niveaux d'entraînement : {moy} | poussées {np.mean([n[2] for n in niv]):.2f} [{time.time() - t0:.0f} s]")
        e["lr_mult"] = float(self.model.lr_mult)
        self.logger.record("test/note", s["note"])
        self.logger.record("test/plat_randomise", s[("plat7", True)][0])
        for t in TYPES:
            for d in (0.5, 1.0):
                self.logger.record(f"test/{t}_{d}", 0.5 * s[(t, d)][0] + 0.5 * min(1.0, s[(t, d)][1]))
        if s["note"] > e["meilleur"]:
            e.update(meilleur=float(s["note"]), bon=z)
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            self.ecrire("   -> meilleur modèle")
        e["mauvais"] = e["mauvais"] + 1 if s[("plat7", True)][0] < e["plat_ref"] - 0.25 else 0
        if e["mauvais"] >= 3 and e["bon"] and e["retours"] < 3:
            self.ecrire(f"!!! la marche sur sol plat se dégrade : retour à {e['bon']}")
            self.model.set_parameters(e["bon"], device="cpu")
            with open(vecnorm_de(e["bon"]), "rb") as f:
                vn = pickle.load(f)
            venv.obs_rms, venv.ret_rms = vn.obs_rms, vn.ret_rms
            e.update(mauvais=0, retours=e["retours"] + 1)
            self.lr0 *= 0.5
            self.model.save(z)
            venv.save(vecnorm_de(z))
        with open(etat_de(z) + ".tmp", "w", encoding="utf-8") as f:
            json.dump(e, f)
        os.replace(etat_de(z) + ".tmp", etat_de(z))              # écrit en dernier : checkpoint complet


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--ouvriers", type=int, default=os.cpu_count() or 4, help="processus de simulation (1 par coeur)")
    ap.add_argument("--out", default="runs/marche_v17")
    ap.add_argument("--fin", default="2026-12-29T08:00", help="heure de Paris")
    ap.add_argument("--base", default="modeles/marche_v16_106M.zip")
    ap.add_argument("--auto", action="store_true", help="reprendre au dernier checkpoint complet")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    # 26/12 : avec 512 pas x 16, deux collectes ne s'accordaient qu'à 1 % sur la direction du gradient (bruit) -> plateau
    ap.add_argument("--n_steps", type=int, default=2048, help="pas par environnement et par collecte")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--bruit_tenu", type=float, default=0.5, help="part du bruit d'exploration tenue ~0,5 s")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--essais", type=int, default=6, help="essais par terrain et difficulté à chaque test")
    ap.add_argument("--max_pas", type=float, default=5_000 * M)
    args = ap.parse_args()
    fin = datetime.datetime.fromisoformat(args.fin).replace(tzinfo=ZoneInfo("Europe/Paris")).timestamp()
    if fin - time.time() < 60:
        print("heure de fin déjà passée")
        sys.exit(0)
    print(f"fin dans {(fin - time.time()) / 3600:.1f} h", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("marche_env_v17\n")
    reprise, etat = (dernier_complet(args.out) if args.auto else None), None
    venv = VecOuvriers("marche_rapide", "MarcheEnvRapide", dict(dr=True, niveau=1.0, n_envs=args.envs), args.envs,
                       args.ouvriers, n_max=args.n_steps, graine=args.graine + (int(time.time()) % 10_000 if reprise else 0))
    if reprise:
        venv = VecNormalize.load(vecnorm_de(reprise), venv)
        venv.training = True
        model = PPOParallele.load(reprise, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr, "n_steps": args.n_steps,
                                                    "batch_size": args.batch, "target_kl": args.kl})
        with open(etat_de(reprise), encoding="utf-8") as f:
            etat = json.load(f)
        print("reprise :", reprise, flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        symetriser_normalisation(venv)
        model = PPOParallele(PolitiqueAsym, venv, n_steps=args.n_steps, batch_size=args.batch, n_epochs=5, learning_rate=args.lr,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, target_kl=args.kl,
                    seed=args.graine,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[512, 256]), n_acteur=V.N_ACTEUR,
                                       activation_fn=torch.nn.ELU, log_std_init=-2.3, lambda_sym=1.0, lambda_sym_v=0.5),
                    tensorboard_log="runs", verbose=1, device="cpu")
        greffer(args.base, model, venv)
        print("greffé depuis", args.base, flush=True)
    model.bruit_tenu = args.bruit_tenu
    model.lr_mult = (etat or {}).get("lr_mult", 0.2)
    pilote = Pilote(args.out, fin, args.lr, etat, args.base, args.essais)
    model.learn(total_timesteps=int(args.max_pas), callback=[Journal(), pilote],
                tb_log_name=os.path.basename(os.path.normpath(args.out)), reset_num_timesteps=not reprise)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out, flush=True)
    venv.close()
