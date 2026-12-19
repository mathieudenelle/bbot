"""
train_getup_v2.py — entraîne le RELEVAGE v2 de zéro (getup_env_v2.py : servo réel, curriculum, critique asymétrique).

PPO (stable-baselines3) + acteur-critique asymétrique + préférence de symétrie (politique_asym.py) +
normalisation symétrique. Pensé pour tourner sans écran sur le serveur (voir serveur/README.md).

Usage (depuis sim/) :
  python train_getup_v2.py --envs 4 --steps 100000000 --out runs/getup_v2            # de zéro (serveur : 4 coeurs)
  python train_getup_v2.py --envs 8 --resume runs/getup_v2/ppo_60000000_steps.zip --steps 60000000 --out runs/getup_v2
Suivre : tensorboard --logdir runs   (courbes rew/*, releve/*, curriculum/*, test/*)
Voir   : python voir_getup_v2.py --run runs/getup_v2            (sur le PC, avec écran)
Tester : python eval_getup_v2.py --run runs/getup_v2 --zip runs/getup_v2/best_model.zip

Calendrier (pas totaux) : robot nominal et régularisation faible au début ; randomisation 15 -> 30 M ;
régularisation 10 -> 40 M. Aide verticale et vitesse max baissent à chaque relevage réussi (par environnement).
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import getup_env_v2 as E
from getup_env_v2 import RelevageEnv
from politique_asym import PolitiqueAsym
from politique_sym import symetriser_normalisation

DEPARTS_TEST = ["dos", "ventre", "cote", "aleatoire", "chute"]
GRAINES_TEST = 4                       # par type de départ -> 20 essais nominal + 20 randomisés
LR0, THREADS_MAJ = 3e-4, 4


def lr(progress_remaining):            # 1 -> 0 au fil du run
    return LR0 * (0.2 + 0.8 * progress_remaining)


def evaluer(model, obs_rms, eps, clip, dr, beta, graine0=31_000):
    """Relevage sans aide, beta du moment ; renvoie (taux de réussite, temps moyen, choc moyen, détail par départ)."""
    env = RelevageEnv(dr=dr, aide=0.0, beta=beta, calendrier=False)
    pol = lambda o: model.predict(np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)
                                  .astype(np.float32), deterministic=True)[0]
    ok, temps, chocs, detail = 0, [], [], {}
    for i, dep in enumerate(DEPARTS_TEST):
        r = 0
        for k in range(GRAINES_TEST):
            obs, _ = env.reset(seed=graine0 + 100 * i + k, options={"depart": dep})
            for _ in range(E.EP_LEN):
                obs, _, _, tr, info = env.step(pol(obs))
            env.beta = beta                                   # le curriculum interne ne doit pas bouger en test
            r += env.releve
            chocs.append(info["choc_max"])
            if env.releve:
                temps.append(info["t_releve"])
        detail[dep] = r / GRAINES_TEST
        ok += r
    env.close()
    n = len(DEPARTS_TEST) * GRAINES_TEST
    return ok / n, (float(np.mean(temps)) if temps else float("nan")), float(np.mean(chocs)), detail


class Journal(BaseCallback):
    """Termes de récompense, réussite par type de départ, curriculum, symétrie -> TensorBoard."""
    def __init__(self):
        super().__init__()
        self.s, self.n = {}, {}

    def _ajouter(self, k, v):
        self.s[k] = self.s.get(k, 0.0) + float(v)
        self.n[k] = self.n.get(k, 0) + 1

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.get("termes", {}).items():
                self._ajouter("rew/" + k, v)
            if "releve" in info:
                self._ajouter("releve/tous", info["releve"])
                self._ajouter("releve/" + info["depart"], info["releve"])
                self._ajouter("releve/choc_max_N", info["choc_max"])
                if info["t_releve"] is not None:
                    self._ajouter("releve/temps_s", info["t_releve"])
                for k in ("aide", "beta", "intensite_dr", "k_regul"):
                    self._ajouter("curriculum/" + k, info[k])
                self._ajouter("curriculum/aide_" + info["depart"], info["aide"])
        return True

    def _on_rollout_start(self):
        torch.set_num_threads(1)               # collecte : les cœurs aux environnements
        t = time.time()
        if getattr(self, "_t_fin", None):      # durée de la mise à jour précédente du réseau
            self.logger.record("temps/maj_s", t - self._t_fin)
            print(f"[temps] collecte {self._t_collecte:.1f} s, mise à jour {t - self._t_fin:.1f} s", flush=True)
        self._t_debut = t

    def _on_rollout_end(self):
        torch.set_num_threads(THREADS_MAJ)     # mise à jour du réseau : PyTorch prend les cœurs
        self._t_fin = time.time()
        self._t_collecte = self._t_fin - self._t_debut
        self.logger.record("temps/collecte_s", self._t_collecte)
        for k in self.s:
            self.logger.record(k, self.s[k] / self.n[k])
        pol = self.model.policy
        if hasattr(pol, "lire_stats_sym"):
            for k, v in pol.lire_stats_sym().items():
                self.logger.record(f"sym/{k}", v)
        self.s, self.n = {}, {}


class Test(BaseCallback):
    """Test régulier sans aide (nominal + randomisé), meilleur modèle, état du curriculum pour la reprise."""
    def __init__(self, out, tous_les):
        super().__init__()
        self.out, self.tous_les = out, tous_les
        self.prochain, self.meilleur = None, (-1.0, 0.0)
        try:
            with open(os.path.join(out, "meilleur.txt"), encoding="utf-8") as f:
                txt = f.read()
            self.meilleur = (float(re.search(r"score ([0-9.]+)", txt).group(1)), 0.0)
            print(f"meilleur score existant : {self.meilleur[0]:.3f}")
        except (OSError, AttributeError, ValueError):
            pass

    def _on_step(self):
        if self.prochain is None:
            self.prochain = self.num_timesteps + self.tous_les
        if self.num_timesteps < self.prochain:
            return True
        self.prochain += self.tous_les
        venv = self.model.get_env()
        aides, betas = map(list, zip(*venv.env_method("etat_curriculum")))   # aides : un dict par environnement
        beta = float(np.mean(betas))
        aide_moy = float(np.mean([np.mean([v for k, v in a.items() if k != "debout"]) for a in aides]))
        with open(os.path.join(self.out, "curriculum.json"), "w", encoding="utf-8") as f:
            json.dump(dict(pas=int(self.num_timesteps), aide=aides,
                           beta=list(map(float, betas))), f)
        intens = float(np.clip((self.num_timesteps - E.DR_DEBUT) / (E.DR_PLEIN - E.DR_DEBUT), 0, 1))
        t0 = time.time()
        rms, eps, clip = venv.obs_rms, venv.epsilon, venv.clip_obs
        s_nom, t_nom, c_nom, d_nom = evaluer(self.model, rms, eps, clip, False, beta)
        if intens > 0:
            s_dr, t_dr, c_dr, d_dr = evaluer(self.model, rms, eps, clip, True, beta)
            score = 0.5 * (s_nom + s_dr)
        else:
            s_dr, t_dr, c_dr, d_dr, score = float("nan"), float("nan"), float("nan"), {}, s_nom
        for k, v in (("score", score), ("reussite_nominal", s_nom), ("temps_nominal_s", t_nom),
                     ("choc_nominal_N", c_nom), ("reussite_dr", s_dr), ("temps_dr_s", t_dr), ("choc_dr_N", c_dr)):
            if not np.isnan(v):
                self.logger.record("test/" + k, v)
        ligne = (f"{self.num_timesteps:>12,} pas  score {score:.3f}  nominal {s_nom:.2f} en {t_nom:.2f} s "
                 f"(choc {c_nom:.0f} N) {d_nom}  |  randomisé {s_dr:.2f} en {t_dr:.2f} s (choc {c_dr:.0f} N) {d_dr}"
                 f"  |  aide {aide_moy:.2f} beta {beta:.2f} DR {intens:.2f}  [{time.time() - t0:.0f} s]")
        print("TEST", ligne, flush=True)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")
        cle = (score, -(t_dr if intens > 0 else t_nom) if score > 0 else 0.0)
        if intens >= 1.0 and cle > self.meilleur:          # tests toujours sans aide ; comparable à DR pleine
            self.meilleur = cle
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            with open(os.path.join(self.out, "meilleur.txt"), "w", encoding="utf-8") as f:
                f.write(ligne + "\n")
            print("  -> nouveau meilleur modèle", flush=True)
        return True


if __name__ == "__main__":                 # obligatoire avec SubprocVecEnv (Windows, et propre sous Linux)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/getup_v2")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads_maj", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--test_tous_les", type=int, default=5_000_000)
    ap.add_argument("--ckpt_tous_les", type=int, default=5_000_000)
    ap.add_argument("--std", type=float, default=None, help="reprise : relancer l'exploration à cet écart-type")
    args = ap.parse_args()
    LR0, THREADS_MAJ = args.lr, args.threads_maj
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("getup_env_v2\n")
    nom_run = os.path.basename(os.path.normpath(args.out))

    deja, aides, betas = 0, [1.0] * args.envs, [1.0] * args.envs
    if args.resume:
        m = re.search(r"ppo_(\d+)_steps", args.resume)
        if m:
            deja = int(m.group(1))
        else:
            from stable_baselines3.common.save_util import load_from_zip_file
            donnees, _, _ = load_from_zip_file(args.resume, device="cpu",
                                               custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
            deja = int(donnees.get("num_timesteps", 0))
        try:                                   # état du curriculum au dernier test
            with open(os.path.join(os.path.dirname(args.resume), "curriculum.json"), encoding="utf-8") as f:
                c = json.load(f)
            aides = (c["aide"] * args.envs)[:args.envs]
            betas = (c["beta"] * args.envs)[:args.envs]
        except (OSError, KeyError, ValueError):
            aides, betas = [0.0] * args.envs, [E.BETA_MIN] * args.envs

    venv = make_vec_env(RelevageEnv, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(dr=True, pas_total=deja // args.envs, n_envs=args.envs))
    for i in range(args.envs):                 # curriculum propre à chaque environnement
        venv.env_method("regler_curriculum", aides[i], betas[i], indices=[i])

    if args.resume:
        pkl = (os.path.join(os.path.dirname(args.resume), "best_vecnormalize.pkl")
               if args.resume.endswith("best_model.zip") else
               os.path.join(os.path.dirname(args.resume), "vecnormalize.pkl")
               if args.resume.endswith("final.zip") else
               args.resume.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"))
        venv = VecNormalize.load(pkl, venv)
        venv.training = True
        model = PPO.load(args.resume, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": lr, "lr_schedule": lr})
        symetriser_normalisation(venv)
        if args.std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(args.std)))
        print(f"reprise : {args.resume} ({deja:,} pas), aide {np.mean([np.mean(list(x.values())) if isinstance(x, dict) else x for x in aides]):.2f}, beta {np.mean(betas):.2f}")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        symetriser_normalisation(venv)
        model = PPO(
            PolitiqueAsym, venv,
            n_steps=512, batch_size=2048, n_epochs=5,
            learning_rate=lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=1.0, target_kl=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[512, 256]), n_acteur=E.N_ACTEUR,
                               activation_fn=torch.nn.ELU, log_std_init=-0.5,
                               lambda_sym=1.0, lambda_sym_v=0.5, max_grad_norm_sym=1.0),
            tensorboard_log="runs", verbose=1, device="cpu",
        )

    ckpt = CheckpointCallback(save_freq=max(args.ckpt_tous_les // args.envs, 1), save_path=args.out,
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps, callback=[Journal(), ckpt, Test(args.out, args.test_tous_les)],
                tb_log_name=nom_run, reset_num_timesteps=not args.resume)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out)
