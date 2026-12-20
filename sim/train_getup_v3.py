"""
train_getup_v3.py — entraîne le RELEVAGE v3 de zéro (getup_env_v3.py : recette getup_filtre + servo réel).

PPO comme getup_filtre (train.py) : n_steps 512, 4 mini-lots par mise à jour, 5 époques, lr 2e-4 constant, ent_coef 0,
log_std initial -0,5, VecNormalize obs + récompense. Ajouts :
  - critique asymétrique (politique_asym.py) : l'acteur ne voit que les 54 mesures du robot ;
  - PLANCHER d'exploration : std >= 0,35 pendant la 1re moitié du run, puis descend à 0,10 à la fin (--plancher).
    (getup_filtre n'a appris qu'à travers 5 reprises qui remettaient chaque fois std à 0,5 ; le v2 de zéro
    a fini à std 0,04, exploration morte) ;
  - tests réguliers sans fenêtre (nominal + randomisé, mêmes départs), meilleur modèle, réussite par départ.
  - aucune préférence de symétrie (se relever est asymétrique par nature).

Usage (depuis sim/) :
  python train_getup_v3.py --envs 16 --steps 60000000 --out runs/getup_v3
  python train_getup_v3.py --envs 16 --resume runs/getup_v3/ppo_30000000_steps.zip --steps 30000000 --out runs/getup_v3
Suivre : tensorboard --logdir runs   (rew/*, releve/*, test/*, train/std)
"""
import argparse
import os
import re
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import getup_env_v3 as E
from getup_env_v3 import RelevageEnvV3
from politique_asym import PolitiqueAsym

DEPARTS_TEST = ["dos", "ventre", "aleatoire", "chute"]
GRAINES_TEST = 5                       # par type de départ -> 20 essais nominal + 20 randomisés
THREADS_MAJ = 4
STD_PLANCHER = (0.35, 0.10)            # début -> fin (2e moitié). Avec le filtre (alpha 0,5), le bruit qui atteint la
                                       # consigne vaut ~0,58 x std. 0,15 -> politique figée à genoux dès 3 M (run du 20/12)


def evaluer(model, obs_rms, eps, clip, dr, graine0=31_000):
    """Relevage sur des départs fixes ; renvoie (réussite, temps moyen, choc moyen, détail par départ)."""
    env = RelevageEnvV3(dr=dr, **E.config_depuis_obs(obs_rms.mean.shape[0]))
    pol = lambda o: model.predict(np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)
                                  .astype(np.float32), deterministic=True)[0]
    ok, temps, chocs, detail = 0, [], [], {}
    for i, dep in enumerate(DEPARTS_TEST):
        r = 0
        for k in range(GRAINES_TEST):
            obs, _ = env.reset(seed=graine0 + 100 * i + k, options={"depart": dep})
            for _ in range(E.EP_LEN):
                obs, _, _, _, info = env.step(pol(obs))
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
    """Termes de récompense, réussite par type de départ, symétrie, durées -> TensorBoard."""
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
        return True

    def _on_rollout_start(self):
        torch.set_num_threads(1)               # collecte : les cœurs aux environnements
        t = time.time()
        if getattr(self, "_t_fin", None):
            self.logger.record("temps/maj_s", t - self._t_fin)
        self._t_debut = t

    def _on_rollout_end(self):
        torch.set_num_threads(THREADS_MAJ)     # mise à jour du réseau : PyTorch prend les cœurs
        self._t_fin = time.time()
        self.logger.record("temps/collecte_s", self._t_fin - self._t_debut)
        for k in self.s:
            self.logger.record(k, self.s[k] / self.n[k])
        pol = self.model.policy
        if hasattr(pol, "lire_stats_sym"):
            for k, v in pol.lire_stats_sym().items():
                self.logger.record(f"sym/{k}", v)
        self.s, self.n = {}, {}


class PlancherStd(BaseCallback):
    """Empêche l'exploration de mourir : log_std >= log(plancher), plancher fonction de l'avancement du run."""
    def __init__(self, total, deja=0):
        super().__init__()
        self.total, self.deja = total, deja

    def plancher(self):
        x = (self.num_timesteps - self.deja) / max(self.total, 1)          # 0 -> 1 sur ce run
        a, b = STD_PLANCHER
        return a if x < 0.5 else a + (b - a) * min(1.0, (x - 0.5) / 0.5)

    def _on_rollout_start(self):
        p = self.plancher()
        with torch.no_grad():
            self.model.policy.log_std.clamp_(min=float(np.log(p)))
        self.logger.record("train/std_plancher", p)

    def _on_step(self):
        return True


class RampeForce(BaseCallback):
    """Budget de couple réaliste (getup_env_v3.regler_force) : de 0 à 1 sur `rampe` pas, ou d'emblée si rampe = 0."""
    def __init__(self, rampe, deja=0):
        super().__init__()
        self.rampe, self.deja = rampe, deja

    def _on_rollout_start(self):
        x = 1.0 if self.rampe <= 0 else min(1.0, (self.num_timesteps - self.deja) / self.rampe)
        self.training_env.env_method("regler_force", x)
        self.logger.record("curriculum/force_reelle", x)

    def _on_step(self):
        return True


class Test(BaseCallback):
    """Test régulier (nominal + randomisé) et meilleur modèle (réussite, puis temps de relevage)."""
    def __init__(self, out, tous_les):
        super().__init__()
        self.out, self.tous_les = out, tous_les
        self.prochain, self.meilleur = None, (-1.0, 0.0)
        try:
            with open(os.path.join(out, "meilleur.txt"), encoding="utf-8") as f:
                self.meilleur = (float(re.search(r"score ([0-9.]+)", f.read()).group(1)), 0.0)
        except (OSError, AttributeError, ValueError):
            pass

    def _on_step(self):
        if self.prochain is None:
            self.prochain = self.num_timesteps + self.tous_les
        if self.num_timesteps < self.prochain:
            return True
        self.prochain += self.tous_les
        venv = self.model.get_env()
        t0 = time.time()
        rms, eps, clip = venv.obs_rms, venv.epsilon, venv.clip_obs
        s_nom, t_nom, c_nom, d_nom = evaluer(self.model, rms, eps, clip, False)
        s_dr, t_dr, c_dr, d_dr = evaluer(self.model, rms, eps, clip, True)
        score = 0.5 * (s_nom + s_dr)
        for k, v in (("score", score), ("reussite_nominal", s_nom), ("temps_nominal_s", t_nom),
                     ("choc_nominal_N", c_nom), ("reussite_dr", s_dr), ("temps_dr_s", t_dr), ("choc_dr_N", c_dr)):
            if not np.isnan(v):
                self.logger.record("test/" + k, v)
        ligne = (f"{self.num_timesteps:>12,} pas  score {score:.3f}  nominal {s_nom:.2f} en {t_nom:.2f} s "
                 f"(choc {c_nom:.0f} N) {d_nom}  |  randomisé {s_dr:.2f} en {t_dr:.2f} s (choc {c_dr:.0f} N) {d_dr}"
                 f"  |  std {float(torch.exp(self.model.policy.log_std.detach()).mean()):.3f}  [{time.time() - t0:.0f} s]")
        print("TEST", ligne, flush=True)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")
        cle = (score, -t_dr if score > 0 and not np.isnan(t_dr) else 0.0)
        if cle > self.meilleur:
            self.meilleur = cle
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            with open(os.path.join(self.out, "meilleur.txt"), "w", encoding="utf-8") as f:
                f.write(ligne + "\n")
            print("  -> nouveau meilleur modèle", flush=True)
        return True


def vecnorm_de(z):
    base = os.path.dirname(z)
    if z.endswith("best_model.zip"):
        return os.path.join(base, "best_vecnormalize.pkl")
    if z.endswith("final.zip"):
        return os.path.join(base, "vecnormalize.pkl")
    return z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")


if __name__ == "__main__":                 # obligatoire avec SubprocVecEnv
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/getup_v3")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--threads_maj", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--test_tous_les", type=int, default=5_000_000)
    ap.add_argument("--ckpt_tous_les", type=int, default=5_000_000)
    ap.add_argument("--std", type=float, default=None, help="reprise : relancer l'exploration à cet écart-type")
    ap.add_argument("--plancher", default=None, help="plancher de std 'début,fin' (défaut 0.35,0.10)")
    ap.add_argument("--rampe_force", type=float, default=0.0,
                    help="pas pour passer au couple réaliste (2,9 N·m) ; 0 = d'emblée")
    args = ap.parse_args()
    THREADS_MAJ = args.threads_maj
    if args.plancher:
        STD_PLANCHER = tuple(float(x) for x in args.plancher.split(","))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write("getup_env_v3\n")
    nom_run = os.path.basename(os.path.normpath(args.out))

    kwargs = dict(dr=True)
    if args.resume:                        # même observation que le modèle repris (54, ou 42 : run sans filtre)
        import pickle
        with open(vecnorm_de(args.resume), "rb") as f:
            kwargs.update(E.config_depuis_obs(pickle.load(f).obs_rms.mean.shape[0]))
        print("environnement :", kwargs, "(filtre alpha", E.ALPHA, ")")
    venv = make_vec_env(RelevageEnvV3, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv, env_kwargs=kwargs)
    deja = 0
    if args.resume:
        m = re.search(r"ppo_(\d+)_steps", args.resume)
        deja = int(m.group(1)) if m else 0
        venv = VecNormalize.load(vecnorm_de(args.resume), venv)
        venv.training = True
        model = PPO.load(args.resume, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
        deja = deja or int(model.num_timesteps)
        if args.std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(args.std)))
        print(f"reprise : {args.resume} ({deja:,} pas)")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            PolitiqueAsym, venv,
            n_steps=512, batch_size=128 * args.envs, n_epochs=5,      # 4 mini-lots (getup_filtre : 4096 / 1024)
            learning_rate=args.lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=1.0,
            policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[512, 256]), n_acteur=E.N_ACTEUR,
                               activation_fn=torch.nn.ELU, log_std_init=-0.5,
                               lambda_sym=0.0, lambda_sym_v=0.0),          # pas de perte miroir
            tensorboard_log="runs", verbose=1, device="cpu",
        )

    ckpt = CheckpointCallback(save_freq=max(args.ckpt_tous_les // args.envs, 1), save_path=args.out,
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps,
                callback=[Journal(), PlancherStd(args.steps, deja), RampeForce(args.rampe_force, deja), ckpt,
                          Test(args.out, args.test_tous_les)],
                tb_log_name=nom_run, reset_num_timesteps=not args.resume)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out)
