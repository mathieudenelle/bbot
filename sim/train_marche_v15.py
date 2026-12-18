"""
train_marche_v15.py — entraînement de la marche v15 (marche_env_v15.py : pas de rattrapage + poussées
progressives) avec la préférence de symétrie de politique_sym.py. Même logique que train_marche_v14.py, plus :
  - --lr : learning rate de départ (décroît jusqu'à 25 % de cette valeur), utile en reprise (défaut 2e-4,
    conseillé 1e-4 pour affiner un modèle déjà entraîné)
  - --std : relance l'exploration en reprise (écart-type d'action ; v14b à 80 M était à 0,04-0,09), optionnel
  - --niveau_poussee : niveau de départ du curriculum de poussées (0 -> 2 N max, 1 -> 5 N max)
  - meilleur modèle : seulement une fois la randomisation au maximum (sinon le modèle d'avant la
    randomisation reste « meilleur » pour toujours, comme en v14b) ; le test avec randomisation utilise les
    poussées complètes (jusqu'à 5 N) pour rester comparable entre versions
  - TensorBoard : curriculum/niveau_poussee

Garde-fous :
  - checkpoints tous les 2 M pas (+ stats de normalisation)
  - TEST FIXE tous les 2 M pas (7 commandes : sur place, avant lent/rapide, arrière, côté, virages),
    sans randomisation puis avec dès qu'elle est active -> sauvegarde du MEILLEUR modèle
    (best_model.zip + best_vecnormalize.pkl + meilleur.txt) : même si la fin du run se dégrade, le
    meilleur est gardé
  - learning rate décroissant (2e-4 -> 5e-5), target_kl 0,02 (mises à jour bornées)
  - curriculum de commande et montée de la randomisation gérés dans l'environnement

Usage (depuis sim/) :
  # v16 : servo réel (modèle BAM mesuré au banc), reprise du meilleur v15
  python train_marche_v15.py --env v16 --envs 16 --resume runs/marche_v15/ppo_90000000_steps.zip --steps 30000000 --lr 1e-4 --out runs/marche_v16
  # affiner v14b (80 M) : 30 M pas de plus, LR réduit
  python train_marche_v15.py --envs 16 --resume runs/marche_v14b/ppo_80000000_steps.zip --steps 30000000 --lr 1e-4
  (--std 0.12 relance l'exploration mais, testé le 14/12, ralentit la marche au début de la reprise :
   0,15 m/s -> 0,13 au lieu de 0,15 sans ; à n'utiliser que si le pas de rattrapage n'apparaît pas)
  # depuis zéro
  python train_marche_v15.py --envs 16
"""
import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from marche_env_v15 import MarcheEnv
from politique_sym import PolitiqueSym, symetriser_normalisation

COMMANDES_TEST = [(0.0, 0.0, 0.0), (0.08, 0.0, 0.0), (0.15, 0.0, 0.0), (-0.06, 0.0, 0.0),
                  (0.0, 0.04, 0.0), (0.10, 0.0, 0.40), (0.0, 0.0, -0.80)]
DUREE_TEST = 500          # 10 s par commande


LR0 = 2e-4                             # remplacé par --lr


def lr(progress_remaining):            # 1 -> 0 au fil du run
    return LR0 * (0.25 + 0.75 * progress_remaining)


class Journal(BaseCallback):
    """Moyenne de chaque terme de récompense + niveau du curriculum + intensité de la DR."""
    def __init__(self):
        super().__init__()
        self.s, self.n = {}, {}

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.get("termes", {}).items():
                self.s[k] = self.s.get(k, 0.0) + float(v)
                self.n[k] = self.n.get(k, 0) + 1
            for k in ("niveau", "intensite_dr", "niveau_poussee"):
                if k in info:
                    self.s["_" + k] = self.s.get("_" + k, 0.0) + float(info[k])
                    self.n["_" + k] = self.n.get("_" + k, 0) + 1
        return True

    def _on_rollout_end(self):
        for k in self.s:
            nom = f"curriculum/{k[1:]}" if k.startswith("_") else f"rew/{k}"
            self.logger.record(nom, self.s[k] / self.n[k])
        pol = self.model.policy
        if hasattr(pol, "lire_stats_sym"):
            for k, v in pol.lire_stats_sym().items():
                self.logger.record(f"sym/{k}", v)
        self.s, self.n = {}, {}


def evaluer(model, obs_rms, eps, clip, dr):
    """Score de 0 à 1 sur les commandes de test (suivi moyen, pénalisé si chute)."""
    env = MarcheEnv(dr=dr, niveau_poussee=1.0)     # test : poussées complètes, comparable entre versions
    scores, chutes = [], 0
    for i, cmd in enumerate(COMMANDES_TEST):
        obs, _ = env.reset(seed=10_000 + i, options={"cmd": cmd})
        s, n = 0.0, 0
        for t in range(DUREE_TEST):
            o = np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)
            a, _ = model.predict(o.astype(np.float32), deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            te = info["termes"]
            if "suivi_vx_vy" in te:
                s += 0.5 * (te["suivi_vx_vy"] / 1.5 + te["suivi_wz"] / 0.8)
                n += 1
            if term:
                chutes += 1
                break
        scores.append(s / DUREE_TEST)               # une chute coûte le reste de l'épisode
    env.close()
    return float(np.mean(scores)), chutes, scores


class Meilleur(BaseCallback):
    def __init__(self, out, tous_les):
        super().__init__()
        self.out, self.tous_les = out, tous_les
        self.prochain = None
        self.meilleur = -1.0
        try:                                   # reprise dans le même dossier : ne pas écraser un meilleur modèle
            import re
            with open(os.path.join(out, "meilleur.txt"), encoding="utf-8") as f:
                self.meilleur = float(re.search(r"score ([0-9.]+)", f.read()).group(1))
            print(f"meilleur score existant : {self.meilleur:.3f}")
        except (OSError, AttributeError, ValueError):
            pass

    def _on_step(self):
        if self.prochain is None:
            self.prochain = self.num_timesteps + self.tous_les
        if self.num_timesteps < self.prochain:
            return True
        self.prochain += self.tous_les
        venv = self.model.get_env()
        rms, eps, clip = venv.obs_rms, venv.epsilon, venv.clip_obs
        t0 = time.time()
        s_nom, ch_nom, det = evaluer(self.model, rms, eps, clip, dr=False)
        intens = float(np.mean(venv.get_attr("intensite")))
        if intens > 0:
            s_dr, ch_dr, _ = evaluer(self.model, rms, eps, clip, dr=True)
            score = 0.5 * s_nom + 0.5 * s_dr
        else:
            s_dr, ch_dr, score = float("nan"), 0, s_nom
        self.logger.record("test/score", score)
        self.logger.record("test/score_nominal", s_nom)
        self.logger.record("test/chutes_nominal", ch_nom)
        if intens > 0:
            self.logger.record("test/score_dr", s_dr)
            self.logger.record("test/chutes_dr", ch_dr)
        ligne = (f"{self.num_timesteps:>11,} pas  score {score:.3f}  (nominal {s_nom:.3f}, "
                 f"{ch_nom} chute(s) ; DR {s_dr:.3f}, {ch_dr} chute(s) ; intensité DR {intens:.2f})  "
                 f"détail {np.round(det, 2).tolist()}  [{time.time() - t0:.0f} s]")
        print("TEST", ligne)
        with open(os.path.join(self.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")
        if intens >= 1.0 and score > self.meilleur:      # comparable seulement à randomisation pleine
            self.meilleur = score
            self.model.save(os.path.join(self.out, "best_model"))
            venv.save(os.path.join(self.out, "best_vecnormalize.pkl"))
            with open(os.path.join(self.out, "meilleur.txt"), "w", encoding="utf-8") as f:
                f.write(ligne + "\n")
            print("  -> nouveau meilleur modèle sauvegardé")
        return True


if __name__ == "__main__":   # OBLIGATOIRE sous Windows (sous-processus)
    # 1 seul thread PyTorch dans le processus principal : sinon il se bat avec les 8 environnements pour
    # les cœurs, et chaque pas attend le calcul du réseau (mesuré : 0,45 -> 0,28 ms par pas)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/marche_v15")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--test_tous_les", type=int, default=2_000_000)
    ap.add_argument("--ckpt_tous_les", type=int, default=2_000_000)
    ap.add_argument("--lambda_sym", type=float, default=None, help="poids de la perte miroir (défaut 1 ; 0 = sans)")
    ap.add_argument("--lambda_sym_v", type=float, default=None, help="poids miroir de la valeur (défaut 0,5)")
    ap.add_argument("--lr", type=float, default=2e-4, help="learning rate de départ")
    ap.add_argument("--std", type=float, default=None, help="reprise : relancer l'exploration à cet écart-type")
    ap.add_argument("--niveau_poussee", type=float, default=0.5, help="curriculum de poussées au départ (0-1)")
    ap.add_argument("--env", default="v15", choices=["v15", "v16"],
                    help="v16 = v15 avec le servo STS3215 mesuré au banc (marche_env_v16.py)")
    args = ap.parse_args()
    LR0 = args.lr
    import importlib
    MarcheEnv = importlib.import_module("marche_env_" + args.env).MarcheEnv
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write(f"marche_env_{args.env}\n")  # lu par eval_marche / voir_marche / piloter
    nom_run = os.path.basename(os.path.normpath(args.out))

    deja = 0
    if args.resume:
        import re
        m = re.search(r"ppo_(\d+)_steps", args.resume)
        deja = int(m.group(1)) if m else 0
    # reprise : la randomisation et le curriculum repartent où ils en étaient
    env_kwargs = dict(pas_total=deja // args.envs, niveau=1.0 if deja else 0.5, n_envs=args.envs,
                      niveau_poussee=args.niveau_poussee)
    venv = make_vec_env(MarcheEnv, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv,
                        env_kwargs=env_kwargs)

    if args.resume:
        if args.resume.endswith("best_model.zip"):
            pkl = os.path.join(os.path.dirname(args.resume), "best_vecnormalize.pkl")
        elif args.resume.endswith("final.zip"):
            pkl = os.path.join(os.path.dirname(args.resume), "vecnormalize.pkl")
        else:
            pkl = args.resume.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
        venv = VecNormalize.load(pkl, venv)
        venv.training = True
        model = PPO.load(args.resume, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"learning_rate": lr, "lr_schedule": lr, "target_kl": 0.02})
        symetriser_normalisation(venv)
        for k in ("lambda_sym", "lambda_sym_v"):        # changer la préférence en reprise (gardé dans les .zip)
            if getattr(args, k) is not None:
                setattr(model.policy, k, getattr(args, k))
                model.policy_kwargs[k] = getattr(args, k)
        if args.std is not None:                         # relancer l'exploration (même valeur G/D : symétrique)
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(args.std)))
        print(f"reprise : {args.resume} ({deja:,} pas) + {pkl} | lr {args.lr:g}"
              + (f" | exploration relancée à {args.std}" if args.std is not None else ""))
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        symetriser_normalisation(venv)
        model = PPO(
            PolitiqueSym, venv,
            n_steps=512, batch_size=1024, n_epochs=5,
            learning_rate=lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=1.0, target_kl=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[256, 128]),
                               activation_fn=torch.nn.ELU, log_std_init=-1.0,
                               lambda_sym=1.0 if args.lambda_sym is None else args.lambda_sym,
                               lambda_sym_v=0.5 if args.lambda_sym_v is None else args.lambda_sym_v,
                               max_grad_norm_sym=1.0),
            tensorboard_log="runs", verbose=1, device="cpu",
        )

    ckpt = CheckpointCallback(save_freq=max(args.ckpt_tous_les // args.envs, 1), save_path=args.out,
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps,
                callback=[Journal(), ckpt, Meilleur(args.out, args.test_tous_les)],
                tb_log_name=nom_run, reset_num_timesteps=not args.resume)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("terminé ->", args.out)
    print(f"perte miroir : lambda {model.policy.lambda_sym} (actions), {model.policy.lambda_sym_v} (valeur)")
