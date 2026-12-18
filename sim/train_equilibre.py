"""
train_equilibre.py — EXPÉRIENCE : rester IMMOBILE et ne pas tomber, à l'arrêt, sous des poussées.
  --env v6 (défaut) : equilibre_env_v6.py = v5, mais le pas est appris d'abord SANS randomisation (aide 1 -> 0
                      sur 0-16 M), puis la randomisation monte de 0 à 1 (16-28 M), puis complète jusqu'à la fin
  --env v5          : equilibre_env_v5.py = v4 + « petites roues » : après une poussée forte, la correction d'une
                      démonstration de pas (demos_pas.py, dossier runs/demos_pas) est ajoutée aux actions, avec une
                      aide qui passe de 1 à 0 (pleine 4 M pas, puis baisse sur 16 M). Le test mesure le robot seul.
  --env v4          : equilibre_env_v4.py = v3 + 30 % de poussées dures (4-8 N) + guide qui ne punit plus le fait
                      de lever un pied + bonus quand le pied se rapproche du point de capture
  --env v3          : equilibre_env_v3.py, environnement minimal depuis zéro (pas de démarche de base, d'horloge,
                      de commande ni de rattrapage ; 36 observations), guidé vers le pas par le point de capture
  --env v2          : equilibre_env_v2.py (sur la base de la marche v15, 42 observations)
  (v1 = equilibre_env.py, « ne pas tomber » seul -> reculait sans fin ; script v1 : train_equilibre_v1.bak.py) Même PPO, même préférence de symétrie, mêmes garde-fous que
train_marche_v15.py (checkpoints, LR décroissant, target_kl, meilleur modèle à randomisation pleine).

TEST tous les 2 M pas, sans puis avec randomisation (robot, latence, IMU) :
  - 0 N : 8 essais de 10 s sans poussée, réussi si pas de chute ET moins de 5 cm de déplacement ;
  - poussées de 0,1 s sur le torse, 8 directions x 3, 4, 5, 6, 7, 8, 10 N : réussi si pas de chute ET de nouveau
    immobile (vitesse < 5 cm/s) 3 s après.
Score = part des essais réussis. « détail » = réussite pour 0 N puis pour chaque force.

  --env v7          : equilibre_env_v7.py = v6 + CRITIQUE PRIVILÉGIÉ (acteur-critique asymétrique, politique_asym.py)
                      + historique de 3 trames pour l'acteur + impulsions 1-8 N sans curriculum + petites forces
                      continues tête/pieds. Départ de zéro (obs 160, incompatible avec les anciens runs).

  --env v7b         : equilibre_env_v7b.py = v7 avec 60 % des impulsions dans l'axe avant/arrière du robot ;
                      se reprend depuis un modèle v7 (même observation). En reprise v7/v7b : PAS d'aide et
                      randomisation complète (le calendrier compte depuis le début du run d'origine).

  --env v7c         : equilibre_env_v7c.py = v7b avec une latence réaliste au pas physique (0-14 ms + gigue,
                      au lieu de 0/20/40 ms) ; se reprend depuis un modèle v7/v7b.

  --env v8          : equilibre_env_v8.py = v7c avec l'actionneur STS3215 12 V MESURÉ au banc (modèle BAM :
                      kp 73, couple 6,4 N·m, armature 0,028, f.c.é.m., limiteur 4,94 rad/s, délai firmware 4 ms) ;
                      se reprend depuis un modèle v7/v7b/v7c.

Usage (depuis sim/) :
  python train_equilibre.py --envs 16 --env v8 --resume runs/equilibre_v7c/ppo_98000000_steps.zip --steps 30000000 --lr 2e-4 --out runs/equilibre_v8
  python train_equilibre.py --envs 16 --env v7c --resume runs/equilibre_v7b/best_model.zip --steps 30000000 --lr 2e-4 --out runs/equilibre_v7c
  python train_equilibre.py --envs 16 --env v7b --resume runs/equilibre_v7/ppo_52000000_steps.zip --steps 30000000 --lr 1e-4 --std 0.15 --out runs/equilibre_v7b
  python train_equilibre.py --envs 16 --env v7 --steps 80000000 --out runs/equilibre_v7    # v7, de zéro
  python train_equilibre.py --envs 16 --resume runs/equilibre_v3/ppo_30000000_steps.zip --steps 40000000 --lr 1e-4 --std 0.12
                                                              # v6 en partant de v3 (sait déjà tenir immobile)
  python train_equilibre.py --envs 16 --env v5 --resume runs/equilibre_v3/ppo_30000000_steps.zip --steps 30000000 --lr 1e-4 --std 0.12 --out runs/equilibre_v5
  python train_equilibre.py --envs 16 --env v4 --resume runs/equilibre_v3/ppo_30000000_steps.zip --steps 30000000 --lr 1e-4 --std 0.15 --out runs/equilibre_v4
  python train_equilibre.py --envs 16 --env v3 --out runs/equilibre_v3   # v3
  python train_equilibre.py --envs 16 --env v2 --resume runs/marche_v15/ppo_90000000_steps.zip --steps 20000000 --lr 1e-4 --out runs/equilibre_v2_marche
  --sans_regul (v2) : retire douceur / effort de la récompense
Voir : python piloter.py --run runs/equilibre_v6   ;   tester : python eval_equilibre.py --run runs/equilibre_v6   (commande toujours nulle ; poussées automatiques toutes les 1 à 3 s)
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

MarcheEnv = None                      # choisi par --env (equilibre_env_v3 ou equilibre_env_v2)
from politique_sym import PolitiqueSym, symetriser_normalisation

FORCES_TEST = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]     # N, 0,1 s sur le torse
DIRECTIONS_TEST = 8
DUREE_TEST = 150          # 3 s après la poussée
V_IMMOBILE = 0.05         # m/s : « de nouveau immobile »
DERIVE_MAX = 0.05         # m : déplacement max en 10 s sans poussée


LR0 = 2e-4                             # remplacé par --lr
THREADS_MAJ = 4                        # remplacé par --threads_maj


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
            for k in ("intensite_dr", "niveau_poussee", "aide"):
                if k in info:
                    self.s["_" + k] = self.s.get("_" + k, 0.0) + float(info[k])
                    self.n["_" + k] = self.n.get("_" + k, 0) + 1
        return True

    def _on_rollout_start(self):
        torch.set_num_threads(1)               # collecte : les cœurs aux 16 environnements

    def _on_rollout_end(self):
        torch.set_num_threads(THREADS_MAJ)     # mise à jour du réseau : environnements à l'arrêt, PyTorch prend les cœurs
        for k in self.s:
            nom = f"curriculum/{k[1:]}" if k.startswith("_") else f"rew/{k}"
            self.logger.record(nom, self.s[k] / self.n[k])
        pol = self.model.policy
        if hasattr(pol, "lire_stats_sym"):
            for k, v in pol.lire_stats_sym().items():
                self.logger.record(f"sym/{k}", v)
        self.s, self.n = {}, {}


def evaluer(model, obs_rms, eps, clip, dr):
    """Part des essais réussis : sans poussée (immobile 10 s), puis 8 directions x FORCES_TEST."""
    env = MarcheEnv(dr=dr, poussees_auto=False)
    pol = lambda o: model.predict(np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)
                                  .astype(np.float32), deterministic=True)[0]
    tenues, chutes = [], 0
    ok = 0                                                      # 0 N : immobile 10 s
    for k in range(DIRECTIONS_TEST):
        obs, _ = env.reset(seed=19_000 + k)
        for t in range(50):
            obs, _, term, _, _ = env.step(pol(obs))
        p0, tombe = env.d.qpos[:2].copy(), bool(term)
        for t in range(500):
            if tombe:
                break
            obs, _, term, _, _ = env.step(pol(obs))
            tombe = bool(term)
        chutes += tombe
        ok += (not tombe) and float(np.linalg.norm(env.d.qpos[:2] - p0)) < DERIVE_MAX
    tenues.append(ok / DIRECTIONS_TEST)
    for fi, F in enumerate(FORCES_TEST):
        ok = 0
        for k in range(DIRECTIONS_TEST):
            obs, _ = env.reset(seed=20_000 + 100 * fi + k)
            for t in range(50):                                 # 1 s pour se poser
                obs, _, term, _, _ = env.step(pol(obs))
            R = env.d.xmat[env.torse].reshape(3, 3)
            ang = 2 * np.pi * k / DIRECTIONS_TEST
            f = R @ np.array([F * np.cos(ang), F * np.sin(ang), 0.0])
            f[2] = 0.0
            tombe, v = bool(term), []
            for t in range(DUREE_TEST + 5):
                if tombe:
                    break
                env.d.xfrc_applied[env.torse, :3] = f if t < 5 else 0.0
                obs, _, term, _, _ = env.step(pol(obs))
                tombe = bool(term)
                v.append(float(np.linalg.norm(env.d.qvel[:2])))
            env.d.xfrc_applied[env.torse, :3] = 0.0
            chutes += tombe
            ok += (not tombe) and float(np.mean(v[-25:])) < V_IMMOBILE
        tenues.append(ok / DIRECTIONS_TEST)
    env.close()
    return float(np.mean(tenues)), chutes, tenues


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
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/equilibre_v6")
    ap.add_argument("--env", default="v6", choices=["v2", "v3", "v4", "v5", "v6", "v7", "v7b", "v7c", "v8"])
    ap.add_argument("--sans_guide", action="store_true", help="v3 : sans la récompense du point de capture")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--test_tous_les", type=int, default=2_000_000)
    ap.add_argument("--ckpt_tous_les", type=int, default=2_000_000)
    ap.add_argument("--lambda_sym", type=float, default=None, help="poids de la perte miroir (défaut 1 ; 0 = sans)")
    ap.add_argument("--lambda_sym_v", type=float, default=None, help="poids miroir de la valeur (défaut 0,5)")
    ap.add_argument("--lr", type=float, default=2e-4, help="learning rate de départ")
    ap.add_argument("--threads_maj", type=int, default=4, help="threads PyTorch pendant la mise à jour du réseau")
    ap.add_argument("--std", type=float, default=None, help="reprise : relancer l'exploration à cet écart-type")
    ap.add_argument("--niveau_poussee", type=float, default=0.0, help="curriculum de poussées au départ (0 = 3 N, 1 = 10 N)")
    ap.add_argument("--sans_regul", action="store_true", help="retire douceur / effort de la récompense")
    args = ap.parse_args()
    LR0 = args.lr
    THREADS_MAJ = args.threads_maj
    import importlib
    module_env = "equilibre_env_" + args.env
    MarcheEnv = importlib.import_module(module_env).MarcheEnv
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env.txt"), "w", encoding="utf-8") as f:
        f.write(module_env + "\n")          # lu par eval_marche / voir_marche / piloter
    nom_run = os.path.basename(os.path.normpath(args.out))

    deja = 0
    if args.resume:
        import re
        m = re.search(r"ppo_(\d+)_steps", args.resume)
        deja = int(m.group(1)) if m else 0
        if not m:                            # best_model.zip / final.zip : lire le compteur dans le modèle
            from stable_baselines3.common.save_util import load_from_zip_file
            donnees, _, _ = load_from_zip_file(args.resume, device="cpu",
                                               custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
            deja = int(donnees.get("num_timesteps", 0))
    # reprise : la randomisation et le curriculum repartent où ils en étaient
    env_kwargs = dict(pas_total=deja // args.envs, niveau=1.0 if deja else 0.5, n_envs=args.envs,
                      niveau_poussee=args.niveau_poussee,
                      **(dict(guide=not args.sans_guide) if args.env in ("v3", "v4", "v5", "v6", "v7", "v7b", "v7c", "v8") else dict(regul=not args.sans_regul)),
                      **(dict(pas_debut_aide=deja) if args.env in ("v5", "v6") else {}),
                      **(dict(pas_debut_aide=0) if args.env in ("v7", "v7b", "v7c", "v8") else {}))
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
        politique, archi, extra = PolitiqueSym, dict(pi=[256, 128], vf=[256, 128]), {}
        if args.env in ("v7", "v7b", "v7c", "v8"): # acteur-critique asymétrique : critique plus large, voit tout
            from politique_asym import PolitiqueAsym, N_ACTEUR
            politique, archi, extra = PolitiqueAsym, dict(pi=[256, 128], vf=[512, 256]), dict(n_acteur=N_ACTEUR)
        model = PPO(
            politique, venv,
            n_steps=512, batch_size=1024, n_epochs=5,
            learning_rate=lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=1.0, target_kl=0.02,
            policy_kwargs=dict(net_arch=archi, **extra,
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
