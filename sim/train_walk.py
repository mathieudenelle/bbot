"""
train_walk.py — entraînement RAPIDE de la marche sur proto_v3 (WalkEnv), pour tester.

Usage (depuis sim/) :
  python train_walk.py                         # 3 M pas, sans randomisation -> runs/walk_v3
  python train_walk.py --steps 1000000         # test encore plus court
  python train_walk.py --dr --out runs/walk_v3_dr --resume runs/walk_v3/final.zip   # affinage avec randomisation
Regarder pendant l'entraînement :
  python walk_env.py --run runs/walk_v3 --vx 0.2
"""
import argparse
import os

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from train import RewardTermsLogger      # logger rew/* déjà écrit (lit info["termes"])
from walk_env import WalkEnv

if __name__ == "__main__":   # OBLIGATOIRE sous Windows (sous-processus)
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default="runs/walk_v3")
    ap.add_argument("--dr", action="store_true", help="randomisation de domaine")
    ap.add_argument("--resume", default=None, help="checkpoint .zip à reprendre")
    args = ap.parse_args()
    run_name = os.path.basename(os.path.normpath(args.out))

    venv = make_vec_env(WalkEnv, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(randomize=args.dr))

    if args.resume:
        if args.resume.endswith("final.zip"):
            pkl = os.path.join(os.path.dirname(args.resume), "vecnormalize.pkl")
        else:
            pkl = args.resume.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
        venv = VecNormalize.load(pkl, venv)
        venv.training = True
        model = PPO.load(args.resume, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"target_kl": 0.02})
        model.policy.log_std.data.fill_(-1.0)
        print("reprise :", args.resume)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy", venv,
            n_steps=512, batch_size=1024, n_epochs=5,
            learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=1.0, target_kl=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[256, 128]),
                               activation_fn=torch.nn.ELU,
                               log_std_init=-1.0),        # action résiduelle : petit bruit (std ≈ 0,37)
            tensorboard_log="runs", verbose=1, device="cpu",
        )

    ckpt = CheckpointCallback(save_freq=max(500_000 // args.envs, 1), save_path=args.out,
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps, callback=[RewardTermsLogger(), ckpt],
                tb_log_name=run_name, reset_num_timesteps=not args.resume)
    model.save(f"{args.out}/final")
    venv.save(f"{args.out}/vecnormalize.pkl")
    print("fini ->", args.out)
