import argparse
import os
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from getup_env import GetupEnv

# Une entrée par tâche : classe d'env + réglages qui diffèrent
# (la marche et l'équilibre ont leurs propres scripts : train_marche*.py, train_equilibre.py)
TACHES = {
    # ent_coef > 0 : prime d'exploration, empêche std de s'effondrer avant d'avoir trouvé le relevage
    "getup": dict(env=GetupEnv, out="runs/getup", steps=10_000_000, log_std_init=-0.5, ent_coef=0.0),
}


class RewardTermsLogger(BaseCallback):
    """Logs the mean of each reward term to TensorBoard (rew/track, rew/progres...).
    Accepte les termes à la racine de info ou dans info["termes"] (GetupEnv)."""
    def __init__(self):
        super().__init__()
        self.sums, self.counts = {}, {}

    def _add(self, k, v):
        self.sums[k] = self.sums.get(k, 0.0) + float(v)
        self.counts[k] = self.counts.get(k, 0) + 1

    def _on_step(self):
        for info in self.locals["infos"]:                 # one info dict per parallel env
            for k, v in info.items():
                if k == "termes" and isinstance(v, dict):  # GetupEnv : termes groupés
                    for kk, vv in v.items():
                        self._add(kk, vv)
                elif isinstance(v, (float, np.floating)):  # termes à plat
                    self._add(k, v)
        return True

    def _on_rollout_end(self):
        for k in self.sums:
            self.logger.record(f"rew/{k}", self.sums[k] / self.counts[k])
        self.sums, self.counts = {}, {}


if __name__ == "__main__":   # REQUIRED on Windows: each subprocess re-imports this file
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TACHES, default="getup")
    ap.add_argument("--steps", type=int, default=None, help="défaut : selon la tâche")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--out", default=None, help="défaut : selon la tâche")
    ap.add_argument("--resume", default=None,
                    help="checkpoint .zip à reprendre (ex. runs/getup3/ppo_3000000_steps.zip)")
    args = ap.parse_args()

    t = TACHES[args.task]
    steps = args.steps or t["steps"]
    out = args.out or t["out"]
    run_name = os.path.basename(os.path.normpath(out))   # nom TensorBoard = nom du dossier

    # N robots in parallel, each in its own process -> N x more experience per second
    venv = make_vec_env(t["env"], n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv)

    if args.resume:
        # stats de normalisation du même checkpoint :
        #   ppo_N_steps.zip -> ppo_vecnormalize_N_steps.pkl   |   final.zip -> vecnormalize.pkl
        if args.resume.endswith("final.zip"):
            pkl = os.path.join(os.path.dirname(args.resume), "vecnormalize.pkl")
        else:
            pkl = args.resume.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
        venv = VecNormalize.load(pkl, venv)
        venv.training = True                       # continuer à mettre à jour les stats
        venv.action_space = venv.venv.action_space # le .pkl garde l'ancien espace (±1) -> prendre celui de l'env (±3)
        model = PPO.load(args.resume, env=venv, device="cpu", tensorboard_log="runs",
                         custom_objects={"ent_coef": t["ent_coef"],
                                         "action_space": venv.action_space,
                                         "target_kl": 0.02})
        # remet le bruit d'exploration à std = e^-0.7 ≈ 0.5 (il avait dérivé jusqu'à 1.8)
        model.policy.log_std.data.fill_(-0.7)
        print(f"reprise : {args.resume} + {pkl}  (ent_coef={t['ent_coef']})")
    else:
        # running mean/std normalisation of obs and rewards -> stable PPO updates
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy", venv,
            n_steps=512,            # ticks per env per rollout -> 512 x 8 = 4096 transitions/update
            batch_size=1024,        # minibatch size for gradient steps
            n_epochs=5,             # passes over each rollout
            learning_rate=2e-4,
            gamma=0.99,             # discount: reward 100 ticks (2 s) ahead weighs 0.99^100 = 0.37
            gae_lambda=0.95,        # advantage smoothing (bias/variance trade-off)
            clip_range=0.2,         # max ±20 % change in action probability per update
            ent_coef=t["ent_coef"],
            max_grad_norm=1.0,
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 128], vf=[256, 128]),   # actor and critic: 2 hidden layers
                activation_fn=torch.nn.ELU,
                # getup : e^-0.5 = 0.61 (action absolue sur toute la plage -> plus d'exploration)
                log_std_init=t["log_std_init"],
            ),
            tensorboard_log="runs", verbose=1, device="cpu",
        )

    ckpt = CheckpointCallback(save_freq=max(1_000_000 // args.envs, 1), save_path=out,
                              name_prefix="ppo", save_vecnormalize=True)
    # reprise : le compteur de pas continue (checkpoints ppo_4000000..., courbe TensorBoard continue)
    model.learn(total_timesteps=steps, callback=[RewardTermsLogger(), ckpt], tb_log_name=run_name,
                reset_num_timesteps=not args.resume)
    model.save(f"{out}/final")
    venv.save(f"{out}/vecnormalize.pkl")   # obs statistics: the policy is useless without them
    print("done ->", out)