"""
voir_saut.py — regarder le saut (fenêtre MuJoCo, sur le PC).
  python voir_saut.py --run runs_serveur/sim/runs/saut_v3            # dernier checkpoint (Syncthing)
  python voir_saut.py --zip .../robot/best_model.zip --reel
Touches : Espace = SAUTE   Suppr = recommencer   Inser = robot réel (randomisation) oui/non   Fin = ralenti x1/x4/x16
"""
import argparse
import pickle
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from eval_getup_v3 import dernier, vecnorm
from saut_env import SautEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_serveur/sim/runs/saut_v3")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--reel", action="store_true")
    ap.add_argument("--aide", type=float, default=0.0, help="force vers le haut pendant le saut (fraction du poids)")
    args = ap.parse_args()
    z = args.zip or dernier(args.run)
    print("modèle", z)
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
    env = SautEnv(dr=args.reel, cfg=dict(aide=args.aide), auto=False)
    touches, graine, ralenti = [], 0, 1
    obs, _ = env.reset(seed=0, options={"depart": "debout"})
    with mujoco.viewer.launch_passive(env.m, env.d, key_callback=touches.append) as v:
        v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, env.torse
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.8, -8, 120
        h = [time.time()]

        def image():
            v.sync()
            h[0] = max(h[0] + 0.002 * ralenti, time.time() - 0.02)
            time.sleep(max(0.0, h[0] - time.time()))
        env.rappel_sous_pas = image
        while v.is_running():
            while touches:
                k = touches.pop(0)
                if k == 32 and not env.en_saut:
                    env.declencher()
                    obs[42], obs[43] = 1.0, 0.0
                elif k == 269:
                    ralenti = {1: 4, 4: 16, 16: 1}[ralenti]
                elif k in (260, 261):
                    graine += 1
                    env.dr_config ^= k == 260
                    print("robot", "RÉEL" if env.dr_config else "nominal")
                    obs, _ = env.reset(seed=graine, options={"depart": "debout"})
            a = model.predict(np.clip((obs - mu) / sd, -vn.clip_obs, vn.clip_obs).astype(np.float32), deterministic=True)[0]
            obs, _, _, _, info = env.step(a)
            if "saut" in info:
                print("saut : garde %.1f mm, vol %.0f ms, apogée CdM +%.0f mm, réception %.0f N, déplacé %.0f mm, lacet %.0f°, deux pieds %d"
                      % info["saut"], flush=True)
