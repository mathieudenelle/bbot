"""
voir_getup_v2.py — regarder le relevage v2 (fenêtre MuJoCo, sur le PC).

  python voir_getup_v2.py --run runs/getup_v2                  # dernier checkpoint du dossier
  python voir_getup_v2.py --zip runs/getup_v2/best_model.zip   # un modèle précis
  python voir_getup_v2.py --run runs/getup_v2 --depart ventre --reel

Touches : Espace = épisode suivant   Page préc. / suiv. = type de départ   Inser = robot réel (randomisation) oui/non
          Fin = ralenti x4 oui/non    Suppr = rejouer le même départ
L'aide verticale est coupée ; beta (vitesse max) = valeur atteinte par l'entraînement (curriculum.json).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

import getup_env_v2 as E
from eval_getup_v2 import dernier, vecnorm

DEPARTS = ["dos", "ventre", "cote", "aleatoire", "chute", "debout", "hasard"]
ESPACE, PAGE_HAUT, PAGE_BAS, INSER, FIN, SUPPR = 32, 266, 267, 260, 269, 261


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/getup_v2")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--depart", default="hasard", choices=DEPARTS)
    ap.add_argument("--reel", action="store_true")
    ap.add_argument("--beta", type=float, default=None)
    args = ap.parse_args()
    z = args.zip or dernier(args.run)
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, clip = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs
    beta = args.beta
    if beta is None:
        try:
            with open(os.path.join(os.path.dirname(z), "curriculum.json"), encoding="utf-8") as f:
                beta = float(np.mean(json.load(f)["beta"]))
        except (OSError, KeyError, ValueError):
            beta = E.BETA_MIN
    print(f"modèle {z}   beta {beta:.2f}")
    env = E.RelevageEnv(dr=args.reel, aide=0.0, beta=beta, calendrier=False)
    etat = dict(i=DEPARTS.index(args.depart), reel=args.reel, ralenti=False, file=[], graine=0)

    def touche(k):
        etat["file"].append(k)

    def nouvel_episode(meme=False):
        if not meme:
            etat["graine"] += 1
        env.dr_config = etat["reel"]
        dep = DEPARTS[etat["i"]]
        obs, _ = env.reset(seed=etat["graine"], options=None if dep == "hasard" else {"depart": dep})
        env.beta = beta
        return obs

    obs = nouvel_episode()
    with mujoco.viewer.launch_passive(env.m, env.d, key_callback=touche) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.torse
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.9, -15, 120
        fin_t = None
        while v.is_running():
            t0 = time.time()
            with v.lock():
                while etat["file"]:
                    k = etat["file"].pop(0)
                    if k in (ESPACE, SUPPR):
                        obs, fin_t = nouvel_episode(meme=(k == SUPPR)), None
                    elif k in (PAGE_HAUT, PAGE_BAS):
                        etat["i"] = (etat["i"] + (1 if k == PAGE_BAS else -1)) % len(DEPARTS)
                        obs, fin_t = nouvel_episode(), None
                    elif k == INSER:
                        etat["reel"] = not etat["reel"]
                        obs, fin_t = nouvel_episode(meme=True), None
                    elif k == FIN:
                        etat["ralenti"] = not etat["ralenti"]
                if env.t < E.EP_LEN:
                    o = np.clip((obs - mu) / sd, -clip, clip).astype(np.float32)
                    obs, _, _, _, info = env.step(model.predict(o, deterministic=True)[0])
                elif fin_t is None:
                    fin_t = time.time()
                elif time.time() - fin_t > 1.5:       # épisode suivant automatiquement
                    obs, fin_t = nouvel_episode(), None
            txt = (f"départ : {env.depart}   ({DEPARTS[etat['i']]})   robot {'RÉEL' if etat['reel'] else 'nominal'}"
                   f"   beta {beta:.2f}\n"
                   f"t = {env.t * E.DT:4.1f} s   " + (f"RELEVÉ en {env.t_releve:.2f} s" if env.releve else "pas encore relevé")
                   + f"   choc max {env.choc_max:4.0f} N")
            if hasattr(v, "set_texts"):
                try:
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, txt, ""))
                except Exception:
                    pass
            v.sync()
            time.sleep(max(0.0, E.DT * (4 if etat["ralenti"] else 1) - (time.time() - t0)))


if __name__ == "__main__":
    main()
