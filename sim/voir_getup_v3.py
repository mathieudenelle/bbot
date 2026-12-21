"""
voir_getup_v3.py — regarder le relevage v3 (fenêtre MuJoCo, sur le PC).

  python voir_getup_v3.py --run runs/getup_v3                  # dernier checkpoint du dossier
  python voir_getup_v3.py --zip runs/getup_v3/best_model.zip   # un modèle précis
  python voir_getup_v3.py --run runs/getup_v3 --depart ventre --reel
  python voir_getup_v3.py --zip ... --ralenti 8                # démarre au ralenti x8

Touches : Espace = épisode suivant   Page préc. / suiv. = type de départ   Inser = robot réel (randomisation) oui/non
          Fin = ralenti x1 -> x2 -> x4 -> x8 -> x16 -> x1   Pause = pause   Suppr = rejouer le même départ
Au ralenti, l'image est rafraîchie à chaque pas physique (2 ms simulées) : mouvement fluide, pas saccadé.
"""
import argparse
import os
import pickle
import time

import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

import getup_env_v3 as E
from eval_getup_v3 import dernier, vecnorm

DEPARTS = ["dos", "ventre", "aleatoire", "chute", "debout", "hasard"]
ESPACE, PAGE_HAUT, PAGE_BAS, INSER, FIN, SUPPR, PAUSE = 32, 266, 267, 260, 269, 261, 284
RALENTIS = [1, 2, 4, 8, 16]
DT_PHYS = 0.002


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/getup_v3")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--depart", default="hasard", choices=DEPARTS)
    ap.add_argument("--reel", action="store_true")
    ap.add_argument("--ralenti", type=int, default=1, choices=RALENTIS, help="facteur de ralenti au démarrage")
    args = ap.parse_args()
    z = args.zip or dernier(args.run)
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    with open(vecnorm(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, clip = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs
    print(f"modèle {z}")
    env = E.RelevageEnvV3(dr=args.reel, **E.config_depuis_obs(mu.shape[0]))
    etat = dict(i=DEPARTS.index(args.depart), reel=args.reel, ralenti=args.ralenti, pause=False, file=[], graine=0)

    def touche(k):
        etat["file"].append(k)

    def nouvel_episode(meme=False):
        if not meme:
            etat["graine"] += 1
        env.dr_config = etat["reel"]
        dep = DEPARTS[etat["i"]]
        obs, _ = env.reset(seed=etat["graine"], options=None if dep == "hasard" else {"depart": dep})
        return obs

    obs = nouvel_episode()
    with mujoco.viewer.launch_passive(env.m, env.d, key_callback=touche) as v:
        horloge = {"t": time.time()}

        def sous_pas():                       # ralenti : une image par pas physique de 2 ms simulées
            v.sync()
            horloge["t"] += DT_PHYS * etat["ralenti"]
            attente = horloge["t"] - time.time()
            if attente > 0:
                time.sleep(attente)
            else:
                horloge["t"] = time.time()    # en retard (PC lent) : on ne rattrape pas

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
                        etat["ralenti"] = RALENTIS[(RALENTIS.index(etat["ralenti"]) + 1) % len(RALENTIS)]
                    elif k == PAUSE:
                        etat["pause"] = not etat["pause"]
                lent = etat["ralenti"] > 1 and not etat["pause"] and env.t < E.EP_LEN
                if etat["pause"]:
                    pass
                elif env.t < E.EP_LEN and not lent:
                    o = np.clip((obs - mu) / sd, -clip, clip).astype(np.float32)
                    obs, _, _, _, info = env.step(model.predict(o, deterministic=True)[0])
                elif env.t < E.EP_LEN:
                    pass                              # pas fait hors verrou, plus bas
                elif fin_t is None:
                    fin_t = time.time()
                elif time.time() - fin_t > 1.5:       # épisode suivant automatiquement
                    obs, fin_t = nouvel_episode(), None
            if lent:                                  # ralenti fluide : le viewer est rafraîchi à chaque pas de 2 ms
                o = np.clip((obs - mu) / sd, -clip, clip).astype(np.float32)
                a = model.predict(o, deterministic=True)[0]
                horloge["t"] = time.time()
                env.rappel_sous_pas = sous_pas
                obs, _, _, _, info = env.step(a)
                env.rappel_sous_pas = None
            txt = (f"départ : {env.depart}   ({DEPARTS[etat['i']]})   robot {'RÉEL' if etat['reel'] else 'nominal'}"
                   + (f"   ralenti x{etat['ralenti']}" if etat["ralenti"] > 1 else "")
                   + ("   PAUSE" if etat["pause"] else "")
                   + "\n"
                   + f"t = {env.t * E.DT:4.1f} s   "
                   + (f"RELEVÉ en {env.t_releve:.2f} s" if env.releve else "pas encore relevé")
                   + f"   choc max {env.choc_max:4.0f} N")
            if hasattr(v, "set_texts"):
                try:
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, txt, ""))
                except Exception:
                    pass
            v.sync()
            if not lent:
                time.sleep(max(0.0, (E.DT if not etat["pause"] else 0.02) - (time.time() - t0)))


if __name__ == "__main__":
    main()
