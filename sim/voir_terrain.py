"""
voir_terrain.py — regarder la marche tout terrain (fenêtre MuJoCo, sur le PC).
  python voir_terrain.py                                             # dernier checkpoint reçu par Syncthing
  python voir_terrain.py --zip modeles/marche_v16_106M.zip           # l'ancienne v16, pour comparer
Touches : flèches haut/bas = vitesse   gauche/droite = tourner   Entrée = stop
          Page préc./suiv. = type de terrain   Début/Fin = difficulté -/+   Suppr = nouveau relief   Inser = robot réel oui/non
"""
import argparse
import time

import marche_env_v17 as V
import mujoco
import mujoco.viewer
import numpy as np

from eval_getup_v3 import dernier
from train_marche_v17 import agent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs_serveur/sim/runs/marche_v17")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--terrain", default="marches_m", choices=V.TM.TYPES)
    ap.add_argument("--diff", type=float, default=0.5)
    ap.add_argument("--reel", action="store_true")
    args = ap.parse_args()
    z = args.zip or dernier(args.run)
    print("modèle", z)
    agir, env = agent(z), V.MarcheEnv(dr=args.reel, niveau_poussee=0.0)
    env.lancer_poussee = lambda f, a: None
    e = dict(i=V.TM.TYPES.index(args.terrain), diff=args.diff, cmd=[0.12, 0.0, 0.0], graine=0)
    touches = []

    def neuf():
        e["graine"] += 1
        o, _ = env.reset(seed=e["graine"], options=dict(terrain=(V.TM.TYPES[e["i"]], e["diff"]), cmd=tuple(e["cmd"])))
        print(f"terrain {env.typ}, difficulté {env.diff:.2f}, robot {'réel' if env.dr_force else 'nominal'}", flush=True)
        return o

    obs = neuf()
    with mujoco.viewer.launch_passive(env.m, env.d, key_callback=touches.append) as v:
        v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, env.torse
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.0, -20, 120
        v.update_hfield(0)
        while v.is_running():
            t0, refaire = time.time(), False
            while touches:
                k = touches.pop(0)
                c = e["cmd"]
                if k in (265, 264):
                    c[0] = float(np.clip(c[0] + (0.02 if k == 265 else -0.02), *V.VX))
                elif k in (263, 262):
                    c[2] = float(np.clip(c[2] + (0.2 if k == 263 else -0.2), *V.WZ))
                elif k == 257:
                    c[:] = [0.0, 0.0, 0.0]
                elif k in (266, 267):
                    e["i"], refaire = (e["i"] + (1 if k == 267 else -1)) % len(V.TM.TYPES), True
                elif k in (268, 269):
                    e["diff"], refaire = float(np.clip(e["diff"] + (0.1 if k == 269 else -0.1), 0, 1)), True
                elif k == 260:
                    env.dr_force, refaire = not env.dr_force, True
                elif k == 261:
                    refaire = True
                env.fixe, env.cmd = tuple(c), np.array(c, float)
                print(f"commande vx {c[0]:+.2f} m/s, rotation {c[2]:+.1f} rad/s", flush=True)
            obs, _, fini, tronque, _ = env.step(agir(obs))
            if fini:
                print(f"CHUTE après {np.hypot(*env.d.qpos[:2]):.2f} m", flush=True)
                time.sleep(0.7)
            if fini or tronque or refaire:
                obs = neuf()
                v.update_hfield(0)
            v.sync()
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))
