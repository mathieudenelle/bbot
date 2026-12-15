"""
pose_editor.py — composer des poses à la souris, sans relancer de script.

Usage (depuis sim/) :
  python pose_editor.py                  # part de la pose genoux
  python pose_editor.py --depart demi_chevalier

Dans la fenêtre :
  - panneau de droite « Control » : un curseur par servo (en RADIANS), la physique tourne en direct
  - Entrée  : affiche la pose actuelle en degrés, prête à coller dans sequence.py / getup_env.py
  - Suppr   : revient à la pose de départ
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from getup_env import GetupEnv

KEY_ENTREE, KEY_SUPPR = 257, 261          # codes GLFW

ap = argparse.ArgumentParser()
ap.add_argument("--depart", default="genoux")
args = ap.parse_args()

env = GetupEnv()
m, d = env.m, env.d
demande = {"afficher": False, "reset": False}


def depart():
    env.reset(options={"depart": args.depart, "jambes_tendues": True, "cote": "G"})
    d.ctrl[:] = env.q0                    # les servos tiennent la pose de départ


def touche(code):
    if code == KEY_ENTREE:
        demande["afficher"] = True
    elif code == KEY_SUPPR:
        demande["reset"] = True


def afficher_pose():
    deg = {n: int(round(np.degrees(v))) for n, v in zip(env.noms, d.ctrl)}
    print("\n# z = %.3f  vertical = %+.2f" % (env.hauteur(), env.verticalite()))
    print("(dict(perso=%s), 50)," % deg)


depart()
with mujoco.viewer.launch_passive(m, d, key_callback=touche) as v:
    while v.is_running():
        t0 = time.time()
        with v.lock():
            if demande["reset"]:
                depart()
                demande["reset"] = False
            if demande["afficher"]:
                afficher_pose()
                demande["afficher"] = False
            mujoco.mj_step(m, d)
        v.sync()
        time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))