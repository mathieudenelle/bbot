"""
voir_equilibre.py — regarder une politique d'ÉQUILIBRE et la pousser soi-même au clavier.

Clavier (dans la fenêtre MuJoCo) :
  Flèches                pousser le robot : haut = vers l'avant, bas = vers l'arrière, gauche / droite = côtés
                         (0,1 s sur le torse, direction dans le repère du robot)
  Page préc. / suiv.     force de la poussée +0,5 / -0,5 N (départ 5 N)
  A                      poussées automatiques au hasard (toutes les 1 à 3 s) : oui / non
  Inser                  robot « réaliste » (randomisation : servos, masse, latence, IMU, bruit des capteurs) / parfait
  R                      ralenti x4 : oui / non
  Espace                 pause
  Suppr                  remettre debout
Le texte affiche la force, le mode, et « PAS » quand un pied est levé de plus de 2 cm.
Aucune aide (« petites roues ») n'est active ici : c'est le robot seul.

Usage (depuis sim/) :
  python voir_equilibre.py --run runs/equilibre_v7c --pas 98000000   # meilleur modèle (poussées 3-8 N)
  python voir_equilibre.py                                        # v6 à 46 M (le pas appris sur robot parfait)
  python voir_equilibre.py --run runs/equilibre_v6 --pas 70000000
  python voir_equilibre.py --run runs/equilibre_v3 --pas 30000000 # pour comparer (pas de pas)
"""
import argparse
import importlib
import os
import pickle
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

HAUT, BAS, GAUCHE, DROITE = 265, 264, 263, 262
PAGE_HAUT, PAGE_BAS, SUPPR, INSER, ESPACE = 266, 267, 261, 260, 32
TOUCHE_A, TOUCHE_R = 65, 82
DIRECTIONS = {HAUT: 0.0, GAUCHE: 90.0, BAS: 180.0, DROITE: 270.0}


class Vue:
    def __init__(self, args):
        z = args.zip or os.path.join(args.run, f"ppo_{args.pas}_steps.zip")
        dossier = os.path.dirname(z)
        try:
            nom_env = open(os.path.join(dossier, "env.txt"), encoding="utf-8").read().strip()
        except OSError:
            nom_env = "equilibre_env_v6"
        self.M = importlib.import_module(nom_env)
        self.model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
        vn = pickle.load(open(z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"), "rb"))
        self.mu, self.sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
        print(f"{z}  ({nom_env})")
        kw = dict(dr=False, poussees_auto=False)
        if nom_env in ("equilibre_env_v5", "equilibre_env_v6", "equilibre_env_v7", "equilibre_env_v7b",
                       "equilibre_env_v7c", "equilibre_env_v8"):
            kw["aide"] = 0.0
        self.env = self.M.MarcheEnv(**kw)
        self.force, self.auto, self.reel, self.ralenti, self.pause = 5.0, False, False, False, False
        self.demande, self.pousse, self.f = [], 0, np.zeros(3)
        self.prochaine, self.message = 10 ** 9, ""
        self.rng = np.random.default_rng()
        self.reset()

    def touche(self, code):
        self.demande.append(code)

    def reset(self):
        self.env.dr_force = self.reel
        self.obs, _ = self.env.reset(seed=int(self.rng.integers(10 ** 6)))
        self.env.d.xfrc_applied[:] = 0.0
        self.pousse, self.chute, self.h_max = 0, None, 0.0
        self.prochaine = self.env.t + int(self.rng.integers(50, 150))

    def pousser(self, angle_deg):
        e = self.env
        R = e.d.xmat[e.torse].reshape(3, 3)
        a = np.radians(angle_deg)
        self.f = R @ np.array([self.force * np.cos(a), self.force * np.sin(a), 0.0])
        self.f[2] = 0.0
        self.pousse = 5
        self.h_max = 0.0
        noms = {0: "avant", 90: "gauche", 180: "arrière", 270: "droite"}
        self.message = f"poussée {self.force:.1f} N vers {noms.get(int(angle_deg), f'{angle_deg:.0f}°')}"

    def traiter_touches(self):
        while self.demande:
            k = self.demande.pop(0)
            if k in DIRECTIONS:
                self.pousser(DIRECTIONS[k])
            elif k == PAGE_HAUT:
                self.force = min(12.0, self.force + 0.5)
            elif k == PAGE_BAS:
                self.force = max(0.5, self.force - 0.5)
            elif k == TOUCHE_A:
                self.auto = not self.auto
            elif k == INSER:
                self.reel = not self.reel
                self.reset()
            elif k == TOUCHE_R:
                self.ralenti = not self.ralenti
            elif k == ESPACE:
                self.pause = not self.pause
            elif k == SUPPR:
                self.reset()

    def pas(self):
        e = self.env
        if self.auto and self.pousse == 0 and e.t >= self.prochaine:
            self.pousser(float(self.rng.uniform(0, 360)))
            self.prochaine = e.t + 5 + int(self.rng.integers(50, 150))
        e.d.xfrc_applied[e.torse, :3] = self.f if self.pousse > 0 else 0.0
        self.pousse = max(0, self.pousse - 1)
        a = self.model.predict(np.clip((self.obs - self.mu) / self.sd, -10, 10).astype(np.float32),
                               deterministic=True)[0]
        self.obs, _, term, _, _ = e.step(a)
        self.h_max = max(self.h_max, float(e.hauteur_pieds().max()))
        if term and self.chute is None:
            self.chute = time.time()
            self.message += "  ->  CHUTE"
        if self.chute is not None and time.time() - self.chute > 1.5:
            self.reset()

    def texte(self):
        e = self.env
        h = float(e.hauteur_pieds().max())
        return (f"force {self.force:.1f} N   auto {'OUI' if self.auto else 'non'}   "
                f"{'robot réaliste' if self.reel else 'robot parfait'}{'   RALENTI' if self.ralenti else ''}"
                f"{'   PAUSE' if self.pause else ''}\n"
                f"{self.message}   pied levé max {1000 * self.h_max:.0f} mm\n"
                f"{'PAS' if h > 0.02 else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/equilibre_v6")
    ap.add_argument("--pas", type=int, default=46_000_000)
    ap.add_argument("--zip", default=None)
    args = ap.parse_args()
    v = Vue(args)
    print(__doc__.split("Usage")[0])
    with mujoco.viewer.launch_passive(v.env.m, v.env.d, key_callback=v.touche) as viewer:
        viewer.cam.trackbodyid = v.env.torse
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance = 0.7
        dt = v.M.CTRL_DT
        while viewer.is_running():
            t0 = time.time()
            v.traiter_touches()
            if not v.pause:
                with viewer.lock():
                    v.pas()
            if hasattr(viewer, "set_texts"):
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      v.texte(), ""))
                except Exception:
                    pass
            viewer.sync()
            time.sleep(max(0.0, dt * (4 if v.ralenti else 1) - (time.time() - t0)))
