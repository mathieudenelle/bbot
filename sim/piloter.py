"""
piloter.py — piloter le robot en simulation avec la politique de marche (clavier ou manette).

Clavier (dans la fenêtre MuJoCo) :
  Flèche haut / bas      vitesse avant / arrière   (pas de 0,02 m/s, -0,10 à +0,20)
  Flèche gauche / droite tourner à gauche / droite (pas de 0,1 rad/s, ±1,0)
  Page préc. / Page suiv. pas chassé gauche / droite (pas de 0,02 m/s, ±0,06)
  Entrée                 STOP (commande nulle)
  Suppr                  remettre le robot debout au centre
  Fin                    recharger le dernier checkpoint (entraînement en cours)
  Inser                  activer / désactiver la randomisation (robot « réel » + poussées)
  Ctrl + double-clic sur le torse, puis Ctrl + clic droit glissé : pousser le robot à la souris

Manette (si pygame est installé et une manette branchée : pip install pygame) :
  stick gauche : avant/arrière + pas chassé, stick droit horizontal : rotation

Usage (depuis sim/) :
  python piloter.py                              # meilleur modèle de runs/marche_v9
  python piloter.py --run runs/marche_v10        # autre entraînement
  python piloter.py --dernier                    # dernier checkpoint au lieu du meilleur
"""
import argparse
import pickle
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

import choix_env
M = choix_env.module_depuis_argv()           # marche_env ou marche_env_v14 selon le run
MarcheEnv = M.MarcheEnv
from voir_marche import choisir

# codes clavier GLFW
HAUT, BAS, GAUCHE, DROITE = 265, 264, 263, 262
PAGE_HAUT, PAGE_BAS, ENTREE, SUPPR, FIN, INSER = 266, 267, 257, 261, 269, 260

PAS_VX, PAS_VY, PAS_WZ = 0.02, 0.02, 0.1
LIM_VX, LIM_VY, LIM_WZ = M.VX, M.VY, M.WZ


class Pilote:
    def __init__(self, args):
        self.args = args
        self.cmd = np.zeros(3)
        self.demande = []                      # actions demandées par le clavier (traitées dans la boucle)
        self.dr = False
        self.env = MarcheEnv(dr=False)
        self.charger()
        self.manette = self.ouvrir_manette()

    # ------------------------------------------------------------------ politique
    def charger(self):
        z, pkl = choisir(self.args.run, meilleur=not self.args.dernier)
        if z is None:
            raise SystemExit(f"Aucun modèle dans {self.args.run}")
        self.model = PPO.load(z, device="cpu",
                              custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
        with open(pkl, "rb") as f:
            self.vn = pickle.load(f)
        self.nom = z
        print("politique :", z)

    def action(self, obs):
        vn = self.vn
        o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a, _ = self.model.predict(o.astype(np.float32), deterministic=True)
        return a

    # ------------------------------------------------------------------ manette
    def ouvrir_manette(self):
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() == 0:
                return None
            j = pygame.joystick.Joystick(0)
            j.init()
            print("manette :", j.get_name())
            self.pygame = pygame
            return j
        except ImportError:
            return None

    def lire_manette(self):
        if self.manette is None:
            return
        self.pygame.event.pump()

        def axe(i):
            v = self.manette.get_axis(i) if i < self.manette.get_numaxes() else 0.0
            return 0.0 if abs(v) < 0.15 else v
        avant, cote, rot = -axe(1), -axe(0), -axe(self.args.axe_rot)
        self.cmd = np.array([avant * (LIM_VX[1] if avant > 0 else -LIM_VX[0]),
                             cote * LIM_VY[1], rot * LIM_WZ[1]])

    # ------------------------------------------------------------------ clavier
    def touche(self, code):
        self.demande.append(code)

    def traiter_touches(self):
        while self.demande:
            k = self.demande.pop(0)
            c = self.cmd
            if k == HAUT:
                c[0] += PAS_VX
            elif k == BAS:
                c[0] -= PAS_VX
            elif k == GAUCHE:
                c[2] += PAS_WZ
            elif k == DROITE:
                c[2] -= PAS_WZ
            elif k == PAGE_HAUT:
                c[1] += PAS_VY
            elif k == PAGE_BAS:
                c[1] -= PAS_VY
            elif k == ENTREE:
                c[:] = 0.0
            elif k == SUPPR:
                self.reset()
            elif k == FIN:
                self.args.dernier = True
                self.charger()
            elif k == INSER:
                self.dr = not self.dr
                print("randomisation + poussées :", "OUI" if self.dr else "non")
                self.reset()
            c[0] = np.clip(c[0], *LIM_VX)
            c[1] = np.clip(c[1], *LIM_VY)
            c[2] = np.clip(c[2], *LIM_WZ)
            c[np.abs(c) < 1e-9] = 0.0

    # ------------------------------------------------------------------ simulation
    def reset(self):
        self.env.dr_force = self.dr
        self.obs, _ = self.env.reset(options={"cmd": tuple(self.cmd)})
        self.chute = None

    def pas(self):
        e = self.env
        e.fixe = tuple(self.cmd)               # pas de tirage aléatoire de commande
        e.cmd = self.cmd.copy()
        self.obs, r, term, trunc, info = e.step(self.action(self.obs))
        if term and self.chute is None:
            self.chute = time.time()
        if self.chute is not None and time.time() - self.chute > 1.5:
            print("chute -> remise debout")
            self.reset()

    def texte(self):
        v, wz = self.env.vitesse_locale()
        return (f"commande  vx {self.cmd[0]:+.2f}  vy {self.cmd[1]:+.2f}  wz {self.cmd[2]:+.1f}\n"
                f"mesure    vx {self.env.v_moy[0]:+.2f}  vy {self.env.v_moy[1]:+.2f}  wz {self.env.v_moy[2]:+.1f}\n"
                f"{'DR + poussées' if self.dr else 'robot nominal'}"
                + ("" if not hasattr(self.env, "rattrapage") else
                   f"  |  mode {'RATTRAPAGE' if self.env.rattrapage else ('arrêt' if self.env.immobile() else 'marche')}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/marche_v12")
    ap.add_argument("--dernier", action="store_true")
    ap.add_argument("--axe_rot", type=int, default=2, help="axe manette pour la rotation (2 ou 3 selon la manette)")
    args = ap.parse_args()

    p = Pilote(args)
    p.reset()
    print(__doc__.split("Usage")[0])
    with mujoco.viewer.launch_passive(p.env.m, p.env.d, key_callback=p.touche) as viewer:
        viewer.cam.trackbodyid = p.env.torse          # la caméra suit le robot
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance = 0.8
        dernier_affichage = 0.0
        while viewer.is_running():
            t0 = time.time()
            p.traiter_touches()
            p.lire_manette()
            with viewer.lock():
                p.pas()
            if hasattr(viewer, "set_texts"):
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      p.texte(), ""))
                except Exception:
                    pass
            if time.time() - dernier_affichage > 1.0:
                print("\r" + p.texte().replace("\n", " | "), end="", flush=True)
                dernier_affichage = time.time()
            viewer.sync()
            time.sleep(max(0.0, M.CTRL_DT - (time.time() - t0)))     # temps réel
