"""
suivre_equilibre.py — OBSERVER un entraînement d'équilibre pendant qu'il tourne.

Charge automatiquement le DERNIER checkpoint du dossier du run, et recharge tout seul dès qu'un nouveau apparaît
(tous les 2 M pas). Le robot passe en boucle un PROTOCOLE DE TEST visible : 8 directions (avant, 45°, gauche,
135°, arrière, 225°, droite, 315°) à la force choisie ; pour chaque essai : 1 s pour se poser, poussée de 0,1 s
sur le torse, 3 s d'observation. Réussi = pas de chute ET de nouveau immobile (< 5 cm/s) à la fin.
C'est le robot SEUL (pas d'aide), comme le test de train_equilibre.py.

À l'écran : checkpoint chargé, force, mode, la « boussole » des 8 directions pour la force courante
(OK = tenu, X = chute ou pas stabilisé, +p = il a fait un pas, pied levé > 2 cm), et la dernière ligne de
tests.txt. Dans le terminal : le tableau de tests.txt à chaque rechargement.

Clavier (dans la fenêtre MuJoCo) :
  Page préc. / suiv.     force +0,5 / -0,5 N (départ 6 N)
  F                      force automatique : enchaîne 4 -> 5 -> 6 -> 7 -> 8 N après chaque tour de boussole
  Inser                  robot « réaliste » (randomisation + bruit des capteurs) / parfait
  V                      accéléré x4 : oui / non
  R                      ralenti x4 : oui / non
  N                      recharger tout de suite le dernier checkpoint
  Espace                 pause
  Flèches                poussée manuelle (interrompt l'essai en cours, puis le protocole reprend)

Usage (depuis sim/, dans un 2e terminal pendant l'entraînement) :
  python suivre_equilibre.py --run runs/equilibre_v7
  python suivre_equilibre.py --run runs/equilibre_v7 --force 7 --reel     # directement en robot réaliste
"""
import argparse
import glob
import importlib
import os
import pickle
import re
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

HAUT, BAS, GAUCHE, DROITE = 265, 264, 263, 262
PAGE_HAUT, PAGE_BAS, INSER, ESPACE = 266, 267, 260, 32
TOUCHE_F, TOUCHE_N, TOUCHE_R, TOUCHE_V = 70, 78, 82, 86
FLECHES = {HAUT: 0.0, GAUCHE: 90.0, BAS: 180.0, DROITE: 270.0}
DIRS = [0, 45, 90, 135, 180, 225, 270, 315]
NOMS = {0: "avant", 45: "45", 90: "gauche", 135: "135", 180: "arriere", 225: "225", 270: "droite", 315: "315"}
FORCES_AUTO = [4.0, 5.0, 6.0, 7.0, 8.0]
POSE, OBSERVE = 50, 150          # pas de 20 ms : 1 s pour se poser, 3 s après la poussée


def dernier_checkpoint(run):
    """Plus récent ppo_N_steps.zip dont le .pkl existe et n'est plus en cours d'écriture."""
    meilleurs = []
    for z in glob.glob(os.path.join(run, "ppo_*_steps.zip")):
        m = re.search(r"ppo_(\d+)_steps", z)
        pkl = z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
        if m and os.path.exists(pkl) and time.time() - os.path.getmtime(pkl) > 5:
            meilleurs.append((int(m.group(1)), z, pkl))
    return max(meilleurs) if meilleurs else None


def lignes_tests(run, n=None):
    try:
        lignes = open(os.path.join(run, "tests.txt"), encoding="utf-8").read().strip().splitlines()
    except OSError:
        return []
    return lignes if n is None else lignes[-n:]


def resume_test(ligne):
    """'  20,000,016 pas  score 0.477 (nominal 0.625 ...; DR 0.328 ...)  détail [...]' -> texte court."""
    m = re.search(r"([\d,]+) pas\s+score ([\d.]+)\s+\(nominal ([\d.]+).*?DR ([\w.]+).*?intensité DR ([\d.]+)\)\s+"
                  r"détail (\[[^\]]*\])", ligne)
    if not m:
        return ligne.strip()[:90]
    pas, sc, nom, dr, intens, det = m.groups()
    return (f"{int(pas.replace(',', '')) / 1e6:.0f} M : score {sc}  nominal {nom}  DR {dr} (intensite {intens})\n"
            f"   0 3 4 5 6 7 8 10 N : {det}")


class Suivi:
    def __init__(self, args):
        self.run = args.run
        try:
            nom_env = open(os.path.join(self.run, "env.txt"), encoding="utf-8").read().strip()
        except OSError:
            nom_env = "equilibre_env_v7"
        self.M = importlib.import_module(nom_env)
        kw = dict(dr=False, poussees_auto=False)
        if nom_env in ("equilibre_env_v5", "equilibre_env_v6", "equilibre_env_v7", "equilibre_env_v7b", "equilibre_env_v7c", "equilibre_env_v8"):
            kw["aide"] = 0.0                                    # le robot seul
        self.env = self.M.MarcheEnv(**kw)
        self.force, self.force_auto, self.reel = args.force, False, args.reel
        self.accelere, self.ralenti, self.pause = False, False, False
        self.demande = []
        self.rng = np.random.default_rng()
        self.ckpt = None
        self.dernier_essai_recharge = 0.0
        self.charger(forcer=True)
        self.i_dir = 0
        self.nouvel_essai()

    # ------------------------------------------------------------------ checkpoints
    def charger(self, forcer=False):
        self.dernier_essai_recharge = time.time()
        c = dernier_checkpoint(self.run)
        if c is None or (not forcer and self.ckpt is not None and c[0] <= self.ckpt):
            return False
        pas, z, pkl = c
        self.model = PPO.load(z, device="cpu",
                              custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
        vn = pickle.load(open(pkl, "rb"))
        self.mu, self.sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
        self.ckpt = pas
        self.stats = {}                                         # (reel, force, dir) -> [réussites, essais, pas]
        self.dernier = {}                                       # (reel, force, dir) -> "OK" / "X" (+p)
        print(f"\n=== checkpoint {pas / 1e6:.0f} M chargé : {os.path.basename(z)} ===")
        for ligne in lignes_tests(self.run):
            print(resume_test(ligne).replace("\n", "   "))
        return True

    # ------------------------------------------------------------------ essais
    def nouvel_essai(self, angle=None):
        e = self.env
        e.dr_force = self.reel
        self.obs, _ = e.reset(seed=int(self.rng.integers(10 ** 6)))
        e.d.xfrc_applied[:] = 0.0
        self.angle = DIRS[self.i_dir] if angle is None else angle
        self.manuel = angle is not None
        self.t_essai, self.h_max, self.v, self.fin_chute = 0, 0.0, [], None
        self.f = np.zeros(3)

    def enregistrer(self, ok, pas):
        if self.manuel:
            self.message = f"manuel {NOMS.get(int(self.angle), self.angle)} : {'OK' if ok else 'X'}"
            return
        cle = (self.reel, self.force, self.angle)
        s = self.stats.setdefault(cle, [0, 0, 0])
        s[0] += ok
        s[1] += 1
        s[2] += pas
        self.dernier[cle] = ("OK" if ok else "X") + ("+p" if pas else "")
        print(f"  {self.ckpt / 1e6:.0f} M  {'réaliste' if self.reel else 'parfait '}  {self.force:.1f} N  "
              f"{NOMS[self.angle]:>7s} : {self.dernier[cle]:<4s}   ({s[0]}/{s[1]} sur cette direction)", flush=True)
        self.i_dir = (self.i_dir + 1) % len(DIRS)
        if self.i_dir == 0 and self.force_auto:                 # tour de boussole fini : force suivante
            i = FORCES_AUTO.index(self.force) if self.force in FORCES_AUTO else -1
            self.force = FORCES_AUTO[(i + 1) % len(FORCES_AUTO)]

    def pas(self):
        e = self.env
        if self.fin_chute is not None:                          # laisser voir la chute ~1 s
            if time.time() > self.fin_chute:
                self.nouvel_essai()
            return
        if self.t_essai == POSE:                                # poussée dans le repère du robot
            R = e.d.xmat[e.torse].reshape(3, 3)
            a = np.radians(self.angle)
            self.f = R @ np.array([self.force * np.cos(a), self.force * np.sin(a), 0.0])
            self.f[2] = 0.0
        e.d.xfrc_applied[e.torse, :3] = self.f if POSE <= self.t_essai < POSE + 5 else 0.0
        a = self.model.predict(np.clip((self.obs - self.mu) / self.sd, -10, 10).astype(np.float32),
                               deterministic=True)[0]
        self.obs, _, term, _, _ = e.step(a)
        self.t_essai += 1
        if self.t_essai > POSE:
            self.h_max = max(self.h_max, float(e.hauteur_pieds().max()))
            self.v.append(float(np.linalg.norm(e.d.qvel[:2])))
        if term:
            self.enregistrer(False, self.h_max > 0.02)
            self.fin_chute = time.time() + 1.0
        elif self.t_essai >= POSE + 5 + OBSERVE:
            self.enregistrer(float(np.mean(self.v[-25:])) < 0.05, self.h_max > 0.02)
            self.nouvel_essai()

    # ------------------------------------------------------------------ clavier
    def touche(self, code):
        self.demande.append(code)

    def traiter_touches(self):
        while self.demande:
            k = self.demande.pop(0)
            if k in FLECHES:
                self.nouvel_essai(angle=FLECHES[k])
            elif k == PAGE_HAUT:
                self.force = min(12.0, self.force + 0.5)
            elif k == PAGE_BAS:
                self.force = max(0.5, self.force - 0.5)
            elif k == TOUCHE_F:
                self.force_auto = not self.force_auto
                if self.force_auto:
                    self.force, self.i_dir = FORCES_AUTO[0], 0
            elif k == INSER:
                self.reel = not self.reel
                self.i_dir = 0
                self.nouvel_essai()
            elif k == TOUCHE_V:
                self.accelere, self.ralenti = not self.accelere, False
            elif k == TOUCHE_R:
                self.ralenti, self.accelere = not self.ralenti, False
            elif k == TOUCHE_N:
                self.charger(forcer=True)
                self.nouvel_essai()
            elif k == ESPACE:
                self.pause = not self.pause

    # ------------------------------------------------------------------ affichage
    def texte(self):
        cles = [(self.reel, self.force, d) for d in DIRS]
        boussole = "   ".join(f"{NOMS[d]} {self.dernier.get(c, '-')}" for d, c in zip(DIRS, cles))
        tot = [self.stats.get(c, [0, 0, 0]) for c in cles]
        n_ok, n, n_pas = (sum(s[i] for s in tot) for i in range(3))
        phase = ("se pose" if self.t_essai < POSE else "POUSSEE" if self.t_essai < POSE + 5 else "observe")
        if self.fin_chute is not None:
            phase = "CHUTE"
        h = float(self.env.hauteur_pieds().max())
        haut = (f"checkpoint {self.ckpt / 1e6:.0f} M   {'robot REALISTE' if self.reel else 'robot parfait'}   "
                f"force {self.force:.1f} N{' (auto)' if self.force_auto else ''}"
                f"{'   x4' if self.accelere else ''}{'   RALENTI' if self.ralenti else ''}"
                f"{'   PAUSE' if self.pause else ''}\n"
                f"essai : {'manuel ' if self.manuel else ''}{NOMS.get(int(self.angle), self.angle)}  "
                f"{phase}{'  PAS' if h > 0.02 else ''}   pied leve max {1000 * self.h_max:.0f} mm\n"
                f"{boussole}\n"
                f"a {self.force:.1f} N : {n_ok}/{n} tenus, {n_pas} avec pas")
        derniere = lignes_tests(self.run, 1)
        bas = "tests.txt : " + (resume_test(derniere[0]) if derniere else "(pas encore)")
        return haut, bas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/equilibre_v7")
    ap.add_argument("--force", type=float, default=6.0)
    ap.add_argument("--reel", action="store_true", help="démarrer en robot réaliste (randomisation + bruit)")
    ap.add_argument("--recharge_s", type=float, default=30.0, help="vérifier les nouveaux checkpoints toutes les N s")
    args = ap.parse_args()
    s = Suivi(args)
    print(__doc__.split("Usage")[0])
    with mujoco.viewer.launch_passive(s.env.m, s.env.d, key_callback=s.touche) as viewer:
        viewer.cam.trackbodyid = s.env.torse
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance = 0.8
        dt = s.M.CTRL_DT
        while viewer.is_running():
            t0 = time.time()
            s.traiter_touches()
            if time.time() - s.dernier_essai_recharge > args.recharge_s:
                with viewer.lock():
                    if s.charger():
                        s.i_dir = 0
                        s.nouvel_essai()
            if not s.pause:
                with viewer.lock():
                    for _ in range(4 if s.accelere else 1):
                        s.pas()
            haut, bas = s.texte()
            try:
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, haut, ""),
                                  (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, bas, "")])
            except Exception:
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      haut + "\n\n" + bas, ""))
                except Exception:
                    pass
            viewer.sync()
            time.sleep(max(0.0, dt * (4 if s.ralenti else 1) - (time.time() - t0)))
