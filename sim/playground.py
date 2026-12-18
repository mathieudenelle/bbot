"""
playground.py — se balader avec le robot sur un terrain en relief et tester ce qu'il sait faire.

Politiques finales (servo STS3215 réel, modèle BAM) :
  marche     runs/marche_v16/ppo_106000000_steps.zip      (avance, recule, tourne, pas chassés, rattrapage)
  équilibre  runs/equilibre_v8/ppo_110000016_steps.zip    (debout, encaisse les poussées jusqu'à ~7-8 N)

Terrain 9 x 9 m (terrain_playground.py) : 6 zones en étoile autour du départ, difficulté croissante le long
de chaque zone : sol rugueux, pentes, marches, obstacles, bosses, dévers. Le record de chaque zone (distance
atteinte sans tomber) s'affiche dans le panneau.

Fenêtre MuJoCo (ou panneau) :
  Flèches haut / bas         avancer / reculer          Flèches gauche / droite   tourner
  Page préc. / Page suiv.    pas chassé gauche / droite Entrée                    STOP
  Suppr                      remettre debout sur place  Début (Home)              retour au départ
Panneau de commande (fenêtre séparée) : mode marche / équilibre, robot « réel » (randomisation), poussées
(boutons + force), poussées automatiques, sol glissant, aller à une zone, ralenti, pause.
Les lettres sont laissées à MuJoCo (raccourcis d'affichage : C contacts, F forces, M centre de masse...).

Usage (depuis sim/) :
  python playground.py
  python playground.py --banc          # sans fenêtre : chaque zone parcourue automatiquement, records imprimés
"""
import argparse
import os
import pickle
import time

import numpy as np

import terrain_playground as TP
os.environ["GETUP_XML"] = TP.ecrire_xml()        # AVANT d'importer les environnements (sol en relief)

import mujoco                                      # noqa: E402
from stable_baselines3 import PPO                  # noqa: E402

import getup_env as G                              # noqa: E402
import marche_env_v13 as V13                       # noqa: E402
import marche_env_v16 as M16                       # noqa: E402
import equilibre_env_v8 as E8                      # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
ZIP_MARCHE = "runs/marche_v16/ppo_106000000_steps.zip"
ZIP_EQUILIBRE = "runs/equilibre_v8/ppo_110000016_steps.zip"
CTRL_DT = V13.CTRL_DT
LIM_VX, LIM_VY, LIM_WZ = V13.VX, V13.VY, V13.WZ
PAS_VX, PAS_VY, PAS_WZ = 0.02, 0.02, 0.1
FROTTEMENTS = [("normal", 1.0), ("glissant", 0.5), ("très glissant", 0.3)]
HAUT, BAS, GAUCHE, DROITE = 265, 264, 263, 262            # codes clavier GLFW
PAGE_HAUT, PAGE_BAS, ENTREE, SUPPR, DEBUT = 266, 267, 257, 261, 268


# ====================================================================== environnements sur le terrain
class SurTerrain:
    """Chute mesurée par rapport au sol sous le robot (le terrain n'est plus plat) ; pas de curriculum."""
    terrain = None

    def tombe(self):
        x, y, z = self.d.qpos[0:3]
        return (z - self.terrain.hauteur(x, y) < V13.Z_CHUTE
                or self.gravite_projetee()[2] > V13.INCLINAISON_CHUTE or self.appui_interdit() > 0)

    def maj_curriculum(self, tombe):
        pass


class MarchePG(SurTerrain, M16.MarcheEnv):
    def appliquer_poussees(self):          # les poussées sont gérées par le playground (les deux modes)
        pass


class EquilibrePG(SurTerrain, E8.MarcheEnv):
    pass


def charger(z):
    z = os.path.join(ICI, z)
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    with open(z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"), "rb") as f:
        vn = pickle.load(f)
    mu, sd, clip = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), vn.clip_obs

    def politique(obs):
        o = np.clip((obs - mu) / sd, -clip, clip).astype(np.float32)
        return model.predict(o, deterministic=True)[0]
    return politique


def quat_lacet(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ====================================================================== playground
class Playground:
    def __init__(self, zip_marche=ZIP_MARCHE, zip_equilibre=ZIP_EQUILIBRE, graine=0):
        self.terrain = TP.Terrain(graine)
        SurTerrain.terrain = self.terrain
        self.marche = MarchePG(dr=False)
        TP.installer(self.marche.m, self.terrain)
        self.eq = EquilibrePG(dr=False, poussees_auto=False, aide=0.0)
        self.eq.m, self.eq.d = self.marche.m, self.marche.d          # un seul monde, affiché par la fenêtre
        self.m, self.d = self.marche.m, self.marche.d
        self.sol = self.m.geom("sol").id
        self.pol = {"marche": charger(zip_marche), "equilibre": charger(zip_equilibre)}
        self.rng = np.random.default_rng(graine)
        self.mode = "marche"
        self.reel = False
        self.auto = False
        self.force = 5.0
        self.i_sol = 0
        self.cmd = np.zeros(3)
        self.pause, self.ralenti = False, False
        self.pousse_pas, self.f_pousse = 0, np.zeros(3)
        self.prochaine_auto = 0
        self.message, self.t_message = "", 0.0
        # statistiques
        self.chutes, self.distance, self.v_max = 0, 0.0, 0.0
        self.records = [0.0] * len(TP.ZONES)
        self.essai_zone = None                     # (zone, s max) de l'essai en cours
        self.poussee_suivie, self.f_max_tenue = None, {"marche": 0.0, "equilibre": 0.0}
        self.chute_t = None
        self.file = []
        self.pilote = False                        # pilote automatique le long de la zone courante
        self.k_pilote = None
        self.hist_pos = []                          # positions de la dernière seconde (vitesse max)
        self.placer(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ outils
    def demander(self, f, *args):
        """Clavier (fil de la fenêtre MuJoCo) et panneau : exécuté dans la boucle, sous le verrou de la fenêtre."""
        self.file.append((f, args))

    def traiter(self):
        while self.file:
            f, args = self.file.pop(0)
            f(*args)

    @property
    def env(self):
        return self.marche if self.mode == "marche" else self.eq

    def dire(self, texte):
        self.message, self.t_message = texte, time.time()
        print(texte)

    def pose(self):
        R = self.d.xmat[self.marche.torse].reshape(3, 3)
        return float(self.d.qpos[0]), float(self.d.qpos[1]), float(np.arctan2(R[1, 0], R[0, 0]))

    def placer(self, x, y, lacet):
        """Remet le robot debout (épisode neuf de la politique active) en (x, y), tourné de « lacet »."""
        e, d = self.env, self.d
        e.dr_force = self.reel
        self.obs, _ = e.reset(seed=int(self.rng.integers(10 ** 6)))
        q = d.qpos
        q[3:7] = quat_mul(quat_lacet(lacet), q[3:7])
        q[0:2] = [x, y]
        q[2] += self.terrain.hauteur_max(x, y) + 0.002
        d.qvel[:] = 0.0
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.m, d)
        self.base_frottement = float(self.m.geom_friction[self.sol, 0])
        self.appliquer_sol()
        self.pousse_pas, self.chute_t, self.poussee_suivie = 0, None, None
        self.prochaine_auto = e.t + int(self.rng.integers(100, 200))
        self.essai_zone = None
        self.pos_prec = np.array([x, y])
        self.hist_pos, self.v_attente = [], []

    def appliquer_sol(self):
        self.m.geom_friction[self.sol, 0] = self.base_frottement * FROTTEMENTS[self.i_sol][1]

    # ------------------------------------------------------------------ actions (clavier / panneau)
    def changer_mode(self, mode=None):
        mode = mode or ("equilibre" if self.mode == "marche" else "marche")
        if mode == self.mode:
            return
        x, y, a = self.pose()
        self.mode = mode
        self.cmd[:] = 0.0
        self.placer(x, y, a)
        self.dire("mode ÉQUILIBRE : pousse-le !" if mode == "equilibre" else "mode MARCHE")

    def basculer_reel(self, val=None):
        self.reel = (not self.reel) if val is None else bool(val)
        self.placer(*self.pose())
        self.dire("robot RÉEL (randomisation : servos, masses, latence, bruit)" if self.reel else "robot nominal")

    def pousser(self, angle_robot_deg, force=None):
        """Poussée de 0,1 s sur le torse ; angle dans le repère du robot (0 = vers l'avant, 90 = vers la gauche)."""
        f = self.force if force is None else force
        a = self.pose()[2] + np.radians(angle_robot_deg)
        self.f_pousse = np.array([f * np.cos(a), f * np.sin(a), 0.0])
        self.pousse_pas = G.POUSSEE["duree"]
        self.poussee_suivie = (f, self.env.t + G.POUSSEE["duree"] + 100)      # tenue = 2 s sans chute

    def aller_zone(self, k):
        if k < 0:
            self.placer(0.0, 0.0, 0.0)
            self.dire("retour au départ")
            return
        nom, ang, L = TP.ZONES[k][:3]
        a = np.radians(ang)
        r = TP.R0 - 0.3
        self.cmd[:] = 0.0
        self.placer(r * np.cos(a), r * np.sin(a), a)
        self.dire(f"zone « {nom} » : {TP.ZONES[k][5]} — flèche haut pour y aller")

    def touche(self, k):
        c = self.cmd
        if k in (HAUT, BAS, GAUCHE, DROITE, PAGE_HAUT, PAGE_BAS) and self.mode != "marche":
            self.dire("mode équilibre : le robot ne se déplace pas (repasse en mode marche)")
            return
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
            self.placer(*self.pose())
        elif k == DEBUT:
            self.aller_zone(-1)
        c[0] = np.clip(c[0], *LIM_VX)
        c[1] = np.clip(c[1], *LIM_VY)
        c[2] = np.clip(c[2], *LIM_WZ)
        c[np.abs(c) < 1e-9] = 0.0

    # ------------------------------------------------------------------ pilote automatique
    def cmd_pilote(self, k, vx=0.10):
        """Avance le long de la zone k en corrigeant cap et écart latéral."""
        x, y, a = self.pose()
        s, l = TP.coord_zone(x, y, k)
        err = (a - np.radians(TP.ZONES[k][1]) + np.pi) % (2 * np.pi) - np.pi
        self.cmd[:] = [vx, np.clip(-0.4 * l, -0.04, 0.04), np.clip(-2.0 * err - 1.0 * l, -0.6, 0.6)]
        return s

    # ------------------------------------------------------------------ un pas de 20 ms
    def pas(self):
        e, d = self.env, self.d
        if not self.pilote:
            self.k_pilote = None
        elif self.mode == "marche" and self.chute_t is None:
            if self.k_pilote is None:                 # zone visée : celle dans la direction du robot
                x, y, a = self.pose()
                z = self.terrain.zone(x, y)
                self.k_pilote = z[0] if z else int(np.argmin([abs((a - np.radians(zz[1]) + np.pi) % (2 * np.pi)
                                                                  - np.pi) for zz in TP.ZONES]))
            if self.cmd_pilote(self.k_pilote) >= TP.ZONES[self.k_pilote][2]:
                self.cmd[:] = 0.0
                self.pilote = False
                self.dire(f"zone « {TP.ZONES[self.k_pilote][0]} » terminée !")
        if self.auto and self.pousse_pas == 0 and e.t >= self.prochaine_auto and self.chute_t is None:
            self.pousser(float(self.rng.uniform(0, 360)), self.force * float(self.rng.uniform(0.5, 1.0)))
            self.prochaine_auto = e.t + int(self.rng.integers(100, 200))
        d.xfrc_applied[e.torse, :3] = self.f_pousse if self.pousse_pas > 0 else 0.0
        self.pousse_pas = max(0, self.pousse_pas - 1)
        if self.mode == "marche":
            e.fixe = tuple(self.cmd)
            e.cmd = self.cmd.copy()
        self.obs, _, term, _, _ = e.step(self.pol[self.mode](self.obs))
        self.suivre(term)

    def suivre(self, term):
        x, y, _ = self.pose()
        p = np.array([x, y])
        dp = float(np.linalg.norm(p - self.pos_prec))
        self.pos_prec = p
        if self.chute_t is None:
            self.distance += dp
            self.hist_pos.append(p)
            if len(self.hist_pos) > 50:                   # vitesse moyenne sur 1 s, hors poussée
                p0 = self.hist_pos.pop(0)
                if self.mode == "marche" and self.poussee_suivie is None and self.pousse_pas == 0:
                    self.v_attente.append((self.env.t + 50, float(np.linalg.norm(p - p0)) / (50 * CTRL_DT)))
            while self.v_attente and self.v_attente[0][0] <= self.env.t:      # validée après 1 s sans chute
                self.v_max = max(self.v_max, self.v_attente.pop(0)[1])
        # record de zone : distance atteinte le long de la zone, essai interrompu par une chute
        z = self.terrain.zone(x, y)
        if z is not None and self.chute_t is None:
            k, s, _ = z
            if self.essai_zone is None or self.essai_zone[0] != k:
                self.essai_zone = [k, s]
            self.essai_zone[1] = max(self.essai_zone[1], s)
            L = TP.ZONES[k][2]
            if self.essai_zone[1] > self.records[k] + 1e-3:
                self.records[k] = min(self.essai_zone[1], L)
        # poussée tenue (2 s sans chute)
        if self.poussee_suivie and self.env.t >= self.poussee_suivie[1] and self.chute_t is None:
            f = self.poussee_suivie[0]
            if f > self.f_max_tenue[self.mode] + 1e-6:
                self.f_max_tenue[self.mode] = f
                self.dire(f"nouvelle poussée encaissée en mode {self.mode} : {f:.1f} N")
            self.poussee_suivie = None
        if term and self.chute_t is None:
            self.chute_t = time.time()
            self.pilote = False
            self.v_attente = []
            self.chutes += 1
            self.essai_zone = None
            self.poussee_suivie = None
            self.dire("chute ! remise debout dans 1,5 s")
        if self.chute_t is not None and time.time() - self.chute_t > (6.0 if self.ralenti else 1.5):
            xr, yr, ar = self.pose()
            self.placer(xr, yr, ar)

    # ------------------------------------------------------------------ affichage
    def texte_hud(self):
        x, y, _ = self.pose()
        v, wz = self.marche.vitesse_locale() if self.mode == "marche" else (np.zeros(2), 0.0)
        z = self.terrain.zone(x, y)
        if z is None:
            lieu = "terrain plat"
        else:
            k, s, _ = z
            lieu = (f"{TP.ZONES[k][0]} : {max(0.0, s):.2f} / {TP.ZONES[k][2]:.1f} m"
                    f"   (record {self.records[k]:.2f} m)")
        l1 = (f"{'MARCHE' if self.mode == 'marche' else 'ÉQUILIBRE'}  |  "
              f"{'robot RÉEL' if self.reel else 'robot nominal'}  |  sol {FROTTEMENTS[self.i_sol][0]}"
              f"{'  |  poussées auto' if self.auto else ''}{'  |  RALENTI x4' if self.ralenti else ''}"
              f"{'  |  PAUSE' if self.pause else ''}")
        l2 = (f"commande vx {self.cmd[0]:+.2f}  vy {self.cmd[1]:+.2f}  wz {self.cmd[2]:+.1f}   "
              f"mesure vx {self.marche.v_moy[0]:+.2f}  vy {self.marche.v_moy[1]:+.2f}"
              if self.mode == "marche" else "mode équilibre : pousse-le (panneau)")
        l3 = f"{lieu}   |   force de poussée {self.force:.1f} N"
        msg = self.message if time.time() - self.t_message < 4.0 else ""
        return f"{l1}\n{l2}\n{l3}\n{msg}"

    def texte_stats(self):
        lignes = [f"distance {self.distance:.1f} m   vitesse max {self.v_max:.2f} m/s   chutes {self.chutes}",
                  f"poussée encaissée : marche {self.f_max_tenue['marche']:.1f} N, "
                  f"équilibre {self.f_max_tenue['equilibre']:.1f} N", "records :"]
        for k, (nom, _, L, _, _, quoi) in enumerate(TP.ZONES):
            lignes.append(f"  {nom:12s} {self.records[k]:4.2f} / {L:.1f} m   ({quoi})")
        return "\n".join(lignes)

    def fleche(self, viewer):
        """Flèche rouge sur le torse pendant une poussée."""
        try:
            scn = viewer.user_scn
            scn.ngeom = 0
            if self.pousse_pas <= 0:
                return
            p = self.d.xpos[self.marche.torse].copy()
            f = self.f_pousse
            depart = p - f / np.linalg.norm(f) * (0.05 + 0.02 * np.linalg.norm(f))
            g = scn.geoms[0]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.9, 0.1, 0.1, 1.0], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, depart, p)
            scn.ngeom = 1
        except Exception:
            pass


# ====================================================================== panneau de commande (tkinter)
class Panneau:
    def __init__(self, pg):
        import tkinter as tk
        self.tk, self.pg = tk, pg
        r = self.racine = tk.Tk()
        r.title("Bbot — playground")
        r.attributes("-topmost", True)
        r.protocol("WM_DELETE_WINDOW", self.fermer)
        self.ouvert = True
        police = ("Segoe UI", 10)

        f = tk.LabelFrame(r, text="Mode", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.v_mode = tk.StringVar(value=pg.mode)
        for txt, val in (("Marche", "marche"), ("Équilibre", "equilibre")):
            tk.Radiobutton(f, text=txt, variable=self.v_mode, value=val, font=police,
                           command=lambda: pg.demander(pg.changer_mode, self.v_mode.get())).pack(side="left")
        self.v_reel = tk.BooleanVar(value=pg.reel)
        tk.Checkbutton(f, text="robot réel (randomisé)", variable=self.v_reel, font=police,
                       command=lambda: pg.demander(pg.basculer_reel, self.v_reel.get())).pack(side="left", padx=8)

        f = tk.LabelFrame(r, text="Poussées (0,1 s sur le torse)", font=police)
        f.pack(fill="x", padx=6, pady=3)
        g = tk.Frame(f)
        g.pack(side="left", padx=4)
        for txt, ang, ligne, col in (("↑ avant", 0, 0, 1), ("← gauche", 90, 1, 0), ("droite →", -90, 1, 2),
                                     ("↓ arrière", 180, 2, 1)):
            tk.Button(g, text=txt, width=9, font=police,
                      command=lambda a=ang: pg.demander(pg.pousser, a)).grid(row=ligne, column=col, padx=1, pady=1)
        tk.Button(g, text="hasard", width=9, font=police,
                  command=lambda: pg.demander(pg.pousser, float(pg.rng.uniform(0, 360)))).grid(row=1, column=1)
        h = tk.Frame(f)
        h.pack(side="left", padx=8)
        self.v_force = tk.DoubleVar(value=pg.force)
        tk.Scale(h, from_=1, to=10, resolution=0.5, orient="horizontal", label="force (N)", length=170,
                 variable=self.v_force, font=police, takefocus=0,
                 command=lambda v: setattr(pg, "force", float(v))).pack()
        self.v_auto = tk.BooleanVar(value=pg.auto)
        tk.Checkbutton(h, text="poussées automatiques (2-4 s)", variable=self.v_auto, font=police,
                       command=lambda: setattr(pg, "auto", self.v_auto.get())).pack(anchor="w")

        f = tk.LabelFrame(r, text="Aller à une zone", font=police)
        f.pack(fill="x", padx=6, pady=3)
        tk.Button(f, text="Départ", width=11, font=police,
                  command=lambda: pg.demander(pg.aller_zone, -1)).grid(row=0, column=0, padx=1, pady=1)
        for k, z in enumerate(TP.ZONES):
            tk.Button(f, text=z[0], width=11, font=police,
                      command=lambda k=k: pg.demander(pg.aller_zone, k)).grid(row=(k + 1) // 4, column=(k + 1) % 4,
                                                                padx=1, pady=1)
        self.v_pilote = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="pilote auto : traverser la zone tout droit", variable=self.v_pilote, font=police,
                       command=lambda: setattr(pg, "pilote", self.v_pilote.get())).grid(row=2, column=0,
                                                                                       columnspan=4, sticky="w")

        f = tk.LabelFrame(r, text="Sol et temps", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.v_sol = tk.IntVar(value=0)
        for i, (nom, mu) in enumerate(FROTTEMENTS):
            tk.Radiobutton(f, text=f"{nom} (µ {mu})", variable=self.v_sol, value=i, font=police,
                           command=self.changer_sol).pack(side="left")
        self.v_ralenti = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="ralenti x4", variable=self.v_ralenti, font=police,
                       command=lambda: setattr(pg, "ralenti", self.v_ralenti.get())).pack(side="left", padx=6)
        self.v_pause = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="pause", variable=self.v_pause, font=police,
                       command=lambda: setattr(pg, "pause", self.v_pause.get())).pack(side="left")

        f = tk.Frame(r)
        f.pack(fill="x", padx=6, pady=3)
        tk.Button(f, text="Remettre debout", font=police, command=lambda: pg.demander(lambda: pg.placer(*pg.pose()))).pack(side="left")
        tk.Button(f, text="STOP", font=police, command=lambda: pg.demander(pg.touche, ENTREE)).pack(side="left", padx=6)
        tk.Label(f, text="déplacement : flèches, Page préc./suiv. (fenêtre 3D ou ici)",
                 font=("Segoe UI", 9)).pack(side="left")

        self.stats = tk.Label(r, text="", justify="left", anchor="w", font=("Consolas", 9))
        self.stats.pack(fill="x", padx=6, pady=4)

        for nom, code in (("<Up>", HAUT), ("<Down>", BAS), ("<Left>", GAUCHE), ("<Right>", DROITE),
                          ("<Prior>", PAGE_HAUT), ("<Next>", PAGE_BAS), ("<Return>", ENTREE),
                          ("<Delete>", SUPPR), ("<Home>", DEBUT)):
            r.bind(nom, lambda ev, c=code: pg.demander(pg.touche, c))
        self.dernier = 0.0

    def changer_sol(self):
        def f(i):
            self.pg.i_sol = i
            self.pg.appliquer_sol()
            self.pg.dire(f"sol {FROTTEMENTS[i][0]}")
        self.pg.demander(f, self.v_sol.get())

    def fermer(self):
        self.ouvert = False
        self.racine.destroy()

    def maj(self):
        if not self.ouvert:
            return
        if time.time() - self.dernier > 0.2:
            self.v_mode.set(self.pg.mode)
            self.v_pilote.set(self.pg.pilote)
            self.stats.config(text=self.pg.texte_stats())
            self.dernier = time.time()
        try:
            self.racine.update()
        except self.tk.TclError:
            self.ouvert = False


# ====================================================================== banc automatique (sans fenêtre)
def banc(pg, essais=3, duree=40.0, vx=0.10):
    """Chaque zone parcourue en marche droite à vx, cap et écart latéral corrigés ; distance max atteinte."""
    print(f"banc : {essais} essais par zone (nominal puis robot réel), vx {vx} m/s, {duree:.0f} s max")
    res = {}
    for reel in (False, True):
        pg.reel = reel
        for k, (nom, ang, L, *_r) in enumerate(TP.ZONES):
            meilleurs = []
            for e_ in range(essais):
                pg.mode = "marche"
                pg.aller_zone(k)
                s_max, fin = 0.0, "temps écoulé"
                for t in range(int(duree / CTRL_DT)):
                    s = pg.cmd_pilote(k, vx)
                    pg.pas()
                    if pg.chute_t is not None:
                        fin = "chute"
                        break
                    s_max = max(s_max, float(s))
                    if s >= L:
                        fin = "réussi"
                        break
                meilleurs.append((min(s_max, L), fin))
            res[(reel, nom)] = meilleurs
            txt = ", ".join(f"{s:.2f} m ({f})" for s, f in meilleurs)
            print(f"  {'réel   ' if reel else 'nominal'} {nom:12s} / {L:.1f} m : {txt}", flush=True)
    return res


# ====================================================================== principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marche", default=ZIP_MARCHE)
    ap.add_argument("--equilibre", default=ZIP_EQUILIBRE)
    ap.add_argument("--banc", action="store_true", help="parcours automatique de chaque zone, sans fenêtre")
    ap.add_argument("--essais", type=int, default=3)
    ap.add_argument("--sans_panneau", action="store_true")
    args = ap.parse_args()
    pg = Playground(args.marche, args.equilibre)
    if args.banc:
        banc(pg, args.essais)
        return

    import mujoco.viewer
    print(__doc__.split("Usage")[0])
    panneau = None
    if not args.sans_panneau:
        try:
            panneau = Panneau(pg)
        except Exception as ex:                       # pas de tkinter : clavier seulement
            print("panneau indisponible :", ex)
    with mujoco.viewer.launch_passive(pg.m, pg.d, key_callback=lambda k: pg.demander(pg.touche, k)) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pg.marche.torse
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 1.0, -20, 150
        while viewer.is_running():
            t0 = time.time()
            if panneau:
                panneau.maj()
            with viewer.lock():
                pg.traiter()
                if not pg.pause:
                    pg.pas()
                    pg.fleche(viewer)
            if hasattr(viewer, "set_texts"):
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      pg.texte_hud(), ""))
                except Exception:
                    pass
            viewer.sync()
            dt = CTRL_DT * (4.0 if pg.ralenti else 1.0)
            time.sleep(max(0.0, dt - (time.time() - t0)))
    if panneau and panneau.ouvert:
        panneau.fermer()


if __name__ == "__main__":
    main()
