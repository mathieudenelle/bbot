"""
arene.py — l'arène de Bbot : piloter le robot au clavier sur des cartes générées, avec obstacles physiques et
pièges dynamiques, courbes en direct et statistiques de robustesse.

Cartes (arene_cartes.py, chacune régénérable : graine + difficulté 1-10) :
  Champ de débris          cailloux, briques, planches, tubes, plaques, rochers en vrac (ils bougent)
  Terrain accidenté        relief aléatoire multi-échelle, collines, rochers
  Escaliers                4 couloirs : réguliers, irréguliers, cuvette, pas japonais
  Plateformes basculantes  dalles sur pivot à ressort + grande bascule
  Tapis roulants           à contre-sens et transversal (vitesse réglable)
  Parcours mixte           tout à la suite, ligne d'arrivée et chrono
  Playground v1            les 6 zones de playground.py
  Bac à sable              sol plat (balles, poussées)

Politiques : marche runs/marche_v16 (avance, recule, tourne, pas chassés), équilibre runs/equilibre_v8.

Fenêtre MuJoCo (ou panneau) :
  Flèches haut / bas         avancer / reculer          Flèches gauche / droite   tourner
  Page préc. / Page suiv.    pas chassé gauche / droite Entrée                    STOP
  Suppr                      remettre debout sur place  Début (Home)              retour au départ
Panneau : carte, difficulté, graine, balles (vitesse, masse, rafales), poussées, vitesse des tapis, sol glissant,
caméra (poursuite, orbite, côté, dessus, libre), ralenti, pause, stats (export CSV).
Fenêtre « Courbes » : inclinaison, vitesses, articulations, couples (% du max), appuis des pieds (10 s).

Usage (depuis sim/) :
  python arene.py                       # carte « débris », difficulté 5
  python arene.py --carte mixte --diff 8 --graine 3
  python arene.py --banc                # sans fenêtre : marche droite sur chaque carte, stats imprimées
"""
import argparse
import csv
import os
import pickle
import threading
import time
from datetime import datetime

import numpy as np

import arene_cartes as AC
os.environ["GETUP_XML"] = AC.ecrire_xml()        # AVANT d'importer les environnements

import mujoco                                      # noqa: E402
from stable_baselines3 import PPO                  # noqa: E402

import getup_env as G                              # noqa: E402
import marche_env_v13 as V13                       # noqa: E402
import marche_env_v16 as M16                       # noqa: E402
import equilibre_env_v8 as E8                      # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
ZIP_MARCHE = "runs/marche_v16/ppo_106000000_steps.zip"
ZIP_EQUILIBRE = "runs/equilibre_v8/ppo_110000016_steps.zip"
FICHIER_STATS = os.path.join(ICI, "arene_stats.csv")
CTRL_DT = V13.CTRL_DT
LIM_VX, LIM_VY, LIM_WZ = V13.VX, V13.VY, V13.WZ
PAS_VX, PAS_VY, PAS_WZ = 0.02, 0.02, 0.1
FROTTEMENTS = [("normal", 1.0), ("glissant", 0.5), ("très glissant", 0.3)]
CAMERAS = ["poursuite", "orbite", "côté", "dessus", "libre"]
HAUT, BAS, GAUCHE, DROITE = 265, 264, 263, 262            # codes clavier GLFW
PAGE_HAUT, PAGE_BAS, ENTREE, SUPPR, DEBUT = 266, 267, 257, 261, 268
ARTICULATIONS = ["hanche_tangage_G", "genou_G", "cheville_G", "hanche_tangage_D", "genou_D", "cheville_D"]
N_HIST = 500                                              # 10 s d'historique


# ====================================================================== environnements sur le terrain
class SurTerrain:
    """Chute mesurée par rapport au sol sous le robot ; pas de curriculum."""
    monde = None

    def tombe(self):
        x, y, z = self.d.qpos[0:3]
        return (z - self.monde.hauteur(x, y) < V13.Z_CHUTE
                or self.gravite_projetee()[2] > V13.INCLINAISON_CHUTE or self.appui_interdit() > 0)

    def maj_curriculum(self, tombe):
        pass


class MarchePG(SurTerrain, M16.MarcheEnv):
    def appliquer_poussees(self):          # les poussées sont gérées par l'arène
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


def angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ====================================================================== historique (courbes)
COLONNES = (["roulis", "tangage", "vx_cmd", "vx", "vy"] + [f"q_{n}" for n in ARTICULATIONS]
            + [f"c_{n}" for n in ARTICULATIONS] + ["f_G", "f_D"])


class Historique:
    def __init__(self):
        self.t = np.full(N_HIST, np.nan)
        self.v = np.full((N_HIST, len(COLONNES)), np.nan)
        self.i = 0

    def ajouter(self, t, valeurs):
        k = self.i % N_HIST
        self.t[k], self.v[k] = t, valeurs
        self.i += 1

    def vider(self):
        self.t[:] = np.nan
        self.v[:] = np.nan

    def tableau(self):
        ordre = np.roll(np.arange(N_HIST), -(self.i % N_HIST))
        t = self.t[ordre]
        return t - np.nanmax(t) if np.isfinite(t).any() else t, self.v[ordre]


# ====================================================================== arène
class Arene:
    def __init__(self, zip_marche=ZIP_MARCHE, zip_equilibre=ZIP_EQUILIBRE, carte="debris", diff=5, graine=0):
        self.marche = MarchePG(dr=False)
        self.m, self.d = self.marche.m, self.marche.d
        self.monde = AC.Monde(self.m)
        SurTerrain.monde = self.monde
        self.eq = EquilibrePG(dr=False, poussees_auto=False, aide=0.0)
        self.eq.m, self.eq.d = self.m, self.d                 # un seul monde, affiché par la fenêtre
        self.pol = {"marche": charger(zip_marche), "equilibre": charger(zip_equilibre)}
        m = self.m
        self.torse = self.marche.torse
        self.pieds = [m.geom("pied_G").id, m.geom("pied_D").id]
        self.i_art = [self.marche.noms.index(n) for n in ARTICULATIONS]
        self.terrain_geoms = np.array([self.monde.sol]
                                      + [o["geom"] for li in self.monde.plateaux for o in li]
                                      + [la["geom"] for t in self.monde.tapis for la in t["lames"]])
        self.rng = np.random.default_rng(graine)
        self.mode, self.reel = "marche", False
        self.cmd = np.zeros(3)
        self.pause, self.ralenti = False, False
        self.force, self.poussees_auto = 5.0, False
        self.pousse_pas, self.f_pousse = 0, np.zeros(3)
        self.v_balle, self.balles_auto = 3.0, False
        self.i_sol = 0
        self.camera = "poursuite"
        self.message, self.t_message = "", 0.0
        self.file = []
        self.gpu = False                                  # relief / texture à recharger dans la fenêtre
        self.n_pas = 0
        self.prochaine_poussee = self.prochaine_balle = 0
        self.balles_suivies = []                          # instants de fin des balles en cours d'évaluation
        self.stats = {}
        self.hist = Historique()
        mujoco.mj_forward(m, self.d)
        self.poids = float(m.body_subtreemass[self.torse]) * 9.81
        self.charger_carte(carte, graine, diff)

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
        print(texte, flush=True)

    def pose(self):
        R = self.d.xmat[self.torse].reshape(3, 3)
        return float(self.d.qpos[0]), float(self.d.qpos[1]), float(np.arctan2(R[1, 0], R[0, 0]))

    def stat(self):
        c = self.carte
        cle = (c.cle, c.diff, self.reel)
        if cle not in self.stats:
            self.stats[cle] = dict(distance=0.0, temps=0.0, chutes=0, serie=0.0, serie_max=0.0, progression=0.0,
                                   record_temps=None, balles=0, balles_tenues=0)
        return self.stats[cle]

    # ------------------------------------------------------------------ carte et placement
    def charger_carte(self, cle, graine=None, diff=None):
        graine = self.carte.graine if graine is None else int(graine)
        diff = self.carte.diff if diff is None else int(diff)
        t0 = time.time()
        self.carte = AC.generer(cle, graine, diff)
        self.monde.appliquer(self.carte, self.d)
        self.gpu = True
        self.cmd[:] = 0.0
        self.placer(*self.carte.depart, depuis_depart=True)
        self.dire(f"{self.carte.nom} — difficulté {diff}, graine {graine} : {self.carte.description} "
                  f"({time.time() - t0:.1f} s)")

    def placer(self, x, y, lacet, depuis_depart=False):
        """Remet le robot debout (épisode neuf de la politique active) en (x, y), tourné de « lacet »."""
        e, d = self.env, self.d
        m = self.m
        etat = self.monde.sauver(d)
        m.qpos0[self.monde.qadr_obj] = etat[0]          # le reset laisse les objets où ils sont
        # le reset pose le robot en (0, 0) pendant 0,3 s : on l'y pose sur le plan invisible z = 0, seul, pour
        # partir d'un état standard quel que soit le terrain (dalle, fosse, débris...)
        ct, ca = m.geom_contype.copy(), m.geom_conaffinity.copy()
        autres = ~self.monde.est_robot
        m.geom_contype[autres] = m.geom_conaffinity[autres] = 0
        m.geom_conaffinity[self.monde.plan] = 1
        e.dr_force = self.reel
        try:
            self.obs, _ = e.reset(seed=int(self.rng.integers(10 ** 6)))
        finally:
            m.geom_contype[:], m.geom_conaffinity[:] = ct, ca
        self.monde.restaurer(d, etat)
        self.monde.reappliquer()
        self.monde.degager(d, x, y)
        q = d.qpos
        q[3:7] = quat_mul(quat_lacet(lacet), q[3:7])
        q[2] += self.monde.hauteur_max(x, y) + 0.002
        q[0:2] = [x, y]
        d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.m, d)
        self.base_frottement = self.m.geom_friction[self.terrain_geoms, 0].copy()
        self.appliquer_sol()
        self.pousse_pas, self.chute_t = 0, None
        self.pos_prec = np.array([x, y])
        self.essai_propre = depuis_depart          # parti du départ sans chute : compte pour la progression
        self.t_essai = self.n_pas
        self.balles_suivies = []

    def appliquer_sol(self):
        self.m.geom_friction[self.terrain_geoms, 0] = self.base_frottement * FROTTEMENTS[self.i_sol][1]

    def progression(self, x, y):
        x0, y0, a0 = self.carte.depart
        if self.carte.arrivee is not None:
            return (x - x0) * np.cos(a0) + (y - y0) * np.sin(a0)
        return float(np.hypot(x - x0, y - y0))

    # ------------------------------------------------------------------ actions (clavier / panneau)
    def changer_mode(self, mode=None):
        mode = mode or ("equilibre" if self.mode == "marche" else "marche")
        if mode == self.mode:
            return
        x, y, a = self.pose()
        self.mode = mode
        self.cmd[:] = 0.0
        self.placer(x, y, a)
        self.dire("mode ÉQUILIBRE : pousse-le, bombarde-le !" if mode == "equilibre" else "mode MARCHE")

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

    def lancer_balle(self, angle_robot_deg=None):
        """Balle tirée vers le torse depuis 0,9 m ; angle = d'où elle vient (repère robot), au hasard si None."""
        if self.chute_t is not None:
            return
        a_rob = float(self.rng.uniform(0, 360)) if angle_robot_deg is None else angle_robot_deg
        a = self.pose()[2] + np.radians(a_rob)
        cible = self.d.xpos[self.torse].copy()
        self.monde.lancer_balle(self.d, cible, a, self.v_balle, self.rng, self.n_pas + 200)
        self.stat()["balles"] += 1
        self.balles_suivies.append(self.n_pas + 100)          # tenue = 2 s sans chute

    def regler_masse_balle(self, mb):
        self.monde.regler_masse_balle(mb)

    def retour_depart(self):
        self.cmd[:] = 0.0
        self.placer(*self.carte.depart, depuis_depart=True)
        self.dire("retour au départ")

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
            self.retour_depart()
        c[0] = np.clip(c[0], *LIM_VX)
        c[1] = np.clip(c[1], *LIM_VY)
        c[2] = np.clip(c[2], *LIM_WZ)
        c[np.abs(c) < 1e-9] = 0.0

    def reinit_stats(self):
        self.stats = {}
        self.dire("statistiques remises à zéro")

    def exporter(self):
        neuf = not os.path.exists(FICHIER_STATS)
        with open(FICHIER_STATS, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            if neuf:
                w.writerow(["date", "carte", "difficulte", "robot", "distance_m", "temps_s", "chutes",
                            "m_par_chute", "serie_max_m", "progression_m", "record_parcours_s",
                            "balles", "balles_tenues"])
            date = datetime.now().strftime("%Y-%m-%d %H:%M")
            for (cle, diff, reel), s in sorted(self.stats.items()):
                w.writerow([date, cle, diff, "reel" if reel else "nominal", f"{s['distance']:.2f}",
                            f"{s['temps']:.1f}", s["chutes"], f"{s['distance'] / max(1, s['chutes']):.2f}",
                            f"{s['serie_max']:.2f}", f"{s['progression']:.2f}",
                            "" if s["record_temps"] is None else f"{s['record_temps']:.1f}",
                            s["balles"], s["balles_tenues"]])
        self.dire(f"stats ajoutées à {FICHIER_STATS}")

    # ------------------------------------------------------------------ un pas de 20 ms
    def pas(self):
        e, d = self.env, self.d
        self.monde.pas(d, self.n_pas)
        libre = self.chute_t is None
        if self.poussees_auto and self.pousse_pas == 0 and self.n_pas >= self.prochaine_poussee and libre:
            self.pousser(float(self.rng.uniform(0, 360)), self.force * float(self.rng.uniform(0.5, 1.0)))
            self.prochaine_poussee = self.n_pas + int(self.rng.integers(100, 200))
        if self.balles_auto and self.n_pas >= self.prochaine_balle and libre:
            self.lancer_balle()
            self.prochaine_balle = self.n_pas + int(self.rng.integers(75, 150))
        d.xfrc_applied[self.torse, :3] = self.f_pousse if self.pousse_pas > 0 else 0.0
        self.pousse_pas = max(0, self.pousse_pas - 1)
        if self.mode == "marche":
            e.fixe = tuple(self.cmd)
            e.cmd = self.cmd.copy()
        self.obs, _, term, _, _ = e.step(self.pol[self.mode](self.obs))
        self.n_pas += 1
        self.suivre(term)
        self.enregistrer()

    def suivre(self, term):
        x, y, _ = self.pose()
        p = np.array([x, y])
        dp = float(np.linalg.norm(p - self.pos_prec))
        self.pos_prec = p
        s = self.stat()
        if self.chute_t is None:
            s["distance"] += dp
            s["temps"] += CTRL_DT
            s["serie"] += dp
            s["serie_max"] = max(s["serie_max"], s["serie"])
            if self.essai_propre:
                prog = self.progression(x, y)
                s["progression"] = max(s["progression"], prog)
                if self.carte.longueur is not None and prog >= self.carte.longueur:
                    dt = (self.n_pas - self.t_essai) * CTRL_DT
                    if s["record_temps"] is None or dt < s["record_temps"]:
                        s["record_temps"] = dt
                    self.dire(f"ARRIVÉE en {dt:.1f} s !  (record {s['record_temps']:.1f} s)")
                    self.essai_propre = False
            while self.balles_suivies and self.balles_suivies[0] <= self.n_pas:
                self.balles_suivies.pop(0)
                s["balles_tenues"] += 1
        if term and self.chute_t is None:
            self.chute_t = time.time()
            s["chutes"] += 1
            s["serie"] = 0.0
            self.essai_propre = False
            self.balles_suivies = []
            self.dire("chute ! remise debout dans 1,5 s (Début = retour au départ)")
        if self.chute_t is not None and time.time() - self.chute_t > (6.0 if self.ralenti else 1.5):
            self.placer(*self.pose())

    def enregistrer(self):
        d = self.d
        R = d.xmat[self.torse].reshape(3, 3)
        roulis = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        tangage = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
        v, _ = self.marche.vitesse_locale()
        e = self.env
        q = np.degrees(d.qpos[e.qadr[self.i_art]])
        tau = 100.0 * np.abs(d.actuator_force[self.i_art]) / np.maximum(self.m.actuator_forcerange[self.i_art, 1], 1e-6)
        _, f = self.monde.contacts_pieds(d, self.pieds)
        self.hist.ajouter(self.n_pas * CTRL_DT, np.concatenate([[roulis, tangage, self.cmd[0], v[0], v[1]], q, tau, f]))

    # ------------------------------------------------------------------ affichage
    def texte_hud(self):
        x, y, _ = self.pose()
        s = self.stat()
        l1 = (f"{self.carte.nom}  (diff. {self.carte.diff}, graine {self.carte.graine})  |  "
              f"{'MARCHE' if self.mode == 'marche' else 'ÉQUILIBRE'}  |  {'robot RÉEL' if self.reel else 'nominal'}"
              f"  |  sol {FROTTEMENTS[self.i_sol][0]}{'  |  RALENTI x4' if self.ralenti else ''}"
              f"{'  |  PAUSE' if self.pause else ''}")
        l2 = (f"commande vx {self.cmd[0]:+.2f}  vy {self.cmd[1]:+.2f}  wz {self.cmd[2]:+.1f}   "
              f"mesure vx {self.marche.v_moy[0]:+.2f}  vy {self.marche.v_moy[1]:+.2f}"
              if self.mode == "marche" else "mode équilibre : pousse-le, lance des balles (panneau)")
        prog = f"progression {self.progression(x, y):.2f} m" if self.essai_propre else "essai hors départ"
        if self.carte.longueur is not None and self.essai_propre:
            prog += f" / {self.carte.longueur:.1f} m   chrono {(self.n_pas - self.t_essai) * CTRL_DT:.1f} s"
        l3 = f"{prog}   |   record {s['progression']:.2f} m   |   série {s['serie']:.2f} m   |   chutes {s['chutes']}"
        msg = self.message if time.time() - self.t_message < 4.0 else ""
        return f"{l1}\n{l2}\n{l3}\n{msg}"

    def texte_stats(self):
        lignes = [f"{'carte':17s}{'dif':>3s} {'robot':7s}{'dist':>6s}{'chut':>5s}{'m/ch':>6s}{'série':>6s}"
                  f"{'prog':>6s}{'chrono':>7s}{'balles':>8s}"]
        for (cle, diff, reel), s in sorted(self.stats.items()):
            if s["temps"] < 0.5:
                continue
            chrono = "-" if s["record_temps"] is None else f"{s['record_temps']:.1f}"
            lignes.append(f"{AC.NOMS_CARTES[cle][:16]:17s}{diff:3d} {'réel' if reel else 'nomin.':7s}"
                          f"{s['distance']:6.1f}{s['chutes']:5d}{s['distance'] / max(1, s['chutes']):6.1f}"
                          f"{s['serie_max']:6.1f}{s['progression']:6.2f}{chrono:>7s}"
                          f"{s['balles_tenues']:>4d}/{s['balles']:<3d}")
        return "\n".join(lignes)

    def fleche(self, viewer):
        """Flèche rouge sur le torse pendant une poussée."""
        try:
            scn = viewer.user_scn
            scn.ngeom = 0
            if self.pousse_pas <= 0:
                return
            p = self.d.xpos[self.torse].copy()
            f = self.f_pousse
            depart = p - f / np.linalg.norm(f) * (0.05 + 0.02 * np.linalg.norm(f))
            g = scn.geoms[0]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.9, 0.1, 0.1, 1.0], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, depart, p)
            scn.ngeom = 1
        except Exception:
            pass

    def regler_camera(self, viewer):
        cam = viewer.cam
        if getattr(self, "camera_prec", None) != self.camera:
            self.camera_prec = self.camera
            if self.camera == "libre":
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                return
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam.trackbodyid = self.torse
            if self.camera == "dessus":
                cam.distance, cam.elevation = 2.5, -88
            else:
                cam.distance, cam.elevation = 1.0, -20
        if self.camera in ("poursuite", "côté"):
            cible = np.degrees(self.pose()[2]) + (90.0 if self.camera == "côté" else 0.0)
            cam.azimuth += np.degrees(angle(np.radians(cible - cam.azimuth))) * 0.06


# ====================================================================== courbes (matplotlib dans tkinter)
class Courbes:
    def __init__(self, racine, ar):
        import tkinter as tk
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.ar = ar
        self.top = tk.Toplevel(racine)
        self.top.title("Bbot — courbes (10 s)")
        self.top.protocol("WM_DELETE_WINDOW", self.fermer)
        self.ouvert = True
        fig = self.fig = Figure(figsize=(7.2, 8.6), dpi=90)
        fig.subplots_adjust(left=0.10, right=0.80, top=0.98, bottom=0.05, hspace=0.25)
        lo = np.degrees(ar.m.actuator_ctrlrange[ar.i_art, 0].min())
        hi = np.degrees(ar.m.actuator_ctrlrange[ar.i_art, 1].max())
        coul = ["tab:blue", "tab:orange", "tab:green"]
        art = [(f"{n.split('_')[0].replace('hanche', 'hanche t.')} {n[-1]}", coul[i % 3], "-" if i < 3 else "--")
               for i, n in enumerate(ARTICULATIONS)]
        panneaux = [
            ("inclinaison (°)", (-35, 35), [("roulis", "tab:blue", "-", 0), ("tangage", "tab:orange", "-", 1)]),
            ("vitesse (m/s)", (-0.25, 0.30), [("vx consigne", "0.5", "--", 2), ("vx mesurée", "tab:blue", "-", 3),
                                              ("vy mesurée", "tab:red", "-", 4)]),
            ("articulations (°)", (lo - 5, hi + 5), [(a[0], a[1], a[2], 5 + i) for i, a in enumerate(art)]),
            ("couple / max (%)", (0, 110), [(a[0], a[1], a[2], 11 + i) for i, a in enumerate(art)]),
            ("appui pieds (N)", (0, 2.5 * ar.poids), [("pied G", "tab:purple", "-", 17),
                                                      ("pied D", "tab:olive", "-", 18)]),
        ]
        self.axes, self.lignes = [], []
        for k, (titre, ylim, series) in enumerate(panneaux):
            ax = fig.add_subplot(len(panneaux), 1, k + 1)
            ax.set_xlim(-N_HIST * CTRL_DT, 0)
            ax.set_ylim(*ylim)
            ax.set_ylabel(titre, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            if k < len(panneaux) - 1:
                ax.tick_params(labelbottom=False)
            if titre.startswith("couple"):
                ax.axhline(100, color="r", lw=0.8, alpha=0.6)
            if titre.startswith("appui"):
                ax.axhline(ar.poids, color="0.4", lw=0.8, ls=":")
            for nom, c, ls, col in series:
                ln, = ax.plot([], [], color=c, ls=ls, lw=1.2, label=nom, animated=True)
                self.lignes.append((ax, ln, col))
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
            self.axes.append(ax)
        self.axes[-1].set_xlabel("temps (s)", fontsize=8)
        self.canvas = FigureCanvasTkAgg(fig, master=self.top)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.fond = None
        self.canvas.mpl_connect("draw_event", self._fond)
        self.canvas.draw()
        self.dernier = 0.0

    def _fond(self, _ev=None):
        self.fond = self.canvas.copy_from_bbox(self.fig.bbox)

    def fermer(self):
        self.ouvert = False
        self.top.destroy()

    def maj(self):
        if not self.ouvert or time.time() - self.dernier < 0.1:
            return
        self.dernier = time.time()
        t, v = self.ar.hist.tableau()
        for _ax, ln, col in self.lignes:
            ln.set_data(t, v[:, col])
        if self.fond is None:
            self.canvas.draw()
            return
        self.canvas.restore_region(self.fond)
        for ax, ln, _col in self.lignes:
            ax.draw_artist(ln)
        self.canvas.blit(self.fig.bbox)


# ====================================================================== panneau de commande (tkinter)
class Panneau:
    def __init__(self, ar, courbes=True):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ar = tk, ar
        r = self.racine = tk.Tk()
        r.title("Bbot — arène")
        r.attributes("-topmost", True)
        r.protocol("WM_DELETE_WINDOW", self.fermer)
        self.ouvert = True
        police = ("Segoe UI", 10)
        demander = ar.demander
        gauche, droite = tk.Frame(r), tk.Frame(r)
        gauche.grid(row=0, column=0, sticky="n")
        droite.grid(row=0, column=1, sticky="n")

        # --- carte
        f = tk.LabelFrame(gauche, text="Carte", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.cles = [c for c, _ in AC.CARTES]
        self.v_carte = tk.StringVar(value=AC.NOMS_CARTES[ar.carte.cle])
        cb = ttk.Combobox(f, textvariable=self.v_carte, values=[AC.NOMS_CARTES[c] for c in self.cles],
                          state="readonly", width=24, font=police)
        cb.grid(row=0, column=0, columnspan=3, sticky="w", padx=2, pady=2)
        cb.bind("<<ComboboxSelected>>", lambda ev: self.generer())
        self.v_diff = tk.IntVar(value=ar.carte.diff)
        tk.Scale(f, from_=1, to=10, orient="horizontal", label="difficulté", length=150, variable=self.v_diff,
                 font=police, takefocus=0).grid(row=1, column=0, rowspan=2)
        tk.Label(f, text="graine", font=police).grid(row=1, column=1, sticky="e")
        self.v_graine = tk.IntVar(value=ar.carte.graine)
        tk.Spinbox(f, from_=0, to=9999, textvariable=self.v_graine, width=6, font=police).grid(row=1, column=2)
        tk.Button(f, text="🎲 nouvelle", font=police, command=self.hasard).grid(row=2, column=1)
        tk.Button(f, text="Générer", font=police, command=self.generer).grid(row=2, column=2, padx=2)
        self.desc = tk.Label(f, text="", font=("Segoe UI", 9), wraplength=330, justify="left", anchor="w")
        self.desc.grid(row=3, column=0, columnspan=3, sticky="w")

        # --- robot
        f = tk.LabelFrame(gauche, text="Robot", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.v_mode = tk.StringVar(value=ar.mode)
        for txt, val in (("Marche", "marche"), ("Équilibre", "equilibre")):
            tk.Radiobutton(f, text=txt, variable=self.v_mode, value=val, font=police,
                           command=lambda: demander(ar.changer_mode, self.v_mode.get())).grid(row=0, column=["marche", "equilibre"].index(val), sticky="w")
        self.v_reel = tk.BooleanVar(value=ar.reel)
        tk.Checkbutton(f, text="robot réel (randomisé)", variable=self.v_reel, font=police,
                       command=lambda: demander(ar.basculer_reel, self.v_reel.get())).grid(row=0, column=2, sticky="w")
        tk.Button(f, text="STOP", font=police, width=9,
                  command=lambda: demander(ar.touche, ENTREE)).grid(row=1, column=0, padx=1, pady=2)
        tk.Button(f, text="Relever", font=police, width=9,
                  command=lambda: demander(ar.touche, SUPPR)).grid(row=1, column=1, padx=1)
        tk.Button(f, text="Retour départ", font=police,
                  command=lambda: demander(ar.retour_depart)).grid(row=1, column=2, padx=1, sticky="w")
        tk.Label(f, text="flèches : avancer / tourner — Page préc./suiv. : pas chassés",
                 font=("Segoe UI", 8)).grid(row=2, column=0, columnspan=3, sticky="w")

        # --- balles
        f = tk.LabelFrame(gauche, text="Balles lancées sur le torse", font=police)
        f.pack(fill="x", padx=6, pady=3)
        g = tk.Frame(f)
        g.pack(side="left", padx=2)
        for txt, ang, ligne, col in (("devant", 0, 0, 1), ("gauche", 90, 1, 0), ("droite", -90, 1, 2),
                                     ("derrière", 180, 2, 1)):
            tk.Button(g, text=txt, width=7, font=police,
                      command=lambda a=ang: demander(ar.lancer_balle, a)).grid(row=ligne, column=col, padx=1, pady=1)
        tk.Button(g, text="hasard", width=7, font=police,
                  command=lambda: demander(ar.lancer_balle)).grid(row=1, column=1)
        h = tk.Frame(f)
        h.pack(side="left", padx=4)
        self.v_vb = tk.DoubleVar(value=ar.v_balle)
        tk.Scale(h, from_=1, to=8, resolution=0.5, orient="horizontal", label="vitesse (m/s)", length=130,
                 variable=self.v_vb, font=police, takefocus=0,
                 command=lambda v: setattr(ar, "v_balle", float(v))).pack()
        self.v_mb = tk.DoubleVar(value=0.1)
        tk.Scale(h, from_=0.02, to=0.5, resolution=0.01, orient="horizontal", label="masse (kg)", length=130,
                 variable=self.v_mb, font=police, takefocus=0,
                 command=lambda v: demander(ar.regler_masse_balle, float(v))).pack()
        self.v_ba = tk.BooleanVar(value=False)
        tk.Checkbutton(h, text="rafale (1,5-3 s)", variable=self.v_ba, font=police,
                       command=lambda: setattr(ar, "balles_auto", self.v_ba.get())).pack(anchor="w")

        # --- poussées
        f = tk.LabelFrame(gauche, text="Poussées (0,1 s sur le torse)", font=police)
        f.pack(fill="x", padx=6, pady=3)
        for txt, ang in (("↑", 0), ("←", 90), ("→", -90), ("↓", 180)):
            tk.Button(f, text=txt, width=3, font=police,
                      command=lambda a=ang: demander(ar.pousser, a)).pack(side="left", padx=1)
        self.v_force = tk.DoubleVar(value=ar.force)
        tk.Scale(f, from_=1, to=10, resolution=0.5, orient="horizontal", label="force (N)", length=110,
                 variable=self.v_force, font=police, takefocus=0,
                 command=lambda v: setattr(ar, "force", float(v))).pack(side="left", padx=4)
        self.v_pa = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="auto", variable=self.v_pa, font=police,
                       command=lambda: setattr(ar, "poussees_auto", self.v_pa.get())).pack(side="left")

        # --- monde et vue
        f = tk.LabelFrame(droite, text="Monde", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.v_tapis = tk.DoubleVar(value=1.0)
        tk.Scale(f, from_=-2, to=2, resolution=0.1, orient="horizontal", label="vitesse des tapis (x carte)",
                 length=200, variable=self.v_tapis, font=police, takefocus=0,
                 command=lambda v: setattr(ar.monde, "facteur_tapis", float(v))).grid(row=0, column=0, columnspan=3,
                                                                                     sticky="w")
        self.v_sol = tk.IntVar(value=0)
        for i, (nom, mu) in enumerate(FROTTEMENTS):
            tk.Radiobutton(f, text=f"{nom}", variable=self.v_sol, value=i, font=police,
                           command=self.changer_sol).grid(row=1, column=i, sticky="w")
        f = tk.LabelFrame(droite, text="Vue et temps", font=police)
        f.pack(fill="x", padx=6, pady=3)
        self.v_cam = tk.StringVar(value=ar.camera)
        for i, nom in enumerate(CAMERAS):
            tk.Radiobutton(f, text=nom, variable=self.v_cam, value=nom, font=police,
                           command=lambda: setattr(ar, "camera", self.v_cam.get())).grid(row=i // 3, column=i % 3,
                                                                                         sticky="w")
        self.v_ralenti = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="ralenti x4", variable=self.v_ralenti, font=police,
                       command=lambda: setattr(ar, "ralenti", self.v_ralenti.get())).grid(row=2, column=0, sticky="w")
        self.v_pause = tk.BooleanVar(value=False)
        tk.Checkbutton(f, text="pause", variable=self.v_pause, font=police,
                       command=lambda: setattr(ar, "pause", self.v_pause.get())).grid(row=2, column=1, sticky="w")

        # --- stats
        f = tk.LabelFrame(droite, text="Robustesse (dist. et séries en m, prog. = record depuis le départ)",
                          font=police)
        f.pack(fill="both", padx=6, pady=3)
        self.stats = tk.Label(f, text="", justify="left", anchor="nw", font=("Consolas", 8), width=72, height=14)
        self.stats.pack(fill="both")
        g = tk.Frame(f)
        g.pack(fill="x")
        tk.Button(g, text="Exporter CSV", font=police, command=lambda: demander(ar.exporter)).pack(side="left")
        tk.Button(g, text="Remettre à zéro", font=police,
                  command=lambda: demander(ar.reinit_stats)).pack(side="left", padx=4)

        for nom, code in (("<Up>", HAUT), ("<Down>", BAS), ("<Left>", GAUCHE), ("<Right>", DROITE),
                          ("<Prior>", PAGE_HAUT), ("<Next>", PAGE_BAS), ("<Return>", ENTREE),
                          ("<Delete>", SUPPR), ("<Home>", DEBUT)):
            r.bind(nom, lambda ev, c=code: demander(ar.touche, c))
        self.courbes = None
        if courbes:
            try:
                self.courbes = Courbes(r, ar)
            except Exception as ex:
                print("courbes indisponibles :", ex)
        self.dernier = 0.0

    def hasard(self):
        self.v_graine.set(int(np.random.default_rng().integers(10000)))
        self.generer()

    def generer(self):
        cle = self.cles[[AC.NOMS_CARTES[c] for c in self.cles].index(self.v_carte.get())]
        try:
            graine = int(self.v_graine.get())
        except Exception:
            graine = 0
        self.ar.demander(self.ar.charger_carte, cle, graine, int(self.v_diff.get()))

    def changer_sol(self):
        def f(i):
            self.ar.i_sol = i
            self.ar.appliquer_sol()
            self.ar.dire(f"sol {FROTTEMENTS[i][0]}")
        self.ar.demander(f, self.v_sol.get())

    def fermer(self):
        self.ouvert = False
        self.racine.destroy()

    def maj(self):
        if not self.ouvert:
            return
        if time.time() - self.dernier > 0.3:
            self.v_mode.set(self.ar.mode)
            self.desc.config(text=self.ar.carte.description)
            self.stats.config(text=self.ar.texte_stats())
            self.dernier = time.time()
        try:
            if self.courbes:
                self.courbes.maj()
            self.racine.update()
        except self.tk.TclError:
            self.ouvert = False


# ====================================================================== banc (sans fenêtre)
def banc(ar, cartes, diffs, duree=25.0, vx=0.12):
    """Marche droite (cap tenu) depuis le départ de chaque carte ; relevé sur place après une chute."""
    print(f"banc : marche droite à {vx} m/s, {duree:.0f} s par essai, robot {'réel' if ar.reel else 'nominal'}")
    print(f"  {'carte':24s} dif  progression  chutes  distance")
    for cle in cartes:
        for diff in diffs:
            ar.charger_carte(cle, 0, diff)
            cap = ar.carte.depart[2]
            for _ in range(int(duree / CTRL_DT)):
                if ar.chute_t is not None:            # pas d'attente en temps réel : relevé immédiat
                    ar.placer(*ar.pose())
                ar.cmd[:] = [vx, 0.0, np.clip(-2.0 * angle(ar.pose()[2] - cap), -0.6, 0.6)]
                ar.pas()
            s = ar.stat()
            print(f"  {ar.carte.nom:24s} {diff:3d}  {s['progression']:8.2f} m  {s['chutes']:6d}  "
                  f"{s['distance']:6.2f} m", flush=True)


# ====================================================================== principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carte", default="debris", choices=[c for c, _ in AC.CARTES])
    ap.add_argument("--diff", type=int, default=5)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--marche", default=ZIP_MARCHE)
    ap.add_argument("--equilibre", default=ZIP_EQUILIBRE)
    ap.add_argument("--reel", action="store_true", help="robot randomisé (servos, masses, latence, bruit)")
    ap.add_argument("--banc", action="store_true", help="sans fenêtre : marche droite sur chaque carte")
    ap.add_argument("--diffs", default="2,5,8", help="difficultés du banc")
    ap.add_argument("--cartes", default="", help="cartes du banc (par défaut : toutes)")
    ap.add_argument("--sans_panneau", action="store_true")
    ap.add_argument("--sans_courbes", action="store_true")
    args = ap.parse_args()
    ar = Arene(args.marche, args.equilibre, args.carte, args.diff, args.graine)
    if args.reel:
        ar.basculer_reel(True)
    if args.banc:
        cartes = args.cartes.split(",") if args.cartes else [c for c, _ in AC.CARTES if c != "plat"]
        banc(ar, cartes, [int(v) for v in args.diffs.split(",")])
        return

    import mujoco.viewer
    print(__doc__.split("Usage")[0])
    panneau = None
    if not args.sans_panneau:
        try:
            panneau = Panneau(ar, courbes=not args.sans_courbes)
        except Exception as ex:                       # pas de tkinter : clavier seulement
            print("panneau indisponible :", ex)
    with mujoco.viewer.launch_passive(ar.m, ar.d, key_callback=lambda k: ar.demander(ar.touche, k)) as viewer:
        hud = {"texte": ""}

        def fil_hud():                                # set_texts attend le rendu (~50 ms) : hors de la boucle
            while viewer.is_running():
                try:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      hud["texte"], ""))
                except Exception:
                    return
                time.sleep(0.1)
        threading.Thread(target=fil_hud, daemon=True).start()
        while viewer.is_running():
            t0 = time.time()
            if panneau:
                panneau.maj()
            with viewer.lock():
                ar.traiter()
                if not ar.pause:
                    ar.pas()
                    ar.fleche(viewer)
                ar.regler_camera(viewer)
            if ar.gpu:                                # nouvelle carte : relief et texture à recharger
                ar.gpu = False
                viewer.update_hfield(ar.monde.hid)
                viewer.update_texture(ar.monde.tid)
            hud["texte"] = ar.texte_hud()
            viewer.sync()
            dt = CTRL_DT * (4.0 if ar.ralenti else 1.0)
            time.sleep(max(0.0, dt - (time.time() - t0)))
    if panneau and panneau.ouvert:
        panneau.fermer()


if __name__ == "__main__":
    main()
