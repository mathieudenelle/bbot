"""
enchainement.py — marche + relevage enchaînés en simulation, avec EXACTEMENT le code du Pi (pi/cerveau.py).

  python enchainement.py                              # fenêtre : il marche, on le pousse, il tombe, se relève, repart
  python enchainement.py --terrain blocs --diff 0.5
  python enchainement.py --test 24                    # mesures (essais par cas)
Touches : flèches haut/bas = vitesse   gauche/droite = tourner   Entrée = stop   Espace = le faire tomber (12 N)   Fin = petite poussée (3 N)
          Page préc./suiv. = type de terrain   Suppr = nouveau relief   Inser = robot réel oui/non
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import marche_env_v17 as V                                   # en premier : sol en relief + proto_v6
import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pi"))
from cerveau import Cerveau                                   # noqa: E402

DT = V.V13.CTRL_DT


class Monde(V.MarcheEnv):
    """Physique, servos, capteurs et défauts de la marche v17 ; les décisions viennent du cerveau du Pi."""

    def __init__(self, dr=False, cerveau=None):
        super().__init__(dr=dr, niveau_poussee=0.0)
        self.cerveau = cerveau or Cerveau()
        assert np.allclose(self.cerveau.marche.lo, self.lo) and np.allclose(self.cerveau.relevage.lo, self.lo), \
            "pi/*.npz exportés pour un autre corps : relancer les deux exporteurs"

    def capteurs(self):
        g, w, q, dq = self.gravite_projetee(), self.gyro(), self.q().copy(), self.dq().copy()
        if self.dr:
            r, B = self.np_random, V.G.BRUIT
            g = self.R_imu @ (g + r.normal(0, B["gravite"], 3))
            w = self.R_imu @ (w + r.normal(0, B["gyro"], 3))
            w[2] += self.biais_gyro
            q = q + self.q_offset + r.normal(0, B["q"], self.nu)
            dq = dq + r.normal(0, B["dq"], self.nu)
        return g, w, q, dq

    def debut(self, graine, typ="plat", diff=0.0, couche=False):
        self.reset(seed=graine, options=dict(terrain=(typ, diff), cmd=(0.0, 0.0, 0.0)))
        d = self.d
        if couche:                                            # posé au sol, angles au hasard
            r = self.np_random
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, np.array([1.0, r.uniform(-0.5, 0.5), 0.0]) / 1.1, r.uniform(1.5, 4.8))
            m, e = (self.lo + self.hi) / 2, 0.25 * (self.hi - self.lo)
            d.qpos[2], d.qpos[3:7] = 0.15, q / np.linalg.norm(q)
            d.qpos[self.qadr] = d.ctrl[:] = r.uniform(m - e, m + e)
            d.qvel[:] = 0
            for _ in range(500):
                mujoco.mj_step(self.m, d)
            self.ctrl_lisse, self.ctrl_prec = d.ctrl.copy(), d.ctrl.copy()
        self.force = np.zeros(3)
        self.reste = 0
        self.cerveau.demarrer(self.capteurs()[2])

    def pousser(self, f, cap, pas=5):
        self.force, self.reste = np.array([f * np.cos(cap), f * np.sin(cap), 0.0]), pas

    def avancer(self, cmd):
        """Un pas de 20 ms. Renvoie l'état du cerveau."""
        self.d.ctrl[:] = self.cerveau.pas(*self.capteurs(), cmd)
        self.d.xfrc_applied[self.torse, :3] = self.force if self.reste > 0 else 0.0
        self.reste -= 1
        self.physique()
        return self.cerveau.etat

    def debout(self):
        return bool(self.z_rel() > 0.8 * self.z_repos and self.gravite_projetee()[2] < -0.8 and not self.appui_interdit())


def essai(j):
    nom, typ, diff, dr, couche, forces, graine, duree = j
    global _m
    if "_m" not in globals() or _m.dr_force != dr:
        _m = Monde(dr=dr)
    e = _m
    e.debut(graine, typ, diff, couche)
    r = np.random.default_rng(graine)
    T = int(duree / DT)
    quand = [int(T * x) for x in np.linspace(0.2, 0.6, forces)]
    chutes, temps, debut_chute, marche, dist, p0 = 0, [], None, 0, 0.0, e.d.qpos[:2].copy()
    for t in range(T):
        if t in quand:
            e.pousser(r.uniform(12, 18), r.uniform(0, 2 * np.pi))
        etat = e.avancer((0.12, 0.0, 0.25 if (t // 250) % 2 else -0.25))
        ok = e.debout()
        if not ok and debut_chute is None:
            chutes, debut_chute = chutes + 1, t
        if debut_chute is not None and ok and etat == "marche" and e.cerveau.t_etat > 50:      # reparti depuis 1 s
            temps.append((t - debut_chute) * DT)
            debut_chute = None
        marche += ok and etat == "marche"
        if t % 25 == 0:
            dist += float(np.hypot(*(e.d.qpos[:2] - p0)))
            p0 = e.d.qpos[:2].copy()
        if np.abs(e.d.qpos[:2]).max() > V.BORD:
            break
    n = t + 1
    return nom, dict(chutes=chutes, repris=len(temps), temps=temps, fin=bool(ok and etat == "marche"), marche=marche / n, dist=dist,
                     releves=e.cerveau.chutes, coince=(n - debut_chute) * DT if debut_chute is not None else 0.0)


def test(n, procs=None, seulement=None):
    cas = [("plat réel, sans poussée", "plat", 0.0, True, False, 0), ("plat nominal, poussé", "plat", 0.0, False, False, 2), ("plat réel, poussé", "plat", 0.0, True, False, 2),
           ("départ couché, réel", "plat", 0.0, True, True, 0), ("rugueux 0.5", "rugueux", 0.5, True, False, 2),
           ("blocs 0.5", "blocs", 0.5, True, False, 2), ("pente_d 0.5", "pente_d", 0.5, True, False, 2),
           ("marches_d 0.5", "marches_d", 0.5, True, False, 2), ("mixte 0.5", "mixte", 0.5, True, False, 2)]
    J = [(*c, 9000 + i, 25.0) for c in cas if not seulement or seulement in c[0] for i in range(n)]
    R = {}
    with Pool(procs or os.cpu_count()) as p:
        for nom, r in p.imap(essai, J, 2):
            R.setdefault(nom, []).append(r)
    for nom, L in R.items():
        c, rep = sum(r["chutes"] for r in L), sum(r["repris"] for r in L)
        t = np.concatenate([r["temps"] for r in L]) if rep else np.array([np.nan])
        print(f"{nom:24s} chutes {c:3d}, reparti {rep:3d} | chute -> reparti : médiane {np.median(t):.1f} s, max {t.max():.1f} s | "
              f"en marche {100 * np.mean([r['marche'] for r in L]):.0f} % du temps | finit en marchant {np.mean([r['fin'] for r in L]):.0%} | "
              f"relevages lancés {sum(r['releves'] for r in L)} | coincé > 8 s : {sum(r['coince'] > 8 for r in L)}/{len(L)}", flush=True)


def fenetre(args):
    import mujoco.viewer
    e, c, touches = Monde(dr=args.reel), [args.vx, 0.0, 0.0], []
    k = dict(i=V.TM.TYPES.index(args.terrain), g=0)

    def neuf():
        k["g"] += 1
        e.debut(k["g"], V.TM.TYPES[k["i"]], args.diff, args.couche)
        print(f"terrain {e.typ} {e.diff:.1f}, robot {'réel' if e.dr_force else 'nominal'}", flush=True)
    neuf()
    avant = "marche"
    with mujoco.viewer.launch_passive(e.m, e.d, key_callback=touches.append) as v:
        v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, e.torse
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.0, -20, 120
        v.update_hfield(0)
        while v.is_running():
            t0, refaire = time.time(), False
            while touches:
                t = touches.pop(0)
                if t in (265, 264):
                    c[0] = float(np.clip(c[0] + (0.02 if t == 265 else -0.02), *V.VX))
                elif t in (263, 262):
                    c[2] = float(np.clip(c[2] + (0.2 if t == 263 else -0.2), *V.WZ))
                elif t == 257:
                    c[:] = [0.0, 0.0, 0.0]
                elif t == 32:
                    e.pousser(12.0, np.random.uniform(0, 2 * np.pi))
                elif t == 269:
                    e.pousser(3.0, np.random.uniform(0, 2 * np.pi))
                elif t in (266, 267):
                    k["i"], refaire = (k["i"] + (1 if t == 267 else -1)) % len(V.TM.TYPES), True
                elif t == 260:
                    e.dr_force, refaire = not e.dr_force, True
                elif t == 261:
                    refaire = True
            etat = e.avancer(tuple(c))
            if etat != avant:
                print({"relevage": "CHUTE -> relevage", "marche": "debout -> marche"}[etat], flush=True)
                avant = etat
            if refaire or np.abs(e.d.qpos[:2]).max() > V.BORD:
                neuf()
                v.update_hfield(0)
            v.sync()
            time.sleep(max(0.0, DT - (time.time() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--cas", default=None)
    ap.add_argument("--terrain", default="plat", choices=V.TM.TYPES)
    ap.add_argument("--diff", type=float, default=0.5)
    ap.add_argument("--vx", type=float, default=0.12)
    ap.add_argument("--reel", action="store_true")
    ap.add_argument("--couche", action="store_true", help="démarre couché")
    args = ap.parse_args()
    test(args.test, seulement=args.cas) if args.test else fenetre(args)
