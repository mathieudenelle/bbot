"""
cerveau.py — marche + relevage enchaînés, en numpy pur. MÊME CODE en simulation (sim/enchainement.py) et sur le Pi.

  marche  --(torse incliné de plus de ~53°, ou coincé replié)-->  relevage  --(droit, posture de repos, immobile 0,3 s)-->  marche
  Après un relevage : 0,5 s à l'arrêt, puis la commande demandée reprend.

Toutes les 20 ms :   consigne = cerveau.pas(gravite, gyro, q, dq, commande)
  gravite  gravité projetée dans le torse (norme 1, robot droit = [0, 0, -1])     gyro  rad/s
  q, dq    12 angles (rad) et vitesses (rad/s), ordre des IDs 1 à 12              commande  (vx m/s, vy m/s, lacet rad/s)
  consigne 12 angles à envoyer (rad)
Aucune autre entrée : tout ce qui décide ici est mesurable sur le vrai robot.
"""
import os

import numpy as np

from politique import Politique, elu

ICI = os.path.dirname(os.path.abspath(__file__))
DT = 0.02


class Marche:
    """Politique de marche v17 (236 entrées) et sa démarche de base : mêmes calculs que marche_env_v13 à v17."""
    # constantes de la simulation (marche_env_v13, v14, v15) : ne pas changer sans réentraîner
    LEVE, PAS, LACET, ROULIS = 9.75, 60.0, 7.2, -42.0
    T_LENT, T_RAPIDE = 0.42, 0.32
    VX, VY, WZ = (-0.10, 0.20), 0.06, 1.0
    HIST = (2, 4, 6, 8)

    def __init__(self, fichier=os.path.join(ICI, "marche.npz")):
        with np.load(fichier) as d:
            self.d = {k: d[k] for k in d.files}
        n = int(self.d["n_couches"])
        self.couches = [(self.d[f"W{i}"].astype(np.float32), self.d[f"b{i}"].astype(np.float32)) for i in range(n)]
        self.mu, self.sd, self.clip = self.d["mu"], self.d["sd"], float(self.d["clip"])
        self.lo, self.hi, self.q_repos, self.echelle = (self.d[k].astype(np.float64) for k in ("lo", "hi", "q_repos", "echelle"))
        self.alpha, self.max_delta = float(self.d["alpha"]), float(self.d["max_delta"])
        noms = [str(x) for x in self.d["noms"]]
        self.j = np.array([i for i, x in enumerate(noms) if not x.startswith("cou")])
        self.ref = [[noms.index(f"{c}_{s}") for c in ("hanche_tangage", "genou", "cheville", "hanche_lacet", "hanche_roulis")]
                    for s in "GD"]

    def demarrer(self, consigne):
        self.cible = np.clip(np.asarray(consigne, np.float64), self.lo, self.hi)
        self.a_prec, self.a_filtree = np.zeros(10), np.zeros(10)
        self.cmd, self.virt = np.zeros(3), np.zeros(3)
        self.amp = self.ph = self.w_moy = 0.0
        self.periode = self.T_LENT
        self.w_filt, self.g_moy, self.hist = np.zeros(2), None, None
        self.ratt, self.t, self.t_ratt = 0, 0, -10 ** 6

    def immobile(self):
        c = np.abs(self.cmd)
        return c[0] < 0.02 and c[1] < 0.02 and c[2] < 0.04

    def _suivre(self, g, w):
        """Ce que l'environnement met à jour après chaque pas : gyro moyenné, rattrapage, horloge."""
        self.t += 1
        self.w_moy += 0.05 * (w[2] - self.w_moy)
        self.w_filt += 0.3 * (w[:2] - self.w_filt)
        if self.g_moy is None:
            self.g_moy = g[:2].copy()
        self.g_moy += 0.02 * (g[:2] - self.g_moy)
        if self.immobile():
            incl = np.arcsin(min(1.0, float(np.hypot(g[0], g[1]))))
            rel = np.arcsin(min(1.0, float(np.hypot(*(g[:2] - self.g_moy)))))
            v = float(np.hypot(w[0], w[1]))
            if self.ratt > 0:
                des = (rel > np.radians(9) or incl > np.radians(15) or v > 2.3) and self.t - self.t_ratt < 100
            else:
                des = rel > np.radians(6) or incl > np.radians(15) or v > 1.5
                if des:
                    self.t_ratt = self.t
            self.ratt = 50 if des else max(0, self.ratt - 1)
        else:
            self.ratt = 0
        if self.ratt > 0 and self.immobile():
            est = np.clip(1.5 * 0.13 * np.array([self.w_filt[1], -self.w_filt[0], 0.0]), [-0.12, -0.10, 0], [0.25, 0.10, 0])
            self.virt = self.virt + 0.3 * (est - self.virt)
        else:
            self.virt = np.zeros(3)
        if self.ratt > 0:
            self.periode = self.T_RAPIDE
        else:
            vx, vy, wz = self.cmd
            s = max(vx / self.VX[1] if vx > 0 else vx / self.VX[0], abs(vy) / self.VY, abs(wz) / self.WZ)
            self.periode = self.T_LENT - (self.T_LENT - self.T_RAPIDE) * min(max(s, 0.0), 1.0)
        if not (self.immobile() and self.ratt == 0):
            self.ph = (self.ph + DT / self.periode) % 1.0

    def _base(self):
        vx, vy, wz = self.virt if self.ratt > 0 and self.immobile() else self.cmd
        d = np.zeros(12)
        for k in (0, 1):
            lp = (self.ph - 0.5 * k) % 1.0
            leve = np.sin(2 * np.pi * lp) if lp < 0.5 else 0.0
            c = np.cos(2 * np.pi * lp)
            pas = self.PAS * (self.periode / 0.3) * vx * c
            d[self.ref[k]] = (-self.LEVE * leve + pas, 2 * self.LEVE * leve, -self.LEVE * leve - pas, -self.LACET * wz * c,
                              self.ROULIS * vy * c)
        return np.radians(d)

    def pas(self, g, w, q, dq, cmd):
        if self.hist is not None:                             # pas au tout premier appel
            self._suivre(g, w)
        self.cmd = np.asarray(cmd, np.float64)
        qj = q[self.j]
        err = self.cible[self.j] - qj
        trame = np.concatenate([g, 0.25 * w, qj, 0.05 * dq[self.j], self.a_prec, err])
        self.hist = [trame] * 9 if self.hist is None else [trame] + self.hist[:-1]
        ph = 2 * np.pi * self.ph
        x = np.concatenate([trame[:36], self.cmd * (5.0, 5.0, 1.0), [np.sin(ph), np.cos(ph), 2.0 * self.w_moy], err,
                            *[self.hist[k] for k in self.HIST]])
        self.obs = x
        x = np.clip((x - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)
        for W, b in self.couches[:-1]:
            x = elu(W @ x + b)
        W, b = self.couches[-1]
        a = np.clip(W @ x + b, -1.0, 1.0).astype(np.float64)
        ratt = self.immobile() and self.ratt > 0
        marche = not self.immobile() or ratt
        self.amp = min(max(self.amp + (1 if marche else -1) * (0.35 if ratt else 0.1), 0.0), 1.0)
        self.a_filtree = self.alpha * a + (1 - self.alpha) * self.a_filtree
        vise = self.q_repos + self.amp * self._base()
        vise[self.j] += self.echelle[self.j] * self.a_filtree
        self.cible = self.cible + np.clip(np.clip(vise, self.lo, self.hi) - self.cible, -self.max_delta, self.max_delta)
        self.a_prec = a
        return self.cible


class Cerveau:
    GZ_CHUTE, N_CHUTE = -0.6, 2                               # incliné de plus de ~53° pendant 2 pas
    REPLI, N_REPLI = 1.0, 25                                  # une articulation à plus de 57° du repos pendant 0,5 s : assis, coincé
    GZ_DROIT, ECART_REPOS, GYRO_CALME, N_DROIT = -0.95, 0.45, 0.8, 15
    N_PAUSE = 25                                              # à l'arrêt après un relevage

    def __init__(self, marche=None, relevage=None):
        self.marche = marche or Marche()
        self.relevage = relevage or Politique()

    def demarrer(self, q):
        """Angles MESURÉS au démarrage. Couché ou debout : le premier appel à pas() choisit."""
        self.consigne = np.asarray(q, np.float64).copy()
        self.etat, self.n, self.n2, self.pause, self.chutes, self.t_etat = "marche", 0, 0, self.N_PAUSE, 0, 0
        self.marche.demarrer(self.consigne)

    def pas(self, g, w, q, dq, cmd):
        g, w, q, dq = (np.asarray(x, np.float64) for x in (g, w, q, dq))
        ecart = float(np.abs(q - self.marche.q_repos)[self.marche.j].max())
        self.t_etat += 1
        if self.etat == "marche":
            self.n = self.n + 1 if g[2] > self.GZ_CHUTE else 0
            self.n2 = self.n2 + 1 if ecart > self.REPLI else 0
            if self.n >= self.N_CHUTE or self.n2 >= self.N_REPLI:
                self.etat, self.n, self.n2, self.t_etat = "relevage", 0, 0, 0
                self.chutes += 1
                self.relevage.demarrer(q)
        else:
            droit = g[2] < self.GZ_DROIT and ecart < self.ECART_REPOS and np.abs(w).max() < self.GYRO_CALME
            self.n = self.n + 1 if droit else 0
            if self.n >= self.N_DROIT:
                self.etat, self.n, self.t_etat, self.pause = "marche", 0, 0, self.N_PAUSE
                self.marche.demarrer(self.consigne)
        if self.etat == "relevage":
            self.consigne = self.relevage.pas(self.relevage.observation(g, w, q, dq))
        else:
            if self.pause > 0:
                self.pause, cmd = self.pause - 1, (0.0, 0.0, 0.0)
            self.consigne = self.marche.pas(g, w, q, dq, cmd)
        return self.consigne


if __name__ == "__main__":
    import time
    c = Cerveau()
    m, pire, t = c.marche, 0.0, []
    m.demarrer(m.d["test_q0"])
    for e, ref in zip(m.d["test_capteurs"], m.d["test_consigne"]):
        t0 = time.perf_counter()
        q = m.pas(e[0:3], e[3:6], e[6:18], e[18:30], m.d["test_cmd"])
        t.append(1000 * (time.perf_counter() - t0))
        pire = max(pire, float(np.degrees(np.abs(q - ref).max())))
    t = np.sort(t[5:])
    print(f"marche : écart max avec la simulation {pire:.5f}° sur {len(m.d['test_consigne'])} pas ->", "OK" if pire < 0.05 else "ERREUR")
    print(f"temps de calcul : médiane {t[len(t) // 2]:.2f} ms, pire {t[-1]:.2f} ms (budget 20 ms par pas)")
