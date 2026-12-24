"""
politique.py — politique de relevage en numpy pur (Raspberry Pi, sans PyTorch).

  python3 politique.py        # vérifie contre la simulation et mesure le temps de calcul. Aucun matériel nécessaire.

Observation (42), dans le repère du torse, angles en radians et dans l'ordre des IDs 1 à 12 :
  gravité projetée (3, norme 1, robot droit = [0, 0, -1]) | gyro rad/s x 0,25 (3) | q (12) | dq rad/s x 0,05 (12)
  | action précédente coupée à [-1, 1] (12)
"""
import os
import time

import numpy as np

FICHIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relevage.npz")


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class Politique:
    """Réseau + filtre passe-bas + limiteur de vitesse : exactement la chaîne de getup_env_v3.step()."""

    def __init__(self, fichier=FICHIER):
        with np.load(fichier) as d:
            self.d = {k: d[k] for k in d.files}
        for k in ("W0", "b0", "W1", "b1", "W2", "b2", "mu", "sd", "lo", "hi", "q_repos"):
            setattr(self, k, self.d[k].astype(np.float32 if k[0] in "Wb" else np.float64))
        self.clip, self.alpha = float(self.d["clip"]), float(self.d["alpha"])
        self.max_delta, self.dt = float(self.d["max_delta"]), float(self.d["dt"])
        self.noms = [str(x) for x in self.d["noms"]]

    def demarrer(self, q):
        """À appeler avec les angles MESURÉS juste avant le premier pas : la consigne part de la pose réelle."""
        self.q_des = np.clip(np.asarray(q, dtype=np.float64), self.lo, self.hi)
        self.a_prec = np.clip(2 * (self.q_des - self.lo) / (self.hi - self.lo) - 1, -1, 1)
        self.a_filtree = self.a_prec.copy()

    def observation(self, gravite, gyro, q, dq):
        return np.concatenate([gravite, 0.25 * np.asarray(gyro), q, 0.05 * np.asarray(dq), self.a_prec])

    def reseau(self, obs):
        x = np.clip((obs - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)
        return self.W2 @ elu(self.W1 @ elu(self.W0 @ x + self.b0) + self.b1) + self.b2

    def pas(self, obs):
        """Une décision (toutes les 20 ms) -> angles à envoyer aux 12 servos (rad)."""
        a = np.clip(self.reseau(obs), -1.0, 1.0).astype(np.float64)
        self.a_filtree = self.alpha * a + (1 - self.alpha) * self.a_filtree
        vise = self.lo + (self.a_filtree + 1) * 0.5 * (self.hi - self.lo)
        self.q_des = self.q_des + np.clip(vise - self.q_des, -self.max_delta, self.max_delta)
        self.a_prec = a
        return self.q_des


if __name__ == "__main__":
    p = Politique()
    p.demarrer(p.d["test_q0"])
    pire, t = 0.0, []
    for obs, ref in zip(p.d["test_obs"], p.d["test_consigne"]):
        o = obs.astype(np.float64)
        pire_a = np.abs(o[30:42] - p.a_prec).max()            # l'action précédente reconstruite ici = celle de la sim
        t0 = time.perf_counter()
        q = p.pas(o)
        t.append(1000 * (time.perf_counter() - t0))
        pire = max(pire, np.degrees(np.abs(q - ref).max()), np.degrees(pire_a))
    t = np.sort(t[5:])
    print(f"écart max avec la simulation : {pire:.5f}°  sur {len(p.d['test_obs'])} pas ->", "OK" if pire < 0.05 else "ERREUR")
    print(f"temps de calcul : médiane {t[len(t) // 2]:.2f} ms, pire {t[-1]:.2f} ms (budget 20 ms par pas)")
