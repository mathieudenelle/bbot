"""Câbles du Bbot : tubes tracés à la pose neutre, dans le repère de l'ensemble (mm).
Les tracés (cables.json) viennent d'une simulation de câble souple poussé hors des pièces sur tout le débattement.
  python cablage.py      # exporte step/electronique_et_cables.step"""
import json
import os

import cadquery as cq
import numpy as np

import composants as Q

ICI = os.path.dirname(os.path.abspath(__file__))


def tube(points, r, pas=7.0):
    p = np.array(points, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(5, int(s[-1] / pas)))
    p = np.c_[[np.interp(u, s, p[:, k]) for k in range(3)]].T
    try:
        t = _balayage(p, r); k = t.Volume() / (np.pi * r * r * s[-1])
        if not t.isValid() or not 0.88 < k < 1.05:
            raise ValueError("tube replié sur lui-même")
        return t
    except Exception:                          # coude trop serré pour cette finesse : tracé un peu plus lisse
        if pas > 20:
            raise
        return tube(points, r, pas + 1.0)


def _balayage(p, r):
    e = cq.Edge.makeSpline([cq.Vector(*map(float, q)) for q in p]); t = e.tangentAt(0)
    return cq.Workplane(cq.Plane(origin=tuple(map(float, p[0])), normal=t.toTuple())).circle(r).sweep(cq.Workplane(obj=cq.Wire.assembleEdges([e])), transition="round").val()


def cables():
    """[(nom, solide, couleur)]"""
    d = json.load(open(os.path.join(ICI, "cables.json"), encoding="utf8"))
    return [(n, tube(p, r), tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))) for n, (r, c, p) in d.items()]


def fiches():
    """Fiches 5264 côté servos (jambes des 2 côtés, lacet, cou, tête)."""
    L = [(f"fiche_lacet_{'G' if s > 0 else 'D'}_{(k + 3) // 2}", Q.fiche(*v)) for (s, k), v in Q.LACET.items()]
    L += [("fiche_cou", Q.fiche(*Q.COU[-1])), ("fiche_tete", Q.fiche(*Q.TETE[-1]))]
    for n, v in Q.JAMBE.items():
        w = Q.fiche(*v); L += [(f"fiche_{n}_G", w), (f"fiche_{n}_D", w.mirror("XZ"))]
    return [(n, w.val(), Q.BLANC) for n, w in L]


def electronique():
    """Cartes et composants, sans les volumes réservés aux fils."""
    L = []
    for groupe, g in (("adaptateur", Q.adaptateur()), ("adaptateur", Q.fiches_adaptateur()), ("pi", Q.pi_zero()), ("pi", Q.fiches_pi()), ("imu", Q.imu()), ("alim", Q.alimentation())):
        L += [(f"{groupe}_{n}", w.val() if len(w.vals()) == 1 else cq.Compound.makeCompound(w.vals()), c) for n, w, c in g if c]
    return L


if __name__ == "__main__":
    a = cq.Assembly(name="electronique_et_cables")
    for n, s, c in electronique() + fiches() + cables():
        a.add(s, name=n, color=cq.Color(*c))
    a.export(os.path.join(ICI, "step", "electronique_et_cables.step"))
