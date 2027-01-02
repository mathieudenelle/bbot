"""Deuxième plateau d'éprouvettes : morceaux des vraies pièces aux emboîtements longs, à imprimer avant les coques et la tête.
    python cad/eprouvettes/joints.py       écrit step/ et stl/plateau_joints
Coques : joint d'une épaule, côté gauche. Tête : coin avant gauche du socle, du capot et du visage. Découpes dans l'orientation d'impression."""
import os, sys
import numpy as np
import cadquery as cq
ICI = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(ICI, "..", d) for d in ("verif", "corps", "tete")]
import commun as c, corps as C, tete as T
from corps import boite
EPAULE, COIN = (-11, 10, 22, 60, 64, 90), (46, 75, 30, 55, 120, 200)
MORCEAUX = {"coque_avant": (EPAULE, C), "coque_arriere": (EPAULE, C), "tete_socle": (COIN, T), "tete_capot": (COIN, T), "tete_visage": ((38, 75, 30, 55, 120, 200), T)}


def morceaux():
    r, x, y, h = {}, 0.0, 0.0, 0.0
    for n, (b, m) in MORCEAUX.items():
        s = cq.Workplane(obj=c.piece(n)).intersect(boite(*b)).solids().vals(); assert len(s) == 1, f"{n} : {len(s)} morceaux"
        w = cq.Workplane(obj=s[0])
        if n in m.IMPRESSION: w = w.rotate((0, 0, 0), *m.IMPRESSION[n])
        q = w.val().BoundingBox()
        if x + q.xlen > 105: x, y, h = 0.0, y + h + 5, 0.0
        r[n] = w.translate((x - q.xmin, y - q.ymin, -q.zmin)); x += q.xlen + 5; h = max(h, q.ylen)
    return r


if __name__ == "__main__":
    P = morceaux(); q = cq.Compound.makeCompound([w.val() for w in P.values()]); b = q.BoundingBox(); assert max(b.xlen, b.ylen) <= 112, (b.xlen, b.ylen)
    for n, w in P.items():
        k = w.val().BoundingBox(); print(n.ljust(14), f"{k.xlen:.1f} x {k.ylen:.1f} x {k.zlen:.1f} mm, {w.val().Volume() / 1000:.2f} cm3, appui à 0,1 mm : {sum(f.Area() for f in w.intersect(boite(-500, 500, -500, 500, 0, .1)).faces('<Z').vals()):.0f} mm2")
    print(f"plateau : {b.xlen:.1f} x {b.ylen:.1f} mm")
    cq.exporters.export(cq.Workplane(obj=q), os.path.join(ICI, "step", "plateau_joints.step")); cq.exporters.export(cq.Workplane(obj=q), os.path.join(ICI, "stl", "plateau_joints.stl"), tolerance=.02, angularTolerance=.1)
