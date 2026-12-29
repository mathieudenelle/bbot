"""Cou et tête du Bbot (CadQuery). Repère de `assemblage Bbot.step` : X avant, Y gauche, Z haut, mm, tête droite.
python tete.py -> step/ et stl/.  Le servo de lacet du cou est caché dans la tête, palonnier vers le bas."""
import os, sys
from functools import lru_cache
import numpy as np
import cadquery as cq
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "corps"))
from corps import V, boite, cyl, cyl_dir, lamage, coin_xz, COU_X, COU_Z as _Z, REHAUSSE, PAS_M3, PAS_M2, TETE_M2, INS_M3        # noqa: E402

# ------------------------------------------------------------------ paramètres
H_COU = 44.0                     # axe de tangage -> face du palonnier de lacet
COU_Z = _Z + REHAUSSE
Z0 = COU_Z + H_COU
Y_PAL, Y_FOU = 18.7, -17.7       # faces des 2 palonniers du servo de tangage
EP_BRAS, L_BRAS = 6.0, 20.0
TETE_M3 = 5.5                    # lamage des vis M3 sur palonnier (comme les jambes)
E = 2.4                          # peau de la tête
X_AR, X_CH = -32.0, -20.0        # arrière, début des chanfreins arrière (repère tête : palonnier = origine)
LARG, MEPLAT = 52.1, 38.1        # hexagone aplati vu de face : demi-largeur aux pointes (101 mm hors tout, comme le corps), demi-largeur des plats
BAS, HAUT = -3.0, 47.0           # la hauteur laisse la place de la fiche au-dessus du servo de lacet
Z_MIL = (BAS + HAUT) / 2         # pointes de l'hexagone = plan de joint capot / socle
R_ARETE = 11.0                   # arrondi des arêtes
PENTE = 6.0                      # la visière avance en haut (degrés)
X_VIS = 51.5                     # bord de la visière à z = Z_MIL
RETRAIT, EP_VIS = 6.0, 2.6       # visage plat en retrait sous la visière
OEIL = (0.0, 24.0)               # centre de l'œil (y, z)
R_OEIL, R_PUP = 14.5, 8.6
VIS_TETE = [(-14.0, 22.5), (27.0, 22.5)]   # M3 par le dessous, socle -> capot


def T(w):
    return w.translate((COU_X, 0, Z0))


# ------------------------------------------------------------------ 1. cou : étrier palonnier -> palonnier
Y_BRAS, Y_VIDE = 28.5, 21.7      # bras : faces extérieure (en haut) et intérieure, identiques à gauche et à droite
X_POSE = 11.7                    # face avant du cou, posée sur le plateau d'impression
H_EVASE = 6.0                    # au-dessous, les bras restent à ±24,7 pour passer dans l'ouverture du corps


def contour(pts, x0=-40.0, l=80.0):
    """Prisme le long de X : polygone (y, z, rayon du congé) à droites et arcs."""
    P = [np.array(q[:2], float) for q in pts]; seg = []
    for i, b in enumerate(P):
        a, c, r = P[i - 1], P[(i + 1) % len(P)], pts[i][2]
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        k = np.arccos(np.clip(u @ v, -1, 1)) / 2; m = (u + v) / np.linalg.norm(u + v)
        seg.append((b + u * r / np.tan(k), b + m * (r / np.sin(k) - r), b + v * r / np.tan(k), r))
    w = cq.Workplane("YZ", origin=(x0, 0, 0)).moveTo(*seg[0][2])
    for p0, m, p1, r in seg[1:] + seg[:1]:
        w = w.lineTo(*p0)
        if r:
            w = w.threePointArc(tuple(m), tuple(p1))
    return w.close().extrude(l)


def cou():
    """Du palonnier de tangage (2 faces) au palonnier de lacet, au-dessus."""
    h, c = H_COU, COU_Z
    yb = Y_PAL + EP_BRAS
    # vue de face : 2 bras droits qui s'évasent, puis pans à 45 degrés : l'hexagone de la tête
    d = [(yb, -30, 0), (yb, H_EVASE, 20), (Y_BRAS, h - 17.8, 6), (Y_BRAS - 14, h - 3.8, 5)]
    a = contour(d + [(-y, z, r) for y, z, r in d[::-1]]).translate((0, 0, c))
    vide = contour([(Y_PAL, -31, 0), (Y_PAL, 12.5, 0), (Y_VIDE, 15.5, 0), (Y_VIDE, h - 17.5, 2), (Y_VIDE - 9.9, h - 7.6, 3),
                    (-Y_VIDE + 9.9, h - 7.6, 3), (-Y_VIDE, h - 17.5, 2), (-Y_VIDE, -31, 0)]).translate((0, 0, c))
    # vue de côté : bas rond, bords droits
    p = cq.Workplane("XZ", origin=(0, 60, c)).moveTo(-12, 0).threePointArc((0, -12), (12, 0)).lineTo(13.5, h + 5).lineTo(-13.5, h + 5).close().extrude(120)
    # gorge pleine, dégagée du servo de tangage pour un recul de 45 degrés
    gorge = boite(-40, 40, -Y_VIDE - 0.05, Y_VIDE + 0.05, c + 16, c + h - 4).cut(cq.Workplane("XZ", origin=(0, 60, c)).moveTo(-40, 0).lineTo(-40, 48).lineTo(-13, 37.5).spline([(-9.6, 33.4), (0, 23.6), (14, 20.5)], includeCurrent=True).lineTo(40, 18).lineTo(40, 0).close().extrude(120))
    ext = a.intersect(p).edges().fillet(2.2).intersect(boite(-60, X_POSE, -60, 60, 0, 300))      # devant plat : c'est la face d'impression
    w = ext.cut(vide).union(ext.intersect(gorge))
    w = w.union(cyl(0, 0, c + h - 4.5, c + h, 20.2).cut(coin_xz(-20, 20, [(8.3, c + h + 0.1), (10.6, c + h - 3.8), (12, c + h - 3.8), (12, c + h + 0.1)])))      # bossage biseauté devant : pas de support
    w = w.union(cyl_dir((0, Y_FOU, c), (0, -1, 0), 22.6, 5.5)).cut(cq.Workplane("XY", origin=(0, 0, c - 15)).polyline([(8.7, Y_FOU + 0.1), (11.4, Y_FOU - 4.0), (20, Y_FOU - 4.0), (20, Y_FOU + 0.1)]).close().extrude(30))     # côté droit : bras écarté, la prise du servo passe derrière
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, z = 4.95 * sx, 4.95 * sy
            for y, s in ((Y_PAL, 1), (Y_FOU, -1)):
                w = w.cut(cyl_dir((x, y - s, c + z), (0, s, 0), PAS_M3, 20)).cut(cyl_dir((x, y + 3 * s, c + z), (0, s, 0), TETE_M3, 20))
            w = w.cut(cyl(x, z, c + h - 20, c + h + 1, PAS_M3)).cut(cyl(x, z, c + h - 28, c + h - 3.6, TETE_M3))
    w = w.cut(cyl_dir((0, Y_PAL - 1, c), (0, 1, 0), 6.5, 20)).cut(cyl_dir((0, Y_FOU + 1, c), (0, -1, 0), 7.9, 2.5)).cut(cyl_dir((0, Y_FOU + 1, c), (0, -1, 0), 6.5, 20)).cut(cyl(0, 0, c + h - 20, c + h + 1, 6.5))
    w = w.cut(boite(-60, -12, -60, 60, 0, 300))
    for a in range(-42, 58, 3):                # la fiche du servo de tangage (prise du bas) passe devant le bras droit
        f = boite(-17.4, -10.8, -40, Y_FOU, -10.6, 0.2).intersect(boite(-60, 60, -27.6, -17.5, -60, 60)).rotate((0, 0, 0), (0, 1, 0), -a).translate((0, 0, c))
        w = w.cut(f.intersect(boite(-60, 60, -60, 60, c - 20, c + 26)))
    w = w.cut(boite(-9.6, -7.8, -60, -15, c + 18, c + 22))         # collier qui tient le câble de la tête au bras droit
    for s in (-1, 1):                          # collier qui tient le câble de la tête sous le bord arrière du plateau
        w = w.cut(cyl(-16.6, s * 3.6, c + h - 9, c + h + 1, 3.0))
    return w.translate((COU_X, 0, 0))


# ------------------------------------------------------------------ 2. volume de la tête : hexagone aplati, arêtes rondes
def hexagone(e=0.0, f=1.0):
    """Contour (y, z) : droites et arcs exacts ; e = retrait, f = échelle autour du centre."""
    h = (HAUT - BAS) / 2
    P = np.array([(LARG, 0), (MEPLAT, h), (-MEPLAT, h), (-LARG, 0), (-MEPLAT, -h), (MEPLAT, -h)], float)
    Q, n = [], len(P)
    for i in range(n):                                             # retrait parallèle, puis congé
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        nu, nv = np.array([-u[1], u[0]]), np.array([-v[1], v[0]])
        k = np.linalg.solve(np.array([nu, nv]), np.array([nu @ b + e, nv @ b + e]))
        Q.append((k, u, v, nu, nv))
    r = max(R_ARETE - e, 1.5)
    ar, prec, prem = [], None, None
    pt = lambda p, x: V(x, p[0] * f, Z_MIL + p[1] * f)
    seg = []
    for k, u, v, nu, nv in Q:
        t = r * np.tan(np.arccos(np.clip(u @ v, -1, 1)) / 2); p0, p1 = k - u * t, k + v * t
        c = p0 + nu * r; q = []
        for w_, n_, k_, dep in ((u, nu, p0, 1), (v, nv, p1, -1)):      # côté plat : amorce à 25 degrés, imprimable sans support
            if abs(w_[1]) < 1e-6:
                al = np.radians(25); a_ = c - n_ * r * np.cos(al) + w_ * dep * r * np.sin(al); q.append((k_ + w_ * dep * r * np.tan(al / 2), a_))
            else:
                q.append((None, k_))
        m = (q[0][1] + q[1][1]) / 2 - c; seg.append((q[0], c + m / np.linalg.norm(m) * r, q[1]))
    def fil(x):
        o = []
        for i, ((f0, p0), m, (f1, p1)) in enumerate(seg):
            s0 = seg[(i + 1) % len(seg)][0]; o.append(cq.Edge.makeThreePointArc(pt(p0, x), pt(m, x), pt(p1, x)))
            pts = [p1] + ([f1] if f1 is not None else []) + ([s0[0]] if s0[0] is not None else []) + [s0[1]]
            o += [cq.Edge.makeLine(pt(i_, x), pt(j_, x)) for i_, j_ in zip(pts, pts[1:])]
        return cq.Wire.assembleEdges(o)
    return fil


@lru_cache(None)
def galet(e=0.0, x1=80.0):
    """Volume plein de la tête rentré de e : prisme hexagonal à l'avant, chanfreins arrondis à l'arrière."""
    from shapely.geometry import Polygon, LineString
    s0 = LARG
    pro = Polygon([(X_AR, -0.74 * s0), (X_CH, -s0), (60, -s0), (60, s0), (X_CH, s0), (X_AR, 0.74 * s0)]).buffer(-6).buffer(6 - e, quad_segs=64) if e < 6 else None
    demi = lambda x: max(q[1] for q in LineString([(x, -99), (x, 99)]).intersection(pro).coords) / (s0 - e)
    xa, xb = X_AR + e, X_CH + 5.0
    xs = xa + (xb - xa) * np.array([0.001, 0.012, 0.045, 0.1, 0.18, 0.28, 0.4, 0.52, 0.64, 0.76, 0.88, 1.0])
    ar = cq.Solid.makeLoft([hexagone(e, demi(x))(x) for x in xs], False)
    av = cq.Solid.extrudeLinear(hexagone(e)(xb), [], V(x1 - xb, 0, 0))
    return cq.Workplane(obj=ar).union(cq.Workplane(obj=av))


N_VIS = np.array([np.cos(np.radians(PENTE)), 0, -np.sin(np.radians(PENTE))])


def devant(d=0.0):
    """Demi-espace en avant du plan de visière, reculé de d."""
    o = np.array([X_VIS, 0, Z_MIL]) - d * N_VIS
    return cq.Workplane(cq.Plane(origin=tuple(o), xDir=(0, 1, 0), normal=tuple(N_VIS))).rect(300, 300).extrude(200)


def tranche(d0, d1):
    o = np.array([X_VIS, 0, Z_MIL]) - d1 * N_VIS
    return cq.Workplane(cq.Plane(origin=tuple(o), xDir=(0, 1, 0), normal=tuple(N_VIS))).rect(300, 300).extrude(d1 - d0)


def servo_boite(j=0.25, z1=60):
    return boite(-10.2 - j, 35.2 + j, -12.4 - j, 12.4 + j, 2.55, z1)


def coque_brute():
    """Peau ouverte devant, avec les 2 rainures qui pincent le visage entre capot et socle."""
    c = galet().cut(galet(E)).cut(devant())
    c = c.union(galet(E - 0.3).cut(galet(E + 1.5)).intersect(tranche(0, RETRAIT + EP_VIS + 2.0)))
    return c.cut(galet(E - 0.2).intersect(tranche(RETRAIT - 0.1, RETRAIT + EP_VIS + 0.15)))


# ------------------------------------------------------------------ 3. socle : moitié basse, porte le servo
def socle():
    c = coque_brute().intersect(boite(-90, 120, -70, 70, -10, Z_MIL))
    c = c.union(boite(-10.45 - E, 35.45 + E, -12.65 - E, 12.65 + E, BAS, 12).edges("|Z").fillet(3))        # berceau du servo
    for s in (-1, 1):
        for x, y in VIS_TETE:                                      # colonnes des vis du capot
            c = c.union(cyl(x, s * y, BAS, Z_MIL, 9.4))
            c = c.union(boite(x - 1, x + 1, *sorted((s * 14, s * y)), BAS, 12))
        c = c.union(boite(15, 17, *sorted((s * 14, s * (MEPLAT + 4))), BAS, 6).intersect(galet(E - 0.2)))
    # languette d'alignement
    lang = galet(E + 0.4).cut(galet(E + 1.8)).intersect(boite(-60, 38, -70, 70, Z_MIL - 4, Z_MIL + 2.5))
    lang = lang.union(galet(E - 0.2).cut(galet(E + 1.7)).intersect(boite(-60, 38, -70, 70, Z_MIL - 4, Z_MIL)))
    for k in range(6):                                             # dessous de la languette en escalier à 45 degrés : pas de support
        lang = lang.union(galet(E - 0.2).cut(galet(E + 0.28 * k + 0.1)).intersect(boite(-60, 38, -70, 70, Z_MIL - 4 - 0.3 * (6 - k), Z_MIL - 3.9)))
    c = c.union(lang).cut(servo_boite())
    for s in (-1, 1):
        for x, y in VIS_TETE:
            c = c.cut(cyl(x, s * y, -10, 40, PAS_M3)).cut(lamage(x, s * y, Z_MIL - 4.5, PAS_M3, 6.2, 32, -1))
        for x in (8.3, 29.0):
            c = c.cut(lamage(x, s * 10.25, 0.2, PAS_M2, TETE_M2, 8, -1))
    c = c.cut(cyl(0, 0, -10, 4, 21.0)).cut(boite(6, 35.6, -7.5, 7.5, 1.2, 4))                                 # palonnier, relief sous le boîtier
    return c.cut(boite(-26, -16.5, -7, 7, -10, 6).edges("|Z").fillet(3))                                      # passage du câble


# ------------------------------------------------------------------ 4. capot : moitié haute, visière
def capot():
    c = coque_brute().intersect(boite(-90, 120, -70, 70, Z_MIL + 0.1, 90))
    for s in (-1, 1):
        for x, y in VIS_TETE:
            c = c.union(cyl(x, s * y, Z_MIL + 0.1, HAUT - 1, 9.0)).cut(cyl(x, s * y, 0, Z_MIL + 7.5, INS_M3))
    return c.cut(boite(8.5, 20.0, -11.5, 11.5, 30, HAUT - 1.2).edges("|Z").fillet(2))      # fiches et fils au-dessus du servo


# ------------------------------------------------------------------ 5. visage, œil
def visage():
    c = galet(E).intersect(tranche(RETRAIT, RETRAIT + EP_VIS))
    return c.cut(axe_oeil(9.6, 30, -15))


def plan_oeil(y=OEIL[0], z=OEIL[1]):
    u = np.array([np.sin(np.radians(PENTE)), 0, np.cos(np.radians(PENTE))])
    o = np.array([X_VIS, 0, Z_MIL]) - RETRAIT * N_VIS + (z - Z_MIL) * u + np.array([0, y, 0])
    return cq.Plane(origin=tuple(o), xDir=(0, 1, 0), normal=tuple(N_VIS))


def axe_oeil(r, l, z0=0.0):
    return cq.Workplane(plan_oeil()).workplane(offset=z0).circle(r).extrude(l)


def tourne(pts):
    """Révolution d'un profil (rayon, hauteur) autour de l'axe de l'œil."""
    w = cq.Workplane("XZ").polyline(pts).close().revolve(360, (0, 0), (0, 1)).val()
    return cq.Workplane(obj=w.moved(plan_oeil().location))


def oeil_bague():
    a = np.linspace(0, np.pi, 25); m, k = (R_OEIL + R_PUP) / 2, (R_OEIL - R_PUP) / 2
    pro = [(m + k * np.cos(q), 0.8 + 4.6 * np.sin(q) ** 0.9) for q in a]
    return tourne([(R_OEIL, 0.05)] + pro + [(R_PUP, 0.05)])


def oeil_pupille():
    q = np.linspace(0, np.pi / 2, 16)
    w = tourne([(0, -2.6), (9.4, -2.6), (9.4, -0.05), (8.4, -0.05)] + [(8.4 * np.cos(v), 0.9 + 3.2 * np.sin(v)) for v in q[:-1]] + [(0.4, 4.1), (0, 4.1)])
    return w.cut(reflet_axe(1.4).circle(2.2).extrude(10))


def reflet_axe(z0):
    return cq.Workplane(plan_oeil()).workplane(offset=z0).center(-3.1, 3.3)


def oeil_reflet():
    q = np.linspace(0, np.pi / 2, 12); w = cq.Workplane("XZ").polyline([(0, 0), (2.0, 0), (2.0, 1.6)] + [(2.0 * np.cos(v), 1.6 + 0.9 * np.sin(v)) for v in q[1:-1]] + [(0.2, 2.5), (0, 2.5)]).close().revolve(360, (0, 0), (0, 1)).val()
    return cq.Workplane(obj=w.moved(reflet_axe(1.5).plane.location))


def tout():
    return dict(cou=cou(), tete_socle=T(socle()), tete_capot=T(capot()), tete_visage=T(visage()), oeil_bague=T(oeil_bague()), oeil_pupille=T(oeil_pupille()), oeil_reflet=T(oeil_reflet()))

COUL = dict(cou=(0.13, 0.14, 0.16), tete_socle=(0.94, 0.63, 0.19), tete_capot=(0.94, 0.63, 0.19), tete_visage=(0.13, 0.14, 0.16), oeil_bague=(0.95, 0.93, 0.88),
            oeil_pupille=(0.03, 0.03, 0.04), oeil_reflet=(1, 1, 1))
# rotation (axe, angle) qui pose la pièce sur le plateau
IMPRESSION = {"cou": ((0, 1, 0), 90), "tete_capot": ((1, 0, 0), 180), "tete_visage": ((0, 1, 0), 90 - PENTE), "oeil_bague": ((0, 1, 0), -90 - PENTE),
              "oeil_pupille": ((0, 1, 0), -90 - PENTE), "oeil_reflet": ((0, 1, 0), -90 - PENTE)}


def exporter(p, dossier):
    os.makedirs(f"{dossier}/step", exist_ok=True); os.makedirs(f"{dossier}/stl", exist_ok=True)
    ens = cq.Assembly(name="tete_bbot")
    for n, w in p.items():
        s = w.solids().val()
        cq.exporters.export(cq.Workplane(obj=s), f"{dossier}/step/{n}.step"); ens.add(s, name=n, color=cq.Color(*COUL[n]))
        if n in IMPRESSION:
            ax, a = IMPRESSION[n]; s = s.rotate(V(0, 0, 0), V(*ax), a)
        b = s.BoundingBox(); s = s.translate(V(-b.center.x, -b.center.y, -b.zmin))
        cq.exporters.export(cq.Workplane(obj=s), f"{dossier}/stl/{n}.stl", tolerance=0.03, angularTolerance=0.12)
    ens.export(f"{dossier}/step/tete_complete.step")


if __name__ == "__main__":
    p = tout()
    for n, w in p.items():
        q = w.solids().vals(); b = q[0].BoundingBox()
        print(f"{n:13} solides={len(q)} valide={q[0].isValid()} {b.xlen:5.1f} x {b.ylen:5.1f} x {b.zlen:5.1f} mm  V={q[0].Volume() / 1000:5.1f} cm3")
    if "--sans-export" not in sys.argv:
        exporter(p, ICI)
