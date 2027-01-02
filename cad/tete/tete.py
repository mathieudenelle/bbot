"""Cou et tête du Bbot (CadQuery). Repère de `assemblage Bbot.step` : X avant, Y gauche, Z haut, mm, tête droite.
python tete.py -> step/ et stl/.  Le servo de lacet du cou est caché dans la tête, palonnier vers le bas."""
import os, sys
from functools import lru_cache
import numpy as np
import cadquery as cq
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "corps"))
from corps import V, boite, cyl, cyl_dir, lamage, coin_xz, coin_yz, COU_X, COU_Z as _Z, REHAUSSE, PAS_M3, PAS_M2, TETE_M2, INS_M3        # noqa: E402

# ------------------------------------------------------------------ paramètres
H_COU = 44.0                     # axe de tangage -> face du palonnier de lacet
COU_Z = _Z + REHAUSSE
Z0 = COU_Z + H_COU
Y_PAL, Y_FOU = 18.7, -17.7       # faces des 2 palonniers du servo de tangage
TETE_M3 = 6.2                    # logement des têtes M3 cylindriques (Ø5,5)
FOND_M3 = 4.0                    # fond sous les têtes M3 de tangage : vis M3x6
D_PORTEE, R_PAL_LACET, D_CENTRE = 22.6, 9.93, 6.0      # portées de tangage, portée de lacet, trou des vis centrales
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
Y_BRAS, Y_VIDE = 27.5, 20.0      # bras droits de 5 mm : faces extérieure et intérieure, identiques à gauche et à droite
X_POSE = 11.7                    # face avant du cou, posée sur le plateau d'impression
X_AR_COU = -12.0                 # dos du cou
PAN = 10.5
PAN_BAS = [(15.3, -30, 0), (Y_BRAS, 8.5, 9)]      # bas de l'étrier : un seul pan, du bout du bras à la face plate (octogone)
CH_BORD, R_BORD = 2.8, 1.6       # arêtes du cou : chanfrein puis arrondi, comme le corps et la tête
Z_CH = 23.0                      # grand chanfrein arrière à 45 degrés : plan z = Z_CH - x au-dessus de l'axe
Z_U, CH_U = 22.0, 4.6            # dessous du pont au-dessus de l'axe, chanfrein à 45 degrés dans les coins du U


def contour(pts, x0=-40.0, l=80.0, pente=0):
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
    return w.close().extrude(l, taper=pente)


P45 = 0.95                    # pente des portées : 43,5 degrés, pour que leurs coins aussi restent sous 45 degrés
K_PORTEE = 13.95              # leurs pans passent à 1,2 mm des trous M3 : |t| = K_PORTEE - P45 x


def forme_portee(e, x0=20):
    """Contour (x, transversal) d'une portée ronde imprimée couchée, plateau vers +x : 2 flancs droits (|t| = e), puis 2 pans à 45 degrés."""
    k, x = K_PORTEE, (K_PORTEE - e) / P45
    return [(-20, -20 * P45 - k), (0, -k), (x, -e), (x0, -e), (x0, e), (x, e), (0, k), (-20, 20 * P45 + k)]


def coin_portee(e, d, pl):
    """Matière à ôter au coin d'une portée, là où elle s'élargit et s'épaissit en même temps ; pl(x, t, d) -> point ; d : épaisseur au début de l'élargissement."""
    x = (K_PORTEE - e) / P45; o = V(*pl(x, e, d)); n = V(*pl(x + 2 ** 0.5 * P45, e + 1, d + 1)) - o
    c = cq.Workplane(cq.Plane(origin=o, normal=n)).rect(12, 12).extrude(8); q = V(*pl(x - 10, e, d))
    return c.intersect(cq.Workplane(obj=cq.Solid.makeBox(10, 40, 40, V(q.x, q.y - 20, q.z - 20))))


def portee_tangage(y0, s):
    """Portée Ø22,6 autour d'un palonnier de tangage, de la face y0 à l'intérieur du bras. Côté plateau elle sort du bras à 45 degrés : pas de support."""
    ep, r = Y_VIDE - abs(y0), D_PORTEE / 2
    w = cyl_dir((0, y0, 0), (0, s, 0), D_PORTEE, ep + 0.5)
    for a in (90, 75, 60, 45, 30, 15, -75, -60, -45, -30, -15):                                   # plans à 43,5 degrés de la verticale d'impression, tout autour du bord : P45 x + cos(a) z + sin(a) profondeur <= k
        k = np.radians(a); n = np.array([P45, -s * abs(np.sin(k)), np.sign(a) * np.cos(k)]); o = np.array([0, s * Y_VIDE, 0]) + n / (n @ n) * (r - 0.03) * (P45 ** 2 + np.cos(k) ** 2) ** 0.5
        w = w.cut(cq.Workplane(cq.Plane(origin=tuple(o), normal=tuple(n))).rect(60, 60).extrude(20))
    return w


def secteur(r0, r1, a0, a1, y0, y1):
    """Secteur de couronne d'axe Y, angles en degrés de +X vers +Z."""
    p = [(2 * r1 * np.cos(np.radians(a)), 2 * r1 * np.sin(np.radians(a))) for a in np.linspace(a0, a1, 5)]
    return cyl_dir((0, y0, 0), (0, 1, 0), 2 * r1, y1 - y0).cut(cyl_dir((0, y0 - 1, 0), (0, 1, 0), 2 * r0, y1 - y0 + 2)).intersect(coin_xz(y0, y1, [(0, 0), *p]))


def trou_couche(p, n, d, l, plat=1.0, bague=1.0):
    """Trou du cou d'axe Y ou Z, horizontal à l'impression : plafond (côté -x) plat entre 2 pans à 43,5 degrés, au lieu d'un haut de cercle sans appui.
    plat : hauteur du plafond, en rayons. Petit trou : cercle complet sur 0,05 mm au ras du palonnier, à la distance bague."""
    r = d / 2; a = np.radians(46.5); u, v = r * np.cos(a), r * np.sin(a); t = v - (r * plat - u) / np.tan(a)
    w = cq.Workplane(cq.Plane(origin=tuple(p), xDir=(-1, 0, 0), normal=tuple(n))).polyline([(0, 0), (u, v), (r * plat, t), (r * plat, -t), (u, -v)]).close().extrude(l)
    if d >= 4:
        return cyl_dir(p, n, d, l).union(w)
    return cyl_dir(p, n, d, l).union(w.intersect(cyl_dir(p, n, 2 * (r + 0.097), l))).cut(boite(p[0] - 9, p[0] - r + 0.08, -60, 60, -60, 60)).union(cyl_dir(tuple(np.array(p) + bague * np.array(n)), n, d, 0.05))      # petit trou : plafond 0,08 mm plus bas


def cou():
    """Du palonnier de tangage (2 faces) au palonnier de lacet, au-dessus."""
    h, c = H_COU, COU_Z
    # vue de face : 2 bras verticaux, puis pans à 45 degrés : l'hexagone de la tête ; arêtes avant et arrière abattues comme le corps
    d = PAN_BAS + [(Y_BRAS, h - 3.8 - PAN, 7), (Y_BRAS - PAN, h - 3.8, 6)]
    d = d + [(-y, z, r) for y, z, r in d[::-1]]
    a = contour(d, X_POSE - CH_BORD, CH_BORD, 42).union(contour(d, X_AR_COU + CH_BORD, -CH_BORD, 45)).union(contour(d, X_AR_COU + CH_BORD, X_POSE - X_AR_COU - 2 * CH_BORD))
    # bout des bras rond, Ø23,8 (0,5 mm dans la chaise) ; côté plateau, pan à 44 degrés ; le coin avec le chanfrein du côté est abattu par 2 facettes
    q, zp = 0.98, 4.35; r = 11.9; m = r / 2 ** 0.5
    x = np.roots([1 + q * q, -2 * q * (zp + q * X_POSE), (zp + q * X_POSE) ** 2 - r * r]).min(); z = q * x - zp - q * X_POSE
    p = cq.Workplane("XZ", origin=(0, 60, 0)).moveTo(-r, 0).threePointArc((-m, -m), (x, z)).lineTo(X_POSE + 1, q - zp).lineTo(X_POSE + 1, h + 5).lineTo(-12, h + 5).lineTo(-12, 1.5).close().extrude(120)
    (y0, z0, _), (y1, z1, _) = PAN_BAS; u = np.array([z1 - z0, y0 - y1]) / np.hypot(z1 - z0, y0 - y1); yc = y0 + (y1 - y0) * (-zp - z0) / (z1 - z0) - CH_BORD * np.tan(np.radians(42)) / u[0]
    for k in (-1, 1):
        for a_ in (24, 48):
            c_, s_ = np.cos(np.radians(a_)), np.sin(np.radians(a_)); n = (u[0] * c_ + u[1] * s_, u[1] * c_ - u[0] * s_)
            p = p.cut(cq.Workplane(cq.Plane(origin=(X_POSE, k * yc, -zp), normal=(P45, k * n[0], n[1]))).rect(80, 80).extrude(30))
    # arêtes arrondies, sauf celles de la face posée sur le plateau : le chanfrein à 45 degrés y va jusqu'au bout
    ext = a.edges(cq.selectors.BoxSelector((-50, -80, -25), (X_POSE - 0.5, 80, 80))).fillet(R_BORD).intersect(p)
    # intérieur du U : coins à 45 degrés sur toute la profondeur ; derrière, un seul grand chanfrein laisse basculer le cou
    y, z = Y_VIDE, Z_U
    u = cq.Workplane("YZ", origin=(-40, 0, 0)).polyline([(y, -40), (y, z - 8), (y - 8, z), (-y + 8, z), (-y, z - 8), (-y, -40)]).close().extrude(80)
    arr = cq.Workplane("XZ", origin=(0, Y_VIDE, 0)).polyline([(-40, 40 + Z_CH), (40, Z_CH - 40), (-40, Z_CH - 40)]).close().extrude(2 * Y_VIDE)
    for k in (-1, 1):                          # coins de la voûte à 45 degrés, dans le sens de la pente
        arr = arr.cut(cq.Workplane(cq.Plane(origin=(40, 0, Z_CH - 40), xDir=(0, 1, 0), normal=(-1, 0, 1))).polyline([(k * (y + 1), -1), (k * (y + 1), CH_U), (k * y, CH_U), (k * (y - CH_U), 0), (k * (y - CH_U), -1)]).close().extrude(120))
    w = ext.cut(u).cut(arr)
    # portée du palonnier de lacet, Ø19,8 : tourne dans le trou du socle ; elle s'appuie à 45 degrés sur la face avant
    r = R_PAL_LACET
    pal = cyl(0, 0, h - 7, h, 2 * r).union(cq.Workplane("XY", origin=(0, 0, h - 7)).polyline([(0, 0), (6.85, -7.21), *forme_portee(6.15, X_POSE)[2:6], (6.85, 7.21)]).close().extrude(7))
    pal = pal.cut(coin_xz(-20, 20, [(7.47, h), (X_POSE, h - P45 * (X_POSE - 7.47)), (X_POSE, h - 9), (X_POSE + 9, h - 9), (X_POSE + 9, h + 1), (7.47, h + 1)]))
    for k in (-1, 1):
        pal = pal.cut(coin_portee(6.15, h - (K_PORTEE - 6.15 - P45 * 7.47), lambda x, t, d: (x, k * t, d)))
    p = 3.3; w = w.union(pal).union(cq.Workplane(obj=cq.Solid.makeCone(R_PAL_LACET + p, R_PAL_LACET, p, V(0, 0, h - 0.5 - p))).intersect(cq.Workplane("XY", origin=(0, 0, h - 5)).polyline(forme_portee(6.15, X_POSE)).close().extrude(9)))      # pied évasé, sous le socle
    # portées des palonniers de tangage
    w = w.union(portee_tangage(Y_PAL, 1)).union(portee_tangage(Y_FOU, -1))
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, z = 4.95 * sx, 4.95 * sy
            for y, s in ((Y_PAL, 1), (Y_FOU, -1)):
                w = w.cut(trou_couche((x, y - s, z), (0, s, 0), PAS_M3, 20, bague=1.5 if s < 0 and x > 0 > z else 1.0)).cut(trou_couche((x, y + (FOND_M3 - (s > 0 > z)) * s, z), (0, s, 0), TETE_M3, 20, 1.43 if s < 0 and x > 0 > z else 1.0))
            w = w.cut(trou_couche((x, z, h - 20), (0, 0, 1), PAS_M3, 21, bague=19.95)).cut(trou_couche((x, z, h - 28), (0, 0, 1), TETE_M3, 24.4))
    # trous des vis centrales des palonniers (tête Ø5,4 du modèle) : Ø6 entre les logements M3
    w = w.cut(trou_couche((0, Y_PAL - 1, 0), (0, 1, 0), D_CENTRE, 20, 1.43)).cut(trou_couche((0, Y_FOU + 1, 0), (0, -1, 0), 7.9, 2.5, 1.43)).cut(trou_couche((0, Y_FOU + 1, 0), (0, -1, 0), D_CENTRE, 20, 1.43)).cut(trou_couche((0, 0, h - 28), (0, 0, 1), D_CENTRE, 29))
    for k in (-1, 1):                          # le haut du logement M3 affleure le pied : lame de 0,2 mm ôtée
        w = w.cut(boite(4.0, 8.6, *sorted((5.0 * k, 10.0 * k)), h - 3.81, h - 3.6))
    g = 0.38                                   # rainure de montage : le bossage Ø6 du palonnier droit (0,6 mm) y glisse, l'étrier ne s'écarte que de 0,22 mm
    w = w.cut(cq.Workplane('XY', origin=(0, 0, -30)).polyline([(3.95, Y_FOU + 1), (3.95, Y_FOU - g), (-3.95, Y_FOU - g), (-3.95 - 2.8 * g, Y_FOU), (-3.95 - 2.8 * g, Y_FOU + 1)]).close().extrude(30))
    w = w.cut(boite(-60, -12, -60, 60, -90, 300))
    # derrière le bras droit, la fiche du servo de tangage (prise du bas) et son coude balaient un arc : 0,55 mm de jeu
    w = w.cut(secteur(10.65, 40, 180 - 41, 224 + 55, -40, -17.5))
    for a in (-41, 56):
        w = w.cut(boite(-17.6, -10.7, -40, -17.5, -10.65, 0.25).rotate((0, 0, 0), (0, 1, 0), -a))
    # entre l'arc et les 2 logements M3 arrière il resterait 0,55 mm : le logement est ouvert là où la paroi ferait moins de 1,2 mm
    w = w.cut(secteur(7, 12, 212, 238, -40, Y_FOU - FOND_M3)).cut(secteur(7, 12, 138, 148.5, -40, Y_FOU - FOND_M3))
    w = w.cut(boite(-12, -7.9, -40, Y_FOU - FOND_M3, 3.58, 6.6)).cut(boite(-12, -7.9, -40, Y_FOU - FOND_M3, -6, -3.58))      # et le plafond du logement, qui n'aurait plus qu'un appui
    w = w.cut(boite(-2, 15, -40, -17.5, -20, -10.65))              # bout du bras droit à plat, sans dent après l'arc
    w = w.cut(boite(-9.6, -7.8, -60, -15, 18, 22))         # collier qui tient le câble de la tête au bras droit
    for s in (-1, 1):                          # collier qui tient le câble de la tête sous le bord arrière du plateau
        w = w.cut(trou_couche((-16.6, s * 3.6, h - 9), (0, 0, 1), 3.0, 10))
    return w.translate((COU_X, 0, c))


# ------------------------------------------------------------------ 2. volume de la tête : hexagone aplati, arêtes rondes
A_PLAT = np.radians(47)        # chanfrein du bord posé sur le plateau : 43 degrés de la verticale, tangent à l'arrondi


def hexagone(e=0.0, f=1.0, g=1.0):
    """Contour (y, z) : droites et arcs exacts ; e = retrait, f et g = échelles en y et en z autour du centre."""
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
    pt = lambda p, x: V(x, p[0] * f, Z_MIL + p[1] * g)
    seg = []
    for k, u, v, nu, nv in Q:
        t = r * np.tan(np.arccos(np.clip(u @ v, -1, 1)) / 2); p0, p1 = k - u * t, k + v * t
        c = p0 + nu * r; q = []
        for w_, n_, k_, dep in ((u, nu, p0, 1), (v, nv, p1, -1)):      # côté plat : chanfrein tangent, imprimable sans support
            if abs(w_[1]) < 1e-6:
                al = A_PLAT; a_ = c - n_ * r * np.cos(al) + w_ * dep * r * np.sin(al); q.append((k_ + w_ * dep * r * np.tan(al / 2), a_))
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
    """Volume plein de la tête rentré de e : prisme hexagonal à l'avant, chanfreins arrondis à l'arrière ; dessus et dessous, le chanfrein arrière part du plateau à 43 degrés."""
    from shapely.geometry import Polygon, LineString, box
    s0, h = LARG, (HAUT - BAS) / 2; p = 1 / np.tan(A_PLAT); k = 0.26 * h
    pro = Polygon([(X_AR, -0.74 * s0), (X_CH, -s0), (60, -s0), (60, s0), (X_CH, s0), (X_AR, 0.74 * s0)]).buffer(-6).buffer(6 - e, quad_segs=64)
    haut = Polygon([(X_AR, k - h), (X_AR + (k + 20) * p, -h - 20), (60, -h - 20), (60, h + 20), (X_AR + (k + 20) * p, h + 20), (X_AR, h - k)]).buffer(-6).buffer(6 - e, quad_segs=64)
    m = lambda x, q: max(c[1] for c in LineString([(x, -99), (x, 99)]).intersection(q).coords)
    xa, xb = X_AR + e, X_CH + 5.0; xc, j = xa + 1, xb
    while j - xc > 1e-7:                                           # xc : le chanfrein quitte le plat
        k = (xc + j) / 2; xc, j = (k, j) if m(k, haut) < h - e - 1e-9 else (xc, k)
    def loft(xs):
        return cq.Solid.makeLoft([hexagone(e, m(x, pro) / (s0 - e), min(m(x, haut), h - e) / (h - e))(x) for x in xs], False)
    ar = loft(xa + (xc - xa) * np.array([0.002, 0.02, 0.07, 0.16, 0.28, 0.42, 0.55, 0.68, 0.8, 0.9, 0.96, 1.0])); mi = loft(np.linspace(xc, xb, 8))
    av = cq.Solid.extrudeLinear(hexagone(e)(xb), [], V(x1 - xb, 0, 0)); v = sum(k.Volume() for k in (ar, mi, av))
    joint = lambda q: q.geomType() == "PLANE" and any(abs(q.Center().x - k) < 1e-3 and q.BoundingBox().xlen < 1e-3 for k in (xc, xb))
    cout = BRepBuilderAPI_Sewing(1e-3)                             # cousu face à face : une union perd parfois un morceau
    for q in [q for k in (ar, mi, av) for q in k.Faces() if not joint(q)]:
        cout.Add(q.wrapped)
    cout.Perform(); w = cq.Solid.makeSolid(cq.Shape.cast(cout.SewedShape()))
    w = cq.Workplane(obj=w.fix()); assert w.val().isValid() and abs(w.val().Volume() / v - 1) < 1e-4, f"galet({e})"
    return w


@lru_cache(None)
def avant(e):
    """Même contour, partie avant seulement (x > 5) : lèvres du visage, tenons."""
    return cq.Workplane(obj=cq.Solid.extrudeLinear(hexagone(e)(5.0), [], V(75, 0, 0)))


N_VIS = np.array([np.cos(np.radians(PENTE)), 0, -np.sin(np.radians(PENTE))])


def devant(d=0.0):
    """Demi-espace en avant du plan de visière, reculé de d."""
    o = np.array([X_VIS, 0, Z_MIL]) - d * N_VIS
    return cq.Workplane(cq.Plane(origin=tuple(o), xDir=(0, 1, 0), normal=tuple(N_VIS))).rect(300, 300).extrude(200)


def tranche(d0, d1):
    o = np.array([X_VIS, 0, Z_MIL]) - d1 * N_VIS
    return cq.Workplane(cq.Plane(origin=tuple(o), xDir=(0, 1, 0), normal=tuple(N_VIS))).rect(300, 300).extrude(d1 - d0)


def servo_boite(j=0.15, z1=60):      # comme corps.JEU
    return boite(-10.2 - j, 35.2 + j, -12.4 - j, 12.4 + j, 2.55, z1)


J_VIS, L_AV, L_AR, H_AR = 0.2, 1.5, 4.0, 2.4      # visage : jeu dans la rainure ; lèvres : hauteur devant, épaisseur et hauteur derrière
D_AR = RETRAIT + EP_VIS + J_VIS                  # face avant de la lèvre arrière, mesurée depuis la visière


def coque_brute():
    """Peau ouverte devant, avec les 2 lèvres qui tiennent le visage entre capot et socle."""
    c = galet().cut(galet(E)).cut(devant())
    c = c.union(avant(E - 0.3).cut(avant(E + L_AV)).intersect(tranche(0, D_AR + 0.1))).union(avant(E - 0.3).cut(avant(E + H_AR)).intersect(tranche(RETRAIT + 1, D_AR + L_AR)))
    return c.cut(avant(E - J_VIS).intersect(tranche(RETRAIT - J_VIS, D_AR)))


def tenon(j=0.0):
    """Tenons du socle aux 2 pointes : ils passent derrière la lèvre du capot, un choc sur la visière va droit dans le socle."""
    return avant(E + 0.4 - j).cut(avant(E + 5.0 + j)).intersect(tranche(D_AR + 2.0 - j, D_AR + L_AR + 2.0 + j)).intersect(boite(0, 60, -70, 70, Z_MIL - 0.5, Z_MIL + 3.0 + j))


def puits(x, y, z, d, D, prof, a=0.0):
    """`lamage` ouvert vers le bas, ponts dans la direction a ; le carré devient trou rond en 0,2 mm de porte-à-faux par couche."""
    w = lamage(0, 0, z, d, D, prof, -1); r = d / 2
    for k in range(1, 5):
        q = 1.414 * (r - 0.19) - 0.19 * (k - 1)
        if q > r:
            w = w.union(boite(-r, r, -r, r, z, z + 0.4 + 0.2 * k).intersect(boite(-q, q, -q, q, z - 1, z + 3).rotate((0, 0, 0), (0, 0, 1), 45)))
    return w.rotate((0, 0, 0), (0, 0, 1), a).translate((x, y, 0))


def gradins(vide, e1, z1, x0, x1, n, corps=None):
    """Dessous en escalier d'une couche (0,2 mm) sous z1 : une saillie de n * 0,19 mm part de la paroi sans support."""
    o = None
    for k in range(n):
        t = vide(E - 0.2).cut(vide(e1 + 0.19 * (k + 1))).intersect(boite(x0, x1, -70, 70, z1 - 0.2 * (n - k), z1 - 0.2 * (n - k - 1)))
        o = t if o is None else o.union(t)
    return o


# ------------------------------------------------------------------ 3. socle : moitié basse, porte le servo
R_TROU = 10.80                # trou du palonnier de lacet : 0,9 mm autour de la portée du cou, 1,2 mm jusqu'aux vis M2


def socle():
    c = coque_brute().intersect(boite(-90, 120, -70, 70, -10, Z_MIL))
    c = c.union(boite(-10.45 - E, 35.45 + E, -12.65 - E, 12.65 + E, BAS, 13).edges("|Z").fillet(3))        # berceau du servo ; les 2 bouts, plus hauts, retiennent la tête poussée en avant ou en arrière
    c = c.union(boite(-10.45 - E, 35.45 + E, -12.65 - E, 12.65 + E, BAS, 22).edges("|Z").fillet(3).cut(boite(-7, 32, -30, 30, 0, 30)))
    dedans = galet(E - 0.2)
    for s in (-1, 1):
        for x, y in VIS_TETE:                                      # colonnes des vis du capot, liées au berceau et, au ras du plancher, au flanc
            c = c.union(cyl(x, s * y, BAS, Z_MIL, 14.0))
            c = c.union(boite(x - 1.5, x + 1.5, *sorted((s * 14, s * y)), BAS, Z_MIL - 1))
            d = -1 if x > 0 else 1                                 # contrefort oblique : tient la colonne dans l'axe de la tête
            c = c.union(cq.Workplane("XY", origin=(0, 0, BAS)).polyline([(x + d * 9.5, s * 14), (x + d * 12.9, s * 14), (x + d * 1.7, s * (y + 1.7)), (x - d * 1.7, s * (y - 1.7))]).close().extrude(Z_MIL - 1 - BAS))
            c = c.union(boite(x - 1.2, x + 1.2, *sorted((s * y, s * (LARG - 1))), BAS, 7).intersect(dedans))
        c = c.union(boite(15, 17, *sorted((s * 14, s * (MEPLAT + 4))), BAS, 6).intersect(dedans))
    # languette d'alignement : 2,2 mm, dessous en escalier à 45 degrés : pas de support
    lang = galet(E + 0.4).cut(galet(E + 2.6)).intersect(boite(-60, 38, -70, 70, Z_MIL - 4, Z_MIL + 2.5))
    lang = lang.union(dedans.cut(galet(E + 2.6)).intersect(boite(-60, 38, -70, 70, Z_MIL - 4, Z_MIL)))
    lang = lang.union(gradins(galet, E - 0.1, Z_MIL - 4, -60, 38, 14))
    # tenons, et lèvre épaissie dessous
    c = c.union(lang).union(tenon()).union(avant(E - 0.2).cut(avant(E + 5.0)).intersect(boite(0, 60, -70, 70, Z_MIL - 6, Z_MIL)).union(gradins(avant, E - 0.1, Z_MIL - 6, 30, 60, 26)).intersect(tranche(D_AR + 0.1, D_AR + L_AR + 2.0))).cut(servo_boite())
    for s in (-1, 1):
        for x, y in VIS_TETE:
            c = c.cut(cyl(x, s * y, -10, 40, PAS_M3)).cut(puits(x, s * y, Z_MIL - 4.55, PAS_M3, 6.2, 32))
        a = np.degrees(np.arctan2(s * 10.25, 8.3))                 # logements M2 avant ouverts vers le trou du palonnier : pas de paroi mince
        c = c.cut(puits(29.0, s * 10.25, 0.2, PAS_M2, TETE_M2, 8)).cut(puits(8.3, s * 10.25, 0.2, PAS_M2, TETE_M2, 8, a + 90))
        c = c.cut(boite(R_TROU - 2, np.hypot(8.3, 10.25), -TETE_M2 / 2, TETE_M2 / 2, -10, 0.2).union(boite(R_TROU - 2, R_TROU + 0.02, -2.6, 2.6, -10, 4)).rotate((0, 0, 0), (0, 0, 1), a))
    p = -BAS + 0.5                                                 # palonnier : trou évasé à 45 degrés dessous, la portée du cou y tourne
    c = c.cut(cyl(0, 0, -10, 4, 2 * R_TROU)).cut(cq.Workplane(obj=cq.Solid.makeCone(R_TROU, R_TROU - 0.5, 0.55, V(0, 0, 4)))).cut(cq.Workplane(obj=cq.Solid.makeCone(R_TROU + p, R_TROU, p, V(0, 0, -p)))).cut(boite(6, 35.6, -7.5, 7.5, 1.2, 4))      # relief sous le boîtier
    # passage du câble et de sa fiche ; 2,2 mm de plancher derrière
    return c.cut(boite(-23.7, -16.5, -7, 7, -10, 6).edges("|Z").fillet(3))


# ------------------------------------------------------------------ 4. capot : moitié haute, visière
def capot():
    c = coque_brute().intersect(boite(-90, 120, -70, 70, Z_MIL + 0.1, 90))
    zr = HAUT - E; dedans = galet(E - 0.2)
    g = boite(-14, 27, 1.0, 3.4, zr - 4, zr + 1)                  # nervures sous le toit, hors de la fiche
    for x, y in VIS_TETE:
        g = g.union(boite(x - 1.2, x + 1.2, -y, y, zr - 4, zr + 1))
    for s in (-1, 1):
        g = g.union(boite(-14, 34.5, *sorted((9.9 * s, 12.3 * s)), zr - 4, zr + 1))
        for x0, x1, zs in ((-10.0, -5.0, 33.1), (19.0, 34.5, 34.5)):               # 4 appuis à 0,35 mm du boîtier du servo : un choc passe dans le servo, pas dans les 4 vis M2
            g = g.union(boite(x0, x1, *sorted((9.9 * s, 12.6 * s)), zs + 0.35, zr))
        # butées à 0,35 mm devant, derrière et à côté du boîtier ; celle de derrière est inclinée, le capot descend à 6 degrés
        g = g.union(boite(35.55, 42.5, *sorted((9.9 * s, 14.9 * s)), 27, zr)).union(boite(19.0, 34.5, *sorted((12.75 * s, 14.9 * s)), 28, zr)).union(boite(19.0, 34.5, *sorted((12.5 * s, 12.8 * s)), 34.85, zr))
        g = g.union(coin_xz(*sorted((9.9 * s, 14.9 * s)), [(-10.55, 33.3), (-11.35, 27), (-17.5, 27), (-17.5, zr), (-10.0, zr), (-10.0, 33.45), (-10.55, 33.45)]))
    g = g.union(boite(25.6, 28.2, -12, 12, 37.2, zr))              # traverse : relie les 2 appuis avant au-dessus du servo
    for x in (8.0, 27.0):                                          # nervures de 2,4 mm le long des flancs
        g = g.union(dedans.cut(galet(E + 2.6)).intersect(boite(x - 1.2, x + 1.2, -70, 70, Z_MIL + 3.5, 60)))
    c = c.union(g)
    for s in (-1, 1):
        for x, y in VIS_TETE:
            c = c.union(cyl(x, s * y, Z_MIL + 0.1, HAUT - 1, 10.0)).union(cq.Workplane(obj=cq.Solid.makeCone(5.0, 9.0, 4.2, V(x, s * y, zr - 4))).intersect(dedans)).cut(cyl(x, s * y, 0, Z_MIL + 7.5, INS_M3))
    c = c.cut(tenon(0.2))
    return c.cut(boite(5.5, 18.4, -11.3, 0.2, 30, HAUT - 1.2).edges("|Z").fillet(1.5))      # fiche, coude et fils au-dessus du servo


# ------------------------------------------------------------------ 5. visage, œil
def visage():
    c = avant(E).intersect(tranche(RETRAIT, RETRAIT + EP_VIS))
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
    bord = reflet_axe(2.25).transformed((0, 0, np.degrees(np.arctan2(3.3, -3.1)))).center(3, 0).rect(6, 4.4).extrude(10)      # logement ouvert vers le bord là où le dôme le percerait : pas de lame fine
    return w.cut(reflet_axe(1.4).circle(2.2).extrude(10)).cut(bord)


def reflet_axe(z0):
    return cq.Workplane(plan_oeil()).workplane(offset=z0).center(-3.1, 3.3)


def oeil_reflet():
    q = np.linspace(0, np.pi / 2, 12); w = cq.Workplane("XZ").polyline([(0, 0), (2.0, 0), (2.0, 1.6)] + [(2.0 * np.cos(v), 1.6 + 0.9 * np.sin(v)) for v in q[1:-1]] + [(0.2, 2.5), (0, 2.5)]).close().revolve(360, (0, 0), (0, 1)).val()
    return cq.Workplane(obj=w.moved(reflet_axe(1.5).plane.location))


def tout():
    return dict(cou=cou(), tete_socle=T(socle()), tete_capot=T(capot()), tete_visage=T(visage()), oeil_bague=T(oeil_bague()), oeil_pupille=T(oeil_pupille()), oeil_reflet=T(oeil_reflet()))

COUL = dict(cou=(0.94, 0.63, 0.19), tete_socle=(0.94, 0.63, 0.19), tete_capot=(0.94, 0.63, 0.19), tete_visage=(0.13, 0.14, 0.16), oeil_bague=(0.95, 0.93, 0.88),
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
        s.exportStl(f"{dossier}/stl/{n}.stl", 0.02, 0.1, relative=False)
    ens.export(f"{dossier}/step/tete_complete.step")


if __name__ == "__main__":
    p = tout()
    for n, w in p.items():
        q = w.solids().vals(); b = q[0].BoundingBox()
        print(f"{n:13} solides={len(q)} valide={q[0].isValid()} {b.xlen:5.1f} x {b.ylen:5.1f} x {b.zlen:5.1f} mm  V={q[0].Volume() / 1000:5.1f} cm3")
    if "--sans-export" not in sys.argv:
        exporter(p, ICI)
