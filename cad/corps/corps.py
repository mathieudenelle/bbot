"""
corps.py — corps court du Bbot : bassin porteur, platine qui forme le logement de batterie sous le cou, 2 demi-coques,
trappe arrière à clips. La batterie est à plat au-dessus des servos ; seule une petite cale change d'une batterie à l'autre. CAO CadQuery.

Repère = celui de « assemblage Bbot.step » : X avant, Y gauche, Z haut, origine entre les axes de lacet, au niveau
des palonniers. Cotes en mm. Les jambes ne sont pas modifiées.

  python corps.py            # exporte step/ (pièces + ensemble) et stl/ (pièces déjà orientées pour l'impression)
"""
import os
import sys
from functools import lru_cache

import cadquery as cq
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import LineString, Polygon

# ------------------------------------------------------------------ paramètres
JEU_CHAISE = 0.25          # avant-arrière : en dessous, le servo du cou n'entre plus en l'inclinant ; ses 4 vis suppriment ce jeu
JEU = 0.15                 # jeu autour des servos, par côté : 0,10 entre juste, 0,25 est trop lâche (contre-essai)
REHAUSSE = 0.0              # hauteur ajoutée au bassin (0 : la batterie est au plus bas)
PEAU = 2.4                 # épaisseur des coques
Z_BAS, Z_BASSIN = 3.0, 44.0
EP_PLATINE = 3.0
Z_PLAT = Z_BASSIN + EP_PLATINE      # dessus de la platine = fond du logement de batterie
Y_LACET = 25.0
# servo STS3215, repère du servo de lacet gauche : axe en (0, Y_LACET)
SX0, SX1, SL, SZ_HAUT = -35.2, 10.2, 12.4, 34.6
# logement de batterie : 76 x 69 x 26 mm, ouvert à l'arrière ; les fiches de la carte servos montent dans son axe, entre les 2 batteries
BAT_X0, BAT_X1, BAT_Y, BAT_H, EP_PAROI = -40.0, 36.0, 34.6, 26.0, 2.6
Z_CHAISE = Z_PLAT + BAT_H + 0.2     # dessous de la chaise du cou = plafond du logement
COU_X, COU_Z = 15.0, 90.0           # axe de tangage du cou
# visserie
INS_M3, INS_M3_P = 4.21, 6.5          # insert laiton M3 à chaud : 4,2 retenu à l'éprouvette (4,21 : à ne pas confondre avec TETE_M2 dans les contrôles) ; 7,0 dans le support des cartes : M3x6 ou M3x8 y vont toutes les deux
PAS_M3, TETE_M3 = 3.4, 6.2
TROU_M2 = 1.8                         # M2 dans le plastique (centrale, Pi) : retenu à l'éprouvette
TROU_M3, TROU_M3_V = 2.7, 2.75        # M3 dans le plastique : carte servos (trou couché), vis arrière du support (trou vertical)
PATTE_X, PATTE_H = 0.6, 3.0           # dent des pattes de la trappe : avance de la rampe vers l'arrière (serrage), hauteur depuis BAT_Y
EP_VERROU = 2.8                       # épaisseur des languettes de la cale
CONTRE = 0.22                         # cran de la cale en contre-dépouille : tirer fait entrer la dent au lieu de la sortir
PAS_M2, TETE_M2 = 2.3, 4.2

V = cq.Vector


# ------------------------------------------------------------------ outils
def boite(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, z0, z1, d):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(d / 2).extrude(z1 - z0)


def cyl_dir(p, n, d, l):
    return cq.Workplane(obj=cq.Solid.makeCylinder(d / 2, l, V(*p), V(*n)))


@lru_cache(None)
def voute(r, ph, h=0.2, tol=0.09, pas=0.205, haut=None):
    """Dessus d'un trou couché, à moins de tol du cercle, qui s'imprime sans support : côtés à 45 degrés au plus puis plat en pont.
    ph = hauteur de la première mi-couche au-dessus de l'axe -> (hauteur du plat, [(demi-largeur, hauteur)]) ; None si impossible."""
    mieux = None
    for f in np.arange(r + (tol if haut is None else haut), r - tol - 1e-9, -0.01):
        hs = np.arange(ph, f - 0.004, h); g = lambda q: np.sqrt(np.maximum(q * q - hs ** 2, 0)); ext, inte, cer = g(r + tol), g(r - tol), g(r)
        for b in np.linspace(ext[-1], inte[-1], 25):
            L = [b] if b > 0.44 or b <= pas else []
            for k in range(len(hs) - 2, -1, -1):
                q = min(max(cer[k], L[0]), L[0] + pas, ext[k]) if L else 0
                if not L or q < inte[k]:
                    L = []; break
                L.insert(0, q)
            if L:
                e = max(abs(np.hypot(a, z) - r) for a, z in zip(L, hs))
                if mieux is None or e < mieux[0]:
                    mieux = (e, f, list(zip(L, hs)))
    return mieux and mieux[1:]


def trou_couche(p, n, d, l, z0, sens=1, rond=None, net=False, **k):
    """Cylindre horizontal dont le dessus, une fois la pièce posée (plateau à la hauteur z0, sens = +1 vers le haut du robot), s'imprime sans support."""
    c = cyl_dir(p, n, d, l); h = (p[2] - z0) * sens; ph = round(0.2 - (h - 0.1) % 0.2, 4); v = voute(d / 2, ph if ph > 0.004 else 0.2, **k)
    if v is None:
        return c
    f, L = v; a = float(np.degrees(np.arctan2(n[1], n[0]))); q = [(d / 2, 0.0)] + L + [(min(L[-1][0], np.sqrt(max((d / 2 + 0.07) ** 2 - f ** 2, 0.0025))), f)]
    w = coin_yz(0, l, [(y, z * sens) for y, z in q] + [(-y, z * sens) for y, z in q[::-1]]).rotate((0, 0, 0), (0, 0, 1), a).translate(p)
    r = c.intersect(boite(-200, 200, -200, 200, *sorted((p[2] - 60 * sens, p[2])))).union(w)
    if rond is not None:
        q = tuple(np.array(p) + np.array(n) * rond); r = (r.cut(cyl_dir(q, n, d + 2, 0.1)) if net else r).union(cyl_dir(q, n, d, 0.1))
    return r      # rond : place d'un collet exactement rond, très court, qui garde l'axe lisible dans le STEP


def demi_espaces(plans):
    """Solide convexe = intersection des demi-espaces n.p <= d."""
    w = cq.Workplane("XY").box(400, 400, 400)
    for n, d in plans:
        n = np.array(n, float); k = np.linalg.norm(n); n /= k
        o = n * (d / k)
        w = w.cut(cq.Workplane(cq.Plane(origin=tuple(o), normal=tuple(n))).rect(1200, 1200).extrude(600))
    return w


def solide_convexe(pts):
    """Solide à faces planes = enveloppe convexe des points (faces coplanaires fusionnées)."""
    plans = []
    for eq in ConvexHull(np.asarray(pts, float)).equations:
        if not any(np.allclose(eq, e, atol=1e-4) for e in plans):
            plans.append(eq)
    return demi_espaces([(e[:3], -e[3]) for e in plans])


def arrondi(poly, r_ext, r_int=0.0):
    """Arrondit un contour : r_ext sur les coins sortants, r_int sur les coins rentrants."""
    p = Polygon(poly).buffer(-r_ext, quad_segs=48).buffer(r_ext, quad_segs=48)
    return p.buffer(r_int, quad_segs=48).buffer(-r_int, quad_segs=48) if r_int else p


def anneau(poly, z, n=48):
    """Courbe fermée lisse (spline) passant par le contour, échantillonné en angle depuis (-5, 0)."""
    pts = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3:
        g = poly.exterior.intersection(LineString([(-5, 0), (-5 + 400 * np.cos(a), 400 * np.sin(a))]))
        g = max(g.geoms, key=lambda q: (q.coords[0][0] + 5) ** 2 + q.coords[0][1] ** 2) if hasattr(g, "geoms") else g
        pts.append(V(g.coords[0][0], g.coords[0][1], z))
    return cq.Wire.assembleEdges([cq.Edge.makeSpline(pts, periodic=True)])


def extrude(poly, z0, z1, n=48):
    return cq.Workplane(obj=cq.Solid.extrudeLinear(anneau(poly, z0, n), [], V(0, 0, z1 - z0)))


def lamage(x, y, z, d, D, prof, sens=1):
    """Trou d, lamage D dont le fond (hauteur z) s'imprime en l'air : 2 couches en pont, puis le carré, puis le trou. sens = +1 : le lamage s'ouvre vers le haut."""
    u = lambda a, b: sorted((z + a * sens, z + b * sens)); r = D / 2 - 0.01
    w = cyl(x, y, *u(0, prof), D).union(cyl(x, y, *u(-prof, 0.1), d))
    w = w.union(boite(x - r, x + r, y - d / 2, y + d / 2, *u(-0.2, 0.1)).intersect(cyl(x, y, *u(-0.3, 0.2), D)))
    for k, h in ((0.71, 0.4), (0.59, 0.6), (0.535, 0.8)):               # le carré se referme en cercle en 2 couches de plus
        w = w.union(boite(x - d / 2, x + d / 2, y - d / 2, y + d / 2, *u(-h, 0.1)).intersect(boite(x - d * k, x + d * k, y - d * k, y + d * k, *u(-1, 0.2)).rotate((x, y, 0), (x, y, 1), 45)))
    return w


def coin_yz(x0, x1, pts):
    """Prisme le long de X, contour (y, z)."""
    return cq.Workplane("YZ", origin=(x0, 0, 0)).polyline(pts).close().extrude(x1 - x0)


def coin_xz(y0, y1, pts):
    """Prisme le long de Y, contour (x, z)."""
    return cq.Workplane("XZ", origin=(0, y1, 0)).polyline(pts).close().extrude(y1 - y0)


def prisme(pts, z0, z1):
    return cq.Workplane("XY", origin=(0, 0, z0)).polyline(pts).close().extrude(z1 - z0)


def sym(f):
    return f(1).union(f(-1))


def miroir(w):
    return w.mirror("XZ")


# ------------------------------------------------------------------ forme extérieure : 8 pans et un grand chanfrein en haut, arêtes à gros filets
X_NEZ, X_DOS, Y_FLANC = 43.0, -45.0, 56.0
Z_TOIT, Z_CH = 84.0, 68.5      # toit ; début du chanfrein du haut
Z_TAILLE = 40.0            # sous cette hauteur, l'avant et l'arrière rentrent vers les hanches
# moitié gauche, de l'avant vers l'arrière : (pan avant, flanc avant, flanc arrière, pan arrière)
P_TAILLE = np.array([(X_NEZ, 35.0), (20.0, Y_FLANC), (-29.0, Y_FLANC), (X_DOS, 38.0)])       # section la plus large, au plan de joint
P_BAS = np.array([(28.0, 24.0), (13.0, 40.3), (-38.4, 40.3), (-42.5, 10.0)])                  # tout en bas, au ras des servos
P_HAUT = np.array([(X_NEZ - 8.0, 28.0), (15.0, Y_FLANC - 12.0), (-24.0, Y_FLANC - 12.0), (X_DOS + 8.0, 31.0)])      # chanfrein prolongé jusqu'au toit
R_TAILLE, R_BAS, R_TOIT = 14.0, 11.0, 11.0      # filets verticaux (taille, bas, toit)
F_BAS, F_TOIT, F_CH = 3.5, 8.0, 14.0            # filets horizontaux (bord du bas, bord du toit, haut des flancs)
_CH = Polygon([(-200, -100), (0, -100), (0, Z_CH), (-(Z_TOIT - Z_CH), Z_TOIT), (-200, Z_TOIT)])
_CH = _CH.buffer(-F_CH, quad_segs=128).buffer(F_CH, quad_segs=128).union(_CH.buffer(-F_TOIT, quad_segs=128).buffer(F_TOIT, quad_segs=128).intersection(Polygon([(-200, 76), (50, 76), (50, 100), (-200, 100)])))

_a = np.radians(38.5); _xt = -(Z_TOIT - Z_CH) - F_TOIT * np.tan(np.radians(22.5))      # bord du toit : petit chanfrein tangent à l'arrondi (38,5 degrés de profil, 45 sur les flancs) : il s'imprime retourné, sans support
_CH = _CH.union(Polygon([(_xt, Z_TOIT), (_xt + F_TOIT * np.tan(_a / 2), Z_TOIT), (_xt + F_TOIT * np.sin(_a), Z_TOIT - F_TOIT * (1 - np.cos(_a))), (_xt, Z_TOIT - F_TOIT * (1 - np.cos(_a)))]))


@lru_cache(None)
def _profil(e):
    return _CH.buffer(-e, quad_segs=128) if e else _CH


def _retrait(z, e):
    """Recul horizontal de la paroi à la hauteur z pour une peau rentrée de e (0 sur le flanc)."""
    return -_profil(e).intersection(LineString([(-150, z), (50, z)])).bounds[2]


@lru_cache(None)
def _silhouette():
    """Vue de profil de la moitié basse, chanfreins compris, arêtes arrondies."""
    p = Polygon([(P_BAS[3][0], Z_BAS), (P_BAS[0][0], Z_BAS), (X_NEZ, Z_TAILLE), (X_NEZ, 90), (X_DOS, 90), (X_DOS, Z_TAILLE)])
    haut_ = p.buffer(-14, quad_segs=128).buffer(14, quad_segs=128); bas = p.buffer(-6, quad_segs=128).buffer(6, quad_segs=128)
    return haut_.union(bas.intersection(Polygon([(-200, 0), (200, 0), (200, 25), (-200, 25)])))


def _bouts(z, e):
    """x des faces avant et arrière à la hauteur z, peau rentrée de e (épaisseur mesurée perpendiculairement)."""
    g = lambda t: _silhouette().intersection(LineString([(-200, t), (200, t)])).bounds
    z = min(max(z, Z_BAS + 1e-4), Z_BASSIN); a, b = g(max(z - 0.05, Z_BAS + 1e-4)), g(z + 0.05); o = g(z); h = z + 0.05 - max(z - 0.05, Z_BAS + 1e-4)
    k = [min(np.hypot(1, (b[i] - a[i]) / h), 1.45) for i in (0, 2)]
    return o[2] - e * k[1], o[0] + e * k[0]


def _coins(z):
    """Polygone de base à la hauteur z, chanfrein compris, avant filets : (sommets, rayon, recul du bas)."""
    if z <= Z_BASSIN:
        u = max(0.0, (z - Z_BAS) / (Z_BASSIN - Z_BAS)); P = P_BAS + (P_TAILLE - P_BAS) * u; r = R_BAS + (R_TAILLE - R_BAS) * u
        h = z - Z_BAS
        return P, r, (F_BAS - np.sqrt(max(0.0, F_BAS ** 2 - (F_BAS - h) ** 2)) if h < F_BAS else 0.0)
    u = np.clip(_retrait(min(z, Z_TOIT - 1e-3), 0.0) / (Z_TOIT - Z_CH), 0, 1.6)
    return P_TAILLE + (P_HAUT - P_TAILLE) * u, max(R_TAILLE + (R_TOIT - R_TAILLE) * u, 6.0), 0.0


def fil(z, e=0.0, z_ref=None):
    """Contour exact (8 droites + 8 arcs) à la hauteur z, rentré de e."""
    zr = z if z_ref is None else z_ref
    if zr <= Z_BASSIN:
        P, r, d = _coins(zr); d += e * 1.03; bouts = _bouts(zr, e)
    else:                                                          # épaisseur constante aussi sur le chanfrein et sous le toit
        x = _retrait(zr, e); u = (x - e) / (Z_TOIT - Z_CH) if x > e else 0.0
        P = P_TAILLE + (P_HAUT - P_TAILLE) * u; r = max(R_TAILLE + (R_TOIT - R_TAILLE) * u, 6.0); d = e; bouts = None
    H = [tuple(q) for q in P]; Q = np.array(H + [(x, -y) for x, y in H[::-1]]); n = len(Q)
    D = [d] * n                                                    # retrait de chaque pan ; 0 = avant, 4 = arrière
    if bouts:
        D[0], D[4] = Q[0][0] - bouts[0], bouts[1] - Q[4][0]
    K = []
    for i in range(n):
        a, b, c = Q[i - 1], Q[i], Q[(i + 1) % n]
        u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        nu, nv = np.array([-u[1], u[0]]), np.array([-v[1], v[0]])
        k = np.linalg.solve(np.array([nu, nv]), np.array([nu @ b + D[i], nv @ b + D[(i + 1) % n]]))
        R = max(r - e, 1.5); t = R * np.tan(np.arccos(np.clip(u @ v, -1, 1)) / 2); p0, p1 = k - u * t, k + v * t
        o = p0 + nu * R; m = (p0 + p1) / 2 - o; K.append((p0, o + m / np.linalg.norm(m) * R, p1))
    w = lambda q: V(q[0], q[1], z)
    ar = []
    for i, (p0, m, p1) in enumerate(K):
        ar += [cq.Edge.makeThreePointArc(w(p0), w(m), w(p1)), cq.Edge.makeLine(w(p1), w(K[(i + 1) % n][0]))]
    return cq.Wire.assembleEdges(ar)


def contour(e=0.0):
    pts = [(p.x, p.y) for a in fil(0.0, e, Z_BASSIN + 0.1).Edges() for p in (a.positionAt(t) for t in np.linspace(0, 1, 24, endpoint=False))]
    return Polygon(pts).convex_hull                                 # section convexe : insensible au sens des arêtes


CONTOUR = contour()        # section la plus large


def bloc(e, z0, z1):
    """Prisme droit sur la section la plus large, rentrée de e."""
    return cq.Workplane(obj=cq.Solid.extrudeLinear(fil(z0, e, Z_BASSIN + 0.1), [], V(0, 0, z1 - z0)))


def loft(anneaux, regle=False):
    return cq.Workplane(obj=cq.Solid.makeLoft(anneaux, regle))


@lru_cache(None)
def ventre(e=0.0, z0=Z_BAS, z1=Z_BASSIN):
    """Moitié basse, rentrée de e."""
    b = [z0 + F_BAS * (1 - np.cos(a)) for a in np.linspace(0, np.pi / 2, 10)]      # filet du bord en bandes de 0,03 mm de flèche
    c = loft([fil(z, e) for z in b + [7.2, 7.9, 8.6, 9.3, 10.0] + list(np.arange(36.4, 43.5, 0.7)) + [z1]], True)                  # flancs réglés : une loft lisse fait échouer le creusage sans prévenir
    if e > 0:                                                      # outil de creusage : dépasse dessous et dessus (pas de faces confondues)
        for z, h in ((z0, -2.0), (z1, 2.0)):
            c = c.union(cq.Workplane(obj=cq.Solid.extrudeLinear(fil(z, e), [], V(0, 0, h))))
    return c


@lru_cache(None)
def haut(e=0.0, z0=Z_BASSIN + 0.2):
    """Moitié haute, rentrée de e."""
    zt = Z_TOIT - e; zs = [60.0, 61.5, 63.2, 65.0, 67.0, 69.0, 71.0, 73.0, 75.0]
    zs += [z for z in 75 + (zt - 75) * np.array([0.2, 0.38, 0.53, 0.66, 0.77, 0.86, 0.93, 0.975, 0.998])]
    return bloc(e, z0, 60.0).union(loft([fil(z, e) for z in zs]))


# ------------------------------------------------------------------ 1. bassin
def poche_servo():
    """Volume enlevé pour un servo de lacet (gauche) : il entre par le dessous, bute en haut, 4 vis M2 par-dessus."""
    y = Y_LACET
    x0, x1, h = SX0 - JEU, SX1 + JEU, SL + JEU
    c = 3.0 - 0.1                    # chanfreins avant du boîtier : la poche les épouse (tenue latérale)
    p = prisme([(x0, y - h), (x1 - c, y - h), (x1, y - h + c), (x1, y + h - c), (x1 - c, y + h), (x0, y + h)],
               -5, SZ_HAUT + 0.1)
    p = p.union(boite(-30.4, -10.9, y - 8.8, y + 8.0, 30, 60)).union(boite(-30.4, -10.9, y - 9.7, y + 9.7, 30, SZ_HAUT + 2.15)).union(boite(-29.9, -10.9, y - 9.7, y + 9.7, 36, 60))      # bossage + prises 5264 ; plus étroit au-dessus du servo, près des têtes de vis
    zl, r = SZ_HAUT + 2.3, TETE_M2 / 2
    rond, tetes = cyl(0, y, 30.6, 60, 21.6).union(cq.Workplane(obj=cq.Solid.makeCone(10.4, 10.8, 0.6, V(0, y, 30.01), V(0, 0, 1)))), None
    for s in (-1, 1):                          # entre la tête de vis de devant et le palonnier libre : méplat des 2 côtés, il reste une paroi de 0,85 mm
        m = np.array([-8.3, s * 10.2]); u = m / np.linalg.norm(m); n = np.array([-u[1], u[0]]); o = np.array([0, y])
        plat = lambda a, b: prisme([tuple(o + u * a - n * 3), tuple(o + u * b - n * 3), tuple(o + u * b + n * 3), tuple(o + u * a + n * 3)], 29, 63)
        rond = rond.cut(plat(10.36, 14))
        t = lamage(-8.3, y + s * 10.2, zl, PAS_M2, TETE_M2, 26).rotate((-8.3, y + s * 10.2, 0), (-8.3, y + s * 10.2, 1), 90).cut(plat(5, np.linalg.norm(m) - 1.93).cut(boite(-50, 50, -50, 90, 0, zl))).union(boite(-11.0, -8.3, *sorted((y + s * (10.2 - r), y + s * (10.6, 11.05)[s * y < 0])), zl, 62))      # logement réuni à la place des prises
        t = t.union(lamage(-32.8, y + s * 10.2, zl, PAS_M2, TETE_M2, 26).cut(boite(-32.8 + 1.93, 0, -50, 90, zl, 90)))
        tetes = t if tetes is None else tetes.union(t)
    return p.union(rond).union(boite(-11, x1, y - 7.2, y + 7.2, 30, 60)).union(tetes)


def porte(n, z, e):
    """Distance de la paroi, rentrée de e, à l'axe suivant la direction n, à la hauteur z."""
    return max(n[0] * p.x + n[1] * p.y for a in fil(z, e).Edges() for p in (a.positionAt(t) for t in np.linspace(0, 1, 9)))


def evide(w, z, e0=PEAU, dirs=((1, 0), (0.675, 0.738), (0.675, -0.738))):
    """Creux w taillé dans la paroi depuis la hauteur z : son fond descend à 45 degrés (pièce imprimée retournée)."""
    return w.intersect(demi_espaces([((*n, -1), (porte(n, z, e0) - z + 0.1)) for n in dirs]))


VIS_PLATINE = [(18.0, 46.5), (-12.0, 47.0), (-38.9, 24.0), (35.35, 27.0)]     # les paires 3 et 4 passent sous la cale de batterie
CRAN_CALE = (-17.3, -13.2)      # crans des 2 verrous de la cale dans les parois du logement : x0, x1
RAINURE = (-42.5, -40.2, 18.0, 38.5)      # rainure de la languette de trappe : x0, x1, demi-largeur, fond


def ventre_haut(e=0.0):
    """Moitié basse prolongée tout droit de REHAUSSE."""
    h = REHAUSSE + (2.0 if e else 0.0)
    return ventre(e).union(cq.Workplane(obj=cq.Solid.extrudeLinear(fil(Z_BASSIN, e), [], V(0, 0, h)))) if h else ventre(e)


Y_CLOISON, Z_G = 10.85, 22.0            # cloisons servos / cartes : face intérieure, départ du renfort avant
PIED = {1: 9.3, -1: 4.4}               # largeur libre au pied, à gauche et à droite de la carte
X_USB = (-27.8, 14.8)                  # ouverture du dessous : barrettes RS485, USB-C et le corps de sa fiche
PEAU_AVANT, Y_AVANT = 4.0, 25.5        # face avant du bassin, entre les 2 vis de devant : elle prend les chocs


def bassin():
    """Coque basse : porte les 2 servos de lacet, les cartes entre eux, et reçoit la platine."""
    zb = Z_BASSIN + REHAUSSE
    ext = ventre_haut()
    creux = ventre_haut(PEAU).intersect(boite(-90, 90, -70, 70, Z_BAS + PEAU, 80))
    zp = Z_BAS + PEAU
    c = ext.cut(creux).union(ventre().intersect(boite(-90, 90, -70, 70, zp - 0.1, zp + 1.1)).cut(loft([fil(zp - 0.1, PEAU - 0.02), fil(zp + 0.5, PEAU + 0.1), fil(zp + 1.1, PEAU - 0.02)], True)))      # tour du plancher : jamais au-delà de 45 degrés
    # pièce imprimée retournée : tout ce qui est en bas doit être porté. 2 cloisons entre les servos et les cartes portent le plancher,
    # prolongées à 45 degrés vers l'avant ; leur pied rentre à 45 degrés sous la carte.
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        k = coin_xz(*Y(Y_CLOISON, 12.6), [(-37.2, Z_BAS), (13.7 + 0.9 * (Z_G - Z_BAS), Z_BAS), (13.7, Z_G), (13.7, zb), (-37.2, zb)])
        k = k.union(coin_yz(*X_USB, [(s * 12.6, 3.0), (s * PIED[s], 3.0), (s * PIED[s], 3.8), (s * Y_CLOISON, 3.8 + Y_CLOISON - PIED[s]), (s * 12.6, 3.8 + Y_CLOISON - PIED[s])]))
        k = k.union(coin_xz(*Y(Y_CLOISON, 13.8), [(13.0, Z_BAS), (13.7 + 0.9 * (Z_G - Z_BAS), Z_BAS), (13.7, Z_G), (13.0, Z_G)]))
        k = k.union(prisme([(21, s * 11), (21, s * 13.6), (32, s * 19), (32, s * 6), (23.5, s * 10.9)], Z_BAS, Z_G).intersect(coin_xz(-60, 60, [(13.0, Z_BAS), (21 + 0.86 * (13.8 - Z_BAS), Z_BAS), (21, 13.8), (13.0, 22.7)])))      # s'évase contre l'avant
        k = k.union(coin_yz(-30.2, 26.5, [(s * 11.2, Z_BAS + 1), (s * 11.2, Z_BAS + PEAU + 1.45), (s * (Y_CLOISON - 1.1), Z_BAS + PEAU), (s * (Y_CLOISON - 1.1), Z_BAS + 1)]))      # congé à 45 degrés : le pont du plancher reste sous 20 mm
        c = c.union(k.intersect(ext))
    for s in (-1, 1):                          # à droite de la carte servos, une équerre à 45 degrés raidit le bord de l'ouverture
        if s < 0:
            c = c.union(coin_yz(X_USB[1], X_USB[1] + 3.0, [(-12, Z_BAS), (0, Z_BAS), (-0.8, zp), (-12, zp + 11.2)]).intersect(ext))
    c = c.union(ventre_haut(PEAU - 0.1).intersect(boite(20, 60, -Y_AVANT, Y_AVANT, Z_BAS + 4, 39)).cut(ventre_haut(PEAU_AVANT)))      # face avant épaissie vers l'intérieur
    flanc = ext.intersect(boite(-38.7, 13.7, 12.6, 40.6, 0, Z_BASSIN))      # logement du servo gauche ; le droit est son miroir
    c = c.union(flanc).union(miroir(flanc))
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        for x in (-26, 2):                      # nervures : le flanc est le point faible en chute latérale
            c = c.union(boite(x - 1, x + 1, *Y(40, 66), 14, zb).intersect(ext))
        for i, (x, y) in enumerate(VIS_PLATINE):
            c = c.union(cyl(x, s * y, zb - 12, zb, 10.6 if i == 1 else 9.4).intersect(ext))
            n = [boite(x, 60, *Y(y - 1.6, y + 1.6), zb - 12, zb), boite(x - 1.6, x + 1.6, *Y(40, 66), 14, zb),
                 boite(-60, -38, *Y(y - 5, y + 5), zb - 12, zb), boite(x, 60, *Y(y - 1.6, y + 1.6), zb - 12, zb)][i]
            c = c.union(n.intersect(ext))
    c = c.union(boite(36.6, 60, -40, 40, 38.5 + REHAUSSE, zb).intersect(ext))
    x0, x1, l, zf = RAINURE
    c = c.union(boite(-60, x1 + 1.6, -l - 3, l + 3, 34 + REHAUSSE, zb).intersect(ext))
    # arête basse des flancs abattue : passage de la pièce de roulis à +25 degrés
    c = c.intersect(demi_espaces([((0, s, -0.8), 40.6 - 0.8 * 6.0) for s in (-1, 1)]))
    p = poche_servo()
    c = c.cut(p).cut(miroir(p))
    c = c.cut(boite(-39.0, -30.2, -Y_CLOISON, Y_CLOISON, 0, 6))      # sortie des câbles des 2 jambes
    c = c.cut(coin_yz(*X_USB, [(-PIED[-1], 0), (PIED[1], 0), (PIED[1], 3.8), (Y_CLOISON, 3.8 + Y_CLOISON - PIED[1]), (Y_CLOISON, 12), (-Y_CLOISON, 12), (-Y_CLOISON, 3.8 + Y_CLOISON - PIED[-1]), (-PIED[-1], 3.8)]))                     # prises du bas de la carte servos (USB-C accessible) et aération
    c = c.cut(boite(-30.3, X_USB[0] + 0.1, -Y_CLOISON, Y_CLOISON, 0, 4.5))      # la 2e barrette RS485 descend là (relevé sur photo)
    pose = boite(-30.3, URT_X1 + 1.0, -Y_CLOISON, Y_CLOISON, 4.4, 8).cut(coin_yz(X_USB[1] - 1, X_USB[1] + 3.0, [(-12, 0), (0.2, 0), (0.2, 4.4), (-0.8, 5.4), (-12, 16.6)]))
    for s in (-1, 1):
        pose = pose.cut(coin_yz(-40, 40, [(s * 12, 4.3), (s * (Y_CLOISON - 1.0), 4.3), (s * (Y_CLOISON - 1.0), 4.4), (s * (Y_CLOISON + 0.2), 5.6), (s * (Y_CLOISON + 0.2), 9), (s * 12, 9)]))
    c = c.cut(pose.cut(boite(X_USB[0] + 0.1, X_USB[1] - 0.1, -50, 50, 0, 20)))      # le bord de la carte servos descend dans l'épaisseur du plancher, d'un seul pont
    c = c.cut(boite(IMU_X - 6.6, IMU_X + 7.0, -32.95, -9.0, 40.2 + REHAUSSE, 60)).cut(boite(IMU_X - 6.6, IMU_X + 7.0, -18.0, -14.0, 34, 60))         # dessous de la centrale inertielle
    c = c.cut(coin_yz(URT[2][0] + 1.9, 24, [(7, 11.5), (Y_CLOISON, 11.5), (Y_CLOISON + 0.65, 14.6), (Y_CLOISON + 0.65, 60), (7, 60)]))
    for x, xb in ((URT[0][0], -30.15), (URT[2][0], URT[2][0] + 2.0)):           # bouts des vis de la carte servos : rainures ouvertes vers le haut, dans la cloison gauche
        c = c.cut(coin_yz(x - 2.0, xb, [(7, 6.9), (Y_CLOISON, 6.9), (Y_CLOISON + 0.65, 7.55), (Y_CLOISON + 0.65, 60), (7, 60)]))
    for s in (-1, 1):                          # têtes des 2 vis du Pi
        c = c.cut(evide(boite(PI_X - 0.5, PI_X + 4.0, s * 29 - 2.9, s * 29 + 2.9, PI_Z0 - 3, 60).intersect(ventre_haut(0.95)), PI_Z0 - 0.6))
    c = c.cut(cyl(IMU_X + IMU_l / 2 + 1.5, IMU_Y, 42.0, 60, 2.6))
    # passage des fils à gauche, vers le Pi : entaille en V à 45 degrés (le câble de la jambe gauche y passe aussi)
    c = c.cut(coin_xz(10, 24.4, [(-3.0, 60), (-3.0, zb), (7.4, zb - 12.0), (10.45, zb - 16.4), (10.45, 60)]))
    c = c.cut(coin_yz(10.4, 24.6, [(-8.4, 60), (-8.4, PI_Z0 + 22.5), (9, PI_Z0 + 22.5), (9, 25.7), (24.4, PI_Z0 + 22.5), (24.4, 60)]).cut(boite(-90, 13.7, -20, Y_CLOISON, 0, 60).intersect(boite(-90, 90, 8.9, 20, 0, 60))))
    c = c.cut(evide(boite(PI_X - 8, PI_X + 0.5, -33.4, 33.4, PI_Z0 - 7, PI_Z0 + 8).intersect(demi_espaces([((-1, 0, -1), -36.2)])).intersect(ventre_haut(1.2)), PI_Z0 - 1.6))      # coins bas du Pi et des montants de son support
    for s in (-1, 1):                          # les câbles des servos de lacet rejoignent le centre par l'arrière
        c = c.cut(boite(-18, -10.9, *sorted((s * 14, s * 35.6)), 36.2, 50))
        zl = SZ_HAUT + 2.3
        if s < 0:                              # à gauche, le câble lacet -> roulis passe ici, derrière la carte servos
            c = c.union(boite(-39.0, -37.2, -13, -Y_CLOISON, zl - 1.5, zb))      # appui du pont au-dessus du servo
        if s > 0:
            c = c.cut(coin_xz(6.8, Y_CLOISON, [(-36, 60), (-39.1, 60), (-39.1, 34.5), (-36, 31.4)]))      # gorge du câble lacet -> roulis gauche, fond à 45 degrés
        xr = (-29.8, -23.0)[s < 0]
        c = c.cut(coin_yz(-37.2, xr, [(s * 10, 50), (s * 10, zl), (s * 15.4, zl), (s * 15.4, 50)])).cut(coin_yz(-37.2, -29.8, [(s * 15.3, 50), (s * 15.3, zl), (s * 15.88, zl), (s * 20.4, zl + 7.0), (s * 20.4, 50)]))
        c = c.cut(boite(-37.2, -30.4, *sorted((s * 13.65, s * 15.95)), zl - 0.2, zl + 0.1)).cut(coin_yz(-30.4, xr, [(s * 13.7, 50), (s * 13.7, zl), (s * 16.3, zl - 2.8), (s * 16.3, 50)]))      # autour du trou de vis, le plafond s'imprime en pont ou à 45 degrés
        if s > 0:
            c = c.cut(coin_yz(-39.1, xr, [(10, 50), (10, zl - 2.8), (12.8, zl), (12.8, 50)]))
        c = c.cut(boite(-28, -20.5, *sorted((s * 15.4, s * 41)), 39.6, 50))     # fils de puissance vers le flanc
        c = c.cut(coin_yz(-28.4, -17.6, [(s * 40.6, 50), (s * 40.6, zb - 9.1), (s * 49.7, zb), (s * 49.7, 50)]))      # sous la fente du flanc : les câbles et leur fiche passent la nervure
    for x, y in VIS_PLATINE:
        for s in (-1, 1):
            c = c.cut(cyl(x, s * y, zb - INS_M3_P - 2.4, zb + 1, 3.2)).cut(cyl(x, s * y, zb - INS_M3_P, zb + 1, INS_M3)).cut(cq.Workplane("XY", origin=(x, s * y, zb - INS_M3_P - 0.6)).polygon(12, 3.1).workplane(offset=0.61).polygon(12, INS_M3 + 0.06).loft())
    c = c.cut(cq.Workplane("XZ", origin=(0, l, 0)).polyline([(x0 + 0.1, 40.6 + REHAUSSE), (x0, 40.6 + REHAUSSE), (x0 - 1.4, zb + 0.01), (x0 + 0.1, zb + 0.01)]).close().extrude(2 * l))      # entrée évasée : la trappe bascule
    c = c.cut(coin_xz(-5.6, 0.4, [(-38, 17.0), (-41.0, 17.0), (-41.75, 18.0), (-41.75, 28.4), (-38, 28.4)]))      # coude des 2 fils du bornier, derrière la carte servos
    return c.cut(boite(x0, x1, -l, l, zf + REHAUSSE, zb + 1))


# ------------------------------------------------------------------ 2. support des cartes, pendu à la platine (hauteurs réelles, REHAUSSE comprise)
# Feetech FE-URT-2, 55,8 x 37,6 mm, debout entre les servos : prises des jambes en haut, USB-C en bas, bornier à l'arrière, UART à l'avant
URT_X1, URT_Z0, URT_Y = 20.3, 4.6, 4.5                   # bord avant, bord bas, dos de la carte : 1,3 mm entre ses broches UART et le processeur du Pi
URT = [(URT_X1 - 27.9 + a * 24.25, URT_Z0 + 18.8 + b * 14.35) for a in (-1, 1) for b in (-1, 1)]
# Raspberry Pi Zero 2 W debout en travers, à l'avant : composants et broches vers l'arrière, broches en haut
PI_X, PI_Z0 = 27.6, 18.6                                  # dos de la carte (vers l'avant), bord bas
PI = [(y, PI_Z0 + z) for y in (-29, 29) for z in (3.5, 26.5)]
VIS_CARTES = [(-26.2, 7.9), (20.8, 29.37), (21.9, -29.37)]      # à droite, le tournevis de la vis haute avant de la FE-URT-2 passe derrière le montant ; à gauche, la carte SD
IMU_X, IMU_Y = 1.5, -21.4                                 # centre de la centrale inertielle, à plat dans la platine
IMU_L, IMU_l, IMU_EP = 26.0, 16.0, 1.6                   # GY-BNO085 : largeur (Y), profondeur (X) mesurées ; 3 mm en tout, puces comprises : circuit 1,6 supposé
Z_IMU = 43.6                                              # dessous du circuit - 1,8 (avant REHAUSSE)


def support_cartes():
    """Une seule pièce, imprimée retournée, posée sur le plan qui touche la platine : plaque de la FE-URT-2, traverse et 2 montants du Pi.
    Le Pi est vissé par ses 2 trous du bas, le haut de la carte est calé dans une fente de la platine."""
    zb = Z_BASSIN + REHAUSSE; x0 = URT_X1 - 55.0; xf = PI_X - 1.4; xp = xf - 2.6; ya, yb = URT_Y + 3.0, Y_CLOISON - 0.25; zt = zb - 2.2; za = zb - 11.8

    c = boite(x0, 21.0, ya, yb, URT_Z0 + 1.2, zb)
    c = c.cut(boite(URT[0][0] + 6, URT[2][0] - 6, 0, 20, URT_Z0 + 5, 28).edges("|Y").chamfer(8.6))                                  # air
    c = c.cut(coin_xz(0, 20, [(-26, 60), (-26, zb - 0.2), (-26 + zb - 0.2 - za, za), (14.6 - zt + za, za), (14.6, zt), (30, zt), (30, 60)]))      # câbles et fiches, en arche à 45 degrés
    x, y = VIS_CARTES[0]
    c = c.union(boite(x - 3.6, x + 3.6, URT_Y + 0.1, yb, zb - 11, zb))
    c = c.union(boite(xp - 3.0, xp + 0.4, -27, 27, zt - 6.0, zt))      # traverse, sous les fiches du Pi, devant la carte servos
    for x, z in URT:                                                          # plots à 45 degrés du côté du plateau
        c = c.union(cyl_dir((x, ya + 0.1, z), (0, -1, 0), 6.4, ya + 0.1 - URT_Y))
        c = c.union(coin_yz(x - 2.4, x + 2.4, [(URT_Y, z), (URT_Y, z + 3.2), (ya + 0.1, z + 6.3), (ya + 0.1, z)]).intersect(boite(-90, 90, 0, 20, 0, zt if x > 0 else zb)))
    for x, y in VIS_CARTES[1:]:
        p = [(xf, PI_Z0 + 0.5), (xf, PI_Z0 + 7.5), (24.4, PI_Z0 + 9.3), (24.4, PI_Z0 + 23.2), (xf, PI_Z0 + 23.2)] if y > 0 else [(xf, PI_Z0 + 0.5)]      # à gauche, creux pour la carte SD
        c = c.union(coin_xz(*sorted((np.sign(y) * 25.65, np.sign(y) * 33.1)), p + [(xf, zb), (x - 3.6, zb), (x - 3.6, zb - 9.0), (xf - 6.0, zb - 9.0 - max(0, x - 3.6 - xf + 6.0)), (xf - 6.0, PI_Z0 + 0.5)]))

    for x, z in URT:
        c = c.cut(trou_couche((x, yb + 1, z), (0, -1, 0), TROU_M3, 12, zb, -1, rond=4.6, haut=-0.04))
    for y, z in PI[::2]:
        c = c.cut(trou_couche((PI_X, y, z), (-1, 0, 0), TROU_M2, 12, zb, -1, rond=3.0))
    for x, y in VIS_CARTES[1:]:
        c = c.cut(cyl(x, y, zb - 7.0, zb + 1, INS_M3))
    c = c.cut(coin_yz(22, 27, [(25.0, 18.5), (25.7, 18.5), (26.0, 18.9), (26.0, 26.1), (25.7, 26.5), (25.0, 26.5)]))      # à côté de la prise mini-HDMI du Pi
    return c.cut(cyl(*VIS_CARTES[0], zb - 9.5, zb + 1, TROU_M3_V))


# ------------------------------------------------------------------ 3. platine : plancher et parois du logement de batterie
VIS_COQUE = [(30.5, 46.0), (30.5, -46.0), (-37.5, 47.5), (-37.5, -47.5)]      # approchés, ramenés sur le contour
Z_VIS_COQUE = Z_PLAT + 3.15
POTEAUX_COU = [(16.0, 38.6), (16.0, -38.6), (-19.0, 38.6), (-19.0, -38.6)]
INS_LAT = 4.9                             # inserts latéraux des coques (courts, 4 mm), trous de 5 mm
E_COQUE, J_COQUE = 4.75, 0.22             # la coque sous la tête de vis : 3 mm de logement + 1,75 mm ; jeu devant le bossage de la platine


def normale(p):
    """Point du contour le plus proche de p et normale sortante."""
    from shapely.geometry import Point
    L = CONTOUR.exterior; d = L.project(Point(p)); a, b, q = L.interpolate(d - 1), L.interpolate(d + 1), L.interpolate(d)
    t = np.array([b.x - a.x, b.y - a.y]); n = np.array([t[1], -t[0]]) / np.linalg.norm(t); o = np.array([q.x, q.y])
    return o, (n if n @ (o - np.array([-1, 0])) > 0 else -n)


FOND_CHAISE = 2.0                          # plastique sous les têtes des 4 vis de la chaise
LEVRE_G = -11.4                             # la joue gauche garde son appui autour de la vis
X_PRISE = -15.45                            # à droite, le dégagement commence aux prises du servo (x = -15,0) : pleine matière autour des 2 vis M2
H_TETE, FOND_VIS = 3.0, 1.6                # tête cylindrique M3 (Ø5,5 x 3) ; plastique laissé sous la tête dans la platine : elle dépasse de 1,6 mm, la cale enjambe


def logement(x, y, z, fond):
    """Trou M3 et logement cylindrique pour une tête normale ; la tête s'appuie à la hauteur `fond`, le logement s'ouvre au-dessus de z."""
    return cyl(x, y, fond - 10, z + 1, PAS_M3).union(cyl(x, y, fond, z + 1, TETE_M3))


def platine():
    z0, z1, zh = Z_BASSIN, Z_PLAT, Z_CHAISE
    limite = bloc(PEAU + 0.6, z0, z1 + 0.1).union(haut(PEAU + 0.6, z0 + 1))
    c = bloc(PEAU + 0.6, z0, z1)            # la platine épaule la coque à 0,3 mm près : elle reprend les chocs
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        paroi = boite(-25.5, BAT_X1 + EP_PAROI, *Y(BAT_Y, BAT_Y + EP_PAROI), z0 + 1, zh)
        paroi = paroi.union(boite(BAT_X0, -23, *Y(BAT_Y + 2, BAT_Y + 4.4), z0 + 1, zh))         # déport : place des pattes de la trappe
        paroi = paroi.union(boite(-25.5, -23, *Y(BAT_Y, BAT_Y + 4.4), z0 + 1, zh))
        c = c.union(paroi.intersect(limite))
    c = c.union(boite(BAT_X1, BAT_X1 + 3.4, -BAT_Y - 1, BAT_Y + 1, z0 + 1, z1 + 17).intersect(limite))
    for x, y in POTEAUX_COU:
        dehors = boite(-90, 90, *sorted((np.sign(y) * BAT_Y, 80 * np.sign(y))), 0, 90)
        c = c.union(cyl(x, y, z0 + 1, zh, 9.6).intersect(dehors)).union(cq.Workplane(obj=cq.Solid.makeCone(5.4, 4.0, 5, V(x, y, z1), V(0, 0, 1))).intersect(dehors))
    for s in (-1, 1):                          # pied des poteaux arrière relié au logement de la vis de platine : c'est là que le poteau s'arrache
        a, b = np.array(POTEAUX_COU[2]), np.array(VIS_PLATINE[1]); u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]]) * 4.8
        w = prisme([tuple(q * (1, s)) for q in (a - n, b - n, b + n, a + n)], z1 - 0.5, z1 + (4.6, 6)[s < 0]).union(cyl(b[0], s * b[1], z1 - 0.5, z1 + (4.6, 6)[s < 0], 9.6)).edges(">Z").chamfer(0.6)
        c = c.union(w.intersect(boite(-40, -13.4, -60, 60, 40, 60)).cut(boite(-28, -16.2, -51, -43.9, 40, 60)).cut(boite(-28, -18.4, 44.7, 47.9, 40, 60)).intersect(limite))
    for p in VIS_COQUE:
        o, m = normale(p); q = o - m * (E_COQUE + J_COQUE + 3.5)
        c = c.union(cq.Workplane("XY").box(7, 9.4, 7.3, centered=(True, True, False)).edges("|Z and <X").chamfer(1.6)
                    .rotate((0, 0, 0), (0, 0, 1), float(np.degrees(np.arctan2(m[1], m[0])))).translate((*q, z1)).intersect(limite))
    for s in (-1, 1):
        c = c.union(boite(19.5, 23.5, *sorted((s * 36.5, s * 40.0)), z1 - 0.5, z1 + 7.3))      # comble le vide entre le poteau de devant et le bossage
        for a, b in ((-25.5, -11), (6, 23)):
            c = c.union(coin_yz(a, b, [(s * BAT_Y, zh), (s * (BAT_Y + 4.0), zh), (s * (BAT_Y + 4.0), zh - 12.9), (s * (BAT_Y + 2.4), zh - 14.7), (s * BAT_Y, zh - 14.7)]).intersect(limite))
    c = c.cut(boite(BAT_X0 - 9, BAT_X1, -BAT_Y, BAT_Y, z1, 90)).cut(boite(BAT_X0 - 9, -25.5, -BAT_Y - 2, BAT_Y + 2, z1, 90))      # logement de batterie, déport des pattes
    c = c.cut(boite(-60, BAT_X0, -RAINURE[2] - 1, RAINURE[2] + 1, 0, 90))    # languette de la trappe
    # passages de câbles : prises des servos, axe central, puissance ; air et câbles à travers les parois
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        c = c.cut(boite(-31, -10.3, *Y(14.4, 34.8), 0, z1 + 1).edges("|Z").chamfer(0.8))
        c = c.cut(coin_yz(CRAN_CALE[0], -10.3, [(s * 30, 0), (s * 35.6, 0), (s * 35.6, z1 - 0.2), (s * 35.4, z1), (s * 35.4, z1 + 4.2), (s * 34.5, z1 + 5.1), (s * 30, z1 + 5.1)]))      # les fiches lacet -> roulis montent le long de la paroi
        c = c.cut(boite(-11, 4, *Y(BAT_Y - 1, BAT_Y + 4), z1 + 5, z1 + 20).edges("|Y").chamfer(4))
        c = c.cut(boite(-34.25, -30, *Y(BAT_Y + 1, BAT_Y + PATTE_H + 0.35), z1 + 1.1, z1 + 13.7))           # cran des pattes de la trappe : son bord arrière appuie sur la rampe à 45 degrés et tire la trappe vers l'avant, sans jeu
        for x, y in ((-26.5, 44.8), (-4, 41.6))[s < 0:]:              # ventilation cachée : l'air entre par le dessous du bassin, sort par le cou
            c = c.cut(boite(x, x + 8, *Y(y, y + 3), 0, z1 + 1).edges("|Z").fillet(1.4))
        c = c.cut(boite(5.5, 13.5, *Y(45.4, 49.6), 0, z1 + 1).edges("|Z").fillet(1.6))      # fils vers le flanc
        for p in (VIS_PLATINE[0], VIS_PLATINE[1]):
            c = c.cut(cyl(p[0], s * p[1], 0, z1 + 1, PAS_M3)).cut(cyl(p[0], s * p[1], z1, zh, TETE_M3 + 0.4))
        c = c.cut(logement(VIS_PLATINE[2][0], s * VIS_PLATINE[2][1], z1, z0 + FOND_VIS)).cut(logement(VIS_PLATINE[3][0], s * VIS_PLATINE[3][1], z1 + 18, z0 + FOND_VIS))      # la paire avant échancre la paroi avant : passage de la vis et du tournevis
    for s in (-1, 1):
        c = c.cut(boite(-46, VIS_PLATINE[2][0], *sorted((s * (VIS_PLATINE[2][1] - 2.2), s * (VIS_PLATINE[2][1] + 2.2))), z0 + FOND_VIS, z1 + 1))      # le logement affleure le bord : ouvert franchement
        c = c.cut(prisme([(CRAN_CALE[0] + 0.5 * CONTRE, s * (BAT_Y - 0.5)), (CRAN_CALE[0] - 1.7 * CONTRE, s * (BAT_Y + 1.7)), (CRAN_CALE[1], s * (BAT_Y + 1.7)), (CRAN_CALE[1], s * (BAT_Y - 0.5))], z1, z1 + 4.2))      # cran du verrou de la cale
    c = c.cut(boite(-10.5, -4.6, 15.0, 24.6, 0, z1 + 1).edges("|Z and >X").chamfer(1.5))      # sortie de la fiche du servo de lacet gauche
    # puits central : fils de batterie vers le bornier, fiches de la carte servos, câble du cou
    c = c.cut(boite(-30.4, -1.2, -7.3, URT_Y - 1.2, 0, z1 + 1).edges("|Z").chamfer(1.0)).cut(boite(-21.8, -1.2, -7.3, URT_Y + 0.6, 0, z1 + 1).edges("|Z").chamfer(1.8)).cut(boite(-37, -20, -11, 1.8, 0, z1 + 1).edges("|Z").chamfer(2)).cut(boite(-6.6, -1.2, 0, 8.0, 0, z1 + 1))
    # le haut du Pi et ses fiches affleurent dans le plancher
    c = c.cut(boite(5.4, 24.6, -7.9, 24.0, 0, z1 + 1)).cut(boite(17, 30.2, -26.2, 26.2, 0, z1 + 1)).cut(boite(PI_X - 1.7, PI_X + 0.3, -33.0, 33.0, 0, z1 + 1))      # fente : cale le haut du Pi
    c = c.cut(boite(-26.9, -16.3, -50.3, -44.1, 0, z1 + 1).edges("|Z").fillet(1.0))      # câble du cou et fils du régulateur : montent dans le flanc droit, hors du chemin de la batterie
    c = c.cut(coin_yz(-32.5, -25.9, [(-45, zh - 4.6), (-39.1, zh - 4.6), (-36.0, zh - 1.5), (-36.0, zh + 1), (-45, zh + 1)])).cut(boite(-32.5, -25.9, -45, -36.5, zh - 3.0, zh + 1))      # coin arrière droit de la paroi abattu : le câble du cou passe par-dessus
    # centrale inertielle : posée par le dessus, composants vers le bas, tenue par 2 têtes de vis M2 sous le niveau du fond
    a, b = IMU_l / 2 + 0.2, IMU_L / 2 + 0.2
    c = c.cut(boite(IMU_X - a, IMU_X + a, IMU_Y - b, IMU_Y + b, Z_IMU + 1.8, z1 + 1)).cut(boite(IMU_X - a + 1.4, IMU_X + a - 1.4, IMU_Y - b + 1.4, IMU_Y + b - 1.4, 0, z1 + 1)).cut(boite(5.4, IMU_X + a, -9.0, -7.0, Z_IMU + 1.8, z1 + 1))
    for x in (IMU_X - a - 1.3, IMU_X + a + 1.3):
        c = c.cut(cyl(x, IMU_Y, 30, z1 + 1, TROU_M2)).cut(cyl(x, IMU_Y, Z_IMU + 1.8 + IMU_EP - 0.1, z1 + 1, 4.4))
    for x, y in VIS_CARTES:
        c = c.cut(logement(x, y, z1, z0 + FOND_VIS))
        if x > 0:
            c = c.cut(boite(x - 2.2, x + 2.2, *sorted((y, np.sign(y) * 25)), z0 + FOND_VIS, z1 + 1))      # logement ouvert vers l'ouverture du Pi : pas de paroi mince
    for x, y in POTEAUX_COU:
        c = c.cut(cyl(x, y, zh - INS_M3_P, zh + 1, INS_M3)).cut(cyl(x, y, zh - 10, zh + 1, 3.2))
    for p in VIS_COQUE:
        o, m = normale(p); q = (*(o - m * (E_COQUE + 0.1)), Z_VIS_COQUE)
        c = c.cut(trou_couche(q, (-m[0], -m[1], 0), INS_M3, INS_LAT + 0.1, z0, rond=1.0))
    return c


# ------------------------------------------------------------------ 4. chaise du cou (servo de tangage couché, axe Y) : c'est aussi le plafond du logement
def servo_cou_loc():
    """Place un solide du repère du servo de lacet gauche sur le servo de cou : axe Z du servo -> Y, X -> X."""
    return cq.Location(V(COU_X, 0, COU_Z + REHAUSSE)) * cq.Location(V(0, 0, 0), V(1, 0, 0), 90) * cq.Location(V(0, -Y_LACET, -18.7))


def chaise():
    z0, z1, zs = Z_CHAISE, Z_CHAISE + 3.0, COU_Z - 12.6      # dessous, dessus de la plaque, assise du servo
    x_ar, x_av = COU_X + SX0 - JEU_CHAISE, COU_X + SX1 + JEU_CHAISE
    g = [(33.5, 14), (28, 22), (21.2, 41.0), (9.5, 41.0), (2, 22), (-9, 22), (-12.5, 41.6), (-25, 41.6), (-34, 28)]
    c = prisme(g + [(x, -y) for x, y in g[::-1]], z0, z1).edges("|Z").chamfer(1.2)
    for s in (-1, 1):
        c = c.union(prisme(g + [(x, -y) for x, y in g[::-1]], z0, zs).intersect(boite(-90, 90, *sorted((s * 17, s * 60)), 0, 200)))
    c = c.union(boite(x_ar - 3.2, x_av + 3, -19.4, 19.4, z0, zs).intersect(boite(-90, 0, -60, 60, 0, 200)).union(boite(-1, x_av + 3, -16.4, 16.4, z0, zs)))
    # joues arrière + dossier : en U autour du boîtier
    u = boite(x_ar - 3.2, x_ar + 14, -19.4, 19.4, z0, COU_Z + 13.4)
    u = u.edges("|Y and >Z").chamfer(2)
    u = u.cut(boite(x_ar, 60, -16.15, 16.15, zs, 160))
    u = u.cut(boite(x_ar, 60, 0, 17.25, COU_Z - 7.6, COU_Z + 7.15))
    u = u.cut(boite(X_PRISE, 60, -18.0, 0, COU_Z - 9.6, COU_Z + 9.6))
    for y0, y1, z, xa in ((16.1, 17.25, COU_Z + 7.15, x_ar), (-18.0, -16.1, COU_Z + 9.6, X_PRISE)):      # dessus des dégagements en pente : pas de support
        i, e = (y0, y1) if y0 > 0 else (y1, y0); u = u.cut(coin_yz(xa, 60, [(i, z - 0.1), (e, z - 0.1), (e, z), (i, z + abs(e - i))]))
    c = c.union(u)
    # butée avant et ses nervures
    c = c.union(boite(x_av, x_av + 3, -13, 13, z0, zs + 6).edges("|X and >Z").chamfer(3))
    for y in (-12, 0, 12):
        c = c.union(cq.Workplane("XZ", origin=(0, y + 1.2, 0)).polyline([(x_av, z1 - 0.5), (x_av, zs + 3), (x_av + 1.8, zs + 3), (32.5, z1), (32.5, z1 - 0.5)]).close().extrude(2.4))
    for y in (-14, -9, 0, 9, 14):              # goussets du dossier : c'est le point faible quand la tête prend un choc
        c = c.union(cq.Workplane("XZ", origin=(0, y + 1.2, 0)).polyline([(x_ar - 3, z1 - 0.5), (x_ar - 3, zs + 11), (-26.8, z1 + 6), (-28.6, z1 + 3.4), (-33.6, z1), (-33.6, z1 - 0.5)]).close().extrude(2.4))
    for s in (-1, 1):                          # nervures vers les poteaux arrière
        c = c.union(cq.Workplane("YZ", origin=(-24.0, 0, 0)).polyline([(s * 18, z1 - 0.5), (s * 18, z1 + 7), (s * 23.5, z1 + 3.8), (s * 25.7, z1 + 1.3), (s * 35, z1), (s * 35, z1 - 0.5)]).close().extrude(6))
    for s in (-1, 1):                          # plaque pleine entre les oreilles
        c = c.union(boite(-25, 21.2, *sorted((s * 20, s * 41)), z0, zs).intersect(haut(PEAU + 2.0, 40)))
    for x, y in POTEAUX_COU:
        c = c.cut(cyl(x, y, zs, zs + 9, 7)).union(cyl(x, y, z0, z0 + FOND_CHAISE + H_TETE, 9.0)).cut(logement(x, y, zs + 8, z0 + FOND_CHAISE))      # tube : la tête s'y enfonce entièrement
    # la languette de la coque arrière doit pouvoir reculer au-dessus des oreilles
    gab = haut(PEAU + 1.95, 40).intersect(boite(-4, -3, -70, 70, 60, 120)).faces("<X").val()
    gab = cq.Workplane(obj=cq.Solid.extrudeLinear(gab, V(-40, 0, 0))).translate((1.05, 0, 0)).union(boite(-60, -3, -19.5, 19.5, 60, 120)).union(boite(-3.01, 60, -70, 70, 60, 120))
    c = c.intersect(gab)
    for y0, y1 in ((17.5, 23.5), (-21.2, -18.1)):                    # goussets au pied des joues, hors du servo et du cou ; plus mince à droite : les câbles du cou passent à côté
        c = c.union(cq.Workplane("XZ", origin=(0, y1, 0)).polyline([(-11, zs - 1), (-11, 96), (-6.9, 96), (5.1, 81.7), (12.5, zs), (12.5, zs - 1)]).close().extrude(y1 - y0))
    c = c.union(coin_yz(-12.4, 4.7, [(-29, zs - 0.5), (-27.2, zs + 1.8), (-17.5, zs + 1.8), (-17.5, zs - 0.5)]))      # semelle du gousset droit, sous la fiche et les câbles
    for x0, x1, s in ((x_ar - 3.2, -8.0, 1), (x_ar - 3.2, -12.0, -1)):      # bourrelets autour des trous M2 du haut
        c = c.union(coin_yz(x0, x1, [(s * 18.0, 91.5), (s * 21.2, 94.9), (s * 21.2, COU_Z + 11.9), (s * 19.7, COU_Z + 13.4), (s * 18.0, COU_Z + 13.4)]).edges("|Z").chamfer(1.2)
                    .intersect(coin_xz(-40, 40, [(-24, 91), (-5.9, 91), (-16.9, 104), (-24, 104)])))      # le cou passe devant à tangage -40
    for s in (-1, 1):                          # le cou tourne à 0,8 mm au moins de la chaise
        c = c.cut(cyl_dir((COU_X, s * 19.0, COU_Z), (0, s, 0), 2 * 13.15, 14))
        c = c.cut(coin_xz(*sorted((s * 19.2, s * 19.7)), [(-5.8, 91), (10, 91), (10, 106), (-18.6, 106)]))      # et son étrier devant les joues, tête en arrière
    # vis M2 du boîtier (2 côté palonnier, 2 côté opposé), mêmes trous que les jambes
    for dz in (-10.2, 10.2):
        c = c.cut(trou_couche((COU_X - 29.0, 0, COU_Z + dz), (0, 1, 0), PAS_M2, 30, z0, rond=17.0)).cut(trou_couche((COU_X - 29.0, 18.2, COU_Z + dz), (0, 1, 0), TETE_M2, 10, z0))
        c = c.cut(trou_couche((COU_X - 32.8, 0, COU_Z + dz), (0, -1, 0), PAS_M2, 30, z0, rond=17.0)).cut(trou_couche((COU_X - 32.8, -18.2, COU_Z + dz), (0, -1, 0), TETE_M2, 10, z0))
    c = c.cut(boite(COU_X - 17.2, COU_X, -30, -17.9, COU_Z - 10.6, COU_Z + 11))      # fiche du servo de cou
    c = c.cut(boite(-40, -30.6, -33.0, -24.6, z0 - 1, zs + 9).edges("|Z and >X").fillet(2))      # montée du câble du cou, coin arrière droit
    c = c.cut(prisme([(-24.6, -60), (-24.6, -39.6), (-33, -27.0), (-45, -27.0), (-45, -60)], z0 - 1, zs + 9))      # le câble du cou tourne autour du coin arrière droit
    # le servo entre par le haut, incliné : haut du dossier, bord de la butée, fond et dégagement gauche reculés de 0,3 mm sur son trajet
    c = c.cut(coin_xz(-16.15, 16.15, [(x_ar + 1, 95.6), (x_ar, 95.6), (x_ar - 0.3, 96.1), (x_ar - 0.3, 110), (x_ar + 1, 110)])).cut(coin_xz(-14, 14, [(x_av - 1, zs + 5.4), (x_av, zs + 5.4), (x_av + 0.6, zs + 6), (x_av + 0.6, zs + 7), (x_av - 1, zs + 7)]))
    c = c.cut(boite(-16.5, -8.6, -16.15, 16.15, zs - 0.25, zs + 1)).cut(boite(x_ar, 0, 15.9, 17.25, COU_Z - 7.9, COU_Z))
    c = c.cut(coin_yz(x_ar, -16.1, [(16.0, 97), (17.25, 97), (17.25, 98.2), (16.0, 99.45)]))
    c = c.cut(coin_yz(-16.2, -11.3, [(16.0, 97), (17.25, 97), (17.25, 97.7), (16.7, 98.25), (16.7, 99.5), (16.0, 100.2)]))
    c = c.cut(boite(LEVRE_G, 20, 15.9, 17.4, COU_Z + 7.0, 120)).cut(boite(X_PRISE, 20, -18.0, -15.9, COU_Z + 9.5, 120))      # haut des joues dégagé : le servo entre sans forcer
    return c.cut(boite(-12, 20, -9, 9, 60, zs + 0.5).edges("|Z").chamfer(4))      # passage de câbles / air


# ------------------------------------------------------------------ 4-5. coques
X_JOINT = 0.0


def ouverture_cou(e=0.0):
    return boite(-28.9 - e, 31.5 + e, -26 - e, 26 + e, 70, 110).edges("|Z").fillet(6 + e)


def coques():
    ext, creux = haut(), haut(PEAU, Z_BASSIN - 1)
    for p in VIS_COQUE:                        # vis M3 à tête cylindrique, noyée dans un tube à l'intérieur de la coque
        o, m = normale(p); w = (-m[0], -m[1], 0); a = float(np.degrees(np.arctan2(w[1], w[0]))); zv = Z_VIS_COQUE
        creux = creux.cut(coin_xz(-4.6, 4.6, [(0, Z_PLAT + 0.2), (E_COQUE, Z_PLAT + 0.2), (E_COQUE, zv + 3.4), (0, zv + 3.4 + E_COQUE)]).rotate((0, 0, 0), (0, 0, 1), a).translate((*o, 0)))      # dessus à 45 degrés : pas de support
        ext = ext.cut(trou_couche((*(o + m * 4), zv), w, TETE_M3, 4 + H_TETE, Z_TOIT, -1, tol=0.15, pas=0.178)).cut(trou_couche((*o, zv), w, PAS_M3, 12, Z_TOIT, -1, rond=3.7, pas=0.18)).cut(trou_couche((*(o - m * H_TETE), zv), w, PAS_M3 + 0.3, 0.12, Z_TOIT, -1, pas=0.18))      # pentes adoucies : le trou débouche de biais dans l'arrondi
    # montants de part et d'autre de la trappe : 4,2 mm au lieu de 2,4, à l'intérieur, au-dessus des vis
    for s in (-1, 1):
        creux = creux.cut(haut(PEAU - 0.2, 40).cut(haut(PEAU + 1.8, 40)).intersect(coin_yz(-60, -27, [(s * 37.1, 55.2), (s * 60, 55.2), (s * 60, 90), (s * 37.1, 90)])).intersect(coin_xz(-60, 60, [(-60, 55.2), (-29, 55.2), (-27, 57.2), (-27, 90), (-60, 90)]))
                          .cut(boite(-60, -20, -39.4, 39.4, 40, 73.6)))      # place des parois du logement
    # bande sous le toit et ses pans inclinés : 3,6 mm au lieu de 2,4, à l'intérieur ; la languette du joint garde sa place
    bande = haut(PEAU - 0.2, 40).cut(haut(PEAU + 1.2, 40)).intersect(boite(-60, 60, -60, 60, 70.5, Z_TOIT - PEAU + 0.1))
    creux = creux.cut(bande.intersect(boite(5.6, 24, -60, 60, 60, 90)).cut(boite(-60, 60, -43.6, 43.6, 60, 78.7))).cut(bande.intersect(boite(-27, -5.5, -60, 60, 60, 90)).cut(boite(-60, 60, -39.4, 39.4, 60, 90)))
    j = 0.08
    # bourrelet intérieur autour du cou : raidit le bord du toit
    ourlet = ouverture_cou(3.0).cut(boite(-90, 90, -70, 70, 0, 79.4)).cut(boite(-32, -15.3, -34, -15, 0, 120))      # sans bourrelet à droite derrière : le câble du cou y passe
    ourlet_av = ouverture_cou(5.0).cut(boite(-90, 90, -70, 70, 0, 78.0))
    creux = creux.cut(ourlet_av.intersect(boite(X_JOINT + 5.3, 90, -70, 70, 0, 120))).cut(ourlet.intersect(boite(-90, X_JOINT - j, 15.8, 70, 0, 120))).cut(ourlet.intersect(boite(-90, X_JOINT - j, -70, -15.8, 0, 120)))
    av = ext.intersect(boite(X_JOINT + j, 90, -70, 70, 0, 120)).cut(creux)
    # le dos porte une languette continue qui s'emboîte sous l'avant : aligne et solidarise les deux coques
    ar = ext.intersect(boite(-90, X_JOINT - j, -70, 70, 0, 120)).cut(creux)
    ar = ar.union(haut(PEAU - 0.4).cut(haut(PEAU + 1.6, 40)).intersect(boite(-5, X_JOINT - j, -70, 70, Z_PLAT + 1.2, 100)))
    ar = ar.union(haut(PEAU + 0.2).cut(haut(PEAU + 1.6, 40)).intersect(coin_xz(-70, 70, [(-5, Z_PLAT + 1.2), (5, Z_PLAT + 1.2), (5, Z_TOIT - PEAU - 16.0), (2.4, Z_TOIT - PEAU - 10.4), (-0.2, Z_TOIT - PEAU), (-0.2, 100), (-5, 100)])))      # s'efface à 45 degrés sous le toit
    ar = ar.cut(ouverture_trappe())
    an = haut(PEAU - 0.3).cut(haut(PEAU + 4.5, 40))
    ent = haut(PEAU - 0.3)
    pou = an.intersect(boite(-60, -36.5, -60, 60, Z_TRAPPE, Z_TRAPPE + 3.5)).union(haut(PEAU + 0.3).cut(haut(PEAU + 4.5, 40)).intersect(boite(-60, -36.5, -32.5, 32.5, 73.4, Z_TRAPPE + 1)))
    for y in (-22, -13, -4.5, 4.5, 13, 22):
        pou = pou.union(haut(PEAU + 0.3).intersect(boite(-60, -34.4, y - 1.2, y + 1.2, 73.5, Z_TRAPPE))).union(ent.intersect(boite(-60, -34.4, y - 1.2, y + 1.2, Z_TRAPPE, 90)))
        if abs(y) != 13:
            pou = pou.union(ent.intersect(boite(-35, -28.9, y - 1.2, y + 1.2, 77.8 if abs(y) == 22 else 76.6, 90)))
    ar = ar.union(pou).union(haut(PEAU - 0.2).intersect(boite(-40.5, -37.4, -34, 34, 76.1, 83)))      # poutre sous le toit, derrière
    av = av.union(haut(PEAU - 0.2).intersect(boite(34.0, 36.6, -34, 34, 73.8, 83)))      # et devant
    for x, y in POTEAUX_COU:                   # appuis du toit sur les 4 tubes de la chaise : les chocs descendent droit dans les poteaux
        q = cyl(x, y, Z_CHAISE + FOND_CHAISE + H_TETE + 0.45, Z_TOIT - 1, 9.0).intersect(ent)
        if x > 0: av = av.union(q)
        else: ar = ar.union(q)
    for x in (8, 20, -8, -14):
        for s in (-1, 1):
            q = an.intersect(boite(x - 1, x + 1, *sorted((s * 26, s * 66)), 78.3, 90)).cut(boite(-60, 60, *sorted((s * 33.6, s * 43.6)), 70, Z_CHAISE + FOND_CHAISE + H_TETE + 0.45))      # au-dessus des têtes de vis de la chaise
            if x > 0: av = av.union(q)
            else: ar = ar.union(q)
    r = []
    for c, sens in ((av, 1), (ar, -1)):
        c = c.cut(ouverture_cou()).cut(boite(COU_X - 25, COU_X - 6, -29.5, -20, 70, 100).edges("|Z").fillet(3))      # câbles du cou, à droite
        r.append(c)
    return r


# ------------------------------------------------------------------ 7. trappe batterie
Z_TRAPPE, Y_TRAPPE = 76.0, BAT_Y + 2.5            # haut et demi-largeur de l'ouverture dans la coque arrière


def ouverture_trappe(j=0.0):
    b = boite(-90, -37.5 - j, -Y_TRAPPE + j, Y_TRAPPE - j, 30, Z_TRAPPE - j)
    if j:                                      # trappe : coins du haut en pan coupé, 0,3 mm en retrait de l'arrondi ; elle s'imprime retournée sans support
        y, z = Y_TRAPPE - j, Z_TRAPPE - j - 0.1; return b.intersect(coin_yz(-95, 0, [(-y, 20), (-y, z - 2.7), (-y + 2.25, z), (y - 2.25, z), (y, z - 2.7), (y, 20)]))
    return b.edges("|X and >Z").fillet(3.0)      # coins ronds : le montant de la coque casse moins


def trappe():
    """Tout le dos, sans outil : languette en bas, 2 pattes à cran sur les côtés ; tirer par la poignée, pousser jusqu'au clic."""
    x0, x1, l, zf = RAINURE
    c = haut().cut(haut(PEAU, 40)).intersect(ouverture_trappe(0.2)).intersect(boite(-90, 0, -60, 60, Z_BASSIN + 0.2, 90)).cut(cq.Workplane("XZ", origin=(0, 60, 0)).polyline([(-60, 40), (-42.6, 40), (-42.6, Z_BASSIN + 0.2), (-60, Z_BASSIN + 0.2 + 17.4 * 0.35)]).close().extrude(120))
    # languette du bas, bout aminci pour entrer en biais
    lg = cq.Workplane("XZ", origin=(0, l - 0.25, 0)).polyline([(-44.4, Z_BASSIN + 0.4), (x0 + 0.15, Z_BASSIN + 0.4), (x0 + 0.15, zf + 0.5), (x0 + 1.05, zf + 0.5), (x1 - 0.25, Z_BASSIN - 0.4), (x1 - 0.25, Z_PLAT - 0.5), (-44.4, Z_PLAT + 4.3)]).close().extrude(2 * l - 0.5)
    c = c.union(lg)
    for y in (-13, 0, 13):                     # 3 nervures à écraser : rattrapent le jeu de la languette dans la rainure
        c = c.union(prisme([(x1 - 0.6, y - 1.0), (x1 - 0.02, y - 0.3), (x1 - 0.02, y + 0.3), (x1 - 0.6, y + 1.0)], Z_BASSIN - 1.6, Z_PLAT - 0.5).intersect(coin_xz(-20, 20, [(-50, 40), (x1, 40), (x1, Z_PLAT - 1.4), (x1 - 0.3, Z_PLAT - 0.5), (-50, Z_PLAT - 0.5)])))
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        zb = Z_PLAT + 0.4
        p = cq.Workplane("XZ").polyline([(-44.6, zb), (-26, zb), (-26, zb + 12.9), (-41.2, Z_TRAPPE - 0.5), (-44.6, Z_TRAPPE - 0.5)]).close().extrude(1.2)      # patte flexible, dessus à 45 degrés
        p = p.translate((0, BAT_Y + 1.9 if s > 0 else -BAT_Y - 0.7, 0)).intersect(haut(0.6, 40)).intersect(ouverture_trappe(0.2).union(boite(-38.2, 0, -50, 50, 30, 90)))
        xr = -34.6 - PATTE_X; b = prisme([(xr, s * (BAT_Y + 1.3)), (xr, s * (BAT_Y + 1.8)), (xr + PATTE_H - 1.8, s * (BAT_Y + PATTE_H)), (-33.2, s * (BAT_Y + PATTE_H)), (-30.8, s * (BAT_Y + 1.8)), (-30.8, s * (BAT_Y + 1.3))], zb + 1, zb + 13)
        b = b.intersect(coin_yz(-40, -30, [(s * (BAT_Y + 1), zb), (s * (BAT_Y + 1.8), zb), (s * (BAT_Y + PATTE_H + 0.1), zb + 2 * PATTE_H - 3.4), (s * (BAT_Y + PATTE_H + 0.1), zb + 16.4 - 2 * PATTE_H), (s * (BAT_Y + 1.8), zb + 13), (s * (BAT_Y + 1), zb + 13)]))      # bouts en pente : pas de support, pas de coin vif
        c = c.union(p).union(b).union(prisme([(-43.0, s * (BAT_Y + 0.8)), (-41.4, s * (BAT_Y + 0.8)), (-42.4, s * (BAT_Y - 0.2)), (-43.0, s * (BAT_Y - 0.2))], zb, 72).intersect(haut(0.8, 40)))      # pied de la patte adouci
    # poignée : creux de 28 x 10 mm avec une visière ; le bout des doigts passe derrière la lèvre. Pentes à 45 degrés : sans support, retournée
    xe, xl, xf, xd = -46.8, -44.6, -41.6, -39.5                               # dehors de la visière, dos de la lèvre, fond du creux, dos du fond
    zl, zc, zr = 66.2, 69.0, 56.0                                             # bas de la lèvre, haut du creux, bas du creux
    c = c.union(coin_xz(-15.8, 15.8, [(-43.6, zr - 0.6), (xd, zr + 3.9), (xd, 70.4), (-41.9, 72.8), (-43.6, 72.8)]).intersect(haut(0.8, 40)))
    c = c.union(coin_xz(-16.5, 16.5, [(-42.6, 72.9), (xe, 72.9 + xe + 42.6), (xe, zl), (-42.6, zl)]).intersect(boite(-60, -30, -16.5, 16.5, zl, 80).edges("|X and <Z").fillet(2.4))
                .intersect(prisme([(-42, 16.5), (-44.4, 16.5), (xe, 14.1), (xe, -14.1), (-44.4, -16.5), (-42, -16.5)], 0, 90)))
    c = c.cut(coin_xz(-14, 14, [(-60, zr + 4.3 - (60 + xf) / 0.72), (xf, zr + 4.3), (xf, zc), (xl, zc), (xl, zl), (-60, zl)]).intersect(boite(-61, -30, -14, 14, zr - 3.4, 80).edges("|X").fillet(3)))
    return c


# ------------------------------------------------------------------ 8. cales : une par batterie, elles seules changent
BATTERIES = {"2x850": dict(boites=[(BAT_X1 - 60.0, BAT_X1 - 2.0, -33.7, -3.7, 22), (BAT_X1 - 60.0, BAT_X1 - 2.0, 4.1, 34.1, 22)]),
             "titan": dict(boites=[(BAT_X1 - 72.0, BAT_X1 - 2.0, -BAT_Y + 0.4, -BAT_Y + 55.4, 19)])}


Z_FICHES = Z_PLAT + 6.6                   # au-dessus des fiches de la carte servos et de leurs fils
Y_CANAL = (-3.4, 3.8)      # canal des fiches de la carte servos


def cale(nom):
    """Bac glissé par l'arrière avec la batterie : la remonte contre le plafond, l'arrête derrière et sur les côtés, et se verrouille
    dans les parois du logement par 2 languettes. Pincer les 2 pattes arrière et tirer pour sortir l'ensemble."""
    B = BATTERIES[nom]["boites"]; zp = Z_CHAISE - 0.6 - B[0][4]; zc = Z_PLAT + 0.2; deux = len(B) > 1
    xa = min(b[0] for b in B); x1 = 7.4                                          # x1 : s'arrête avant le Pi, elle l'accrocherait en glissant
    ep = 4.2 if deux else 2.4; x0 = xa - ep; ym = lambda a, b, s: sorted((s * a, s * b))
    c = None
    def plus(w):
        nonlocal c; c = w if c is None else c.union(w)
    for a, b in ((-17.8, -16.0), (-5.2, -3.4), (11.0, 12.8), (18.6, 20.4)):      # longerons
        plus(boite(x0, x1, a, b, zc, zp))
    for s in (-1, 1):
        plus(boite(-27.4 if deux else -26.4, x1, *ym(27.6, 29.4, s), zc, zp))
    for u, v in ((-26.4, -24.0), (-12.6, -10.2), (0.6, 3.0), (5.0, x1)):          # traverses
        plus(boite(u, v, -29.4, 29.4, zc, zp))
    if not deux:                                                                 # relie les 2 moitiés derrière les fiches ; les fils de batterie passent dessous
        plus(boite(-35.2, -32.4, -17.8, 20.4, zc, zp).cut(coin_yz(-40, -30, [(-11.5, 0), (-11.5, Z_PLAT + 2.0), (-10.5, Z_PLAT + 3.0), (-3.0, Z_PLAT + 3.0), (-2.0, Z_PLAT + 2.0), (-2.0, 0)])))
    if not deux:                                                      # arrêt arrière
        plus(boite(xa - 2.4, xa - 0.3, -17.8, 20.4, zc, zp + 7))
    else:
        plus(boite(x0, xa - 0.3, -29.4, 29.4, zc, zp + 7))
        for y in (-29.4, 27.6):                # goussets derrière l'arrêt, hors du passage des câbles
            plus(coin_xz(y, y + 1.8, [(x0 + 0.1, zc), (-33.4, zc), (-33.4, zc + 1.6), (x0 + 0.1, zp + 6.6)]))
    passe = [(-27.6, -17.8), (20.4, 27.6)]                                       # têtes de vis de la platine et de la centrale inertielle : barres en pont
    for a, b in passe:
        c = c.cut(boite(-60, 60, a, b, 0, Z_PLAT + 1.9))
    c = c.cut(boite(-29.2, 60, 4.9, 11.0, 0, Z_PLAT + 1.9)).cut(boite(-29.2, 60, *Y_CANAL, 0, Z_FICHES)).cut(boite(-29.2, 60, 3.0, 5.0, 0, Z_FICHES)).cut(boite(-29.2, 60, 4.9, 11.0, 0, Z_FICHES))
    if not deux:                                                                 # passage des câbles qui montent ou traversent derrière la platine
        c = c.cut(boite(-32.4, -27.8, -30, 30, 0, Z_PLAT + 4.4)).cut(boite(-60, -27.8, -5.3, -3.0, 0, Z_PLAT + 3.0))
    if deux:
        c = c.union(coin_yz(x0, xa - 0.3, [(11.2, Z_PLAT + 1.9), (11.0, Z_PLAT + 1.9), (6.3, Z_FICHES), (6.3, Z_FICHES + 0.1), (11.2, Z_FICHES + 0.1)]))
    if deux:                                                                     # cloison entre les 2 batteries : elles ne peuvent pas glisser sur les fiches ; dessous à 45 degrés
        h = Z_CHAISE - 1.2; c = c.union(coin_xz(Y_CANAL[0] + 0.1, Y_CANAL[1] - 0.1, [(x0, Z_FICHES), (xa - 0.3, Z_FICHES), (xa - 0.3 + h - Z_FICHES, h), (x0, h)]))
    ya, yb = min(b[2] for b in B) - 0.4, max(b[3] for b in B) + 0.4
    if BAT_Y - yb > 3:                                                           # butées latérales en équerre
        for u, v in ((-26.4, -24.0), (-12.6, -10.2), (0.6, 3.0)):
            c = c.union(coin_yz(u, v, [(yb, zp - 1), (yb, zp + 11), (yb + 1.6, zp + 11), (29.4, zp + 2), (29.4, zp - 1)]))
    for s in (-1, 1):                                                            # verrous
        c = c.union(boite(5.0, x1, *ym(29.0, 34.2, s), zc, zp)).union(boite(-39.4, x1, *ym(34.2 - EP_VERROU, 34.2, s), zc, Z_PLAT + 3.4))
        c = c.union(prisme([(CRAN_CALE[0] + 0.3 + 0.6 * CONTRE, s * 34.0), (CRAN_CALE[0] + 0.3 - 1.4 * CONTRE, s * 36.0), (CRAN_CALE[0] + 1.1, s * 36.0), (CRAN_CALE[1] - 0.3, s * 34.0)], zc, Z_PLAT + 3.4))
        c = c.union(boite(-39.4, -36.8, *ym(29.0, 34.2, s), zc, Z_PLAT + 3.4)).union(boite(-39.4, -36.8, *ym(28.6, 31.4, s), zc, Z_PLAT + 11))      # patte à pincer
    if not deux:
        c = c.cut(boite(-60, -35.2, -11, 2, 0, 200))                             # fils de la batterie
    return c


# ------------------------------------------------------------------ assemblage / export
COUL = {"bassin": (0.94, 0.63, 0.19), "platine": (0.13, 0.14, 0.16), "chaise_cou": (0.13, 0.14, 0.16),
        "coque_avant": (0.94, 0.63, 0.19), "coque_arriere": (0.94, 0.63, 0.19), "trappe_batterie": (0.94, 0.63, 0.19),
        "support_cartes": (0.13, 0.14, 0.16)}
CALES = {"cale_2x850": "2x850", "cale_titan": "titan"}      # une seule à la fois dans le robot
# rotation (axe, angle) qui pose la pièce sur le plateau
IMPRESSION = {"bassin": ((1, 0, 0), 180), "coque_avant": ((1, 0, 0), 180), "coque_arriere": ((1, 0, 0), 180), "trappe_batterie": ((1, 0, 0), 180),
              "support_cartes": ((1, 0, 0), 180), "chaise_cou": ((0, 0, 1), 0)}


def pieces(noms=None):
    """Toutes les pièces, ou seulement celles de `noms`."""
    f = {"bassin": bassin, "platine": platine, "chaise_cou": chaise, "trappe_batterie": trappe,
         "support_cartes": support_cartes}
    noms = noms or list(COUL) + list(CALES)
    r = {n: f[n]() for n in noms if n in f}
    r.update({n: cale(CALES[n]) for n in noms if n in CALES})
    if {"coque_avant", "coque_arriere"} & set(noms):
        r.update(zip(("coque_avant", "coque_arriere"), coques()))
    return {n: w if n == "bassin" or n.startswith("support") else w.translate((0, 0, REHAUSSE)) for n, w in r.items()}


def exporter(p, dossier):
    os.makedirs(f"{dossier}/step", exist_ok=True); os.makedirs(f"{dossier}/stl", exist_ok=True)
    ens = cq.Assembly(name="corps_bbot")
    for n, w in p.items():
        s = w.val() if len(w.vals()) == 1 else cq.Compound.makeCompound(w.vals())
        cq.exporters.export(cq.Workplane(obj=s), f"{dossier}/step/{n}.step")
        if n in COUL:
            ens.add(s, name=n, color=cq.Color(*COUL[n]))
        q = s
        if n in IMPRESSION:
            ax, a = IMPRESSION[n]; q = q.rotate(V(0, 0, 0), V(*ax), a)
        b = q.BoundingBox()
        q = q.translate(V(-b.center.x, -b.center.y, -b.zmin))
        q.exportStl(f"{dossier}/stl/{n}.stl", 0.02, 0.1, relative=False)      # écart absolu : l'écart relatif, par défaut, facettait jusqu'à 0,49 mm
    ens.export(f"{dossier}/step/corps_complet.step")


if __name__ == "__main__":
    ici = os.path.dirname(os.path.abspath(__file__))
    p = pieces()
    for n, w in p.items():
        s = cq.Compound.makeCompound(w.vals()); b = s.BoundingBox()
        print(f"{n:16} solides={len(s.Solids())} valide={s.isValid()} {b.xlen:6.1f} x {b.ylen:6.1f} x {b.zlen:5.1f} mm  V={s.Volume()/1000:5.1f} cm3")
    if "--sans-export" not in sys.argv:
        exporter(p, ici)
