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
JEU = 0.25                 # jeu autour des servos (comme les jambes)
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
INS_M3, INS_M3_P = 4.0, 6.5           # insert laiton M3 à chaud
PAS_M3, TETE_M3 = 3.4, 6.2
TROU_M25 = 2.1                        # Pi : vis M2,5 autotaraudée dans le plot
PAS_M2, TETE_M2 = 2.3, 4.2

V = cq.Vector


# ------------------------------------------------------------------ outils
def boite(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, z0, z1, d):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(d / 2).extrude(z1 - z0)


def cyl_dir(p, n, d, l):
    return cq.Workplane(obj=cq.Solid.makeCylinder(d / 2, l, V(*p), V(*n)))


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
    return w.union(boite(x - r, x + r, y - d / 2, y + d / 2, *u(-0.2, 0.1)).intersect(cyl(x, y, *u(-0.3, 0.2), D))).union(boite(x - d / 2, x + d / 2, y - d / 2, y + d / 2, *u(-0.4, 0.1)))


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

_a = np.radians(25); _xt = -(Z_TOIT - Z_CH) - F_TOIT * np.tan(np.radians(22.5))      # l'arrondi du toit part à 25 degrés : il s'imprime retourné, sans support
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
    p = p.union(boite(-30.4, -10.9, y - 9.7, y + 9.7, 30, 60))      # bossage + prises 5264
    p = p.union(cyl(0, y, 30, 60, 21.6)).union(boite(-11, x1, y - 7.5, y + 7.5, 30, 60))
    for xv in (-32.8, -8.3):
        for s in (-1, 1):
            p = p.union(lamage(xv, y + s * 10.2, SZ_HAUT + 2.3, PAS_M2, TETE_M2, 26))
    return p


VIS_PLATINE = [(18.0, 46.5), (-12.0, 47.0), (-38.9, 24.0), (35.2, 27.0)]     # la paire arrière est fraisée : elle passe sous la batterie
RAINURE = (-42.5, -40.2, 18.0, 38.5)      # rainure de la languette de trappe : x0, x1, demi-largeur, fond


def ventre_haut(e=0.0):
    """Moitié basse prolongée tout droit de REHAUSSE."""
    h = REHAUSSE + (2.0 if e else 0.0)
    return ventre(e).union(cq.Workplane(obj=cq.Solid.extrudeLinear(fil(Z_BASSIN, e), [], V(0, 0, h)))) if h else ventre(e)


Y_CLOISON, Z_G = 10.85, 22.0            # cloisons servos / cartes : face intérieure, départ du renfort avant
PIED = {1: 8.6, -1: 4.4}               # largeur libre au pied, à gauche et à droite de la carte


def bassin():
    """Coque basse : porte les 2 servos de lacet, les cartes entre eux, et reçoit la platine."""
    zb = Z_BASSIN + REHAUSSE
    ext = ventre_haut()
    creux = ventre_haut(PEAU).intersect(boite(-90, 90, -70, 70, Z_BAS + PEAU, 80))
    c = ext.cut(creux)
    # pièce imprimée retournée : tout ce qui est en bas doit être porté. 2 cloisons entre les servos et les cartes portent le plancher,
    # prolongées à 45 degrés vers l'avant ; leur pied rentre à 45 degrés sous la carte.
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        k = coin_xz(*Y(Y_CLOISON, 12.6), [(-37.2, Z_BAS), (Z_G + 13.7 - Z_BAS, Z_BAS), (13.7, Z_G), (13.7, zb), (-37.2, zb)])
        k = k.union(coin_yz(-26.2, 13.2, [(s * 12.6, 3.0), (s * PIED[s], 3.0), (s * PIED[s], 3.8), (s * Y_CLOISON, 3.8 + Y_CLOISON - PIED[s]), (s * 12.6, 3.8 + Y_CLOISON - PIED[s])]))
        k = k.union(coin_xz(*Y(Y_CLOISON, 13.8), [(13.0, Z_BAS), (Z_G + 13.7 - Z_BAS, Z_BAS), (13.7, Z_G), (13.0, Z_G)]))
        k = k.union(prisme([(21, s * 11), (21, s * 13.6), (32, s * 19), (32, s * 6)], Z_BAS, Z_G).intersect(coin_xz(-60, 60, [(13.0, Z_BAS), (Z_G + 13.7 - Z_BAS, Z_BAS), (13.7, Z_G)])))      # s'évase contre l'avant
        c = c.union(k.intersect(ext))
    flanc = ext.intersect(boite(-38.7, 13.7, 12.6, 40.6, 0, Z_BASSIN))      # logement du servo gauche ; le droit est son miroir
    c = c.union(flanc).union(miroir(flanc))
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        for x in (-26, 2):                      # nervures : le flanc est le point faible en chute latérale
            c = c.union(boite(x - 1, x + 1, *Y(40, 66), 14, zb).intersect(ext))
        for i, (x, y) in enumerate(VIS_PLATINE):
            c = c.union(cyl(x, s * y, zb - 12, zb, 9.4).intersect(ext))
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
    c = c.cut(coin_yz(-26.2, 13.2, [(-PIED[-1], 0), (PIED[1], 0), (PIED[1], 3.8), (Y_CLOISON, 3.8 + Y_CLOISON - PIED[1]), (Y_CLOISON, 12), (-Y_CLOISON, 12), (-Y_CLOISON, 3.8 + Y_CLOISON - PIED[-1]), (-PIED[-1], 3.8)]))                     # prises du bas de la carte servos (USB-C accessible) et aération
    c = c.cut(boite(-30.3, 22.6, -Y_CLOISON, Y_CLOISON, 4.2, 10).intersect(boite(-30.3, -26.1, -20, 20, 0, 20).union(boite(13.1, 22.6, -20, 20, 0, 20))))      # la carte repose dans l'épaisseur ; barrettes de 1,2 mm en pont
    c = c.cut(boite(IMU_X - 7.0, IMU_X + 7.0, -34.0, -9.0, 40.2 + REHAUSSE, 60))         # dessous de la centrale inertielle
    c = c.cut(cyl(IMU_X + IMU_l / 2 + 1.5, IMU_Y, 42.0, 60, 2.6))
    # passage des fils à gauche, vers le Pi : entaille en V à 45 degrés (le câble de la jambe gauche y passe aussi)
    c = c.cut(coin_xz(10, 24.4, [(-6.0, 60), (-6.0, zb), (3.85, zb - 9.85), (13.7, zb), (13.7, 60)]))
    c = c.cut(coin_yz(3.8, 24.6, [(-8.4, 60), (-8.4, PI_Z0 + 22.5), (9, PI_Z0 + 22.5), (9, 25.7), (24.4, PI_Z0 + 22.5), (24.4, 60)]).cut(boite(-90, 13.7, -20, Y_CLOISON, 0, 60).intersect(boite(-90, 90, 8.9, 20, 0, 60))))
    c = c.cut(boite(PI_X - 2, PI_X + 0.5, -33, 33, PI_Z0 - 0.5, PI_Z0 + 8).intersect(ventre_haut(1.4)))      # coins bas du Pi
    for s in (-1, 1):                          # les câbles des servos de lacet rejoignent le centre par l'arrière
        c = c.cut(boite(-18, -10.9, *sorted((s * 14, s * 35.6)), 36.2, 50))
        c = c.cut(boite(-37.2, (-30.0, -23.0)[s < 0], *sorted((s * 10, s * 15.4)), SZ_HAUT + 2.3, 50)).cut(boite(-37.2, -30.0, *sorted((s * 15, s * 18.5)), SZ_HAUT + 2.3, 50))
        c = c.cut(boite(-28, -20.5, *sorted((s * 15, s * 41)), 39.6, 50))     # fils de puissance vers le flanc
    for x, y in VIS_PLATINE:
        for s in (-1, 1):
            c = c.cut(cyl(x, s * y, zb - INS_M3_P - 2, zb + 1, 3.2)).cut(cyl(x, s * y, zb - INS_M3_P, zb + 1, INS_M3))
    c = c.cut(cq.Workplane("XZ", origin=(0, l, 0)).polyline([(x0 + 0.1, 40.6 + REHAUSSE), (x0, 40.6 + REHAUSSE), (x0 - 1.4, zb + 0.01), (x0 + 0.1, zb + 0.01)]).close().extrude(2 * l))      # entrée évasée : la trappe bascule
    return c.cut(boite(x0, x1, -l, l, zf + REHAUSSE, zb + 1))


# ------------------------------------------------------------------ 2. support des cartes, pendu à la platine (hauteurs réelles, REHAUSSE comprise)
# Feetech FE-URT-2, 55,8 x 37,6 mm, debout entre les servos : prises des jambes en haut, USB-C en bas, bornier à l'arrière, UART à l'avant
URT_X1, URT_Z0, URT_Y = 21.8, 4.6, 5.0                   # bord avant, bord bas, dos de la carte
URT = [(URT_X1 - 27.9 + a * 24.25, URT_Z0 + 18.8 + b * 14.35) for a in (-1, 1) for b in (-1, 1)]
# Raspberry Pi Zero 2 W debout en travers, à l'avant : composants et broches vers l'arrière, broches en haut
PI_X, PI_Z0 = 27.6, 18.6                                  # dos de la carte (vers l'avant), bord bas
PI = [(y, PI_Z0 + z) for y in (-29, 29) for z in (3.5, 26.5)]
VIS_CARTES = [(-26.2, 7.9), (17.5, 29.0), (17.5, -29.0)]
IMU_X, IMU_Y = 1.5, -21.4                                 # centre de la centrale inertielle, à plat dans la platine
IMU_L, IMU_l, IMU_EP = 26.0, 16.0, 1.6                    # GY-BNO085 : largeur (Y), profondeur (X), épaisseur du circuit (cotes à mesurer)
Z_IMU = 43.6                                              # dessous du circuit - 1,8 (avant REHAUSSE)


def support_cartes():
    """Une seule pièce, imprimée retournée, posée sur le plan qui touche la platine : plaque de la FE-URT-2, traverse et 2 montants du Pi.
    Le Pi est vissé par ses 2 trous du bas, le haut de la carte est calé dans une fente de la platine."""
    zb = Z_BASSIN + REHAUSSE; x0 = URT_X1 - 55.8; xf = PI_X - 1.4; xp = xf - 2.6; ya, yb = URT_Y + 2.8, Y_CLOISON - 0.25; zt = zb - 2.2
    c = boite(x0, 22.0, ya, yb, URT_Z0 + 1.2, zb)
    for x, z in URT:                                                          # plots à 45 degrés du côté du plateau
        c = c.union(cyl_dir((x, ya + 0.1, z), (0, -1, 0), 6.4, ya + 0.1 - URT_Y))
        c = c.union(coin_yz(x - 2.4, x + 2.4, [(URT_Y, z), (URT_Y, z + 2.1), (ya + 0.1, z + 5.0), (ya + 0.1, z)]))
    c = c.cut(boite(URT[0][0] + 5, URT[2][0] - 5, 0, 20, URT_Z0 + 5, 28).edges("|Y").chamfer(8.6))                                  # air
    c = c.cut(coin_xz(0, 20, [(-26, 60), (-26, zb - 0.2), (-26 + zb - 33.2, 33), (14.6 - zt + 33, 33), (14.6, zt), (30, zt), (30, 60)]))      # câbles et fiches, en arche à 45 degrés
    x, y = VIS_CARTES[0]
    c = c.union(boite(x - 3.6, x + 3.6, URT_Y + 0.1, yb, zb - 11, zb))
    c = c.union(boite(xp - 3.2, xp, -27, 27, zt - 6.0, zt)).union(boite(xp - 1, xp + 0.5, -3, 8, zt - 6.0, zt)).cut(boite(0, URT_X1 + 0.3, 3.0, URT_Y + 0.3, zt - 7, 60))      # traverse, sous les fiches du Pi, creusée au coin de la carte servos
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        c = c.union(coin_xz(*Y(26.4, 33.0), [(xf, PI_Z0 + 0.5), (xf, PI_Z0 + 6.4), (xp, PI_Z0 + 9.0), (xp, PI_Z0 + 23.2), (xf, PI_Z0 + 23.2), (xf, zb),
                                             (VIS_CARTES[1][0] - 3.3, zb), (VIS_CARTES[1][0] - 3.3, zb - 8.5), (xf - 6.0, zb - 8.5), (xf - 6.0, PI_Z0 + 0.5)]))
    for x, z in URT:
        c = c.cut(cyl_dir((x, yb + 1, z), (0, -1, 0), 2.5, 12))
    for y, z in PI[::2]:
        c = c.cut(cyl_dir((PI_X, y, z), (-1, 0, 0), TROU_M25, 12))
    for x, y in VIS_CARTES[1:]:
        c = c.cut(cyl(x, y, zb - INS_M3_P, zb + 1, INS_M3))
    return c.cut(cyl(*VIS_CARTES[0], zb - 9.5, zb + 1, 2.6))


# ------------------------------------------------------------------ 3. platine : plancher et parois du logement de batterie
VIS_COQUE = [(30.5, 46.0), (30.5, -46.0), (-37.5, 47.5), (-37.5, -47.5)]      # approchés, ramenés sur le contour
Z_VIS_COQUE = Z_PLAT + 3.0
POTEAUX_COU = [(16.0, 38.6), (16.0, -38.6), (-19.0, 38.6), (-19.0, -38.6)]
INS_LAT = 5.2                             # inserts latéraux des coques


def normale(p):
    """Point du contour le plus proche de p et normale sortante."""
    from shapely.geometry import Point
    L = CONTOUR.exterior; d = L.project(Point(p)); a, b, q = L.interpolate(d - 1), L.interpolate(d + 1), L.interpolate(d)
    t = np.array([b.x - a.x, b.y - a.y]); n = np.array([t[1], -t[0]]) / np.linalg.norm(t); o = np.array([q.x, q.y])
    return o, (n if n @ (o - np.array([-1, 0])) > 0 else -n)


def fraisure(x, y, z):
    """Trou M3 à tête fraisée affleurant z."""
    return cyl(x, y, z - 10, z + 1, PAS_M3).union(cq.Workplane(obj=cq.Solid.makeCone(1.7, 3.3, 1.7, V(x, y, z - 1.75), V(0, 0, 1)))).union(cyl(x, y, z - 0.06, z + 1, 6.6))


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
    c = c.union(boite(BAT_X1, BAT_X1 + 1.6, -BAT_Y - 1, BAT_Y + 1, z0 + 1, z1 + 17).intersect(limite))
    for x, y in POTEAUX_COU:
        c = c.union(cyl(x, y, z0 + 1, zh, 9.6).intersect(boite(-90, 90, *sorted((np.sign(y) * BAT_Y, 80 * np.sign(y))), 0, 90))).union(cq.Workplane(obj=cq.Solid.makeCone(5.2, 3.9, 4, V(x, y, z1), V(0, 0, 1))).intersect(boite(-90, 90, *sorted((np.sign(y) * BAT_Y, 80 * np.sign(y))), 0, 90)))
    for p in VIS_COQUE:
        o, m = normale(p); q = o - m * (PEAU + 0.5 + 4.0)
        c = c.union(cq.Workplane("XY").box(8, 9.4, 7.3, centered=(True, True, False)).edges("|Z and <X").chamfer(2.5)
                    .rotate((0, 0, 0), (0, 0, 1), float(np.degrees(np.arctan2(m[1], m[0])))).translate((*q, z1)).intersect(limite))
    for s in (-1, 1):
        for a, b in ((-25.5, -11), (6, 23)):
            c = c.union(boite(a, b, *sorted((s * BAT_Y, s * (BAT_Y + 4.0))), zh - 13, zh).intersect(limite))
    c = c.cut(boite(BAT_X0 - 9, BAT_X1, -BAT_Y, BAT_Y, z1, 90)).cut(boite(BAT_X0 - 9, -25.5, -BAT_Y - 2, BAT_Y + 2, z1, 90))      # logement de batterie, déport des pattes
    c = c.cut(boite(-60, BAT_X0, -RAINURE[2] - 1, RAINURE[2] + 1, 0, 90))    # languette de la trappe
    # passages de câbles : prises des servos, axe central, puissance ; air et câbles à travers les parois
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        c = c.cut(boite(-31, -10.3, *Y(14.4, 35.6), 0, z1 + 1).edges("|Z").chamfer(0.8)).cut(boite(-31, -10.3, *Y(15, 34.9), 0, z0 + 1.7))
        c = c.cut(boite(-11, 4, *Y(BAT_Y - 1, BAT_Y + 4), z1 + 5, z1 + 20).edges("|Y").chamfer(4))
        c = c.cut(boite(-34.25, -30, *Y(BAT_Y + 1, BAT_Y + 6), z1 + 1.1, z1 + 13.7))           # cran des pattes de la trappe : son bord arrière appuie sur la rampe à 45 degrés et tire la trappe vers l'avant, sans jeu
        for x in (-28, -4)[s < 0:]:              # ventilation cachée : l'air entre par le dessous du bassin, sort par le cou
            c = c.cut(boite(x, x + 8, *Y(41.6, 44.6), 0, z1 + 1).edges("|Z").fillet(1.4))
        c = c.cut(boite(5.5, 13.5, *Y(45.4, 49.6), 0, z1 + 1).edges("|Z").fillet(1.6))      # fils vers le flanc
        for p in (VIS_PLATINE[0], VIS_PLATINE[1]):
            c = c.cut(cyl(p[0], s * p[1], 0, z1 + 1, PAS_M3)).cut(cyl(p[0], s * p[1], z1, zh, TETE_M3 + 0.4))
        c = c.cut(fraisure(VIS_PLATINE[2][0], s * VIS_PLATINE[2][1], z1)).cut(fraisure(VIS_PLATINE[3][0], s * VIS_PLATINE[3][1], z1))
    # puits central : fils de batterie vers le bornier, fiches de la carte servos, câble du cou
    c = c.cut(boite(-28.8, -1.2, -7.6, URT_Y - 1.2, 0, z1 + 1).edges("|Z").chamfer(1.2)).cut(boite(-21.8, -1.2, -7.6, URT_Y + 0.6, 0, z1 + 1).edges("|Z").chamfer(1.8)).cut(boite(-37, -20, -11, 1.8, 0, z1 + 1).edges("|Z").chamfer(2)).cut(boite(-6.6, -1.2, 0, 8.0, 0, z1 + 1))
    # le haut du Pi et ses fiches affleurent dans le plancher
    c = c.cut(boite(5.4, 24.6, -7.9, 24.0, 0, z1 + 1)).cut(boite(17, 30.2, -26.2, 26.2, 0, z1 + 1)).cut(boite(PI_X - 1.7, PI_X + 0.3, -33.0, 33.0, 0, z1 + 1))      # fente : cale le haut du Pi
    c = c.cut(boite(-28.0, -17.8, -48.4, -43.4, 0, z1 + 1).edges("|Z").fillet(2.2))      # câble du cou et fils du régulateur : montent dans le flanc droit, hors du chemin de la batterie
    c = c.cut(coin_yz(-32.5, -24.2, [(-45, zh - 4.6), (-39.1, zh - 4.6), (-36.0, zh - 1.5), (-36.0, zh + 1), (-45, zh + 1)]))      # coin arrière droit de la paroi abattu : le câble du cou passe par-dessus
    # centrale inertielle : posée par le dessus, composants vers le bas, tenue par 2 têtes de vis M2 sous le niveau du fond
    a, b = IMU_l / 2 + 0.2, IMU_L / 2 + 0.2
    c = c.cut(boite(IMU_X - a, IMU_X + a, IMU_Y - b, IMU_Y + b, Z_IMU + 1.8, z1 + 1)).cut(boite(IMU_X - a + 1.4, IMU_X + a - 1.4, IMU_Y - b + 1.4, IMU_Y + b - 1.4, 0, z1 + 1))
    for x in (IMU_X - a - 1.3, IMU_X + a + 1.3):
        c = c.cut(cyl(x, IMU_Y, 30, z1 + 1, 1.7)).cut(cyl(x, IMU_Y, Z_IMU + 1.8 + IMU_EP - 0.1, z1 + 1, 4.4))
    c = c.cut(boite(BAT_X1 - 1, BAT_X1 + 4, -11, 11, z1 + 5, z1 + 13).edges("|X").chamfer(3.9))
    for x, y in VIS_CARTES:
        c = c.cut(fraisure(x, y, z1))
    for x, y in POTEAUX_COU:
        c = c.cut(cyl(x, y, zh - INS_M3_P, zh + 1, INS_M3)).cut(cyl(x, y, zh - 10, zh + 1, 3.2))
    for p in VIS_COQUE:
        o, m = normale(p); q = (*(o - m * PEAU), Z_VIS_COQUE)
        c = c.cut(cyl_dir(q, (-m[0], -m[1], 0), INS_M3, INS_LAT + 0.4))
    return c


# ------------------------------------------------------------------ 4. chaise du cou (servo de tangage couché, axe Y) : c'est aussi le plafond du logement
def servo_cou_loc():
    """Place un solide du repère du servo de lacet gauche sur le servo de cou : axe Z du servo -> Y, X -> X."""
    return cq.Location(V(COU_X, 0, COU_Z + REHAUSSE)) * cq.Location(V(0, 0, 0), V(1, 0, 0), 90) * cq.Location(V(0, -Y_LACET, -18.7))


def chaise():
    z0, z1, zs = Z_CHAISE, Z_CHAISE + 3.0, COU_Z - 12.6      # dessous, dessus de la plaque, assise du servo
    x_ar, x_av = COU_X + SX0 - JEU, COU_X + SX1 + JEU
    g = [(33.5, 14), (28, 22), (21.2, 41.0), (9.5, 41.0), (2, 22), (-9, 22), (-12.5, 41.6), (-25, 41.6), (-34, 28)]
    c = prisme(g + [(x, -y) for x, y in g[::-1]], z0, z1).edges("|Z").chamfer(1.2)
    for s in (-1, 1):
        c = c.union(prisme(g + [(x, -y) for x, y in g[::-1]], z0, zs).intersect(boite(-90, 90, *sorted((s * 17, s * 60)), 0, 200)))
    c = c.union(boite(x_ar - 3.2, x_av + 3, -19.4, 19.4, z0, zs).intersect(boite(-90, 0, -60, 60, 0, 200)).union(boite(-1, x_av + 3, -16.4, 16.4, z0, zs)))
    # joues arrière + dossier : en U autour du boîtier
    u = boite(x_ar - 3.2, x_ar + 14, -19.4, 19.4, z0, COU_Z + 13.4)
    u = u.edges("|Y and >Z").chamfer(2)
    u = u.cut(boite(x_ar, 60, -16.05, 16.05, zs, 160))
    u = u.cut(boite(x_ar, 60, 0, 17.4, COU_Z - 7.6, COU_Z + 7.6))
    u = u.cut(boite(x_ar, 60, -18.0, 0, COU_Z - 9.6, COU_Z + 9.6))
    for y0, y1, z, xa in ((16.0, 17.4, COU_Z + 7.6, x_ar), (-18.0, -16.0, COU_Z + 9.6, COU_X - 30.6)):      # dessus des dégagements en pente : pas de support
        i, e = (y0, y1) if y0 > 0 else (y1, y0); u = u.cut(coin_yz(xa, 60, [(i, z - 0.1), (e, z - 0.1), (e, z), (i, z + abs(e - i))]))
    c = c.union(u)
    # butée avant et ses nervures
    c = c.union(boite(x_av, x_av + 3, -13, 13, z0, zs + 6).edges("|X and >Z").chamfer(3))
    for y in (-12, 0, 12):
        c = c.union(cq.Workplane("XZ", origin=(0, y + 1.2, 0)).polyline([(x_av, z1 - 0.5), (x_av + 2.5, zs + 3), (33.3, z1), (33.3, z1 - 0.5)]).close().extrude(2.4))
    for y in (-14, -9, 0, 9, 14):              # goussets du dossier : c'est le point faible quand la tête prend un choc
        c = c.union(cq.Workplane("XZ", origin=(0, y + 1.2, 0)).polyline([(x_ar - 3, z1 - 0.5), (x_ar - 3, zs + 11), (-26.8, z1 + 6), (-28.6, z1 + 3.4), (-33.6, z1), (-33.6, z1 - 0.5)]).close().extrude(2.4))
    for s in (-1, 1):                          # nervures vers les poteaux arrière
        c = c.union(cq.Workplane("YZ", origin=(-24.0, 0, 0)).polyline([(s * 18, z1 - 0.5), (s * 18, z1 + 7), (s * 23.5, z1 + 3.8), (s * 25.7, z1 + 1.3), (s * 35, z1), (s * 35, z1 - 0.5)]).close().extrude(6))
    for s in (-1, 1):                          # plaque pleine entre les oreilles
        c = c.union(boite(-25, 21.2, *sorted((s * 20, s * 41)), z0, zs).intersect(haut(PEAU + 2.0, 40)))
    for y in (17.5, -22.0):                    # goussets au pied des joues, hors du servo
        c = c.union(cq.Workplane("XZ", origin=(0, y + (4.5 if y > 0 else 3.9), 0)).polyline([(-11, zs - 1), (-11, 92), (-6.5, 92), (1.0, zs), (1.0, zs - 1)]).close().extrude(4.5 if y > 0 else 3.9))
    for x, y in POTEAUX_COU:
        c = c.cut(fraisure(x, y, zs)).cut(cyl(x, y, zs, zs + 9, 7))
    # la languette de la coque arrière doit pouvoir reculer au-dessus des oreilles
    gab = haut(PEAU + 1.95, 40).intersect(boite(-4, -3, -70, 70, 60, 120)).faces("<X").val()
    gab = cq.Workplane(obj=cq.Solid.extrudeLinear(gab, V(-40, 0, 0))).union(boite(-60, -3, -19.5, 19.5, 60, 120)).union(boite(-3.01, 60, -70, 70, 60, 120))
    c = c.intersect(gab)
    # vis M2 du boîtier (2 côté palonnier, 2 côté opposé), mêmes trous que les jambes
    for dz in (-10.2, 10.2):
        c = c.cut(cyl_dir((COU_X - 29.0, 0, COU_Z + dz), (0, 1, 0), PAS_M2, 30)).cut(cyl_dir((COU_X - 29.0, 18.2, COU_Z + dz), (0, 1, 0), TETE_M2, 10))
        c = c.cut(cyl_dir((COU_X - 32.8, 0, COU_Z + dz), (0, -1, 0), PAS_M2, 30)).cut(cyl_dir((COU_X - 32.8, -18.2, COU_Z + dz), (0, -1, 0), TETE_M2, 10))
    c = c.cut(boite(COU_X - 17.2, COU_X - 8, -30, -17.9, COU_Z - 10.6, COU_Z))      # fiche du servo de cou
    c = c.cut(boite(-40, -30.6, -33.0, -24.6, z0 - 1, zs + 9).edges("|Z and >X").fillet(2))      # montée du câble du cou, coin arrière droit
    c = c.cut(prisme([(-24.6, -60), (-24.6, -39.6), (-33, -27.0), (-45, -27.0), (-45, -60)], z0 - 1, zs + 9))      # le câble du cou tourne autour du coin arrière droit
    return c.cut(boite(-12, 20, -9, 9, 60, zs + 0.1).edges("|Z").chamfer(4))      # passage de câbles / air


# ------------------------------------------------------------------ 4-5. coques
X_JOINT = 0.0


def ouverture_cou(e=0.0):
    return boite(-28.9 - e, 31.5 + e, -26 - e, 26 + e, 70, 110).edges("|Z").fillet(6 + e)


def coques():
    ext, creux = haut(), haut(PEAU, Z_BASSIN - 1)
    for p in VIS_COQUE:                        # vis M3 à tête fraisée, à fleur de la coque
        o, m = normale(p); w = (-m[0], -m[1], 0)
        creux = creux.cut(cyl_dir((*o, Z_VIS_COQUE), w, 8.6, 12).cut(haut(PEAU + 0.45, 40)))      # appui à 0,15 mm de la platine
        q = (*o, Z_VIS_COQUE)
        t = cq.Workplane("XZ").polyline([(0, -4), (3.3, -4), (3.3, 0), (1.7, 1.6), (1.7, 10), (0, 10)]).close().revolve(360, (0, 0), (0, 1)).val()
        ext = ext.cut(cq.Workplane(obj=t.moved(cq.Plane(origin=q, xDir=(0, 0, 1), normal=w).location)))
    # montants de part et d'autre de la trappe : 4,2 mm au lieu de 2,4, à l'intérieur, au-dessus des vis
    for s in (-1, 1):
        creux = creux.cut(haut(PEAU - 0.2, 40).cut(haut(PEAU + 1.8, 40)).intersect(coin_yz(-60, -27, [(s * 37.1, 55.2), (s * 60, 55.2), (s * 60, 90), (s * 37.1, 90)])).intersect(coin_xz(-60, 60, [(-60, 55.2), (-29, 55.2), (-27, 57.2), (-27, 90), (-60, 90)]))
                          .cut(boite(-60, -20, -39.4, 39.4, 40, 73.6)))      # place des parois du logement
    j = 0.08
    # bourrelet intérieur autour du cou : raidit le bord du toit
    ourlet = ouverture_cou(3.0).cut(boite(-90, 90, -70, 70, 0, 79.4)).cut(boite(-32, -15.3, -34, -15, 0, 120))      # sans bourrelet à droite derrière : le câble du cou y passe
    ourlet_av = ouverture_cou(5.0).cut(boite(-90, 90, -70, 70, 0, 77.6))
    creux = creux.cut(ourlet_av.intersect(boite(X_JOINT + 5.3, 90, -70, 70, 0, 120))).cut(ourlet.intersect(boite(-90, X_JOINT - j, 15.8, 70, 0, 120))).cut(ourlet.intersect(boite(-90, X_JOINT - j, -70, -15.8, 0, 120)))
    av = ext.intersect(boite(X_JOINT + j, 90, -70, 70, 0, 120)).cut(creux)
    # le dos porte une languette continue qui s'emboîte sous l'avant : aligne et solidarise les deux coques
    ar = ext.intersect(boite(-90, X_JOINT - j, -70, 70, 0, 120)).cut(creux)
    ar = ar.union(haut(PEAU - 0.4).cut(haut(PEAU + 1.6, 40)).intersect(boite(-5, X_JOINT - j, -70, 70, Z_PLAT + 1.2, 100)))
    ar = ar.union(haut(PEAU + 0.2).cut(haut(PEAU + 1.6, 40)).intersect(coin_xz(-70, 70, [(-5, Z_PLAT + 1.2), (5, Z_PLAT + 1.2), (5, Z_TOIT - PEAU - 5.2), (-0.2, Z_TOIT - PEAU), (-0.2, 100), (-5, 100)])))      # s'efface à 45 degrés sous le toit
    ar = ar.cut(ouverture_trappe())
    an = haut(PEAU - 0.3).cut(haut(PEAU + 4.5, 40))
    ent = haut(PEAU - 0.3)
    pou = an.intersect(boite(-60, -36.5, -60, 60, Z_TRAPPE, Z_TRAPPE + 3.5)).union(haut(PEAU + 0.3).cut(haut(PEAU + 4.5, 40)).intersect(boite(-60, -36.5, -32.5, 32.5, 73.4, Z_TRAPPE + 1)))
    for y in (-22, -13, -4.5, 4.5, 13, 22):
        pou = pou.union(haut(PEAU + 0.3).intersect(boite(-60, -34.4, y - 1.2, y + 1.2, 73.5, Z_TRAPPE))).union(ent.intersect(boite(-60, -34.4, y - 1.2, y + 1.2, Z_TRAPPE, 90)))
        if abs(y) != 13:
            pou = pou.union(ent.intersect(boite(-35, -28.9, y - 1.2, y + 1.2, 77.8 if abs(y) == 22 else 76.6, 90)))
    ar = ar.union(pou)
    for x in (8, 20, -8, -14):
        for s in (-1, 1):
            q = an.intersect(boite(x - 1, x + 1, *sorted((s * 26, s * 66)), 77.8, 90))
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
    return boite(-90, -37.5, -Y_TRAPPE + j, Y_TRAPPE - j, 30, Z_TRAPPE - j).edges("|X and >Z").fillet(3.0)      # coins ronds : le montant de la coque casse moins


def trappe():
    """Tout le dos, sans outil : languette en bas, 2 pattes à cran sur les côtés ; tirer par la poignée, pousser jusqu'au clic."""
    x0, x1, l, zf = RAINURE
    c = haut().cut(haut(PEAU, 40)).intersect(ouverture_trappe(0.2)).intersect(boite(-90, 0, -60, 60, Z_BASSIN + 0.2, 90)).cut(cq.Workplane("XZ", origin=(0, 60, 0)).polyline([(-60, 40), (-42.6, 40), (-42.6, Z_BASSIN + 0.2), (-60, Z_BASSIN + 0.2 + 17.4 * 0.35)]).close().extrude(120))
    # languette du bas, bout aminci pour entrer en biais
    lg = cq.Workplane("XZ", origin=(0, l - 0.25, 0)).polyline([(-44.4, Z_BASSIN + 0.4), (x0 + 0.15, Z_BASSIN + 0.4), (x0 + 0.15, zf + 0.5), (x0 + 0.9, zf + 0.5), (x1 - 0.25, Z_BASSIN - 0.4), (x1 - 0.25, Z_PLAT - 0.5), (-44.4, Z_PLAT + 3.8)]).close().extrude(2 * l - 0.5)
    c = c.union(lg)
    for y in (-13, 0, 13):                     # 3 nervures à écraser : rattrapent le jeu de la languette dans la rainure
        c = c.union(prisme([(x1 - 0.6, y - 1.0), (x1 - 0.02, y - 0.3), (x1 - 0.02, y + 0.3), (x1 - 0.6, y + 1.0)], Z_BASSIN - 1.6, Z_PLAT - 0.5))
    for s in (-1, 1):
        Y = lambda a, b: sorted((s * a, s * b))
        zb = Z_PLAT + 0.4
        p = cq.Workplane("XZ").polyline([(-44.6, zb), (-26, zb), (-26, zb + 13.6), (-41.2, Z_TRAPPE - 0.5), (-44.6, Z_TRAPPE - 0.5)]).close().extrude(1.4)      # patte flexible, dessus à 45 degrés
        p = p.translate((0, BAT_Y + 1.9 if s > 0 else -BAT_Y - 0.5, 0)).intersect(haut(0.6, 40)).intersect(ouverture_trappe(0.2).union(boite(-37.6, 0, -50, 50, 30, 90)))
        b = prisme([(-34.6, s * (BAT_Y + 1.3)), (-34.6, s * (BAT_Y + 1.8)), (-33.8, s * (BAT_Y + 2.6)), (-33.2, s * (BAT_Y + 2.6)), (-30.8, s * (BAT_Y + 1.8)), (-30.8, s * (BAT_Y + 1.3))], zb + 1, zb + 13)
        c = c.union(p).union(b)
    # poignée : creux de 28 x 10 mm avec une visière ; le bout des doigts passe derrière la lèvre. Pentes à 45 degrés : sans support, retournée
    xe, xl, xf, xd = -46.8, -44.6, -41.6, -40.0                               # dehors de la visière, dos de la lèvre, fond du creux, dos du fond
    zl, zc, zr = 66.2, 69.0, 56.0                                             # bas de la lèvre, haut du creux, bas du creux
    c = c.union(coin_xz(-15.8, 15.8, [(-43.6, zr + 0.6), (xd, zr + 4.2), (xd, 70.4), (-42.4, 72.8), (-43.6, 72.8)]).intersect(haut(0.8, 40)))
    c = c.union(coin_xz(-16.5, 16.5, [(-42.6, 72.9), (xe, 72.9 + xe + 42.6), (xe, zl), (-42.6, zl)]).intersect(boite(-60, -30, -16.5, 16.5, zl, 80).edges("|X and <Z").fillet(2.4))
                .intersect(prisme([(-42, 16.5), (-44.4, 16.5), (xe, 14.1), (xe, -14.1), (-44.4, -16.5), (-42, -16.5)], 0, 90)))
    c = c.cut(coin_xz(-14, 14, [(-60, zr - 60 - xf + 3.4), (xf, zr + 3.4), (xf, zc), (xl, zc), (xl, zl), (-60, zl)]).intersect(boite(-61, -30, -14, 14, zr - 0.4, 80).edges("|X").fillet(3)))
    return c


# ------------------------------------------------------------------ 8. cales : une par batterie, elles seules changent
BATTERIES = {"2x850": dict(boites=[(BAT_X1 - 60.0, BAT_X1 - 2.0, -33.7, -3.7, 22), (BAT_X1 - 60.0, BAT_X1 - 2.0, 4.1, 34.1, 22)]),
             "titan": dict(boites=[(BAT_X1 - 72.0, BAT_X1 - 2.0, -BAT_Y + 0.4, -BAT_Y + 55.4, 19)])}


Y_CANAL = (URT_Y - 8.4, URT_Y - 1.2)      # canal des fiches de la carte servos


def cale(nom):
    """Bac léger posé au fond du logement : remonte la batterie contre le plafond, la bloque sur les côtés et enjambe les fiches."""
    B = BATTERIES[nom]["boites"]; h = B[0][4]; zp = Z_CHAISE - 0.6 - h
    xa, xb = min(b[0] for b in B), max(b[1] for b in B); ya, yb = min(b[2] for b in B) - 0.4, max(b[3] for b in B) + 0.4
    y0, y1 = -BAT_Y + 0.3, BAT_Y - 0.3; x0 = max(min(xa - 2.4, -33.4), BAT_X0 + 1.5)
    zc = Z_PLAT + 0.2; c = boite(x0, xb, y0, y1, zc, zp)                      # grille pleine hauteur : tout part du plateau d'impression
    for u, v in ((-34.5, -24.4), (-22.0, -12.6), (-10.2, 0.6), (3.0, 27.9)):
        for a, b in ((-32.2, -17.4), (-15.0, -5.5), (6.0, 18.0), (20.4, 32.2)):
            if u + 1 > x0:
                c = c.cut(boite(max(u, x0 + 2.4), v, a, b, 0, zp + 0.01).edges("|Z").chamfer(1.4))
    if xa - 2.4 > BAT_X0 + 1.5:                 # arrêt arrière
        c = c.union(boite(xa - 2.4, xa - 0.3, y0, y1, zc, zp + 7))
    for a, b in ((y0, ya), (yb, y1)):
        if b - a > 1.2:
            c = c.union(boite(xa, xb, *((a, b) if b - a < 4 else (a, a + 2.4) if a > 0 else (b - 2.4, b)), zc, zp + 12))
    c = c.cut(boite(8.9, 27.9, -33.3, 33.3, 0, Z_PLAT + 1.9))                 # au-dessus du Pi et de ses fiches : les barres passent en pont
    c = c.cut(boite(-30.0, 60, *Y_CANAL, 0, 200))                             # canal ouvert vers l'avant : la cale se glisse par l'arrière
    return c.cut(boite(-60, -31, -11, 2, 0, 200))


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
        cq.exporters.export(cq.Workplane(obj=q), f"{dossier}/stl/{n}.stl", tolerance=0.03, angularTolerance=0.15)
    ens.export(f"{dossier}/step/corps_complet.step")


if __name__ == "__main__":
    ici = os.path.dirname(os.path.abspath(__file__))
    p = pieces()
    for n, w in p.items():
        s = cq.Compound.makeCompound(w.vals()); b = s.BoundingBox()
        print(f"{n:16} solides={len(s.Solids())} valide={s.isValid()} {b.xlen:6.1f} x {b.ylen:6.1f} x {b.zlen:5.1f} mm  V={s.Volume()/1000:5.1f} cm3")
    if "--sans-export" not in sys.argv:
        exporter(p, ici)
