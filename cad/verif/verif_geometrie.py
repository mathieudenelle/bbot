"""Géométrie et impression des 16 pièces : solides, STL et STEP à jour, plateau, parois, matière autour des trous, surplombs, ponts, îlots, sens des couches.
    python cad/verif/verif_geometrie.py [--tout] [--autotest] [--piece=nom]
Tout est mesuré dans l'orientation d'impression. Les endroits sont donnés deux fois : [plateau] = repère du STL, [robot] = repère de l'assemblage."""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cadquery as cq
import numpy as np
import shapely
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Surface
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

import commun
from commun import SEUILS as S, Resultat, V

PIECES = commun.CORPS + commun.TETE
H = 0.2                      # couche (README, supposé)
CORDON = S["paroi_mini"] / 2      # 0,42
PAS = H * math.tan(math.radians(S["surplomb"]))      # avance permise par couche
BRUIT_PAS = 0.007            # mm : bruit de facettage d'une pente dessinée à 45 degrés (équivaut à 1 degré)
TOL_STL = 0.03               # tolérance d'export des sources
ECART_MAX = 0.05             # mm : 0,03 annoncés à l'export + 0,02 de marge de calcul
TOL_JOUR = 0.02              # mm : un sommet du fichier doit être sur la surface du source
AIRE_MIN = 0.1               # mm2 : plus petit reste compté (un carré de 0,3 mm)


# ------------------------------------------------------------------ mailles et repères
def lire_stl(f):
    m = trimesh.load(f, process=False); m = trimesh.Trimesh(m.vertices, m.faces, process=False); m.merge_vertices(digits_vertex=5); return m


def retour(nom):
    """Fonction : point du plateau -> point du robot."""
    s = commun.piece(nom); r = commun.orientation(nom); a = s.rotate(V(0, 0, 0), V(*r[0]), r[1]) if r else s
    b = a.BoundingBox(); d = np.array([b.center.x, b.center.y, b.zmin])
    M = trimesh.transformations.rotation_matrix(-math.radians(r[1]), r[0])[:3, :3] if r else np.eye(3)
    return lambda p: tuple(round(float(q), 1) for q in M @ (np.asarray(p, float) + d))


def lieu(p, f=None):
    t = f"plateau ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})"
    return t + (" robot ({}, {}, {})".format(*f(p)) if f else "")


class Rayons:
    """Premier obstacle le long d'un rayon (VTK)."""
    def __init__(s, m):
        import pyvista as pv, vtk
        s.vtk = vtk; s.pd = pv.PolyData(np.asarray(m.vertices), np.hstack([np.full((len(m.faces), 1), 3), m.faces]).ravel())
        s.l = vtk.vtkStaticCellLocator(); s.l.SetDataSet(s.pd); s.l.BuildLocator(); s.n = m.face_normals

    def __call__(s, p, d, lmax=200.0):
        t, sub, cid = s.vtk.reference(0.0), s.vtk.reference(0), s.vtk.reference(0); x, pc = [0.0] * 3, [0.0] * 3
        q = np.asarray(p) + np.asarray(d) * lmax
        return (float(t) * lmax, int(cid)) if s.l.IntersectWithLine(p, q, 1e-7, t, x, pc, sub, cid) else (None, -1)


# ------------------------------------------------------------------ 1. géométrie
def etat_maille(m):
    """Étanche, bien orienté, volume positif, 1 seul corps, triangles nuls."""
    e = np.linalg.norm(m.triangles[:, [1, 2, 0]] - m.triangles, axis=2); nuls = int((m.area_faces < 1e-9).sum())
    nb = len(trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1))
    return dict(etanche=bool(m.is_watertight), oriente=bool(m.is_winding_consistent), volume=float(m.volume), corps=nb, nuls=nuls, arete_mini=float(e.min()))


def ecart_points(q, ref, forme):
    """Distance maxi des points q à la surface exacte `forme` : dégrossie sur la maille `ref`, puis exacte (noyau CAO) sur les pires."""
    import pyvista as pv
    d = np.abs(pv.PolyData(np.asarray(q)).compute_implicit_distance(_pv(ref))["implicit_distance"]); o = d.argsort()[::-1]; co = forme.Shells(); pire = (0.0, tuple(q[o[0]]))
    if d[o[0]] <= .005:                                           # la maille est inscrite : rien à préciser
        return float(d[o[0]]), tuple(q[o[0]])
    for i in o[:25]:
        if d[i] <= pire[0]:
            break
        e = min(k.distance(cq.Vertex.makeVertex(*map(float, q[i]))) for k in co)
        if e > pire[0]:
            pire = (e, tuple(q[i]))
    return pire


def _pv(m):
    import pyvista as pv
    return pv.PolyData(np.asarray(m.vertices), np.hstack([np.full((len(m.faces), 1), 3), m.faces]).ravel())


def sommets(forme):
    return np.array([v.toTuple() for v in forme.Vertices()])


# ------------------------------------------------------------------ couches
def polys(g, aire=0.0):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > aire] if g is not None and not g.is_empty else []


def couches(m):
    """[(z du bas de la couche, contour)] : coupe à mi-couche, comme un trancheur."""
    zs = np.arange(H / 2, m.extents[2], H) + 1.3e-5; r = []      # décalage : jamais pile sur un sommet
    for z, s in zip(zs, m.section_multiplane([0, 0, 0], [0, 0, 1], zs)):
        if s is None:
            r.append((z - H / 2, Polygon())); continue
        T = s.metadata.get("to_3D", np.eye(4))
        u = unary_union([p.buffer(0) for p in s.polygons_full]) if len(s.polygons_full) else Polygon()
        r.append((z - H / 2, affinity.affine_transform(u, [T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[0, 3], T[1, 3]])))
    return r


def ecart_couches(m, C):
    """% entre le volume des couches et celui de la maille : garde-fou, une coupe ratée ne doit pas passer pour du vide."""
    return abs(sum(u.area for _, u in C) * H - m.volume) / m.volume * 100


# ------------------------------------------------------------------ 3. surplombs, ponts, îlots
def profondeur(g, appui):
    """Distance du point de g le plus loin de l'appui."""
    if appui.is_empty:
        return 99.0
    q = shapely.get_coordinates(shapely.segmentize(g, 0.3))
    if not len(q):                                                # GEOS rend parfois un contour vide
        q = shapely.get_coordinates(g)
    return float(shapely.distance(shapely.points(q), appui).max()) if len(q) else 99.0


def ponts(g, prev):
    """Meilleure direction de pontage de la zone g : (couvert, long, portée, portée longue). Une corde n'est tenue que si ses 2 bouts ont 0,25 mm d'appui."""
    best = None; c = g.centroid
    for a in range(0, 180, 10):
        q = affinity.rotate(g, -a, origin=c); A = affinity.rotate(prev, -a, origin=c); x0, y0, x1, y1 = q.bounds
        n = max(4, min(80, int((y1 - y0) / 0.25))); w = (y1 - y0) / n; ok, lg, mx, ml = [], [], 0.0, 0.0
        L = [LineString([(x0 - 1, y), (x1 + 1, y)]) for y in y0 + (np.arange(n) + .5) * w]
        for s in shapely.get_parts(shapely.intersection(q, L)):
            if s.geom_type != "LineString" or s.length < 0.02:
                continue
            (xa, y), (xb, _) = sorted((s.coords[0], s.coords[-1]))
            if A.distance(Point(xa - .25, y)) < .02 and A.distance(Point(xb + .25, y)) < .02:
                l = xb - xa; b = box(xa - .01, y - w / 2 - .001, xb + .01, y + w / 2 + .001)
                if l <= S["pont"]:
                    ok.append(b); mx = max(mx, l)
                else:
                    lg.append(b); ml = max(ml, l)
        ok, lg = unary_union(ok).intersection(q) if ok else Polygon(), unary_union(lg).intersection(q) if lg else Polygon()
        k = (ok.area + lg.area, 0, mx, ml, a, ok, lg)                 # d'abord tenir le plus de surface, ensuite la portée la plus courte
        if best is None or k[0] > best[0] + .03 * g.area or (k[0] > best[0] - .03 * g.area and max(mx, ml) < max(best[2], best[3])):
            best = k
    t = lambda w: affinity.rotate(w, best[4], origin=c)
    return t(best[5]), t(best[6]), best[2], best[3]


def surplombs(C):
    """Zones de chaque couche qui dépassent de plus de 45 degrés, classées :
    îlot (ne touche rien), encorbellement (plus d'un cordon dans le vide), pente (45 à 64 degrés), pont, pont long (portée > seuil)."""
    R = []; prev = None
    def note(t, z, g, v):
        x, y = g.representative_point().coords[0]; R.append(dict(type=t, z=z, aire=g.area, val=v, p=(x, y, z), b=g.bounds, g=g))
    for z, u in C:
        if prev is not None and not u.is_empty:
            for corps in polys(u):                                # îlots : morceau de couche qui ne repose sur rien
                if corps.area > .01 and (prev.is_empty or corps.intersection(prev).area < .01):
                    note("îlot", z, corps, 0.0)
            tenu = [q for q in polys(u) if q.intersection(prev).area >= .01]
            for g in polys(unary_union(tenu).difference(prev), .02) if tenu else []:
                p = profondeur(g, prev)
                if p <= PAS + BRUIT_PAS:
                    continue
                if p > CORDON:
                    ok, lg, mx, ml = ponts(g, prev)
                    if p < 2.0: lg = Polygon()                    # bande étroite tenue par ses 2 bouts lointains : c'est un encorbellement, pas un pont
                    if ok.area > AIRE_MIN: note("pont", z, ok, mx)
                    if lg.area > AIRE_MIN: note("pont long", z, lg, ml)
                    appui = unary_union([prev, ok.buffer(.02), lg.buffer(.02)]); reste = g.difference(appui.buffer(.03))
                else:
                    appui, reste = prev, g
                for r in polys(reste, AIRE_MIN):
                    p = profondeur(r, appui)
                    if p > PAS + BRUIT_PAS:
                        note("encorbellement" if p > CORDON else "pente", z, r, p)
        prev = u
    return R


def groupe(R, ecart=1.0, dz=0.45):
    """Réunit les zones voisines de couches successives."""
    G = []
    for r in sorted(R, key=lambda r: r["z"]):
        t = [g for g in G if any(r["z"] - q["z"] < dz and r["b"][0] < q["b"][2] + ecart and q["b"][0] < r["b"][2] + ecart and r["b"][1] < q["b"][3] + ecart and q["b"][1] < r["b"][3] + ecart and r["g"].distance(q["g"]) < ecart for q in g[-40:])]
        for g in t:
            G.remove(g)
        G.append(sorted(sum(t, []) + [r], key=lambda r: r["z"]))
    return G


def resume(g, f=None):
    b = np.array([q["b"] for q in g]); u = unary_union([q["g"] for q in g]); k = max(g, key=lambda q: q["val"] if q["type"] != "îlot" else q["aire"])
    return dict(aire=u.area, val=k["val"], n=len(g), z0=g[0]["z"], z1=g[-1]["z"] + H, p=k["p"], t=f"{u.area:.1f} mm2, z {g[0]['z']:.1f} à {g[-1]['z'] + H:.1f}, x {b[:, 0].min():.1f}..{b[:, 2].max():.1f} y {b[:, 1].min():.1f}..{b[:, 3].max():.1f}, {lieu(k['p'], f)}")


def facettes(m):
    """Contrôle croisé sans découpage : aire et angle maxi des facettes à plus de 45 degrés (le plateau exclu)."""
    a = np.degrees(np.arcsin(np.clip(-m.face_normals[:, 2], -1, 1))); k = (a > S["surplomb"] + 1) & (m.triangles[:, :, 2].max(1) > .02)
    return float(m.area_faces[k].sum()), float(a[k].max()) if k.any() else 0.0


# ------------------------------------------------------------------ 2. parois
def rayons_parois(m, para=30.0):
    """Épaisseur suivant la normale rentrante. Compte si la face opposée est parallèle à `para` degrés près ; sinon c'est un coin (chanfrein, arête) : rendu à part."""
    n = int(np.clip(2.5 * m.area, 20000, 150000)); R = Rayons(m); P, F = trimesh.sample.sample_surface(m, n, seed=2)      # 2,5 rayons par mm2
    N = m.face_normals[F]; T = np.full(len(P), 99.0); O = np.zeros(len(P))
    for i in range(len(P)):
        t, c = R(P[i] - N[i] * 2e-3, -N[i], 30.0)
        if t is not None:
            T[i] = t + 2e-3; O[i] = N[i] @ R.n[c]
    return P, N, T, O < -math.cos(math.radians(para))


def amas(P, d=1.5):
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    return connected_components(cKDTree(P).sparse_distance_matrix(cKDTree(P), d), directed=False)[1]


def fins(C):
    """Par couche : ce que 2 cordons ne remplissent pas (ouverture de rayon 0,42, coins vifs reconstitués en onglet)."""
    r = CORDON - .005; R = []
    for z, u in C:
        if u.is_empty:
            continue
        o = u.buffer(-r, join_style="mitre", mitre_limit=5).buffer(r + 1e-3, join_style="mitre", mitre_limit=5)
        for g in polys(u.difference(o), .03):
            L = g.length / 2; x, y = g.representative_point().coords[0]
            R.append(dict(type="fin", z=z, aire=g.area, val=g.area / L, L=L, p=(x, y, z), b=g.bounds, g=g, ext=min(profondeur(g, o), 9.0)))
    return R



# ------------------------------------------------------------------ 2 bis. matière autour des trous
INS = 4.21      # corps.INS_M3
TROUS = {  # nombre attendu par diamètre (visserie de corps.py et tete.py) : un trou non retrouvé donne NON EXÉCUTÉ, pas OK
    "bassin": {INS: 8, 2.3: 8, 2.6: 1}, "platine": {INS: 8, 3.4: 11, 1.8: 2}, "chaise_cou": {3.4: 4, 2.3: 4}, "support_cartes": {INS: 2, 2.7: 4, 1.8: 2, 2.75: 1},
    "coque_avant": {3.4: 2}, "coque_arriere": {3.4: 2}, "cou": {3.4: 12}, "tete_socle": {3.4: 4, 2.3: 4}, "tete_capot": {INS: 4}}
DEGAGEMENT = {("bassin", 2.6)}      # trou borgne qui laisse passer le bout de la vis M2 de l'IMU : aucune vis n'y tient, donc pas de seuil (INFO)
ROLE = {4.0: "insert M3", INS: "insert M3", 3.4: "passage M3", 2.3: "passage M2", 2.6: "dégagement", 2.75: "vis M3 dans le plastique", 2.7: "vis M3 autotaraudée", 1.8: "vis M2 autotaraudée"}


def trous(forme, diametres):
    """Cylindres creux du solide, réunis par axe : {diamètre: [(point, direction, début, fin)]}."""
    r = {d: [] for d in diametres}
    for f in forme.Faces():
        if f.geomType() != "CYLINDER":
            continue
        c = BRepAdaptor_Surface(f.wrapped).Cylinder(); d = round(2 * c.Radius(), 3)
        if d not in r:
            continue
        p, a = c.Axis().Location(), c.Axis().Direction(); p, a = np.array([p.X(), p.Y(), p.Z()]), np.array([a.X(), a.Y(), a.Z()])
        u0, u1, v0, v1 = f._uvBounds(); n, q = (np.array(w.toTuple()) for w in f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)); w = q - p; w = w - (w @ a) * a
        if n @ w > 0:                                             # face bombée : un plot, pas un trou
            continue
        a = a if a[np.abs(a).argmax()] > 0 else -a; p0 = p - (p @ a) * a
        k = [np.array(v.toTuple()) @ a for e in f.Edges() for v in (e.positionAt(t) for t in (0, .25, .5, .75, 1))]
        for h in r[d]:
            if np.linalg.norm(h[0] - p0) < .02 and abs(h[1] @ a) > .9999 and min(k) < h[3] + 2 and max(k) > h[2] - 2:      # même axe, sans grand vide entre les 2
                h[2], h[3], h[4] = min(h[2], *k), max(h[3], *k), h[4] + f.Area(); break
        else:
            r[d].append([p0, a, min(k), max(k), f.Area()])
    return {d: [h for h in l if h[4] > .4 * math.pi * d * (h[3] - h[2])] for d, l in r.items()}      # moins de 40 % du tour : un congé


def matiere(R, h, d, na=48, pas=0.4):
    """Plastique radial autour d'un trou : [(épaisseur, profondeur, point)] pour chaque rayon. 0 = le trou est ouvert de ce côté."""
    p, a, z0, z1, _ = h; u = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(a, u); L = []
    e = min(.4, (z1 - z0) / 4)
    for z in np.linspace(z0 + e, z1 - e, max(3, int((z1 - z0) / pas))):
        o = p + a * z
        for t in np.linspace(0, 2 * np.pi, na, endpoint=False) + .013:
            w = u * np.cos(t) + v * np.sin(t); l, c = R(o, w, 60.0)
            if l is None or l > d / 2 + .1 or l < d / 2 - .1 or R.n[c] @ w > 0:
                L.append((0.0, z, o + w * d / 2)); continue
            t2, _ = R(o + w * (l + 3e-3), w, 60.0); L.append((60.0 if t2 is None else t2 + 3e-3, z, o + w * l))
    return L


# ------------------------------------------------------------------ 3 bis. sens des couches
def tours(pts, z0, z1, r=5.0):
    return [(x - r, x + r, y - r, y + r, z0, z1) for x, y in pts]


def efforts():
    """(pièce, élément, sens de la traction dans le robot, zones (robot), sens de la poussée pour la flexion ou None, effort supposé)"""
    import corps as c
    import tete as t
    zb, zp, zc = c.Z_BASSIN, c.Z_PLAT, c.Z_CHAISE; X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1); s2 = (1, -1)
    return [
        ("bassin", "tours d'insert de la platine", Z, tours([(x, s * y) for x, y in c.VIS_PLATINE for s in s2], zb - 12, zb - 6.5), None, "la tête ou la platine tire vers le haut"),
        ("bassin", "flancs", Z, [(-26, 13, *sorted((s * 41, s * 57)), 14, 40) for s in s2], Y, "chute sur le côté : le flanc plie"),
        ("bassin", "plancher", X, [], None, "poussée du servo vers le bas : le plancher plie dans le plan des couches"),
        ("platine", "poteaux du cou", Z, tours(c.POTEAUX_COU, zp + 5, zc - 7), X, "couple du cou : 2 poteaux sont tirés vers le haut"),
        ("platine", "plancher entre poteaux et vis", X, [], None, "flexion de la plaque"),
        ("platine", "inserts des coques", X, [], None, "arrachement horizontal, le long des couches"),
        ("chaise_cou", "dossier et joues", Z, [(-34, 6, -24, 24, c.COU_Z - 12, c.COU_Z + 6)], X, "choc sur la tête, servo bloqué : le dossier plie"),
        ("chaise_cou", "plaque entre les oreilles", Y, [], None, "flexion de la plaque"),
        ("support_cartes", "tours d'insert et vis arrière", Z, tours(c.VIS_CARTES, zb - 8, zb - 7, 4), None, "poids des cartes et tirage des câbles"),
        ("support_cartes", "montants du Pi", Z, [(20, 27, *sorted((s * 26, s * 33.5)), 28, 34) for s in s2], X, "câbles du Pi tirés"),
        ("trappe_batterie", "pattes souples", X, [], None, "flexion de la patte le long de X, dans le plan des couches"),
        ("trappe_batterie", "languette du bas", Z, [(-44.5, -40, -19, 19, 42, 46)], X, "la batterie pousse la trappe : la languette plie vers l'arrière"),
        ("cale_2x850", "languettes des verrous", X, [], None, "flexion dans le plan des couches"),
        ("cale_2x850", "pattes à pincer", Z, [(-39.5, -36.7, *sorted((s * 28, s * 34.5)), 51, 57) for s in s2], Y, "pincement des doigts en haut de la patte"),
        ("cale_2x850", "arrêt arrière", Z, [(-28, -24, -30, 30, 51, 57)], X, "la batterie pousse vers l'arrière"),
        ("cale_titan", "languettes des verrous", X, [], None, "flexion dans le plan des couches"),
        ("cale_titan", "pattes à pincer", Z, [(-39.5, -36.7, *sorted((s * 28, s * 34.5)), 51, 57) for s in s2], Y, "pincement des doigts en haut de la patte"),
        ("cale_titan", "arrêt arrière", Z, [(-39, -36, -18, 21, 54, 60)], X, "la batterie pousse vers l'arrière"),
        ("coque_avant", "toit et chanfrein", X, [], None, "chute sur le dos ou le ventre : flexion du toit"),
        ("coque_avant", "flancs et face avant", Z, [(1, 44, -57, 57, 52, 66)], X, "choc de face : la paroi plie entre le toit et la platine"),
        ("coque_arriere", "toit", X, [], None, "flexion du toit"),
        ("coque_arriere", "montants de la trappe", Z, [(-45, -30, *sorted((s * 37, s * 57)), 56, 72) for s in s2], X, "chute sur le dos"),
        ("cou", "bras de l'étrier", Z, [], None, "couple de tangage et choc sur la tête : bras tirés suivant Z, couché à l'impression"),
        ("cou", "vis des palonniers", Y, [], None, "vis serrées suivant Y ou Z, dans le plan des couches"),
        ("tete_socle", "colonnes des vis", Z, tours([(x + c.COU_X, s * y) for x, y in t.VIS_TETE for s in s2], t.Z0 + 13, t.Z0 + 16), None, "le capot tire vers le haut"),
        ("tete_socle", "parois", Z, [(-18, 60, -51, 51, t.Z0 + 6, t.Z0 + 18)], Y, "chute sur le côté de la tête"),
        ("tete_capot", "colonnes d'insert", Z, tours([(x + c.COU_X, s * y) for x, y in t.VIS_TETE for s in s2], t.Z0 + 30, t.Z0 + 42), None, "le socle tire vers le bas"),
        ("tete_capot", "parois", Z, [(-18, 60, -51, 51, t.Z0 + 24, t.Z0 + 38)], Y, "chute sur le côté de la tête"),
        ("tete_visage", "plaque", Y, [], None, "choc de face : flexion de la plaque"),
    ]


def normale_couches(nom):
    """Normale aux couches, exprimée dans le robot."""
    r = commun.orientation(nom); return trimesh.transformations.rotation_matrix(-math.radians(r[1]), r[0])[:3, :3] @ [0, 0, 1] if r else np.array([0, 0, 1.0])


def section(forme, zone, n, pousse):
    """Plus petite section entre 2 couches dans la zone (robot) : (aire mm2, module de flexion mm3, hauteur)."""
    x0, x1, y0, y1, z0, z1 = zone; m = commun.maille(forme, .05); best = None
    for z in np.linspace(z0 + .05, z1 - .05, 9):
        s = m.section([0, 0, 1], [0, 0, z])
        if s is None:
            continue
        T = s.to_2D(to_2D=trimesh.transformations.translation_matrix([0, 0, -z]))[0]; u = unary_union([p.buffer(0) for p in T.polygons_full]).intersection(box(x0, y0, x1, y1)) if len(T.polygons_full) else Polygon()
        if u.area < .5:
            continue
        W = None
        if pousse:                                                # module élastique de la section, poussée suivant `pousse`
            I = Ac = 0.0; g = u.centroid; i = 0 if pousse[0] else 1; q = np.array([v for p in polys(u) for v in p.exterior.coords])[:, i]; c0 = (g.x, g.y)[i]
            y = np.linspace(q.min(), q.max(), 201); y = (y[1:] + y[:-1]) / 2; h = (q.max() - q.min()) / 200
            for a in y:
                w = u.intersection(box(*((a - h / 2, -99, a + h / 2, 99) if i == 0 else (-99, a - h / 2, 99, a + h / 2)))).area; I += w * (a - c0) ** 2
            W = I / max(q.max() - c0, c0 - q.min())
        if best is None or (W if pousse else u.area) < (best[1] if pousse else best[0]):
            best = (u.area, W, z)
    return best


# ------------------------------------------------------------------ contrôles d'une pièce
def essaie(res, controle, objet, grandeur, f):
    """Un contrôle qui plante est NON EXÉCUTÉ, jamais OK."""
    try:
        r = f(); res += r if isinstance(r, list) else [r]
    except Exception as e:
        res.append(Resultat("geometrie", controle, objet, grandeur, None, detail=f"{type(e).__name__} : {e}"[:300], verdict="NON EXÉCUTÉ"))


def res_solide(nom, s):
    return [Resultat("geometrie", "solide", nom, "nombre de solides", len(s.Solids()), "", 1, "=="),
            Resultat("geometrie", "solide", nom, "valide (noyau CAO)", int(all(q.isValid() for q in [s, *s.Solids()])), "", 1, "=="),
            Resultat("geometrie", "solide", nom, "cavités fermées", len(s.Shells()) - len(s.Solids()), "", 0, "==")]


def res_maille(nom, m):
    e = etat_maille(m)
    return [Resultat("geometrie", "stl étanche", nom, "étanche, orienté, volume > 0", int(e["etanche"] and e["oriente"] and e["volume"] > 0), "", 1, "==", detail=str(e)),
            Resultat("geometrie", "stl étanche", nom, "corps séparés dans le STL", e["corps"], "", 1, "=="),
            Resultat("geometrie", "stl étanche", nom, "triangles d'aire nulle", e["nuls"], "", None, None, detail=f"arête la plus courte {e['arete_mini']:.4f} mm ; un trancheur les ignore")]


def res_a_jour(nom, quoi, m, forme, f=None, vol=None):
    """À jour : chaque sommet du fichier est sur la surface du source, et chaque sommet du source est dans le fichier (indépendant de la finesse des facettes)."""
    from scipy.spatial import cKDTree
    ref = commun.maille(forme, .01, .1); d, p = ecart_points(np.asarray(m.vertices), ref, forme); w = sommets(forme); e = cKDTree(m.vertices).query(w)[0]; i = int(e.argmax()); bb = forme.BoundingBox()
    r = [Resultat("geometrie", quoi, nom, "sommets hors du source", d, "mm", TOL_JOUR, "<=", detail=lieu(p, f)), Resultat("geometrie", quoi, nom, "sommets du source absents", float(e[i]), "mm", TOL_JOUR, "<=", detail=lieu(w[i], f)),
         Resultat("geometrie", quoi, nom, "écart d'encombrement", float(np.abs(m.bounds - ref.bounds).max()), "mm", ECART_MAX, "<="),
         Resultat("geometrie", quoi, nom, "écart de volume", abs((vol or m.volume) - forme.Volume()) / forme.Volume() * 100, "%", .5, "<=", detail="0,5 % : facettage")]
    return r


def res_fidele(nom, m, forme, f=None):
    """Finesse : distance entre les facettes et la vraie surface."""
    q = np.vstack([m.triangles_center, trimesh.sample.sample_surface(m, 20000, seed=1)[0]]); d, p = ecart_points(q, commun.maille(forme, .01, .1), forme)
    return [Resultat("geometrie", "stl fidèle", nom, "facette la plus loin de la surface", d, "mm", ECART_MAX, "<=", detail=lieu(p, f) + f" ; tolérance annoncée {TOL_STL}")]


def res_plateau(nom, m, C):
    a, b, h = m.extents; u = C[0][1]; q = polys(u); k = u.convex_hull; r = np.array(k.minimum_rotated_rectangle.exterior.coords); w = min(np.linalg.norm(r[0] - r[1]), np.linalg.norm(r[1] - r[2])); g = Point(*m.center_mass[:2])
    return [Resultat("geometrie", "plateau", nom, "plus grande cote à plat", float(max(a, b)), "mm", S["plateau"], "<=", detail=f"{a:.1f} x {b:.1f} x {h:.1f} ; marge par côté {(S['plateau'] - a) / 2:.1f} en X, {(S['plateau'] - b) / 2:.1f} en Y : bordure maxi"),
            Resultat("geometrie", "adhérence", nom, "1re couche", float(u.area), "mm2", None, None, detail=f"{len(q)} morceau(x), le plus petit {min(p.area for p in q):.0f} mm2 ; hauteur/largeur d'appui {h / w:.2f} ; centre de masse {'dans' if k.contains(g) else 'HORS de'} l'appui, à {k.exterior.distance(g):.1f} mm du bord")]


def res_surplombs(nom, C, f=None, m=None):
    R = surplombs(C); par = lambda *t: [resume(g, f) for g in groupe([r for r in R if r["type"] in t])]; ang = lambda v: math.degrees(math.atan(v / H)); r = []
    il, en, pe, po = par("îlot"), par("encorbellement"), par("pente"), [q for q in R if q["type"].startswith("pont")]
    hors = [q for q in R if not q["type"].startswith("pont")]; A = lambda l: sum(q["aire"] for q in l); haut = lambda l: sorted(l, key=lambda q: -q["aire"])
    k = max((q for q in hors if q["type"] != "îlot"), key=lambda q: q["val"], default=None); a = 90.0 if il else ang(k["val"]) if k else S["surplomb"]
    bas = A([q for q in en + pe if q["z0"] < 1.5])
    r.append(Resultat("geometrie", "surplomb", nom, "angle maxi hors ponts", a, "deg", S["surplomb"], "<=", detail=(f"à plus d'un cordon dans le vide {A(en):.0f} mm2, entre 45 et 64 deg {A(pe):.0f} mm2, dont bord arrondi posé sur le plateau {bas:.0f} mm2 ; pire : {lieu(k['p'], f)}" if k else "pentes à 45 degrés comprises") + (" ; contrôle croisé, facettes à plus de 46 deg, ponts compris : {:.0f} mm2".format(facettes(m)[0]) if m is not None else "")))
    r.append(Resultat("geometrie", "îlots", nom, "zone isolée", A(il), "mm2", 0, "==", detail=" | ".join(q["t"] for q in haut(il)[:5])))
    k = max(po, key=lambda q: q["val"], default=None); lg = [q for q in par("pont long")]
    r.append(Resultat("geometrie", "ponts", nom, "portée maxi", k["val"] if k else 0.0, "mm", S["pont"], "<=", detail=(f"{len(lg)} pont(s) au-delà du seuil : " + " | ".join(f"{q['val']:.1f} mm, {q['t']}" for q in haut(lg)) if lg else lieu(k["p"], f) if k else "aucun pont")))
    for q in haut(en)[:12]:
        if q["aire"] >= 1:
            r.append(Resultat("geometrie", "support utile", nom, "bord arrondi sur le plateau" if q["z0"] < 1.5 and q["z1"] < 4 else "encorbellement", q["aire"], "mm2", None, None, detail=f"dépasse de {q['val']:.1f} mm ; {q['t']}"))
    for q in haut(pe)[:6]:
        if q["aire"] >= 5:
            r.append(Resultat("geometrie", "pente", nom, "45 à 64 degrés", q["aire"], "mm2", None, None, detail=f"{ang(q['val']):.0f} deg ; {q['t']}"))
    return r


def res_parois(nom, m, C, f=None):
    seuil = S["paroi_mini"]; P, N, T, ok = rayons_parois(m); r = []; tol = .005
    k = (T < seuil - tol) & ok; i = int(np.where(ok & ~k, T, 99).argmin()); l = []
    if k.any():
        a = amas(P[k]); surf = m.area / len(P); Q, t = P[k], T[k]
        for j in range(a.max() + 1):
            q = Q[a == j]; l.append((len(q) * surf / 2, float(t[a == j].min()), float(np.median(t[a == j])), q[t[a == j].argmin()]))
        l.sort(key=lambda q: -q[0])
    petit, l = [q for q in l if q[0] < 1], [q for q in l if q[0] >= 1]      # moins de 1 mm2 : pointe d'un biseau, pas une paroi ; écarté mais cité
    r.append(Resultat("geometrie", "paroi (rayons)", nom, "épaisseur mini", round(min(q[1] for q in l) if l else float(T[i]), 3), "mm", seuil, ">=", detail=(" | ".join(f"{e:.2f} (médiane {md:.2f}) sur {s:.0f} mm2, {lieu(p, f)}" for s, e, md, p in l[:10]) + (f" ; {len(l)} zones" if len(l) > 10 else "") if l else lieu(P[i], f))
                      + (f" ; écartées, {len(petit)} pointes de biseau de moins de 1 mm2 : " + " | ".join(f"{q[1]:.2f} {lieu(q[3], f)}" for q in petit[:4]) if petit else "")))
    F = [resume(g, f) | dict(larg=min(q["val"] for q in g), ext=max(q["ext"] for q in g), L=max(q["L"] for q in g), h=len(g) * H) for g in groupe(fins(C), .3)]
    vrai = [q for q in F if q["ext"] >= CORDON and q["h"] > 2 * H + .01]; bis = [q for q in F if q["ext"] >= CORDON and q["h"] <= 2 * H + .01]; coin = [q for q in F if q["ext"] < CORDON]
    vrai.sort(key=lambda q: -q["h"] * q["L"]); q = min(vrai, key=lambda q: q["larg"], default=None)
    r.append(Resultat("geometrie", "détail fin (couches)", nom, "largeur mini", round(q["larg"], 2) if q else seuil, "mm", seuil, ">=", detail=(" | ".join(f"largeur {q['larg']:.2f}, long {q['L']:.1f}, {q['t']}" for q in vrai[:8]) if vrai else "rien sous 0,84")
                      + (" ; écartés, biseaux de 1 ou 2 couches : " + " | ".join(f"{q['larg']:.2f} x {q['L']:.1f} {lieu(q['p'], f)}" for q in bis[:4]) if bis else "") + (f" ; écartées, {len(coin)} pointes de coin de moins d'un cordon" if coin else "")))
    return r


def res_trous(nom, m, forme, attendu, f=None):
    R = Rayons(m); r = []
    for d, L in trous(forme, attendu).items():
        if len(L) != attendu[d]:
            r.append(Resultat("geometrie", "matière autour", nom, f"trous de {d}", None, detail=f"{len(L)} trouvés, {attendu[d]} attendus", verdict="NON EXÉCUTÉ")); continue
        s = S["matiere_insert"] if d in (4.0, INS) else S["matiere_vis"]
        for h in L:
            M = matiere(R, h, d); k = min(M, key=lambda q: q[0]); sous = sum(q[0] < s for q in M) / len(M) * 100; ouv = sum(q[0] == 0 for q in M) / len(M) * 100
            med = np.median([q[0] for q in M]); dg = (nom, d) in DEGAGEMENT; mauv = [q[1] for q in M if q[0] < s]
            r.append(Resultat("geometrie", "matière autour", nom, "dégagement de vis" if dg else ROLE[d], round(k[0], 2), "mm", None if dg else s, None if dg else ">=", detail=(f"manque sur {max(mauv) - min(mauv):.1f} mm de profondeur ; " if mauv else "") + f"diamètre {d}, long {h[3] - h[2]:.1f} ; sous le seuil sur {sous:.0f} % du pourtour, ouvert sur {ouv:.0f} %, médiane {med:.1f} ; {lieu(k[2], f)}"))
    return r


def res_couches(nom, C, m):
    e = ecart_couches(m, C); assert e < 1.0, f"coupe en couches fausse de {e:.1f} %"
    return []


def res_sens(nom):
    r = []; n = normale_couches(nom); s = commun.piece(nom)
    for p, el, t, zones, pousse, effort in efforts():
        if p != nom:
            continue
        a = math.degrees(math.asin(min(1, abs(np.dot(t, n))))); d = f"effort supposé : {effort} ; " + ("DÉCOLLE les couches" if a > 45 else "le long des couches")
        q = [x for x in (section(s, z, n, pousse) for z in zones) if x] if zones else []
        if q:
            x = min(q, key=lambda x: x[1] or x[0]); d += f" ; plus petite section entre couches {x[0]:.0f} mm2" + (f", module {x[1]:.1f} mm3 (poussée {'XYZ'[int(np.argmax(np.abs(pousse)))]})" if x[1] else "") + f" à z = {x[2]:.1f} (robot)"
        elif zones:
            d += " ; section non trouvée"
        r.append(Resultat("geometrie", "sens des couches", nom, el, round(a), "deg", None, None, detail=d))
    return r


def controle_piece(nom):
    r = []; f = [None]; g = lambda *a: essaie(r, *a)
    g("solide", nom, "solide", lambda: res_solide(nom, commun.piece(nom)))
    try:
        m = lire_stl(commun.stl(nom)); forme = commun.posee(nom); f = retour(nom); C = couches(m)
    except Exception as e:
        for c in ("stl étanche", "stl à jour", "step à jour", "plateau", "paroi (rayons)", "surplomb", "matière autour"):
            r.append(Resultat("geometrie", c, nom, "lecture", None, detail=f"{type(e).__name__} : {e}"[:200], verdict="NON EXÉCUTÉ"))
        return r
    g("stl étanche", nom, "maille", lambda: res_maille(nom, m))
    g("stl à jour", nom, "comparaison", lambda: res_a_jour(nom, "stl à jour", m, forme, f)); g("stl fidèle", nom, "facettes", lambda: res_fidele(nom, m, forme, f))
    def st():
        s = cq.importers.importStep(commun.step(nom)).val(); a = commun.piece(nom); x = res_a_jour(nom, "step à jour", commun.maille(s, .01, .1), a, vol=s.Volume())
        return x + [Resultat("geometrie", "step à jour", nom, "nombre de solides", len(s.Solids()), "", 1, "==")]
    g("step à jour", nom, "comparaison", st)
    g("plateau", nom, "encombrement", lambda: res_plateau(nom, m, C))
    n = len(r); g("couches", nom, "découpe", lambda: res_couches(nom, C, m))
    if len(r) == n:                                               # couches fiables : on peut s'en servir
        g("surplomb", nom, "surplombs", lambda: res_surplombs(nom, C, f, m)); g("paroi", nom, "parois", lambda: res_parois(nom, m, C, f))
    if nom in TROUS:
        g("matière autour", nom, "trous", lambda: res_trous(nom, m, forme, TROUS[nom], f))
    g("sens des couches", nom, "direction", lambda: res_sens(nom))
    return r


def ensembles():
    """Les 2 STEP d'ensemble contiennent les mêmes pièces que le source."""
    r = []
    for f, noms in (("corps/step/corps_complet.step", [n for n in commun.CORPS if not n.startswith("cale")]), ("tete/step/tete_complete.step", commun.TETE)):
        def go():
            s = cq.importers.importStep(os.path.join(commun.CAD, f)).solids().vals(); pire = 0.0; det = f"{len(s)} solides"
            for n in noms:
                p = commun.piece(n); c = p.Center(); e = min(abs(q.Volume() - p.Volume()) / p.Volume() * 100 + q.Center().sub(c).Length for q in s)
                if e >= pire: pire, det = e, f"{len(s)} solides, {len(noms)} attendus ; pire : {n}"
            return [Resultat("geometrie", "step à jour", os.path.basename(f), "écart volume % + centre mm", pire, "", .05, "<=", detail=det), Resultat("geometrie", "step à jour", os.path.basename(f), "nombre de solides", len(s), "", len(noms), "==")]
        essaie(r, "step à jour", os.path.basename(f), "ensemble", go)
    return r


def _tache(n):
    r = ensembles() if n == "*" else controle_piece(n)
    for q in r:
        q.commande = "python cad/verif/verif_geometrie.py" + ("" if n == "*" else f" --piece={n}")
    return r


def choix():
    p = [a[8:] for a in sys.argv if a.startswith("--piece=")]; return p or ["bassin", "tete_socle", "platine", "cou", "*"] + [n for n in PIECES if n not in ("bassin", "tete_socle", "platine", "cou")]


def controles():
    noms = choix(); par = {}
    with ProcessPoolExecutor(2) as x:
        for n, r in zip(noms, x.map(_tache, noms)):
            par[n] = r
    return [r for n in [*PIECES, "*"] for r in par.get(n, [])]


# ------------------------------------------------------------------ défauts volontaires
def autotest():
    B = lambda *a: cq.Workplane("XY").box(*a, centered=(True, True, False)); M = lambda w: commun.maille(w.val(), .03, .15); T = []
    v = lambda l, c=None: {r.juge().verdict for r in l if c is None or r.controle == c}; ko = lambda l, c=None: "ÉCHEC" in v(l, c); bon = lambda l: "ÉCHEC" not in v(l) and "NON EXÉCUTÉ" not in v(l)
    def t(d, f):
        try:
            T.append((d, bool(f())))
        except Exception as e:
            T.append((f"{d} [{type(e).__name__} : {e}]", False))
    m = M(B(20, 20, 10)); C = lambda w: couches(M(w))
    # maille
    q = m.copy(); q.update_faces(np.arange(len(q.faces)) > 0); t("STL percé (1 triangle ôté)", lambda: ko(res_maille("t", q)))
    q2 = trimesh.Trimesh(m.vertices, np.vstack([m.faces[:1, ::-1], m.faces[1:]]), process=False); t("STL avec un triangle retourné", lambda: ko(res_maille("t", q2)))
    t("STL avec un morceau séparé", lambda: ko(res_maille("t", trimesh.util.concatenate([m, m.copy().apply_translation([40, 0, 0])]))))
    b = B(20, 20, 10); troue = lambda x: b.cut(cq.Workplane("XY").center(x, 0).circle(2).extrude(10))
    t("STL périmé : trou déplacé de 0,3 mm, même encombrement, même volume", lambda: ko(res_a_jour("t", "stl à jour", M(troue(0)), troue(.3).val())))
    t("STL périmé : pièce plus haute de 0,2 mm", lambda: ko(res_a_jour("t", "stl à jour", m, B(20, 20, 10.2).val())))
    r = cq.Workplane("XY").circle(20).extrude(5); t("STL trop grossier (cylindre de 40 mm en 24 pans)", lambda: ko(res_fidele("t", commun.maille(r.val(), 1.0, .52), r.val())))
    t("STL périmé : trou oublié", lambda: ko(res_a_jour("t", "stl à jour", m, troue(0).val())))
    t("2 solides", lambda: ko(res_solide("t", cq.Compound.makeCompound([B(5, 5, 5).val(), B(5, 5, 5).translate((9, 0, 0)).val()]))))
    t("cavité fermée", lambda: ko(res_solide("t", b.cut(cq.Workplane("XY", origin=(0, 0, 5)).sphere(2)).val())))
    g = B(116, 20, 2); t("pièce de 116 mm", lambda: ko(res_plateau("t", M(g), C(g))))
    # parois
    u = lambda e: B(20, 20, 2).union(cq.Workplane("XY", origin=(0, 0, 2)).box(e, 20, 8, centered=(True, True, False)))
    t("paroi verticale de 0,5 mm (rayons)", lambda: ko(res_parois("t", M(u(.5)), C(u(.5))), "paroi (rayons)")); t("paroi verticale de 0,5 mm (couches)", lambda: ko(res_parois("t", M(u(.5)), C(u(.5))), "détail fin (couches)"))
    h = B(20, 20, 10).cut(cq.Workplane("XY", origin=(0, 0, .5)).box(16, 16, 8, centered=(True, True, False))); t("fond horizontal de 0,5 mm (rayons)", lambda: ko(res_parois("t", M(h), C(h)), "paroi (rayons)"))
    # trous
    p = lambda x: B(20, 20, 10).cut(cq.Workplane("XY", origin=(x, 0, 3)).circle(2).extrude(10))
    t("1,2 mm de plastique autour d'un insert", lambda: ko(res_trous("t", M(p(6.8)), p(6.8).val(), {4.0: 1}))); t("trou d'insert ouvert sur le côté", lambda: ko(res_trous("t", M(p(9)), p(9).val(), {4.0: 1})))
    t("trou attendu mais absent", lambda: "NON EXÉCUTÉ" in v(res_trous("t", m, b.val(), {4.0: 1})))
    # surplombs
    def pente(a):
        d = 10 * math.tan(math.radians(a)); return cq.Workplane("XZ").polyline([(0, 0), (20, 0), (20 + d, 10), (0, 10)]).close().extrude(20)
    t("surplomb à 60 degrés", lambda: ko(res_surplombs("t", C(pente(60))), "surplomb")); t("surplomb à 50 degrés", lambda: ko(res_surplombs("t", C(pente(50))), "surplomb"))
    c = B(10, 20, 10).union(cq.Workplane("XY", origin=(8, 0, 6)).box(8, 20, 4, centered=(True, True, False))); t("console horizontale de 7 mm", lambda: any(r.grandeur == "encorbellement" and r.valeur > 100 for r in res_surplombs("t", C(c))) and ko(res_surplombs("t", C(c)), "surplomb"))
    i = B(20, 20, 10).cut(cq.Workplane("XY", origin=(0, 0, 2)).box(16, 16, 9, centered=(True, True, False))).union(cq.Workplane("XY", origin=(0, 0, 6)).box(5, 5, 4, centered=(True, True, False))).union(cq.Workplane("XY", origin=(0, 0, 8)).box(20, 3, 2, centered=(True, True, False)))
    t("îlot isolé", lambda: ko(res_surplombs("t", C(i)), "îlots"))
    k = lambda l: B(l + 10, 10, 8).cut(B(l, 12, 6)); t("pont de 25 mm", lambda: ko(res_surplombs("t", C(k(25))), "ponts"))
    w = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]); t("couche manquante dans la découpe", lambda: _leve(lambda: res_couches("t", couches(m)[:-2], m)))
    l = []; essaie(l, "x", "t", "x", lambda: 1 / 0); t("exception du noyau : NON EXÉCUTÉ, pas OK", lambda: v(l) == {"NON EXÉCUTÉ"})
    # cas sains : rien ne doit être signalé
    t("cas sain : pente à 45 degrés non signalée", lambda: bon(res_surplombs("t", C(pente(45))))); t("cas sain : pont de 15 mm non signalé", lambda: bon(res_surplombs("t", C(k(15)))))
    t("cas sain : paroi de 0,9 mm non signalée", lambda: bon(res_parois("t", M(u(.9)), C(u(.9)))))
    s = B(30, 30, 12).edges("|Z").fillet(4).faces(">Z").chamfer(2).cut(cq.Workplane("XY", origin=(8, 0, 4)).circle(2).extrude(12)); sm = M(s)
    t("cas sain : bloc à congés, chanfreins et insert, aucun ÉCHEC", lambda: bon(res_solide("t", s.val()) + res_maille("t", sm) + res_a_jour("t", "stl à jour", sm, s.val()) + res_fidele("t", sm, s.val()) + res_plateau("t", sm, couches(sm)) + res_surplombs("t", couches(sm)) + res_parois("t", sm, couches(sm)) + res_trous("t", sm, s.val(), {4.0: 1})))
    return T


def _leve(f):
    try:
        f(); return False
    except AssertionError:
        return True


if __name__ == "__main__":
    if any(a.startswith("--piece=") for a in sys.argv):           # résultat partiel : ne pas écraser le résultat complet
        commun.RESULTATS = os.path.join(commun.RESULTATS, "partiel")
    commun.principal("geometrie", controles, autotest)
