"""Montage et visserie du Bbot : trajets d'assemblage dans l'ordre des README, accès des outils, fiches, vis et nomenclature.
    python cad/verif/verif_montage.py [--tout] [--autotest]
Trajets : intersection de maillages (manifold3d, flèche 0,02 mm) à chaque pas de 1 mm au plus (0,5 mm si la pièce tourne) ; toute collision est recalculée avec le noyau CAO
exact à la pire position. Les câbles souples ne gênent pas un trajet ; les fiches rigides, si. Les cotes des outils et des doigts sont supposées."""
import math
import os
import re
from collections import Counter
from functools import lru_cache

import cadquery as cq
import manifold3d as M
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location

import commun
from commun import CORPS, SEUILS, TETE, V, Resultat

BRUIT = SEUILS["bruit_volume"]
PAS = 1.0                                                   # mm, pas maxi d'un trajet droit ; 0,5 si la pièce tourne
# outils (supposés) : (nom, longueur de la lame Ø3, Ø manche, longueur du manche avant la main, Ø de la main)
TOURNEVIS = [("tournevis", 60.0, 12.0, 40.0, 40.0), ("tournevis long 100", 100.0, 12.0, 40.0, 40.0), ("tournevis long 150", 150.0, 12.0, 40.0, 40.0)]
CLE = {"M3": (2.9, 16.5, 56.0), "M2.5": (2.3, 15.0, 50.0), "M2": (1.75, 13.0, 45.0)}      # clé coudée ISO 2936 : Ø sur angles, bras court sorti, bras long
TETES = {"M3": (5.5, 3.0), "M2.5": (4.5, 2.5), "M2": (3.8, 2.0)}                          # têtes cylindriques : Ø, hauteur
DIAM = {"M3": 3.0, "M2.5": 2.5, "M2": 2.0}
COMMERCE = {"M3": [4, 5, 6, 8, 10, 12, 14, 16, 20], "M2.5": [4, 5, 6, 8, 10, 12], "M2": [3, 4, 5, 6, 8, 10, 12]}
INSERT_LONG, INSERT_COURT = 5.7, 4.0
INS = 4.21      # corps.INS_M3
JEU_APPUI = 0.3                                             # mm (supposé) : vide admis sous une pièce serrée = jeu de 0,25 autour des servos
COURSE = 8.0                                                # mm, branchement d'une fiche

JG = [n for n in commun.JAMBES if n.endswith("_G")]; JD = [n for n in commun.JAMBES if n.endswith("_D")]
TT = ["tete_socle", "tete_capot", "tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet", "servo_tete"]
AXE = lambda: (_c().COU_X, 0.0, _c().COU_Z + _c().REHAUSSE)


def _c():
    import corps
    return corps


# ------------------------------------------------------------------ formes et maillages
@lru_cache(None)
def S(n):
    if n == "servo_cou": return commun.servo_cou()
    if n == "servo_tete": return commun.servo_tete()
    if n in CORPS + TETE: return commun.piece(n)
    if n in commun.jambes(): return commun.jambes()[n]
    if n == "batterie_titan": return commun.batteries("titan")["batterie_1"]
    if n.startswith("batterie"): return commun.batteries()[n]
    return commun.electronique()[n]


def man(s, tol=0.02, ang=0.1):
    o = None
    for q in s.Solids():
        v, t = q.tessellate(tol, ang)
        P = np.round(np.array([p.toTuple() for p in v]), 5); u, i = np.unique(P, axis=0, return_inverse=True); t = i.reshape(-1)[np.array(t)]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        m = M.Manifold(M.Mesh64(vert_properties=u.astype(np.float64), tri_verts=t.astype(np.uint64)))
        if m.status() != M.Error.NoError or abs(m.volume() - q.Volume()) > 0.02 * q.Volume():
            raise RuntimeError(f"maillage refusé : {m.status()}")
        o = m if o is None else o + m
    return o


@lru_cache(None)
def G(n):
    return man(S(n))


def D(*ns):
    return {n: G(n) for n in ns}


def electro(*prefixes):
    return [n for n in commun.electronique() if n.startswith(prefixes)]


def rot(ax, a, p):
    a = math.radians(a); x, y, z = ax; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float); R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    p = np.array(p, float); return np.c_[R, p - R @ p]


def pose(q, pivot, ax=(0, 1, 0)):
    """q = (dx, dy, dz, angle)"""
    m = rot(ax, q[3], pivot); m[:, 3] += q[:3]; return m


def tete_bouge(ns, t=0.0, l=0.0):
    """Maillages {nom} à la pose tangage t, lacet l."""
    x, _, z = AXE(); r = {}
    for n in ns:
        m = G(n)
        if n in TT or n == "fiche_tete":
            m = m.transform(rot((0, 0, 1), l, (x, 0, 0)))
        r[n] = m.transform(rot((0, 1, 0), t, (x, 0, z)))
    return r


def bb(m):
    b = m.bounding_box(); return np.array(b[:3]), np.array(b[3:])


def commun_mm3(a, F):
    """[(nom, volume commun, épaisseur mm)] des obstacles touchés."""
    lo, hi = bb(a); r = []
    for n, f in F.items():
        l, h = bb(f)
        if (lo < h).all() and (l < hi).all():
            i = a ^ f; v = i.volume()
            if v > BRUIT:
                r.append((n, v, max(float((bb(c)[1] - bb(c)[0]).min()) for c in i.decompose() if c.volume() > BRUIT / 4)))
    return r


def _loc(m):
    t = gp_Trsf(); t.SetValues(*[float(q) for q in m.reshape(-1)]); return cq.Location(TopLoc_Location(t))


# ------------------------------------------------------------------ trajets
def trajet(mobile, fixes, points, pivot=(0, 0, 0), ax=(0, 1, 0)):
    """Suit la ligne brisée `points` = (dx, dy, dz, angle). -> dict(volume, mm, pose, avec, chez)"""
    M_ = mobile if isinstance(mobile, dict) else D(*mobile); pire = dict(volume=0.0, mm=0.0, pose=None, avec="", mobile="", ou=None)
    bras = max(np.linalg.norm(np.maximum(abs(bb(m)[0] - pivot), abs(bb(m)[1] - pivot))) for m in M_.values())
    for a, b in zip(points, points[1:]):
        a, b = np.array(a, float), np.array(b, float); d = b - a
        n = max(1, math.ceil((np.linalg.norm(d[:3]) + math.radians(abs(d[3])) * bras) / PAS * (2 if abs(d[3]) else 1)))
        for k in range(n + 1):
            T = pose(a + d * k / n, pivot, ax)
            for nm, m in M_.items():
                q = m.transform(T)
                for f, v, e in commun_mm3(q, fixes):
                    pire["mm"] = max(pire["mm"], e)
                    if v > pire["volume"]:
                        l, h = bb(q ^ fixes[f]); pire.update(volume=v, pose=T, q=(a + d * k / n).round(2).tolist(), avec=f, mobile=nm, ou=((l + h) / 2).round(1).tolist())
    return pire


def droit(d, L):
    return [(0, 0, 0, 0), (*(np.array(d, float) * L), 0)]


def exact(p):
    """Recalcule la pire position avec le noyau CAO ; None si une des formes n'existe qu'en maillage."""
    try:
        a, b = S(p["mobile"]), S(p["avec"])
    except Exception:
        return None
    return commun.volume_commun(a.moved(_loc(p["pose"])), b)


# ------------------------------------------------------------------ outils
def cylindre(p, d, r, l0, l1, n=48):
    d = np.array(d, float) / np.linalg.norm(d); u = np.cross(d, (1, 0, 0) if abs(d[0]) < 0.9 else (0, 1, 0)); u /= np.linalg.norm(u); w = np.cross(d, u)
    return M.Manifold.cylinder(l1 - l0, r, r, n).transform(np.c_[u, w, d, np.array(p, float) + d * l0])


def boite(c, axes, dims):
    """Boîte centrée en c, axes unitaires en colonnes."""
    return M.Manifold.cube(tuple(dims), True).transform(np.c_[np.array(axes, float).T, np.array(c, float)])


def _touche(o, F):
    return [n for n, _, _ in commun_mm3(o, F)]


def _incline(d, a, k):
    d = np.array(d, float) / np.linalg.norm(d); u = np.cross(d, (1, 0, 0) if abs(d[0]) < 0.9 else (0, 1, 0)); u /= np.linalg.norm(u); w = np.cross(d, u); b = 2 * math.pi * k / 12
    return d * math.cos(math.radians(a)) + (u * math.cos(b) + w * math.sin(b)) * math.sin(math.radians(a))


def acces(p, d, vis, L, F):
    """Meilleur outil pour la vis (p = appui de la tête, d = vers l'extérieur) ; None si aucun. -> (outil, remarque, ce qui gêne)"""
    dt, ht = TETES[vis]; d = np.array(d, float) / np.linalg.norm(d); h = np.array(p, float) + d * ht
    sortie = _touche(cylindre(p, d, dt / 2 - 0.05, 0.05, ht + L + 1), F)      # la vis doit pouvoir sortir en entier
    if sortie:
        return None, "la vis ne peut pas entrer dans son trou", sortie
    gene = []
    libre = not _touche(cylindre(p, d, dt / 2 - 0.05, 0.05, 60), F)
    rq = "" if libre else "vis à poser avec une pince ou un tournevis aimanté"
    for nom, lame, dm, lm, dmain in TOURNEVIS:
        t = _touche(cylindre(h, d, 1.5, 0.05, lame) + cylindre(h, d, dm / 2, lame, lame + lm), F)
        if not t:
            m = _touche(cylindre(h, d, dmain / 2, lame + lm, lame + lm + 50), F)
            if not m:
                return nom, rq, []
            t = [q + " (main)" for q in m]
        gene += [q for q in t if q not in gene]
    for k in range(12):                                                     # embout à boule incliné de 15 degrés
        e = _incline(d, 15, k)
        if not _touche(cylindre(h, e, 1.5, 0.3, 60) + cylindre(h, e, 6, 60, 100), F) and not _touche(cylindre(h, e, 20, 100, 150), F):
            return "tournevis à boule, incliné 15°", rq, gene
    dc, court, long_ = CLE[vis]
    if not _touche(cylindre(h, d, dc / 2, 0.05, court), F):
        u = np.cross(d, (1, 0, 0) if abs(d[0]) < 0.9 else (0, 1, 0)); u /= np.linalg.norm(u); w = np.cross(d, u)
        ok = [not _touche(cylindre(h + d * court, u * math.cos(b) + w * math.sin(b), dc / 2, 0, long_, 12), F) for b in np.radians(np.arange(0, 360, 15))]
        suite = mx = 0
        for q in ok + ok:
            suite = suite + 1 if q else 0; mx = max(mx, suite)
        if mx * 15 >= 75:                                                   # 60 degrés de course + reprise
            return "clé coudée seulement", f"secteur libre {min(360, mx * 15)}°", gene
    return None, rq, gene


def prises(c, n, u, F, nom):
    """Branche la fiche : course 8 mm le long de n, tenue aux doigts, à la pince ou poussée. c = pied de la fiche."""
    c, n, u = (np.array(q, float) for q in (c, n, u)); w = np.cross(n, u); H = 6.1
    if nom in F:                                                            # la prise du servo reçoit la fiche : ses contacts ne la gênent pas
        F = {**F, nom: F[nom] - boite(c + n * 10, (u, w, n), (10.3, 6.0, 20.0))}
    f = boite(c + n * (H / 2 + 0.05), (u, w, n), (9.8, 5.5, H - 0.1))
    for k in range(int(COURSE / PAS) + 1):
        t = _touche(f.translate(tuple(n * k * PAS)), F)
        if t:
            return None, t
    gene = []
    for outil, ep, la, lg, prise in (("doigts", 12.0, 14.0, 55.0, 4.0), ("pince à becs", 2.5, 5.0, 45.0, 3.0)):
        for a, b, da, nomf in ((u, w, 5.0, "grandes faces"), (w, u, 10.0, "petits côtés")):      # mors de part et d'autre selon b
            o = None
            for s in (-1, 1):
                j = boite(c + n * (H - prise + lg / 2 + 0.1) + b * s * (da / 2 + ep / 2 + 0.05), (a, b, n), (la, ep, lg)); o = j if o is None else o + j
            t = []
            for k in (0, 4, 8):
                t += _touche(o.translate(tuple(n * k)), F)
            if not t:
                return f"{outil} ({nomf})", gene
            gene += [q for q in t if q not in gene]
    if not _touche(cylindre(c + n * H, n, 1.5, 0.1, 60), F):
        return "poussée au tournevis seulement (retrait en tirant sur les fils)", gene
    return None, gene


def passe_trou(trou, F, dims=(10.0, 5.0, 10.0)):
    """La fiche nue passe-t-elle dans l'ouverture (x0, x1, y0, y1, z0, z1), traversée selon Z ? -> volume commun mini"""
    x0, x1, y0, y1, z0, z1 = trou; best = (1e9, None); F = {n: m ^ cube(x0 - 12, x1 + 12, y0 - 12, y1 + 12, z0, z1) for n, m in F.items()}
    for i in range(3):
        a, b, c = dims[i], dims[(i + 1) % 3], dims[(i + 2) % 3]
        for r in range(0, 180, 10):
            for dx in np.arange(-1.5, 1.6, 0.5):
                for dy in np.arange(-1.0, 1.1, 0.25):
                    q = M.Manifold.cube((a, b, z1 - z0 + c), True).rotate((0, 0, r)).translate(((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, (z0 + z1) / 2))
                    v = sum(t[1] for t in commun_mm3(q, F))
                    if v < best[0]:
                        best = (v, f"section {a} x {b}, tournée de {r}°")
                    if v == 0:
                        return best
    return best


# ------------------------------------------------------------------ trous et vis, lus dans les pièces
def cylindres(s, cones=False):
    """Alésages (ou cônes intérieurs) : [(diamètre, axe unitaire, point de l'axe à t = 0, t0, t1, angle)]"""
    d = {}
    for f in s.Faces():
        if f.geomType() != ("CONE" if cones else "CYLINDER"):
            continue
        a = BRepAdaptor_Surface(f.wrapped); g = a.Cone() if cones else a.Cylinder(); r = g.RefRadius() if cones else g.Radius()
        if r > 5.5:
            continue
        o = g.Axis().Direction(); l = g.Axis().Location(); D_ = np.array([o.X(), o.Y(), o.Z()]); P = np.array([l.X(), l.Y(), l.Z()])
        D_ = -D_ if D_[np.argmax(abs(D_))] < 0 else D_
        u0, u1, v0, v1 = f._uvBounds(); n, p = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2); w = np.array(p.toTuple()) - P; w = w - (w @ D_) * D_
        if w @ np.array(n.toTuple()) > 0:                                 # face extérieure
            continue
        t = [np.array(q.toTuple()) @ D_ for q in f.Vertices()]
        if not t:
            continue
        c = P - (P @ D_) * D_; d.setdefault((round(2 * r, 2), tuple(np.round(D_, 3) + 0.0), tuple(np.round(c, 2) + 0.0)), []).append([min(t), max(t), math.degrees(u1 - u0), D_, c])
    r = []
    for (dia, _, _), L in d.items():
        g = []; ax, c = L[0][3:]
        for t0, t1, a in sorted(q[:3] for q in L):
            if g and t0 < g[-1][1] + 0.3:
                g[-1][1] = max(g[-1][1], t1); g[-1][2] += a
            else:
                g.append([t0, t1, a])
        r += [(dia, np.array(ax), np.array(c), *q) for q in g]
    return r


@lru_cache(None)
def trous_de(n):
    return cylindres(S(n))


def meme_axe(a, b, tol=0.12):
    return abs(abs(a[1] @ b[1]) - 1) < 1e-4 and np.linalg.norm(a[2] - b[2] * np.sign(a[1] @ b[1])) < tol if a[1] @ b[1] > 0 else False


PIECES_VIS = ["bassin", "platine", "chaise_cou", "support_cartes", "coque_avant", "coque_arriere", "trappe_batterie", "cale_2x850", "cou", "tete_socle", "tete_capot", "tete_visage"]
SERVOS_VIS = ["servo_lacet_G", "servo_lacet_D", "servo_cou", "servo_tete"]
# (pièce serrée, pièce qui reçoit) : (nom, longueur écrite dans les README, None = non écrite)
FAMILLES = {("platine", "bassin"): ("platine sur bassin", 8), ("platine", "support_cartes"): ("support des cartes", 8), ("chaise_cou", "platine"): ("chaise du cou", 8),
            ("coque_avant", "platine"): ("coques", 6), ("coque_arriere", "platine"): ("coques", 6), ("adaptateur_carte", "support_cartes"): ("FE-URT-2", 8),
            ("pi_carte", "support_cartes"): ("Pi Zero", 8), ("imu_carte", "platine"): ("IMU", 4), ("bassin", "servo_lacet_G"): ("servo de lacet G", 6),
            ("bassin", "servo_lacet_D"): ("servo de lacet D", 6), ("chaise_cou", "servo_cou"): ("servo du cou", 6), ("tete_socle", "servo_tete"): ("servo de la tête", 6),
            ("tete_socle", "tete_capot"): ("capot de tête", 10), ("cou", "servo_cou"): ("cou sur palonniers de tangage", 6), ("cou", "servo_tete"): ("cou sur palonnier de lacet", 6)}


def _anneau(p, d, r0, r1, t0, t1):
    f = lambda r: cq.Solid.makeCylinder(r, t1 - t0, V(*(p + d * t0)), V(*d))
    return f(r1).cut(f(r0))


@lru_cache(None)
def _vis_reelles():
    return visserie({})


def visserie(sup=None):
    """[dict] une vis par alésage récepteur qui a un passage en face. sup : {nom: forme} remplace une pièce (autotest)."""
    if sup is None:
        return _vis_reelles()
    forme = lambda n: sup.get(n) or S(n); tr = lambda n: cylindres(sup[n]) if n in sup else trous_de(n)
    P, R, seuls = [], [], []
    for n in PIECES_VIS:
        for h in tr(n):
            if h[5] < 285: continue
            if h[0] in (3.4, 2.3): P.append((n, h))
            elif h[0] == INS or (n in ("support_cartes", "platine") and h[0] in (2.75, 2.7, 1.8)): R.append((n, h))
    for n in SERVOS_VIS:
        R += [(n, h) for h in tr(n) if h[0] in (2.5, 1.5) and h[5] > 285 and h[4] - h[3] < 6]
    P += [("adaptateur_carte", h) for h in tr("adaptateur_carte") if h[0] == 3.0] + [("pi_carte", h) for h in tr("pi_carte") if h[0] == 2.7]
    vis, pris = [], set()
    for r, h in R:
        cand = []
        for i, (n, g) in enumerate(P):
            if n != r and (n, r) in FAMILLES and meme_axe(h, g):
                ec = max(g[3] - h[4], h[3] - g[4])
                if ec < 6: cand.append((ec, i, n, g))
        if r == "platine" and h[0] == 1.8:
            cand.append((0, None, "imu_carte", (2.4, h[1], h[2], h[4], h[4] + 0.1, 360)))
        if not cand:
            if not r.startswith("servo"): seuls.append((r, "trou sans vis en face", h))
            continue
        _, i, n, g = min(cand, key=lambda q: q[0]); pris.add(i)
        s = 1 if (g[3] + g[4]) > (h[3] + h[4]) else -1; d = h[1] * s; t_r = h[4] if s > 0 else -h[3]      # d : vers l'extérieur ; t compté le long de d
        t_p = g[4] if s > 0 else -g[3]; typ = "M3" if g[0] in (3.4, 3.0) else "M2"; dt, ht = TETES[typ]
        if n == "imu_carte":
            seat = float(np.max([S("imu_carte").BoundingBox().zmax]))
        else:
            z = forme(n).intersect(_anneau(h[2], d, g[0] / 2 + 0.15, dt / 2 - 0.05, t_p - 0.8, t_p + 1.2)); q = [np.array(V_.toTuple()) @ d for V_ in z.Vertices()]; seat = max(q)
        jeu = 0.0 if n == "imu_carte" else float(min(np.array(V_.toTuple()) @ d for V_ in forme(n).intersect(_anneau(h[2], d, g[0] / 2 + 0.15, dt / 2 - 0.05, t_r - 0.5, seat)).Vertices())) - t_r
        fam, L = FAMILLES[(n, r)]
        rec = "insert" if h[0] == INS else "palonnier" if r.startswith("servo") and h[0] == 2.5 else "boîtier servo" if r.startswith("servo") else "plastique"
        # logement de la tête : alésage plus large, de même axe, au-dessus de l'appui
        lg = [q for q in (tr(n) if n in PIECES_VIS else []) if q[0] > g[0] + 0.5 and q[0] <= 8 and meme_axe(h, q) and (q[4] if s > 0 else -q[3]) > seat + 0.05 and (q[3] if s > 0 else -q[4]) < seat + 1.0]
        vis.append(dict(famille=fam, type=typ, serre=n, recoit=r, d=d, p=h[2] + d * seat, seat=seat, t_r=t_r, ep=seat - t_r, prof=h[4] - h[3], d_trou=h[0], jeu=jeu, passage=g[0], rec=rec, L=L,
                        logement=max((q[0] for q in lg), default=None), prof_log=max(((q[4] if s > 0 else -q[3]) for q in lg), default=seat) - seat, axe=h[2]))
    seuls += [(n, "passage sans trou en face", g) for i, (n, g) in enumerate(P) if i not in pris and n in PIECES_VIS]
    return vis, seuls


def fond(v, F):
    """Longueur libre devant la pointe à partir de la face du trou qui reçoit : première matière (toutes pièces) dans l'axe."""
    r = min(DIAM[v["type"]], v["d_trou"]) / 2 - 0.08 if v["rec"] != "insert" else 1.45
    c = cylindre(v["axe"], v["d"], r, v["t_r"] - 25, v["t_r"] - 0.05, 32); best, qui = 25.0, "rien avant 25 mm"
    lo, hi = bb(c)
    for n, f in F.items():
        l, h = bb(f)
        if (lo < h).all() and (l < hi).all():
            i = c ^ f
            for k in i.decompose():
                if k.volume() < 0.02: continue
                t = v["t_r"] - float((k.to_mesh64().vert_properties[:, :3] @ v["d"]).max())
                if t < best and not (t < 0.1 and n == v["serre"]): best, qui = t, n
    return best, qui


def engage(v, L, libre):
    """(prise, fond libre) pour une longueur de vis L."""
    pt = L - v["ep"]; cap = {"insert": INSERT_LONG if v["prof"] > 5.5 else INSERT_COURT}.get(v["rec"], v["prof"])
    return max(0.0, min(pt, cap)), libre - pt


PROF_SERVO = 5.0      # profondeur des trous M2 du boîtier du STS3215, mesurée le 01/01/2027


def exigence(v):
    return {"insert": SEUILS["prise_insert"], "plastique": SEUILS["prise_autotaraudee"] * DIAM[v["type"]], "boîtier servo": SEUILS["prise_autotaraudee"] * 2.0}.get(v["rec"], 2.0)


def meilleure(v, libre):
    ok = [(L, *engage(v, L, libre)) for L in COMMERCE[v["type"]]]; e = exigence(v); b = [q for q in ok if q[1] >= e - 1e-6 and q[2] >= SEUILS["fond_de_trou"] - 1e-6]
    if v["L"] and any(q[0] == v["L"] for q in b):
        return next(q for q in b if q[0] == v["L"])
    if v["rec"] == "palonnier" and b:
        return b[0]
    return max(b, key=lambda q: (round(q[1], 1), -q[0])) if b else None


# ------------------------------------------------------------------ contrôle 8 : visserie
@lru_cache(None)
def scene():
    F = {n: G(n) for n in PIECES_VIS if n not in ("cale_2x850",)}; F.update(D(*SERVOS_VIS, "equerre_lacet_G", "equerre_lacet_D", "cale_2x850", "batterie_1", "batterie_2"))
    F.update({n: G(n) for n in commun.electronique() if not n.startswith("imu_vis") and not any(k in n for k in ("roulis", "tangage", "genou", "cheville"))}); return F


@lru_cache(None)
def fils():
    r = {}
    for n, s in commun.cables().items():
        try: r["câble " + n] = man(s, 0.1, 0.3)
        except Exception: pass
    return r


def cote_vis(vis=None, F=None):
    vis = vis or visserie()[0]; F = F or scene(); R = []; grp = {}
    for v in vis:
        v["libre"], v["qui"] = fond(v, F); v["mieux"] = meilleure(v, v["libre"]); grp.setdefault((v["famille"], v["rec"], v["type"], round(v["ep"], 1), round(v["libre"], 1)), []).append(v)
    for (fam, rec, typ, ep, lib), g in grp.items():
        v = g[0]; ou = "; ".join(str(tuple(q["p"].round(1).tolist())) for q in g); m = v["mieux"]; L = v["L"]
        ob = f"{len(g)} x {typ} {fam} ({rec})"; det = f"serré {v['ep']:.2f} mm, trou {v['prof']:.1f} mm, matière à {v['libre']:.1f} mm ({v['qui']}), en {ou}"
        if rec == "boîtier servo":
            Lu = L or 6; pr, fo = min(Lu - v["ep"], PROF_SERVO), v["ep"] + PROF_SERVO - Lu; det = f"serré {v['ep']:.2f} mm, trou {PROF_SERVO:.0f} mm mesuré sur le servo, en {ou}"
            R.append(Resultat("", "vis", ob, f"prise, M2x{Lu} (README)", round(pr, 2), "mm", exigence(v), ">=", "calculé", det)); R.append(Resultat("", "vis", ob, f"fond libre, M2x{Lu} (README)", round(fo, 2), "mm", SEUILS["fond_de_trou"], ">=", "calculé", det)); continue
        Lu = L or (m[0] if m else COMMERCE[typ][2]); p, f = engage(v, Lu, v["libre"]); src = "README" if L else "non écrite, essai"
        R.append(Resultat("", "vis", ob, f"prise, {typ}x{Lu} ({src})", round(p, 2), "mm", exigence(v) if rec != "palonnier" else 2.0, ">=", "calculé" if rec != "palonnier" else "supposé", det + (" ; critère propre aux palonniers (4 filets)" if rec == "palonnier" else "")))
        R.append(Resultat("", "vis", ob, f"fond libre, {typ}x{Lu} ({src})", round(f, 2), "mm", SEUILS["fond_de_trou"], ">=", "calculé", det))
        R.append(Resultat("", "vis", ob, "longueurs du commerce qui conviennent", 1 if m else 0, "", 1, ">=", "calculé", f"conseil : {typ}x{m[0]} (prise {m[1]:.1f}, fond {m[2]:.1f})" if m else "aucune : " + ", ".join(f"x{q} prise {engage(v, q, lib)[0]:.1f} fond {engage(v, q, lib)[1]:.1f}" for q in COMMERCE[typ][1:5])))
    for (fam, typ, lg, pl), g in _groupe(vis, lambda v: (v["famille"], v["type"], v["logement"], round(v["prof_log"], 1))).items():
        dt, ht = TETES[typ]; ou = "; ".join(str(tuple(q["p"].round(1).tolist())) for q in g)
        if lg:
            R.append(Resultat("", "tête", f"{len(g)} x {typ} {fam}", "jeu au diamètre du logement", round(lg - dt, 2), "mm", 2 * SEUILS["jeu_fixe"], ">=", "calculé", f"logement Ø{lg}, tête Ø{dt} (cote supposée), en {ou}" + (" ; les jambes déjà montées ont la même cote Ø5,5" if lg == 5.5 else "")))
        noyee = fam in ("coques", "capot de tête", "chaise du cou", "servo de la tête")
        R.append(Resultat("", "tête", f"{len(g)} x {typ} {fam}", "dépassement de la tête", round(max(0.0, ht - pl), 2), "mm", 0.05 if noyee else None, "<=" if noyee else None, "calculé", f"logement profond de {pl:.1f} mm, tête {ht} mm"))
    for (fam, typ, pa), g in _groupe([v for v in vis if v["serre"] != "imu_carte"], lambda v: (v["famille"], v["type"], v["passage"])).items():
        R.append(Resultat("", "passage", f"{len(g)} x {typ} {fam}", "jeu au diamètre du passage", round(pa - DIAM[typ], 2), "mm", SEUILS["jeu_fixe"], ">=", "supposé" if fam in ("FE-URT-2", "Pi Zero") else "calculé", f"passage Ø{pa} dans {g[0]['serre']}"))
    for (fam, j, d), g in _groupe(vis, lambda v: (v["famille"], round(v["jeu"], 2), tuple(np.sign(v["d"].round(2))))).items():
        R.append(Resultat("", "appui", f"{len(g)} x {g[0]['type']} {fam}", "vide sous la pièce serrée", j, "mm", JEU_APPUI, "<=", "calculé", f"plastique réellement sous la tête : {g[0]['ep'] - j:.2f} mm, en " + "; ".join(str(tuple(q["p"].round(1).tolist())) for q in g)))
    for v in vis:
        L = v["L"] or (v["mieux"][0] if v["mieux"] else 6); dt, ht = TETES[v["type"]]; v["corps"] = cylindre(v["p"], v["d"], DIAM[v["type"]] / 2 - 0.02, -L, 0); v["tete"] = cylindre(v["p"], v["d"], dt / 2, 0.02, ht)
        O = {n: f for n, f in {**F, **fils()}.items() if n not in (v["serre"], v["recoit"]) and not n.startswith("imu")}
        t = [(n, round(x, 1), round(e, 2)) for o in ("corps", "tete") for n, x, e in commun_mm3(v[o], O)]
        gap = min([(v["tete"].min_gap(f, 1.0), n) for n, f in O.items()] + [(v["corps"].min_gap(f, 1.0), n) for n, f in O.items() if not n.startswith("câble")], default=(1.0, "")) if not t else (0.0, t[0][0])
        v["gap"], v["touche"] = gap, t
    for (fam, rec, typ), g in _groupe(vis, lambda v: (v["famille"], v["rec"], v["type"])).items():
        q = min(g, key=lambda v: v["gap"][0]); n = sum(v["gap"][0] < SEUILS["jeu_fixe"] for v in g)
        R.append(Resultat("", "vis voisines", f"{len(g)} x {typ} {fam} ({rec})", "jeu avec servo, carte, câble, pièce", round(q["gap"][0], 2), "mm", SEUILS["jeu_fixe"], ">=", "calculé", f"au plus près : {q['gap'][1]} en {tuple(q['p'].round(1).tolist())}" + (f" ; {n} vis sur {len(g)}" if n else "") + (f" ; traverse {q['touche']}" if q["touche"] else "") + " (1 = au moins 1 mm)"))
    return R


def _groupe(l, cle):
    g = {}
    for q in l: g.setdefault(cle(q), []).append(q)
    return g


def inserts(sup=None):
    r = []
    for n in PIECES_VIS:
        for h in (cylindres(sup[n]) if sup and n in sup else trous_de(n)):
            if h[0] == INS and h[5] > 285:
                r.append((n, h, INSERT_LONG if h[4] - h[3] > 5.5 else INSERT_COURT))
    return r


def coniques(noms=PIECES_VIS, sup=None):
    """Cônes intérieurs dans l'axe d'un alésage de vis."""
    r = []
    for n in noms:
        s = (sup or {}).get(n) or S(n); axes = [h for h in cylindres(s) if h[0] in (1.8, 2.3, 2.6, 2.7, 2.75, 3.4, INS) and h[5] > 285]
        for c in cylindres(s, True):
            if any(meme_axe(c, a) for a in axes): r.append((n, c))
    return r


def lire_nomenclature():
    """Quantités écrites dans les 2 README."""
    a = open(os.path.join(commun.CAD, "corps", "README.md"), encoding="utf8").read(); b = open(os.path.join(commun.CAD, "tete", "README.md"), encoding="utf8").read()
    f = lambda t, r: sum(int(q) for q in re.findall(r, t))
    r = {"insert M3x5,7": f(a, r"- (\d+) inserts laiton M3 × 5,7") + f(b, r"(\d+) inserts M3 × 5,7"), "insert M3x4": f(a, r"- (\d+) inserts \*\*courts\*\* M3 × 4"),
         "M3 corps x8": f(a, r"- (\d+) × M3×8 :") + f(a, r"autotaraudées \(avant-trous Ø2,7\) : (\d+) × M3×8"), "M3 coques x6": f(a, r"- (\d+) × M3×6 :"),
         "M2 IMU": f(a, r"(\d+) × \*\*M2×4\*\*"), "M2 Pi": f(a, r"(\d+) × M2×8"), "M2 servos": f(a, r"- (\d+) × M2×6 :") + f(b, r"(\d+) × M2×6 \(servo"), "M3 capot": f(b, r"(\d+) × M3×10 \(socle"),
         "M3 palonniers": f(b, r"(\d+) × M3×6 \(cou")}
    return r


def compter(vis, ins):
    c = Counter()
    for n, h, l in ins: c["insert M3x5,7" if l == INSERT_LONG else "insert M3x4"] += 1
    for v in vis:
        f = v["famille"]; c["M2 servos" if v["rec"] == "boîtier servo" else "M3 palonniers" if v["rec"] == "palonnier" else "M3 capot" if f == "capot de tête" else "M3 coques x6" if f == "coques" else "M2 IMU" if f == "IMU" else "M2 Pi" if f == "Pi Zero" else "M3 corps x8"] += 1
    return c


def nomenclature(vis, ins, lu=None):
    c, lu = compter(vis, ins), lu or lire_nomenclature()
    return [Resultat("", "nomenclature", k, "quantité dans le modèle", c.get(k, 0), "", lu.get(k, 0), "==", "calculé", f"README : {lu.get(k, 0)}") for k in sorted(set(c) | set(lu))]


def controle_vis():
    vis, seuls = visserie(); ins = inserts(); R = nomenclature(vis, ins)
    R.append(Resultat("", "nomenclature", "trous de vis", "trous sans vis ou vis sans trou", len(seuls), "", 0, "==", detail="; ".join(f"{n} : {t}, Ø{h[0]} en {tuple((h[2] + h[1] * h[3]).round(1).tolist())}" for n, t, h in seuls)))
    nl = sorted({v["famille"] for v in vis if v["L"] is None}); R.append(Resultat("", "nomenclature", "README", "familles de vis sans longueur écrite", len(nl), "", 0, "==", detail=", ".join(nl)))
    k = coniques(); R.append(Resultat("", "trou conique", "toutes les pièces", "cônes dans l'axe d'une vis", len(k), "", 0, "==", detail="; ".join(f"{n} Ø{c[0]} en {tuple((c[2] + c[1] * c[3]).round(1).tolist())}" for n, c in k)))
    for (n, l, p), g in _groupe(ins, lambda q: (q[0], q[2], round(q[1][4] - q[1][3], 2))).items():
        R.append(Resultat("", "insert", f"{len(g)} x M3x{l} {n}", "profondeur du trou Ø4", p, "mm", l + 0.5, ">=", "calculé", "ouverture en " + "; ".join(str(tuple((h[2] + h[1] * (h[4] if (n != "tete_capot" and abs(h[1][2]) > .5) or h[1] @ (h[2] + h[1] * h[4]) > 0 and n != "tete_capot" else h[3])).round(1).tolist())) for _, h, _ in g)))
    R += cote_vis(vis)
    return R, vis


# ------------------------------------------------------------------ contrôle 7 : montage
_R = []


def note(etape, objet, grandeur, valeur, unite="", seuil=None, sens=None, nature="simulé", detail="", verdict=""):
    _R.append(Resultat("", etape, objet, grandeur, valeur, unite, seuil, sens, nature, detail, verdict=verdict))


def essai(etape, objet, mobile, fixes, points, pivot=(0, 0, 0), ax=(0, 1, 0), info=False, rq=""):
    F = fixes if isinstance(fixes, dict) else D(*fixes)
    try:
        p = trajet(mobile, F, points, pivot, ax)
    except Exception as e:
        note(etape, objet, "volume commun maxi du trajet", None, "mm3", 0.0, "<=", detail=f"{type(e).__name__} : {e}", verdict="NON EXÉCUTÉ"); return None
    v, d = p["volume"], rq
    if v:
        try: x = exact(p)
        except Exception as e: x, d = None, d + f" ; noyau CAO en échec ({type(e).__name__}), valeur du maillage gardée"
        if x is not None: v = x
        d = f"{p['mobile']} contre {p['avec']} en {tuple(p['ou'])}, pénétration maxi du trajet {p['mm']:.2f} mm, position (dx, dy, dz, angle) = {p['q']} ; " + d
    note(etape, objet, "volume commun maxi du trajet", round(float(v), 2), "mm3", None if info else 0.0, None if info else "<=", detail=d); return p


def visser(etape, vis, scenes, info=False, rq=""):
    """scenes : [(nom de pose, transformation des vis ou None, obstacles)] ; garde la pose la plus commode pour chaque vis."""
    rang = {"tournevis": 0, "tournevis long 100": 1, "tournevis long 150": 2, "tournevis à boule, incliné 15°": 3, "clé coudée seulement": 4, None: 9}; res = []
    for v in vis:
        L = v["L"] or (v.get("mieux") or [6])[0]; best = None
        for nom, T, F in scenes:
            p, d = v["p"], v["d"]
            if T is not None: p, d = T[:, :3] @ p + T[:, 3], T[:, :3] @ d
            o, r, g = acces(p, d, v["type"], L, F); k = rang[o] + (0.5 if r and o != "clé coudée seulement" else 0)
            if best is None or k < best[0]: best = (k, o, r, g, nom)
            if k == 0: break
        res.append((v, best))
    for (o, r, _), g in _groupe(res, lambda q: (q[1][1], q[1][2], () if q[1][1] else tuple(q[1][3][:3]))).items():
        v, b = g[0]; ob = f"{len(g)} x {v['type']} {v['famille']}"
        note(etape, ob, "accès de l'outil (1 = oui)", 0 if o is None else 1, "", None if info else 1, None if info else ">=", detail=f"{o or 'AUCUN outil'}" + (f", {r}" if r else "") + (f", pose {b[4]}" if b[4] else "") + (f", gêné par {', '.join(b[3][:4])}" if b[3] else "") + f" ; en {'; '.join(str(tuple(q['p'].round(1).tolist())) for q, _ in g)}" + (f" ; {rq}" if rq else ""))
    return res


def brancher(etape, objet, cle, F, info=False, servo=""):
    c, n, u = cle; o, g = prises(c, n, u, F, servo)
    note(etape, objet, "branchement, course 8 mm (1 = oui)", 0 if o is None else 1, "", None if info else 1, None if info else ">=", detail=f"{o or 'IMPOSSIBLE'}" + (f", gêné par {', '.join(g[:4])}" if g else "") + f" ; prise en {tuple(round(float(q), 1) for q in c)}")
    return o


# trajets trouvés par recherche dans le plan XZ (dx, dy, dz, angle autour de Y) ; à refaire si les pièces changent
T_SERVO = [(0, 0, 0, 0), (0, 0, 1.5, -1), (0, 0, 2.3, -2.5), (.2, 0, 2.6, -4), (.4, 0, 3, -5.25), (.5, 0, 3.25, -6), (.75, 0, 3.5, -6.5), (1.5, 0, 4.25, -8), (2.5, 0, 5.25, -10), (3.5, 0, 6.25, -12), (5, 0, 6.25, -12), (7, 0, 8, -12), (10, 0, 8, -12), (10, 0, 14, -8), (12, 0, 28, 0)]
T_TRAPPE = [(0, 0, 0, 0), (0, 0, 0, -4), (0, 0, 1, -10), (-1, 0, 2, -20), (-1, 0, 3, -25), (-1.5, 0, 5, -30), (-3, 0, 8, -35), (-10, 0, 10, -40), (-35, 0, 10, -40)]


def cube(x0, x1, y0, y1, z0, z1):
    return M.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def fleche(m, F, points, pivot, sens, pas=0.05, maxi=4.0, depart=0.0):
    """Déplacement mini (mm) de la languette m vers `sens` pour suivre le trajet sans toucher ; depart < 0 : mesure aussi la place en trop."""
    d = np.array(sens, float); f = depart
    for a, b in zip(points, points[1:]):
        a, b = np.array(a, float), np.array(b, float); n = max(1, math.ceil(np.linalg.norm((b - a)[:3]) / PAS + abs(b - a)[3] / 1.0))
        for k in range(n + 1):
            q = m.transform(pose(a + (b - a) * k / n, pivot))
            while f < maxi and commun_mm3(q.translate(tuple(d * f)), F): f += pas
    return round(f, 2)


def servo_sans_tetons(bague=True):
    """Servo du cou dont les saillies au-delà des 2 faces de palonnier sont enlevées ; bague=True garde le bossage du palonnier libre (côté droit)."""
    import tete
    m = G("servo_cou"); y0 = tete.Y_FOU - (0.62 if bague else 0.0); r = m ^ cube(-200, 200, tete.Y_FOU + 0.01, tete.Y_PAL - 0.01, -10, 300)
    return r + (G("servo_cou") ^ cube(11.5, 18.5, y0, tete.Y_FOU + 0.02, 86.5, 93.5)) if bague else r


def controle_montage(vis):
    import composants as Q
    _R.clear(); par = _groupe(vis, lambda v: v["famille"]); x, _, z = AXE()
    ada, pi, imu, alim = electro("adaptateur"), electro("pi_"), ["imu_carte", "imu_puce"], electro("alim"); cartes = ada + pi + imu
    # --- corps 1 : inserts, pièce seule
    e = "corps 1"
    for (n, l), g in _groupe(inserts(), lambda q: (q[0], q[2])).items():
        ko = []
        for _, h, _ in g:
            s = -1 if n == "tete_capot" else 1
            if n == "platine" and abs(h[1][2]) < 0.5: s = 1 if (h[2] + h[1] * h[4])[:2] @ (h[1][:2]) > 0 and abs(h[4]) > abs(h[3]) else -1
            p = h[2] + h[1] * (h[4] if s > 0 else h[3]); d = h[1] * s; t = _touche(cylindre(p, d, 2.5, 0.05, 30) + cylindre(p, d, 9.0, 30, 100), D(n))
            if t: ko.append(tuple(p.round(1).tolist()))
        note("tête 1" if n == "tete_capot" else e, f"{len(g)} inserts M3x{l} {n}", "inserts hors d'accès du fer", len(ko), "", 0, "==", detail="panne Ø5 x 30 puis corps Ø18 (supposé), pièce seule" + (f" ; {ko}" if ko else ""))
    # --- corps 2 : jambes
    e = "corps 2"
    essai(e, "jambe gauche entière par le dessous", JG, ["bassin"], droit((0, 0, -1), 60)); essai(e, "jambe droite, la gauche en place", JD, ["bassin", *JG], droit((0, 0, -1), 60))
    essai(e, "servo de lacet seul", ["servo_lacet_G"], ["bassin"], droit((0, 0, -1), 60))
    visser(e, par["servo de lacet G"] + par["servo de lacet D"], [("", None, D("bassin", *JG, *JD))])
    # --- corps 3 : cartes
    e = "corps 3"
    carte = {n: G(n) for n in ada if "fil" not in n}
    essai(e, "carte servos sur support, tout droit", carte, ["support_cartes"], droit((0, -1, 0), 25), info=True, rq="trajet droit, pour information")
    essai(e, "carte servos : 5 mm en arrière puis de côté", carte, ["support_cartes"], [(0, 0, 0, 0), (-5, 0, 0, 0), (-5, -28, 0, 0), (-60, -28, 0, 0)])
    visser(e, par["FE-URT-2"], [("", None, D("support_cartes", *ada))], rq="Pi pas encore posé")
    essai(e, "Pi sur support, carte servos déjà vissée", pi, ["support_cartes", *ada], droit((1, 0, 0), 40)); visser(e, par["Pi Zero"], [("", None, D("support_cartes", *ada, *pi))])
    for i, k in enumerate(("fiche_jambe_G", "fiche_jambe_D")):
        a = (33.5, 44.5)[i]; o = {n: G(n) for n in ["support_cartes", *ada, *pi] if n not in ("adaptateur_" + k,)}
        brancher(e, k + " sur la carte servos", ((_c().URT_X1 - a, _c().URT_Y - 1.6 - 3.2, _c().URT_Z0 + 39.6), (0, 0, 1), (1, 0, 0)), o)
    essai(e, "support équipé sous la platine", ["support_cartes", *ada, *pi], ["platine"], droit((0, 0, -1), 60)); visser(e, par["support des cartes"], [("", None, D("platine", "support_cartes", *ada, *pi))])
    essai(e, "IMU par le dessus", imu, ["platine", "support_cartes", *ada, *pi], droit((0, 0, 1), 40)); visser(e, par["IMU"], [("", None, D("platine", "support_cartes", *cartes))])
    # --- corps 4
    e = "corps 4"
    for n in alim:
        if "condensateur" not in n and "regulateur" not in n: essai(e, n[5:], [n], ["platine", "support_cartes", *cartes, *[q for q in alim if q != n]], droit((0, 0, 1), 40))
    v, s = passe_trou((-39.0, -30.2, -10.85, 10.85, 0, 8), D("bassin")); note(e, "fiche 5264 par la fente arrière du bassin", "volume commun mini", round(v, 2), "mm3", 0.0, "<=", detail=s)
    # --- corps 5 : platine équipée
    e = "corps 5"; dessous = ["bassin", *JG, *JD]; bloc = ["platine", "support_cartes", *cartes]
    for k, (cl, nm) in {"G_2": ((1, 1), "gauche, vers roulis"), "D_1": ((-1, -1), "droit, vers roulis"), "G_1": ((1, -1), "gauche, vers carte"), "D_2": ((-1, 1), "droit, vers carte")}.items():
        o = {n: G(n) for n in dessous + bloc}
        for q in ("G_1", "G_2", "D_1", "D_2"):
            if q != k: o["fiche_lacet_" + q] = G("fiche_lacet_" + q)
        brancher(e, f"servo de lacet {nm}, par l'ouverture de la platine", Q.LACET[cl], o, servo="servo_lacet_" + k[0])
    fl = ["fiche_lacet_G_2", "fiche_lacet_D_1"]
    for i, c_ in enumerate(((1, 1), (-1, -1))): brancher(e, f"servo de lacet {('gauche', 'droit')[i]}, vers roulis, AVANT la platine", Q.LACET[c_], D(*dessous), servo="servo_lacet_" + "GD"[i])
    tv = {f"têtes de vis {f}": _union([v["corps"] + v["tete"] for v in par[f]]) for f in ("FE-URT-2", "Pi Zero", "IMU", "support des cartes")}
    essai(e, "platine équipée dans le bassin, sans les vis", bloc, [*dessous, *fl], droit((0, 0, 1), 60), rq="fiches lacet-roulis déjà branchées")
    for f, m in tv.items(): essai(e, f"platine équipée : {f}", {f: m}, [*dessous, *fl], droit((0, 0, 1), 20))
    visser(e, par["platine sur bassin"], [("", None, D(*dessous, *bloc))])
    rg = [n for n in alim if "regulateur" in n]; essai(e, "régulateur, après les 8 vis", rg, [*dessous, *bloc], [(0, 0, 0, 0), (0, -1, 1, 0), (0, -2, 3, 0), (0, -2, 40, 0)], rq="coques enlevées, fils déjà passés dans la platine"); bloc = bloc + rg
    cd = [n for n in alim if "condensateur" in n]; essai(e, "condensateur, après les 8 vis", cd, [*dessous, *bloc], [(0, 0, 0, 0), (0, 1, 2, 0), (0, 1, 40, 0)], rq="coques enlevées"); bloc = bloc + cd
    # --- tête 1 à 5 (sur l'établi)
    e = "tête 1"; essai(e, "servo de lacet dans le socle", ["servo_tete"], ["tete_socle"], droit((0, 0, 1), 50))
    M2T = par["servo de la tête"]; av = [v for v in M2T if v["p"][0] < 30]; ar = [v for v in M2T if v["p"][0] > 30]
    visser(e, M2T, [("", None, D("tete_socle", "servo_tete"))], rq="cou absent")
    visser(e, av, [(f"lacet {l}°", None, {**D("tete_socle", "servo_tete"), "cou": G("cou").transform(rot((0, 0, 1), -l, (x, 0, 0)))}) for l in range(-90, 91, 15)], info=True, rq="démontage : cou déjà posé, tête tournée")
    e = "tête 2"; u = (math.sin(math.radians(6)), 0, math.cos(math.radians(6)))
    essai(e, "visage et œil dans la rainure du socle", ["tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet"], ["tete_socle", "servo_tete"], droit(u, 60))
    essai(e, "capot, incliné de 6° comme le visage", ["tete_capot"], ["tete_socle", "servo_tete", "tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet"], droit(u, 40)); visser(e, par["capot de tête"], [("", None, D(*TT))], rq="tête seule")
    e = "tête 3"; essai(e, "cou sur le palonnier de lacet", ["cou"], TT, droit((0, 0, -1), 40)); PL = par["cou sur palonnier de lacet"]; PT = par["cou sur palonniers de tangage"]
    visser(e, PL, [("", None, D("cou", *TT))], rq="cou pas encore sur le servo de tangage")
    e = "tête 4"; tq = {n: G(n) for n in TT + ["cou"]}
    brancher(e, "servo de tête, capot déjà posé (ordre interdit par le README)", Q.TETE[-1], tq, info=True, servo="servo_tete"); brancher(e, "servo de tête, capot enlevé", Q.TETE[-1], {n: m for n, m in tq.items() if n != "tete_capot"}, servo="servo_tete")
    v, s = passe_trou((x - 26, x - 16.5, -7, 7, 130, 141), D("tete_socle", "servo_tete")); note(e, "fiche 5264 par le trou arrière du socle", "volume commun mini", round(v, 2), "mm3", 0.0, "<=", detail=s)
    e = "tête 5"
    essai(e, "étrier sur le servo, vis centrale du palonnier gauche en place", ["cou"], ["servo_cou"], [(0, 0, 0, 0), (0, -0.2, 0, 0), (0, -0.2, 45, 0)], info=True, rq="ordre interdit par le README : la tête de vis centrale (1,5 mm) et le bossage du palonnier droit (0,6 mm) dépassent des faces")
    sans = {"servo sans vis centrale": servo_sans_tetons(True)}; GL = [(0, 0, 0, 0), (0, -0.65, 0, 0), (0, -0.65, 45, 0)]
    essai(e, "étrier sur le servo, vis centrale gauche enlevée, décalé de 0,65 mm", ["cou"], sans, GL, rq="remettre la vis centrale ensuite par le trou Ø6,5 du bras")
    for nom, sv in (("tel quel", G("servo_cou")), ("vis centrale gauche enlevée", servo_sans_tetons(True))):
        g_ = fleche(G("cou") ^ cube(-100, 100, 5, 60, 0, 113), {"s": sv}, droit((0, 0, 1), 16), (0, 0, 0), (0, 1, 0), depart=-1.6); d_ = fleche(G("cou") ^ cube(-100, 100, -60, -5, 0, 113), {"s": sv}, droit((0, 0, 1), 16), (0, 0, 0), (0, -1, 0), depart=-1.6); o_ = max(0.0, g_ + d_)
        note(e, f"écartement de l'étrier, servo {nom}", "somme des 2 bras", round(o_, 2), "mm", detail=f"flexion à part ; bras gauche {g_:+.2f}, bras droit {d_:+.2f} (négatif = place en trop) ; effort environ {160 * o_ / 2:.0f} N par bras (E = 1800 MPa, bras de 30 x 7,5 mm, supposé)")
    visser(e, PT, [("tête montée", None, {**tq, **D("servo_cou")})], rq="sur l'établi, servo hors de la chaise")
    # --- corps 6 : chaise
    e = "corps 6"; piv = (x, 0, z)
    essai(e, "servo du cou dans la chaise, tout droit", ["servo_cou"], ["chaise_cou"], droit((0, 0, 1), 28), info=True, rq="trajet droit, pour information"); essai(e, "servo du cou dans la chaise, incliné jusqu'à 12°", ["servo_cou"], ["chaise_cou"], T_SERVO, piv, rq="meilleur trajet trouvé")
    pire, bon = 0, []
    for t in range(-40, 56, 19):
        p = trajet({"cou": tete_bouge(["cou"], t)["cou"]}, D("chaise_cou"), T_SERVO, piv); pire = max(pire, p["volume"]); bon += [t] if not p["volume"] else []
    note(e, "cou déjà sur le servo, même trajet", "positions du cou sans contact", len(bon), "", 1, ">=", detail=f"tangages libres : {bon}")
    p = [trajet(tete_bouge(["cou", *TT], t), D("chaise_cou"), T_SERVO, piv)["volume"] for t in (0, 40)]; note(e, "cou et tête déjà sur le servo, même trajet", "volume commun mini", round(min(p), 2), "mm3", 0.0, "<=", detail="meilleur tangage parmi 0 et 40")
    ang = range(-40, 56, 5)
    visser(e, par["servo du cou"], [(f"cou à {t}°", None, {**D("chaise_cou", "servo_cou"), **tete_bouge(["cou"], t)}) for t in ang], rq="sur l'établi, cou monté")
    visser(e, par["servo du cou"], [(f"cou à {t}°", None, {**D("chaise_cou", "servo_cou"), **tete_bouge(["cou", *TT], t)}) for t in ang], rq="sur l'établi, cou et tête montés")
    v, s = passe_trou((-26.9, -16.3, -50.3, -44.1, 43, 48), D("platine")); note(e, "fiche 5264 par la fente du flanc droit (câble du cou)", "volume commun mini", round(v, 2), "mm3", 0.0, "<=", detail=f"meilleure position : {s} ; fente 10,6 x 6,2, coins arrondis")
    corps5 = [*dessous, *bloc, "fiche_lacet_G_1", "fiche_lacet_G_2", "fiche_lacet_D_1", "fiche_lacet_D_2"]
    essai(e, "chaise + servo + cou sur les poteaux", ["chaise_cou", "servo_cou", "cou"], corps5, droit((0, 0, 1), 40)); base = [*corps5, "chaise_cou", "servo_cou"]
    ch = par["chaise du cou"]; B = D(*base)
    visser(e, ch, [(f"cou à {t}°", None, {**B, **tete_bouge(["cou"], t)}) for t in ang], rq="cou monté, sans la tête")
    visser(e, ch, [(f"tangage {t}°, lacet {l}°", None, {**B, **tete_bouge(["cou", *TT], t, l)}) for t in (0, 55, 40, -40, -20, 20) for l in (0, 90)], rq="cou et tête montés")
    k = [(t, *prises(*Q.COU[-1], {**B, **tete_bouge(["cou"], t)}, "servo_cou")) for t in range(-40, 56, 19)]; ok = [q for q in k if q[1]]; g = min(k, key=lambda q: len(q[2]))
    note(e, "fiche du servo du cou, chaise posée, coques absentes", "branchement, course 8 mm (1 = oui)", int(bool(ok)), "", 1, ">=", detail=f"{ok[0][1]}, cou à {[q[0] for q in ok]}°" if ok else f"gêné par {g[2]}")
    p = trajet({"fiche_cou": G("fiche_cou")}, D("chaise_cou"), T_SERVO, piv); note(e, "servo entré dans la chaise, fiche déjà branchée", "volume commun maxi du trajet", round(p["volume"], 2), "mm3", detail=f"{p['ou']} {p['q'] if p['pose'] is not None else ''}")
    # --- corps 7 : coques
    e = "corps 7"; B7 = [*base, "fiche_cou"]
    for nom, extra in (("cou seul", ["cou"]), ("cou et tête", ["cou", *TT])):
        for t in (0,):
            essai(e, f"coque arrière d'abord, {nom}", ["coque_arriere"], {**D(*B7), **tete_bouge(extra, t)}, droit((-1, 0, 0), 80)); essai(e, f"puis coque avant, {nom}", ["coque_avant"], {**D(*B7, "coque_arriere"), **tete_bouge(extra, t)}, droit((1, 0, 0), 80))
    cq_ = par["coques"]; C7 = D(*B7, "coque_avant", "coque_arriere"); visser(e, cq_, [("", None, {**C7, **tete_bouge(["cou", *TT])})])
    # tête posée à la fin, corps fermé
    e = "tête à la fin"; piedM = TT[:1] + TT[2:]
    R_ = lambda t: rot((0, 1, 0), t, piv); C8 = {**{n: m for n, m in C7.items() if n != "servo_cou"}, **sans}
    essai(e, "cou et tête assemblés sur l'établi, étrier glissé sur le servo, corps fermé", ["cou", *TT], C8, GL, rq="vis centrale gauche du palonnier enlevée")
    visser(e, PT, [(f"tangage {t}°", R_(t), {**C7, **tete_bouge(["cou", *TT], t)}) for t in (-40, 0, 55, -20, 20)], rq="corps fermé, tête montée")
    essai(e, "tête (capot absent) sur le cou déjà en place", piedM, {**C7, **D("cou")}, droit((0, 0, 1), 40))
    visser(e, PL, [(f"tangage {t}°", R_(t), tete_bouge(["cou", *piedM], t) | D("servo_cou")) for t in range(-40, 56, 19)], info=True, rq="ordre interdit par le README : étrier déjà sur le servo de tangage")
    visser(e, PT, [(f"tangage {t}°", R_(t), {**B, **tete_bouge(["cou", *TT], t)}) for t in (-40, 0, 55)], info=True, rq="démontage du cou, coques enlevées, chaise en place")
    brancher(e, "servo de tête, capot absent, robot monté", Q.TETE[-1], {**C7, **D("cou", *piedM)}, servo="servo_tete"); essai(e, "capot sur le robot monté", ["tete_capot"], {**C7, **D("cou", *piedM)}, droit(u, 40))
    vc = par["capot de tête"]; Rl = lambda t, l: _compose(R_(t), rot((0, 0, 1), l, (x, 0, 0)))
    visser(e, vc, [(f"tangage {t}°, lacet {l}°", Rl(t, l), {**C7, **tete_bouge(["cou", *TT], t, l)}) for t in (-40, 0, 55) for l in (-90, 90, 0)], rq="robot fermé ; il faut pouvoir tourner cou et tête à la main")
    # --- corps 8 : batterie et trappe
    e = "corps 8"; plein = [*B7, "coque_avant", "coque_arriere", "cou"]
    verrou = {s: G("cale_2x850") ^ cube(-39.5, 4.8, *sorted((s * 31.0, s * 37)), 0, 60) for s in (1, -1)}
    for c, ba in (("cale_2x850", ["batterie_1", "batterie_2"]), ("cale_titan", ["batterie_titan"])):
        raide = G(c) - cube(-39.6, 4.8, 31.3, 37, 0, 60) - cube(-39.6, 4.8, -37, -31.3, 0, 60)
        essai(e, f"{c} et batterie, verrous à part", {c + " (sans verrous)": raide, **({b: G(b) for b in ba} if ba[0] != "batterie_titan" else {"batterie titan": man(list(commun.batteries("titan").values())[0])})}, plein, droit((-1, 0, 0), 90))
    f = max(fleche(verrou[s], D("platine", "coque_arriere"), droit((-1, 0, 0), 40), (0, 0, 0), (0, -s, 0)) for s in (1, -1)); L = 5.0 + 12.0
    note(e, "verrous de la cale", "flèche nécessaire par patte", f, "mm", detail=f"languette {_c().EP_VERROU:.1f} mm, libre sur {L:.0f} mm jusqu'au cran : déformation {150 * _c().EP_VERROU * f / L ** 2:.1f} % (poutre encastrée, supposé)")
    note(e, "pincer les pattes de la cale", "place pour le bout du doigt, côté paroi", round(36.6 - 31.4, 1), "mm", nature="calculé", detail="entre la patte (|y| = 31,4) et la paroi du logement (36,6) ; un bout de doigt fait 8 à 12 mm : à la pointe des ongles, à essayer")
    tr = G("trappe_batterie"); pa = {s: tr ^ cube(-37.4, 0, *sorted((s * 30, s * 40)), 0, 99) for s in (1, -1)}; ra = tr - cube(-37.4, 0, 30, 40, 0, 99) - cube(-37.4, 0, -40, -30, 0, 99)
    for y in (-13, 0, 13): ra = ra - cube(-40.46, -39, y - 1.2, y + 1.2, 42, 46.6)
    F8 = {**D(*plein, "cale_2x850", "batterie_1", "batterie_2")}; pt = (-41, 0, 42)
    essai(e, "trappe basculée, pattes et nervures à écraser à part", {"trappe (sans pattes)": ra}, F8, T_TRAPPE, pt)
    f = max(fleche(pa[s], D("platine", "coque_arriere", "bassin"), T_TRAPPE, pt, (0, -s, 0)) for s in (1, -1)); L = 44.6 - 32.8 - 2.4
    note(e, "pattes de la trappe", "flèche nécessaire par patte", f, "mm", detail=f"patte 1,4 mm, libre sur {L:.1f} mm environ : déformation {150 * 1.4 * f / L ** 2:.1f} % (poutre encastrée, supposé)")
    # --- démontage et accès
    e = "accès"; tout = {**D(*plein, "cale_2x850", "batterie_1", "batterie_2", "trappe_batterie", *TT)}
    o = {n: m for n, m in tout.items() if n != "adaptateur_usb_c"}
    c = np.array([8.3 + _c().URT_X1 - 21.8, 1.75 + _c().URT_Y - 5.0, 3.3]); f = boite(c + (0, 0, -15.0), np.eye(3), (12.0, 6.5, 30.0)) + boite(c + (0, 0, 3.0), np.eye(3), (8.3, 2.6, 6.0))
    t = [q for k in range(0, 9) for q in _touche(f.translate((0, 0, -k)), o)]; mq = next((k / 10 for k in range(80) if not _touche(f.translate((0, 0, -k / 10)), o)), None); note(e, "USB-C de la carte servos, robot complet, par le dessous", "obstacles", len(set(t)), "", 0, "==", detail=f"surmoulage 12 x 6,5 x 30 (supposé), entre les jambes en position neutre ; {sorted(set(t))} ; il manque {mq} mm pour enfoncer la fiche à fond")
    sd = {"carte SD": G("pi_carte_sd")}
    reste = [n for n in tout if n != "pi_carte_sd"]; p = trajet(sd, D(*reste), droit((0, 1, 0), 18)); note(e, "carte SD, robot complet", "volume commun maxi", round(p["volume"], 1), "mm3", detail=f"bloquée par {p['avec']}" if p["volume"] else "libre")
    p = trajet(sd, D(*[n for n in bloc if n != "pi_carte_sd"]), droit((0, 1, 0), 18)); note(e, "carte SD, platine équipée sortie du bassin", "volume commun maxi", round(p["volume"], 1), "mm3", 0.0, "<=", detail=f"{p['avec']}")
    B2 = {**D(*base), **tete_bouge(["cou", *TT], 0)}
    visser(e, par["platine sur bassin"], [(f"tangage {t}°, lacet {l}°", None, {**D(*base), **tete_bouge(["cou", *TT], t, l)}) for t in (0, 55, -40, 30) for l in (0, 90)], info=True, rq="démontage de la platine avec chaise, cou et tête dessus, coques enlevées")
    essai(e, "platine avec chaise, servo et cou, sortie d'un bloc", [*bloc, "chaise_cou", "servo_cou", "cou"], [*dessous, *fl], droit((0, 0, 1), 60), rq="fiches lacet-roulis en place ; débrancher avant les 2 fiches carte-lacet")
    for i, (cl, nm) in enumerate({(1, -1): "gauche, vers carte", (-1, 1): "droit, vers carte"}.items()):
        ow = {n: G(n) for n in base + ["cou"] if n != ("fiche_lacet_G_1", "fiche_lacet_D_2")[i]}; brancher(e, f"débrancher servo de lacet {nm}, chaise en place", Q.LACET[cl], ow, info=True, servo="servo_lacet_" + "GD"[i])
    return list(_R)


def _union(l):
    o = l[0]
    for m in l[1:]: o = o + m
    return o


def _compose(a, b):
    return np.c_[a[:, :3] @ b[:, :3], a[:, :3] @ b[:, 3] + a[:, 3]]


def controles():
    try:
        R, vis = controle_vis()
    except Exception as e:
        return [Resultat("", "visserie", "toutes les vis", "contrôle interrompu", None, detail=f"{type(e).__name__} : {e}", verdict="NON EXÉCUTÉ")]
    try:
        return R + controle_montage(vis)
    except Exception as e:                                                  # ce qui suit l'erreur n'a pas tourné : ne pas le compter comme bon
        return R + list(_R) + [Resultat("", "montage", "étapes suivantes", "contrôle interrompu", None, detail=f"{type(e).__name__} : {e}", verdict="NON EXÉCUTÉ")]


# ------------------------------------------------------------------ défauts volontaires
def autotest():
    T = []; c = _c(); W = lambda n: cq.Workplane(obj=S(n))
    # trajet bouché : ergot dans la poche du servo ; cas sain : le même trajet sans ergot
    erg = {"bassin": man(W("bassin").union(c.boite(-20, -10, 11.5, 14.5, 8, 12)).val())}
    T.append(("trajet bouché (ergot de 2 mm dans la poche d'un servo)", trajet(["servo_lacet_G"], erg, droit((0, 0, -1), 60))["volume"] > 0))
    T.append(("cas sain : le même trajet sans ergot n'est pas signalé", trajet(["servo_lacet_G"], D("bassin"), droit((0, 0, -1), 60))["volume"] == 0))
    vis, _ = visserie(); F = scene(); v = next(q for q in vis if q["famille"] == "platine sur bassin"); s = dict(v)
    B = D("bassin", "platine"); couv = {**B, "couvercle": man(c.boite(-60, 60, -60, 60, 60, 62).val())}
    T.append(("vis inaccessible (plaque 13 mm au-dessus)", acces(v["p"], v["d"], "M3", 8, couv)[0] is None)); T.append(("cas sain : vis dégagée, tournevis normal", acces(v["p"], v["d"], "M3", 8, B)[0] == "tournevis"))
    s["L"] = 12; r = [q.juge() for q in cote_vis([dict(s)], F)]; T.append(("vis trop longue (M3x12 dans la platine)", any("fond libre" in q.grandeur and q.verdict == "ÉCHEC" for q in r)))
    s["L"] = 4; r = [q.juge() for q in cote_vis([dict(s)], F)]; T.append(("vis trop courte (M3x4 dans la platine)", any("prise" in q.grandeur and q.verdict == "ÉCHEC" for q in r)))
    s["L"] = 8; r = [q.juge() for q in cote_vis([dict(s)], F) if q.controle == "vis"]; T.append(("cas sain : M3x8 dans la platine n'est pas signalée", all(q.verdict == "OK" for q in r)))
    # tête qui dépasse : logement de la coque rebouché de 1,5 mm
    k = next(q for q in vis if q["famille"] == "coques" and q["serre"] == "coque_avant"); sup = {"coque_avant": W("coque_avant").union(cq.Workplane(obj=_anneau(k["axe"], k["d"], 1.7, 3.15, k["seat"] - 0.1, k["seat"] + 1.5))).val()}
    k = next(q for q in visserie(sup)[0] if q["famille"] == "coques" and np.allclose(q["d"], k["d"])); r = [q.juge() for q in cote_vis([k], F)]; T.append(("tête de vis qui dépasse de la coque", any("dépassement" in q.grandeur and q.verdict == "ÉCHEC" for q in r)))
    # trou conique : fraisure de 90 degrés dans la chaise
    x, y = c.POTEAUX_COU[0]; fr = W("chaise_cou").cut(cq.Workplane(obj=cq.Solid.makeCone(1.7, 3.0, 1.3, V(x, y, c.Z_CHAISE + 0.7), V(0, 0, 1)))).val()
    T.append(("trou conique dans la chaise", bool(coniques(["chaise_cou"], {"chaise_cou": fr})))); T.append(("cas sain : aucun trou conique dans la chaise réelle", not coniques(["chaise_cou"])))
    # insert manquant : un trou d'insert du bassin rebouché
    px, py = c.VIS_PLATINE[0]; bo = W("bassin").union(c.cyl(px, py, 36, 44, 4.4)).val(); sup = {"bassin": bo}
    r = [q.juge() for q in nomenclature(visserie(sup)[0], inserts(sup))]; T.append(("insert manquant dans la nomenclature", any(q.objet == "insert M3x5,7" and q.verdict == "ÉCHEC" for q in r) and len(visserie(sup)[1]) > 0))
    fi = {**D("tete_socle", "servo_tete", "tete_visage")}; import composants as Q
    T.append(("fiche impossible à brancher (bloc 5 mm au-dessus)", prises(*Q.TETE[-1], {**fi, "bloc": man(c.boite(0, 60, -20, 20, 178, 182).val())}, "servo_tete")[0] is None)); T.append(("cas sain : fiche dégagée", prises(*Q.TETE[-1], fi, "servo_tete")[0] is not None))
    return T


if __name__ == "__main__":
    commun.principal("montage", controles, autotest)
