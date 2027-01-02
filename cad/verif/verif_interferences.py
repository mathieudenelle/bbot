"""Contrôles 4, 5, 6 : interférences en position neutre, jeux, mouvement du cou, de la tête et des hanches.

Méthode : filtre par boîtes, puis maillages (volumes par manifold3d, distances par FCL, erreur mesurée par
erreur_maillage() et annoncée +/- 0,05 mm), puis noyau CAO exact sur la zone découpée autour du point trouvé dès qu'un cas est serré ou se croise.
Une exception du noyau donne "NON EXÉCUTÉ", jamais OK.   python verif_interferences.py [--autotest] [--tout]"""
import itertools
import os
import sys
import time
from functools import cached_property

import cadquery as cq
import fcl
import manifold3d
import numpy as np

import commun as c
from commun import V, SEUILS, Resultat

FLECHE, FLECHE_P = (0.02, 0.1), (0.005, 0.05)      # finesse demandée (mm, rad) : composants ; pièces imprimées et objets d'essai
ERR = 0.05                        # erreur sur une distance entre 2 maillages ; erreur_maillage() la mesure sur les faces courbes
NUAGE = 2.0 / 3 ** 0.5 + 0.8 * 3 ** 0.5      # triangles de 2 mm au plus, puis un seul point par cube de 0,8 mm
# Les jeux sont donnés à 0,01 mm près, sous l'erreur de mesure : 0,1996 au noyau exact pour 0,2 dessiné n'est pas un défaut.
PROCHE = 0.8                      # au-delà, une paire fixe n'est pas mesurée plus finement
MODULE = "interferences"


# ------------------------------------------------------------------ objets
class Objet:
    """cache=True seulement pour les objets de l'inventaire : un objet modifié par l'autotest ne doit pas relire un ancien maillage."""
    def __init__(self, nom, nature, forme, groupe="fixe", cache=False):
        self.nom, self.nature, self.forme, self.groupe, self.cache = nom, nature, forme, groupe, cache

    @cached_property
    def maille(self):
        k = FLECHE_P if self.nature == "piece" else FLECHE
        f = os.path.join(c.CACHE, c.empreinte(), f"maille_{self.nom}_{k[0]}_{k[1]}.npz") if self.cache else None
        if f and os.path.exists(f):
            z = np.load(f); return z["v"], z["t"], bool(z["ok"])
        from OCP.BRepTools import BRepTools
        BRepTools.Clean_s(self.forme.wrapped)                      # un maillage déjà présent, d'une autre finesse, laisserait des fentes entre les faces
        m = c.maille(self.forme, *k)
        if not m.is_volume:
            m.fix_normals()
        r = np.asarray(m.vertices, float), np.asarray(m.faces, np.int32), bool(m.is_volume)
        if f and r[2]:
            os.makedirs(os.path.dirname(f), exist_ok=True); t = f"{f}.{os.getpid()}.tmp.npz"; np.savez(t, v=r[0], t=r[1], ok=r[2]); os.replace(t, f)
        return r

    @cached_property
    def bornes(self):
        """Boîte du maillage : le calcul de commun.bornes sur la forme exacte est lent et serait refait à chaque paire."""
        v = self.maille[0]; return np.c_[v.min(0) - ERR, v.max(0) + ERR].ravel()

    @cached_property
    def bvh(self):
        v, t, _ = self.maille; b = fcl.BVHModel(); b.beginModel(len(v), len(t)); b.addSubModel(v, t); b.endModel(); return b

    @cached_property
    def nuage(self):
        """Points de la surface tels que toute la surface est à moins de NUAGE mm d'un point."""
        import trimesh
        v, t, _ = self.maille; p, _ = trimesh.remesh.subdivide_to_size(v, t, 2.0, max_iter=12); _, i = np.unique(np.round(p / 0.8), axis=0, return_index=True); return p[i]

    @cached_property
    def plein(self):
        v, t, ok = self.maille
        m = manifold3d.Manifold(manifold3d.Mesh64(vert_properties=v, tri_verts=t.astype(np.uint64)))      # en simple précision, des sommets proches se confondent
        if not ok or m.status() != manifold3d.Error.NoError:
            raise ValueError(f"maillage de {self.nom} non étanche")
        return m


def decoupe(s, q):
    b = cq.Solid.makeBox(q[1] - q[0], q[3] - q[2], q[5] - q[4], V(q[0], q[2], q[4]))
    k = s.intersect(b)
    return k if k and k.Volume() > 1e-9 else None


def zone(a, b, d):
    p, q = c.bornes(a), c.bornes(b)
    return [(max(x, y) - d if k % 2 == 0 else min(x, y) + d) for k, (x, y) in enumerate(zip(p, q))]


def volume_exact(a, b, q=None):
    """Volume commun au noyau exact, sur la zone commune. Rend (volume, [(centre, volume)])."""
    q = q or zone(a, b, 0.5)
    if any(q[2 * k] >= q[2 * k + 1] for k in range(3)):
        return 0.0, []
    if a.Volume() > b.Volume():
        a, b = b, a
    a = decoupe(a, q)
    if a is None:
        return 0.0, []
    if len(b.Faces()) > 60 and len(a.Faces()) > 60:
        b = decoupe(b, q)
        if b is None:
            return 0.0, []
    i = a.intersect(b); s = [(tuple(round(x, 1) for x in k.Center().toTuple()), k.Volume()) for k in i.Solids()] if i else []
    return sum(v for _, v in s), sorted(s, key=lambda k: -k[1])


def distance_maille(a, b, ta=None, tb=None):
    """(distance, point sur a, point sur b) ; <= 0 si les surfaces se coupent."""
    r = fcl.DistanceResult()
    d = fcl.distance(fcl.CollisionObject(a.bvh, ta or fcl.Transform()), fcl.CollisionObject(b.bvh, tb or fcl.Transform()), fcl.DistanceRequest(enable_nearest_points=True), r)
    return d, np.array(r.nearest_points[0]), np.array(r.nearest_points[1])


def distance_exacte(a, b, p=None, r=2.0):
    """Distance exacte ; avec p, seulement dans un cube de demi-côté r autour de p (le minimum y a été trouvé par maillage)."""
    q = [p[k // 2] + (-r if k % 2 == 0 else r) for k in range(6)] if p is not None else zone(a, b, 1.0)
    a, b = decoupe(a, q), decoupe(b, q)
    return None if a is None or b is None else a.distance(b)


def lit(p):
    return "(" + ", ".join(f"{x:.1f}" for x in p) + ")"


# ------------------------------------------------------------------ inventaire
JAMBE_FICHES = ("fiche_roulis", "fiche_tangage", "fiche_genou", "fiche_cheville")
JAMBE_CABLES = ("bus_roulis", "bus_tangage", "bus_genou")
SERVOS_CORPS = ("servo_lacet_G", "servo_lacet_D", "servo_cou", "servo_tete")


def scinde_servo(nom):
    """(boîtier, palonniers) : les 2 palonniers tournent avec la pièce menée, le boîtier non. Coupe dans le repère du servo de lacet gauche."""
    import corps
    s = c.jambes()["servo_lacet_D" if nom == "servo_lacet_D" else "servo_lacet_G"]; y = -corps.Y_LACET if nom == "servo_lacet_D" else corps.Y_LACET
    o = cq.Solid.makeCylinder(10.4, 4.55, V(0, y, -2), V(0, 0, 1)).fuse(cq.Solid.makeCylinder(10.4, 2.5, V(0, y, 34.25), V(0, 0, 1)))
    r = [s.cut(o), s.intersect(o)]
    if nom == "servo_cou":
        r = [k.moved(corps.servo_cou_loc()) for k in r]
    if nom == "servo_tete":
        r = [k.rotate(V(0, 0, 0), V(0, 0, 1), 180).translate(V(corps.COU_X, y, corps.COU_Z + corps.REHAUSSE + 44.0)) for k in r]
    return r


def inventaire():
    import composants as Q
    L = [Objet(n, "piece", c.piece(n), "cou" if n in c.MOBILE_COU else "tete" if n in c.MOBILE_TETE else "fixe") for n in c.CORPS + c.TETE]
    for n in SERVOS_CORPS:
        b, p = scinde_servo(n)
        L += [Objet(n, "composant", b, "tete" if n == "servo_tete" else "fixe"),
              Objet("palonniers" + n[5:], "composant", p, {"servo_cou": "cou", "servo_tete": "cou"}.get(n, n[-1]))]
    for n, s in c.electronique().items():
        L.append(Objet(n, "jambe" if n.startswith(JAMBE_FICHES) else "composant", s, "tete" if n == "fiche_tete" else "fixe"))
    for g, w in (("adaptateur", Q.fiches_adaptateur()), ("pi", Q.fiches_pi()), ("imu", Q.imu())):
        L += [Objet(f"{g}_{n}", "reserve", s.val()) for n, s, col in w if not col]      # place des fils, absente de commun.electronique()
    for n, v in (("cou", Q.COU[-1]), ("tete", Q.TETE[-1]), *((f"lacet_{'G' if s > 0 else 'D'}_{(k + 3) // 2}", v) for (s, k), v in Q.LACET.items())):
        L.append(Objet("coude_fiche_" + n, "reserve", Q.fiche(*v, h0=6.1, h1=6.2).val(), "tete" if n == "tete" else "fixe"))      # fiche à ras de la prise, 6 mm en tout pour plier les fils (mesuré) : c'est déjà le volume de la fiche, 0 à 6,1
    for m in ("2x850", "titan"):
        L += [Objet(f"{m}_{n}", "composant", s) for n, s in c.batteries(m).items()]
    for n, s in c.cables().items():
        L.append(Objet(n, "jambe" if n.startswith(JAMBE_CABLES) else "cable", s))
    L += [Objet(n, "jambe", s) for n, s in c.jambes().items() if n not in SERVOS_CORPS]
    for o in L:
        o.cache = True
        if o.nom == "bus_cou_bras": o.groupe = "cou"
        if o.nom == "bus_tete": o.groupe = "tete"
    return {o.nom: o for o in L}


def erreur_maillage(o, n=3):
    """Plus grand écart mesuré entre les n plus grands triangles de chaque face courbe et la surface exacte (mm)."""
    k, e = FLECHE_P if o.nature == "piece" else FLECHE, 0.0
    o.forme.mesh(*k)
    for f in o.forme.Faces():
        if f.geomType() == "PLANE":
            continue
        v, t = f.tessellate(*k); T = np.array([p.toTuple() for p in v])[np.array(t)]; a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        e = max([e] + [f.distance(cq.Vertex.makeVertex(*T[i].mean(0))) for i in np.argsort(-a)[:n]])
    return e


# ------------------------------------------------------------------ ce qui est voulu, une ligne par paire, avec l'endroit du source
# volume maximal admis (mm3), raison, source ; dépasser le maximum est un ÉCHEC
_BR = "3 broches de la prise dans sa fiche"
SERRAGES = {
    ("platine", "trappe_batterie"): (0.35, "cran des 2 pattes : 0,75 mm de serrage voulu, c'est la patte 8 retenue au contre-essai ; seuil d'origine gardé", "corps.platine (cran des pattes), corps.trappe (b)"),
    **{(s, f): (17.0, _BR, "composants.LACET / COU / TETE") for s, f in (
        ("servo_lacet_G", "fiche_lacet_G_1"), ("servo_lacet_G", "fiche_lacet_G_2"), ("servo_lacet_D", "fiche_lacet_D_1"),
        ("servo_lacet_D", "fiche_lacet_D_2"), ("servo_cou", "fiche_cou"), ("servo_tete", "fiche_tete"))},
    **{(f, k): (m, "fils dans leur propre fiche", "cables.json, extrémité du câble") for f, k, m in (
        ("adaptateur_fiche_jambe_G", "bus_carte_lacet_G", 12), ("adaptateur_fiche_jambe_D", "bus_carte_lacet_D", 12), ("fiche_lacet_G_1", "bus_carte_lacet_G", 1),
        ("fiche_lacet_G_2", "bus_lacet_roulis_G_haut", 1), ("fiche_lacet_D_1", "bus_lacet_roulis_D_haut", 1), ("fiche_lacet_D_2", "bus_carte_lacet_D", 1), ("fiche_cou", "bus_servo_cou", 4), ("fiche_tete", "bus_tete", 4),
        ("fiche_roulis_1_G", "bus_lacet_roulis_G", 2), ("fiche_roulis_1_D", "bus_lacet_roulis_D", 2), ("pi_connecteurs_broches_3_a_26", "serie_pi_carte", 1),
        ("pi_connecteurs_broches_3_a_26", "alim_pi_5V", 1), ("pi_connecteurs_broches_3_a_26", "imu_pi", 1))},
    **{("adaptateur_bornier", k): (1.6, "fil dans le bornier", "cables.json, extrémité du câble") for k in ("bat_plus", "bat_moins", "alim_regulateur", "fils_condensateur")},
    ("adaptateur_uart", "serie_pi_carte"): (0.2, "fils soudés sur les broches UART", "cables.json, extrémité du câble"),
    ("alim_regulateur_5V", "alim_regulateur"): (0.1, "fil soudé au régulateur", "cables.json, extrémité du câble"),
    ("alim_regulateur_5V", "alim_pi_5V"): (0.1, "fil soudé au régulateur", "cables.json, extrémité du câble"),
}
# câbles d'un même faisceau : se touchent seulement à leur bout commun (moins de RAYON_BOUT mm d'une extrémité) ; ailleurs, c'est un croisement
RAYON_BOUT = 6.0
BOUTS = {frozenset(p): r for p, r in (
    (("bus_carte_lacet_D", "bus_cou_bas"), "départ du Y vers le cou (CABLAGE.md, schéma)"), (("bus_cou_bas", "bus_servo_cou"), "Y du cou"),
    (("bus_cou_bas", "bus_cou_boucle"), "Y du cou"), (("bus_servo_cou", "bus_cou_boucle"), "Y du cou"), (("bus_cou_bras", "bus_cou_boucle"), "même câble"),
    (("bus_cou_bras", "bus_tete_boucle"), "même câble"), (("bus_tete", "bus_tete_boucle"), "même câble"),
    (("bus_lacet_roulis_G_haut", "bus_lacet_roulis_G"), "même câble"), (("bus_lacet_roulis_D_haut", "bus_lacet_roulis_D"), "même câble"),
    (("bat_plus", "alim_regulateur"), "même borne"), (("bat_moins", "alim_regulateur"), "même bornier"), (("bat_plus", "bat_moins"), "même bornier"),
    (("bat_plus", "fils_condensateur"), "même bornier"), (("bat_moins", "fils_condensateur"), "même bornier"), (("alim_regulateur", "fils_condensateur"), "même bornier"))}
# contacts ou jeux faibles voulus : direction de l'appui ("z", "x", "lat" = toute direction horizontale, "*"), raison, source.
# Un jeu faible dans une autre direction que l'appui reste jugé.
APPUIS = {
    ("bassin", "platine"): ("z", "platine vissée sur le bassin", "corps.platine z0 = Z_BASSIN"),
    ("bassin", "trappe_batterie"): ("x", "3 nervures à écraser (0,02 mm au dessin)", "corps.trappe, « 3 nervures à écraser »"),
    ("platine", "support_cartes"): ("z", "support vissé sous la platine", "corps.support_cartes zb = Z_BASSIN"),
    ("platine", "chaise_cou"): ("z", "chaise vissée sur les poteaux", "corps.chaise z0 = Z_CHAISE"),
    ("coque_avant", "coque_arriere"): ("x", "plan de joint des 2 coques, 0,16 mm au dessin", "corps.coques j = 0.08"),
    ("platine", "trappe_batterie"): ("*", "clip", "corps.trappe"),
    ("support_cartes", "adaptateur_carte"): ("y", "carte vissée sur ses 4 plots", "corps.support_cartes, plots en URT_Y"),
    ("support_cartes", "pi_carte"): ("x", "Pi vissé sur ses montants", "corps.support_cartes xf = PI_X - 1.4"),
    ("platine", "imu_carte"): ("z", "carte posée dans son creux", "corps.platine, Z_IMU + 1.8"),
    ("platine", "imu_vis_imu_0"): ("z", "tête de vis en appui sur la carte et la platine", "corps.platine, « 2 têtes de vis M2 »"),
    ("platine", "imu_vis_imu_1"): ("z", "tête de vis en appui sur la carte et la platine", "corps.platine, « 2 têtes de vis M2 »"),
    ("platine", "alim_condensateur"): ("z", "condensateur collé sur la platine", "composants.COND « collé sur la platine »"),
    ("cou", "palonniers_cou"): ("y", "cou vissé sur les 2 palonniers", "tete.Y_PAL, tete.Y_FOU"),
    ("cou", "palonniers_tete"): ("z", "cou vissé sous le palonnier de lacet", "tete.H_COU"),
    ("tete_socle", "tete_capot"): ("z", "plan de joint vissé, 0,1 mm au dessin", "tete.capot, Z_MIL + 0.1"),
    ("tete_visage", "oeil_bague"): ("n", "bague collée sur le visage, 0,05 mm au dessin", "tete.oeil_bague"),
    ("tete_visage", "oeil_pupille"): ("n", "épaulement de la pupille collé derrière le visage", "tete.oeil_pupille"),
    ("oeil_bague", "oeil_pupille"): ("n", "collées", "tete.oeil_bague"),
    ("oeil_pupille", "oeil_reflet"): ("n", "reflet collé dans la pupille, 0,1 mm au fond", "tete.reflet_axe(1.4) et (1.5)"),
    ("servo_lacet_G", "bassin"): ("z", "servo en butée en haut de sa poche", "corps.poche_servo SZ_HAUT + 0.1"),
    ("servo_lacet_D", "bassin"): ("z", "servo en butée en haut de sa poche", "corps.poche_servo SZ_HAUT + 0.1"),
}
MEME = ("adaptateur_", "pi_", "imu_")      # éléments d'une même carte, soudés ou enfichés : pas de contrôle entre eux


def cle(d, a, b):
    return d.get((a, b)) or d.get((b, a))


def meme_ensemble(a, b):
    if any(a.nom.startswith(m) and b.nom.startswith(m) for m in MEME) and "cable" not in (a.nature, b.nature):
        return True
    p = {a.nom, b.nom}
    return any(p == {"servo" + k, "palonniers" + k} for k in ("_cou", "_tete", "_lacet_G", "_lacet_D")) or a.nature == b.nature == "jambe" \
        or p in ({"palonniers_lacet_G", "equerre_lacet_G"}, {"palonniers_lacet_D", "equerre_lacet_D"}) or ({a.nature, b.nature} == {"reserve", "cable"})


def alternatives(a, b):
    m = [("2x850" if "2x850" in n else "titan" if "titan" in n else None) for n in (a.nom, b.nom)]
    return None not in m and m[0] != m[1]


def bouts(nom):
    import json
    global _BOUTS
    if "_BOUTS" not in globals():
        _BOUTS = {n: (np.array(p[0]), np.array(p[-1])) for n, (_, _, p) in json.load(open(os.path.join(c.CAD, "corps", "cables.json"), encoding="utf8")).items()}
    return _BOUTS.get(nom, ())


# ------------------------------------------------------------------ jeux des faces en regard, par direction
def polydata(o):
    import pyvista as pv
    v, t, _ = o.maille; return pv.PolyData(v, np.c_[np.full(len(t), 3), t])


def facettes(a, b, dmax=0.3, n=60000, graine=0):
    """Points de la surface de a en regard d'une face de b (normales opposées, à dmax près) : (points, jeux, normales, aire par point)."""
    z = [(max(x, y) - dmax if k % 2 == 0 else min(x, y) + dmax) for k, (x, y) in enumerate(zip(a.bornes, b.bornes))]
    v, t, _ = a.maille; T = v[t]
    ok = np.all([(T[:, :, k].min(1) <= z[2 * k + 1]) & (T[:, :, k].max(1) >= z[2 * k]) for k in range(3)], 0); T = T[ok]
    if not len(T):
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), 0.0
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(N, axis=1) / 2; N = N / np.maximum(2 * A, 1e-12)[:, None]
    g = np.random.default_rng(graine); i = g.choice(len(T), n, p=A / A.sum()); u = g.random((n, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
    P = T[i, 0] + u[:, :1] * (T[i, 1] - T[i, 0]) + u[:, 1:] * (T[i, 2] - T[i, 0]); Na = N[i]
    k = np.all([(P[:, j] >= z[2 * j]) & (P[:, j] <= z[2 * j + 1]) for j in range(3)], 0); P, Na = P[k], Na[k]
    if not len(P):
        return P, np.zeros(0), Na, A.sum() / n
    pb = polydata(b); cel, Q = pb.find_closest_cell(P, return_closest_point=True)
    vb, tb, _ = b.maille; Tb = vb[tb[cel]]; Nb = np.cross(Tb[:, 1] - Tb[:, 0], Tb[:, 2] - Tb[:, 0]); Nb /= np.maximum(np.linalg.norm(Nb, axis=1), 1e-12)[:, None]
    d = np.linalg.norm(Q - P, axis=1); k = (d < dmax) & ((Na * Nb).sum(1) < -0.94) & ((d < 0.02) | (((Q - P) * Na).sum(1) > 0.94 * d))
    return P[k], d[k], Na[k], A.sum() / n


def jeu_exact_au_point(a, b, p, n):
    """Distance exacte à b du point de la surface exacte de a le plus proche de p : corrige l'erreur du maillage.
    Infini si le point le plus proche de b n'est pas en face (à plus de 25° de la normale n) : c'est alors une autre face."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    q = [p[k // 2] + (-1.5 if k % 2 == 0 else 1.5) for k in range(6)]; a, b = decoupe(a, q), decoupe(b, q)
    if a is None or b is None:
        raise ValueError("faces introuvables au noyau exact")
    x = BRepExtrema_DistShapeShape(cq.Vertex.makeVertex(*map(float, p)).wrapped, cq.Compound.makeCompound(a.Faces()).wrapped).PointOnShape2(1)
    y = BRepExtrema_DistShapeShape(cq.Vertex.makeVertex(x.X(), x.Y(), x.Z()).wrapped, cq.Compound.makeCompound(b.Faces()).wrapped); z = y.PointOnShape2(1)
    return y.Value() if abs(np.dot(n, (z.X() - x.X(), z.Y() - x.Y(), z.Z() - x.Z()))) > 0.9 * y.Value() else np.inf


def direction(n):
    import tete
    x, y, z = np.abs(n).T; f = np.abs(n @ tete.N_VIS) > 0.985
    return np.where(f & (z > 0.05), "n", np.where(z > 0.94, "z", np.where(x > 0.94, "x", np.where(y > 0.94, "y", "oblique"))))


# ------------------------------------------------------------------ position neutre : volume commun et jeu d'une paire
def profondeur(mobile, creux):
    """Plus grande distance dont `mobile` s'enfonce dans `creux` (mm, maillage)."""
    import pyvista as pv
    i = mobile.plein ^ creux.plein
    if i.is_empty():
        return 0.0
    p = np.asarray(i.to_mesh64().vert_properties)[:, :3].astype(float)
    return float(np.abs(pv.PolyData(p).compute_implicit_distance(polydata(creux))["implicit_distance"]).max())


def proches(a, b):
    return np.all(a.bornes[::2] < b.bornes[1::2] + PROCHE) and np.all(b.bornes[::2] < a.bornes[1::2] + PROCHE)


def controle_paire(a, b):
    """Résultats « interférence » et « jeu fixe » d'une paire à la position neutre ([] si elle est loin)."""
    if meme_ensemble(a, b) or alternatives(a, b):
        return []
    try:
        pres = proches(a, b)
    except Exception as e:
        return [Resultat(MODULE, "interférence", f"{a.nom} / {b.nom}", "contrôle de la paire", None, "", verdict="NON EXÉCUTÉ", detail=f"{type(e).__name__} : {e}")]
    if not pres:
        return []
    nom, R = f"{a.nom} / {b.nom}", []
    mou = "cable" in (a.nature, b.nature); res = "reserve" in (a.nature, b.nature)
    type_ = "câble" if mou else "place des fils" if res else "pièce ou composant"
    try:
        d, p, q = distance_maille(a, b); vm = (a.plein ^ b.plein).volume(); v, morceaux, note = 0.0, [], ""
        if vm > 0 or d < ERR:
            v, morceaux = volume_exact(a.forme, b.forme)
            if abs(v - vm) > 0.05 + 0.15 * max(v, vm):          # le noyau peut rendre 0 sans prévenir : la valeur la plus défavorable compte
                note = f"noyau exact {v:.2f}, maillage {vm:.2f} mm3 : désaccord, la plus grande est retenue ; "
                if vm > v:
                    bb = (a.plein ^ b.plein).bounding_box(); morceaux = [(tuple((bb[k] + bb[k + 3]) / 2 for k in range(3)), vm)]; v = vm
        s, bout = cle(SERRAGES, a.nom, b.nom), BOUTS.get(frozenset((a.nom, b.nom)))
        if bout and v:
            E = [e for n in (a.nom, b.nom) for e in bouts(n)]; dedans = [m for m in morceaux if min(np.linalg.norm(e - np.array(m[0])) for e in E) <= RAYON_BOUT]
            vb = sum(m[1] for m in dedans)
            if vb:
                R.append(Resultat(MODULE, "serrage voulu", nom, "volume au bout commun", vb, "mm3", None, None, detail=f"{bout} ; à moins de {RAYON_BOUT:.0f} mm d'une extrémité, en {lit(dedans[0][0])} ; cables.json"))
            morceaux = [m for m in morceaux if m not in dedans]; v = sum(m[1] for m in morceaux)
        v = v if v > SEUILS["bruit_volume"] else 0.0
        ou = "en " + lit(morceaux[0][0]) if morceaux else "près de " + lit(p)
        if s and v:
            R.append(Resultat(MODULE, "serrage voulu", nom, "volume commun", v, "mm3", s[0], "<=", detail=f"{note}{s[1]} ; {ou} ; source : {s[2]}"))
        else:
            if v:
                x, y = (a, b) if a.nature in ("cable", "reserve") or a.forme.Volume() < b.forme.Volume() else (b, a)
                note += f"enfoncement {profondeur(x, y):.2f} mm ; "
            R.append(Resultat(MODULE, "interférence", nom, "volume commun (" + type_ + ")", v, "mm3", SEUILS["volume_commun"], "<=", detail=note + ou))
        if mou or res or v or s or a.groupe != b.groupe or "jambe" in (a.nature, b.nature):
            return R                                               # un câble peut toucher ; les paires mobiles sont jugées avec le mouvement
        if d < SEUILS["jeu_fixe"] + 3 * ERR:
            app, dex = cle(APPUIS, a.nom, b.nom), None
            if d > ERR:
                dex = distance_exacte(a.forme, b.forme, p)
                if dex is None:
                    raise ValueError("distance exacte introuvable au point donné par le maillage")
                d, note = (dex if abs(dex - d) <= ERR else min(d, dex)), f"maillage {d:.3f}, exact local {dex:.3f} ; "
            else:
                d = max(d, 0.0)
            if app and d < SEUILS["jeu_fixe"]:                     # l'appui est admis dans sa direction, le reste de la paire est jugé
                R.append(Resultat(MODULE, "appui voulu", nom, "jeu à l'appui", round(d, 2), "mm", None, None, detail=f"{app[1]} ; source : {app[2]}"))
                P, g, N, aire = facettes(a, b); dr = direction(N); garde = (dr != app[0]) if app[0] != "*" else np.zeros(len(g), bool)
                k = garde & (g < SEUILS["jeu_fixe"] - 0.005)
                w = np.flatnonzero(k); w = w[np.argsort(g[w])]; w = w[np.unique(np.linspace(0, len(w) - 1, 8).astype(int))] if len(w) else w
                n0 = k.sum()
                if k.sum() * aire > 0.3 and g[k].min() > 0.01:     # 8 points du plus serré au moins serré, repris au noyau exact
                    e = np.array([jeu_exact_au_point(a.forme, b.forme, P[i], N[i]) for i in w])
                    if (e >= SEUILS["jeu_fixe"] - 0.005).all(): g[k] = min(e.min(), 0.3); k[:] = False
                    else: g[w] = e; k[:] = False; k[w] = e < SEUILS["jeu_fixe"] - 0.005; aire *= n0 / max(k.sum(), 1)      # seuls les points repris au noyau exact comptent
                if k.sum() * aire > 0.3:                           # moins de 0,3 mm2 : bord d'un arrondi, pas une face
                    j = np.flatnonzero(k)[np.argmin(g[k])]
                    R.append(Resultat(MODULE, "jeu fixe", nom, f"faces en regard ({dr[j]}), hors appui", round(float(g[j]), 2), "mm", SEUILS["jeu_fixe"], ">=", detail=f"en {lit(P[j])} ; environ {k.sum() * aire:.0f} mm2 sous le seuil"))
                else:
                    h = g[garde & ~k]
                    R.append(Resultat(MODULE, "jeu fixe", nom, "faces en regard, hors appui", round(float(h.min()), 2) if len(h) else 0.3, "mm", SEUILS["jeu_fixe"], ">=", detail=f"maillage +/- {ERR}" + ("" if len(h) else " ; aucune autre face à moins de 0,3 mm")))
                return R
            if d < SEUILS["jeu_fixe"] and a.nature == b.nature == "piece":
                P, g, N, aire = facettes(a, b); dr = direction(N); k = g < SEUILS["jeu_fixe"] - 0.005
                note += " ; ".join(f"{(k & (dr == x)).sum() * aire:.1f} mm2 sous le seuil en {x} (mini {g[k & (dr == x)].min():.2f})" for x in ("x", "y", "z", "n", "oblique") if (k & (dr == x)).sum() * aire > 0.3) or "contact ponctuel ou sur une arête"
        R.append(Resultat(MODULE, "jeu fixe", nom, "distance mini", round(float(d), 2), "mm", SEUILS["jeu_fixe"], ">=", detail=f"en {lit(p)} ; {note or f'maillage +/- {ERR}'}"))
    except Exception as e:
        R.append(Resultat(MODULE, "interférence", nom, "contrôle de la paire", None, "", verdict="NON EXÉCUTÉ", detail=f"{type(e).__name__} : {e}"))
    return R


def neutre(L):
    return [r for a, b in itertools.combinations(L, 2) for r in controle_paire(a, b)]


# ------------------------------------------------------------------ mouvement
def rot(axe, deg):
    a = np.radians(deg); x, y, z = axe; k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def autour(point, axe, deg):
    """(R, t) : rotation de deg autour de l'axe passant par point."""
    r = rot(axe, deg); p = np.array(point, float); return r, p - r @ p


def compose(a, b):
    """a après b."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def pose_cou(tangage, lacet=0.0):
    """Même convention que commun.bouge (vérifiée par l'autotest)."""
    import corps
    x, z = corps.COU_X, corps.COU_Z + corps.REHAUSSE
    return compose(autour((x, 0, z), (0, 1, 0), tangage), autour((x, 0, 0), (0, 0, 1), lacet))


ID = (np.eye(3), np.zeros(3))


def deplacee(forme, pose):
    """Forme exacte déplacée par (R, t)."""
    r, t = pose; m = [list(r[k]) + [t[k]] for k in range(3)]
    from OCP.gp import gp_Trsf
    g = gp_Trsf(); g.SetValues(*[float(x) for l in m for x in l]); return forme.moved(cq.Location(g))


class Balayage:
    """Distance mini entre un mobile et un fixe sur une plage d'angles, par séparation et évaluation : une case d'angles n'est
    abandonnée que si aucun de ses points ne peut descendre sous le seuil ; le minimum trouvé est ensuite affiné sur place."""
    def __init__(self, a, b, pose, plages, rayons, pas=5.0, fin=0.4, seuil=None):
        self.a, self.b, self.pose, self.n = a, b, pose, 0
        seuil = SEUILS["jeu_mobile"] if seuil is None else seuil
        self.oa, self.ob = fcl.CollisionObject(a.bvh, fcl.Transform()), fcl.CollisionObject(b.bvh, fcl.Transform())
        ax = [np.linspace(u, v, max(2, int(np.ceil((v - u) / pas)) + 1)) for u, v in plages]; dem = [(x[1] - x[0]) / 2 for x in ax]
        ouvertes = [(ang, tuple(dem)) for ang in itertools.product(*ax)]; self.mini = (np.inf, None, None); self.borne = np.inf; self.grille = []
        va, vb = a.maille[0], b.maille[0]; ea = va[::max(1, len(va) // 400)]; ca, cb = va.mean(0), vb.mean(0)
        ra, rb = np.linalg.norm(va - ca, axis=1).max(), np.linalg.norm(vb - cb, axis=1).max(); premier = True
        while ouvertes:
            suite = []
            for ang, h in ouvertes:
                marge = sum(r * np.radians(k) for r, k in zip(rayons, h))
                R, t = pose(*ang); loin = np.linalg.norm(R @ ca + t - cb) - ra - rb
                if loin - marge > 3.0:                             # sphères englobantes : trop loin pour compter
                    self.borne = min(self.borne, loin - marge); continue
                d = self.mesure(ang)
                if premier: self.grille.append((ang, d))
                if d - marge >= seuil + ERR:
                    self.borne = min(self.borne, d - marge)
                elif max(h) > (fin if self.mini[0] >= seuil else 1.0) and self.mini[0] > 0 and self.n < 6000:
                    suite += [(tuple(min(max(x + s * k / 2, p[0]), p[1]) for x, s, k, p in zip(ang, sg, h, plages)), tuple(k / 2 for k in h)) for sg in itertools.product((-1, 1), repeat=len(h))]
                else:
                    self.borne = min(self.borne, d - marge)
            ouvertes = suite; premier = False
        k = pas / 2
        while self.mini[1] and 0 < self.mini[0] < 3.0 and k > 0.1:      # affinage du minimum
            avant, c0 = self.mini[0], self.mini[1]
            for j in range(len(c0)):
                for sg in (-1, 1):
                    self.mesure(tuple(min(max(x + (sg * k if i == j else 0), plages[i][0]), plages[i][1]) for i, x in enumerate(c0)))
            if self.mini[0] > avant - 1e-3: k /= 2

    def mesure(self, ang):
        R, t = self.pose(*ang); self.oa.setTransform(fcl.Transform(R, t)); r = fcl.DistanceResult(); self.n += 1
        d = fcl.distance(self.oa, self.ob, fcl.DistanceRequest(enable_nearest_points=True), r)
        if d < self.mini[0]:
            self.mini = (max(d, 0.0), ang, np.array(r.nearest_points[1]))
        return max(d, 0.0)


def rayon(o, point, axe):
    """Plus grande distance d'un point de o à un axe."""
    q = o.maille[0] - np.array(point, float); u = np.array(axe, float); return float(np.linalg.norm(q - np.outer(q @ u, u), axis=1).max())


def profil(p, point, axe):
    """(rayon, hauteur) autour d'un axe : ce que balaie un point quel que soit l'angle."""
    q = p - np.array(point, float); u = np.array(axe, float); h = q @ u; return np.c_[np.linalg.norm(q - np.outer(h, u), axis=1), h]


def bornes_revolution(a, B, point, axe, poses=(ID,), marge=0.0):
    """Pour chaque b de B, minorant de la distance à a tourné de n'importe quel angle autour de l'axe, sur toutes les poses (inverses appliquées à b)."""
    from scipy.spatial import cKDTree
    if not hasattr(a, "_arbres"): a._arbres = {}
    k = (tuple(point), tuple(axe)); t = a._arbres.get(k)
    if t is None: t = a._arbres[k] = cKDTree(profil(a.nuage, point, axe))
    n = [b.nuage for b in B]; deb = np.r_[0, np.cumsum([len(x) for x in n])[:-1]]; P = np.vstack(n)
    h = 8.0 + 2 * NUAGE + marge                                    # au-delà de 8 mm, la valeur exacte n'est pas cherchée
    return np.min([np.minimum.reduceat(np.minimum(t.query(profil((P - T) @ R, point, axe), distance_upper_bound=h)[0], h), deb) for R, T in poses], axis=0) - 2 * NUAGE - marge


def controle_mobile(a, b, pose, plages, rayons, noms, controle, **k):
    """Jeu mini d'une paire mobile, avec confirmation au noyau exact quand il est serré. [] si la paire reste à plus de 3 mm."""
    nom = f"{a.nom} / {b.nom}"
    try:
        s = Balayage(a, b, pose, plages, rayons, **k); d, ang, p = s.mini
        if ang is None or d > 3.0:
            return []
        note = ", ".join(f"{n} {x:+.1f}°" for n, x in zip(noms, ang)) + f" ; en {lit(p)} ; "
        if d < SEUILS["jeu_mobile"] + 0.15:
            f = deplacee(a.forme, pose(*ang))
            if d == 0:
                t = [x for x, y in s.grille if y == 0]
                try:
                    vol = lambda x: (a.plein.transform(np.c_[pose(*x)[0], pose(*x)[1]]) ^ b.plein).volume()
                    m, y = max((vol(x), x) for x in (t[::max(1, len(t) // 25)] or [ang]))
                    note = ", ".join(f"{n} {x:+.1f}°" for n, x in zip(noms, y)) + f" ; en {lit(p)} ; volume commun le plus grand {m:.2f} mm3 (maillage)"
                except Exception as e:                             # le contact est établi, seul son volume manque
                    note += f"volume commun non calculé ({type(e).__name__})"
                if len(noms) == 1: note += " ; contact à partir de 0 dès " + (", ".join(f"{q:+.0f}°" for q in debut_contact(a, b, pose, plages[0])) or "?")
                elif t: note += f" ; {len(t)} poses en contact sur {len(s.grille)}, la plus proche du neutre : " + ", ".join(f"{q:+.0f}°" for q in min(t, key=lambda x: sum(map(abs, x))))
            else:
                e = distance_exacte(f, b.forme, p)
                if e is None: raise ValueError("distance exacte introuvable au point donné par le maillage")
                note += f"maillage {d:.3f}, exact local {e:.3f}"; d = e if abs(e - d) <= ERR else min(d, e)
        else:
            note += f"maillage +/- {ERR}"
        if d >= SEUILS["jeu_mobile"] > s.borne + ERR: note += f" ; entre 2 pas d'angle, borne sûre {max(s.borne, 0):.2f}"
        return [Resultat(MODULE, controle, nom, "jeu mini sur toute la plage", round(float(d), 2), "mm", SEUILS["jeu_mobile"], ">=", detail=note)]
    except Exception as e:
        return [Resultat(MODULE, controle, nom, "jeu mini", None, "mm", SEUILS["jeu_mobile"], verdict="NON EXÉCUTÉ", detail=f"{type(e).__name__} : {e}")]


def mouvement_cou(L):
    """Cou contre fixe (tangage), tête contre cou (lacet), tête contre fixe (tangage et lacet combinés)."""
    import corps
    x, z = corps.COU_X, corps.COU_Z + corps.REHAUSSE; T, W = ((x, 0, z), (0, 1, 0)), ((x, 0, 0), (0, 0, 1)); R = []
    G = {g: [o for o in L if o.groupe == g and o.nature != "jambe"] for g in ("cou", "tete", "fixe")}
    G["fixe"] = [o for o in G["fixe"] if o.bornes[5] > 40 and not o.nom.endswith("_boucle")]      # les 2 boucles se déforment : voir boucles()
    faisceau = lambda a, b: a.nature == b.nature == "cable" or meme_ensemble(a, b)
    for a in G["cou"]:
        B = [b for b in G["fixe"] if not faisceau(a, b)]
        for b, m in zip(B, bornes_revolution(a, B, *T)):
            if m <= 3.0:
                R += controle_mobile(a, b, lambda t: pose_cou(t), [c.PLAGE_COU], [rayon(a, *T)], ("tangage",), "mouvement du cou")
    for a in G["tete"]:
        for b in G["cou"]:
            if not faisceau(a, b):
                R += controle_mobile(a, b, lambda l: pose_cou(0.0, l), [c.PLAGE_TETE], [rayon(a, *W)], ("lacet",), "tête contre cou")
        ra = float(np.linalg.norm(a.maille[0] - np.array([x, 0, z]), axis=1).max())      # tous lacets confondus
        poses = [pose_cou(t) for t in np.arange(c.PLAGE_COU[0], c.PLAGE_COU[1] + 0.1, 2.5)]; loin = []
        B = [b for b in G["fixe"] if not faisceau(a, b)]
        for b, m in zip(B, bornes_revolution(a, B, *W, poses, ra * np.radians(1.25))):
            if m > 3.0: loin.append((float(m), b.nom))
            else:
                R += controle_mobile(a, b, pose_cou, [c.PLAGE_COU, c.PLAGE_TETE], [ra, rayon(a, *W)], ("tangage", "lacet"), "mouvement de la tête", fin=0.7)
        if loin:
            R.append(Resultat(MODULE, "mouvement de la tête", f"{a.nom} / {len(loin)} autres objets fixes", "minorant du jeu, tous angles", round(min(loin)[0], 1), "mm", SEUILS["jeu_mobile"], ">=", detail=("au moins 8 mm partout" if min(loin)[0] > 7.99 else f"le plus proche : {min(loin)[1]}") + " ; enveloppe balayée sur 360° de lacet, plus prudente que la plage réelle"))
    return R


def boucles():
    """Câbles souples entre 2 parties mobiles : seule la longueur est calculée (tension). Leur contact n'est pas exécuté."""
    R = []; L = lambda n: float(np.linalg.norm(np.diff(tracé[n], axis=0), axis=1).sum())
    import json
    tracé = {n: np.array(p) for n, (_, _, p) in json.load(open(os.path.join(c.CAD, "corps", "cables.json"), encoding="utf8")).items()}
    for n, fixe, plage, pose, ax in (("bus_cou_boucle", "bus_cou_bas", c.PLAGE_COU, lambda t: pose_cou(t), "tangage"), ("bus_tete_boucle", "bus_cou_bras", c.PLAGE_TETE, lambda l: pose_cou(0, l), "lacet")):
        p = tracé[n]; f = tracé[fixe]; e = min((0, -1), key=lambda k: np.linalg.norm(f[[0, -1]] - p[k], axis=1).min()); m = -1 - e
        D = [(np.linalg.norm(pose(t)[0] @ p[m] + pose(t)[1] - p[e]), t) for t in np.arange(plage[0], plage[1] + 1, 1.0)]; d, t = max(D)
        R.append(Resultat(MODULE, "boucle de câble", n, "longueur - corde maximale", round(L(n) - d, 1), "mm", 0.0, ">=", detail=f"longueur {L(n):.0f}, corde maximale {d:.0f} mm à {ax} {t:+.0f}° ; dit seulement que le câble ne se tend pas"))
        R.append(Resultat(MODULE, "boucle de câble", n, "contact du câble souple en mouvement", None, "", verdict="NON EXÉCUTÉ", nature="à mesurer", detail="câble souple non simulé ici : essai à la main, servos éteints, sur toute la plage"))
    return R


# ------------------------------------------------------------------ jambes : axes et butées de proto_v6.xml, origine du torse à z = 40 dans le repère de la CAO
MENE = {"hanche_lacet": ("equerre_lacet", "servo_roulis", "fiche_roulis_1", "fiche_roulis_2"), "hanche_roulis": ("equerre_tangage",),
        "hanche_tangage": ("cuisse", "servo_tangage", "servo_genou", "fiche_tangage_1", "fiche_tangage_2", "fiche_genou_1", "fiche_genou_2"),
        "genou": ("tibia", "servo_cheville", "fiche_cheville_1"), "cheville": ("pied", "semelle")}
ORDRE = list(MENE)


def articulations(cote):
    """{articulation: (point, axe, (mini, maxi))} dans le repère de la CAO, lu dans proto_v6.xml."""
    import xml.etree.ElementTree as E
    f = next((p for p in (os.path.join(c.CAD, "..", "sim", "proto_v6.xml"),) if os.path.exists(p)), None)
    if f is None:
        raise FileNotFoundError("sim/proto_v6.xml")
    r = {}
    def descend(b, o):
        for k in b.findall("body"):
            p = o + 1000 * np.array([float(x) for x in k.get("pos").split()]); assert k.get("quat") is None and k.get("euler") is None
            for j in k.findall("joint"):
                r[j.get("name")] = (p, np.array([float(x) for x in j.get("axis").split()]), tuple(float(x) for x in j.get("range").split()))
            descend(k, p)
    t = next(b for b in E.parse(f).getroot().iter("body") if b.get("name") == "torse"); descend(t, np.array([0.0, 0, 40.0]))
    return {a: r[f"{a}_{cote}"] for a in ORDRE}


def pose_jambe(A, ang, niveau):
    """Pose du segment mené par la niveau-ième articulation ; ang : angles dans l'ordre ORDRE."""
    m = ID
    for a, x in list(zip(ORDRE, ang))[:niveau + 1]:
        if x: m = compose(m, autour(*A[a][:2], x))
    return m


def fusion(nom, L):
    """Plusieurs maillages en un seul objet FCL (test de contact seulement)."""
    v, t, k = [], [], 0
    for o in L:
        v.append(o.maille[0]); t.append(o.maille[1] + k); k += len(o.maille[0])
    v, t = np.vstack(v), np.vstack(t).astype(np.int32); b = fcl.BVHModel(); b.beginModel(len(v), len(t)); b.addSubModel(v, t); b.endModel(); return b


def corps_fixe(L):
    """Ce qu'une jambe peut toucher : pièces et composants du torse, cou et tête compris à la position neutre."""
    ext = ("bassin", "coque_avant", "coque_arriere", "trappe_batterie", "servo_lacet_G", "servo_lacet_D", "adaptateur_usb_c", "adaptateur_rs485_1", "adaptateur_rs485_2", "cou", "tete_socle", "tete_capot", "tete_visage", "oeil_bague")
    return [o for o in L if o.nom in ext]


def jambes_seules(I, cotes="GD"):
    """Chaque articulation seule, les autres à 0 : jeu mini et angle où le contact commence."""
    R = []; F = corps_fixe(I.values())
    for k in cotes:
        A = articulations(k)
        for i, art in enumerate(ORDRE):
            for n in [m for a in ORDRE[i:] for m in MENE[a]]:
                a = I[f"{n}_{k}"]; r = rayon(a, *A[art][:2]); f = lambda x, i=i: autour(*A[art][:2], x)
                for b, m in zip(F, bornes_revolution(a, F, *A[art][:2])):
                    if m > 3.0: continue
                    if b.nom == f"servo_lacet_{k}" and n == "equerre_lacet":      # menée par son palonnier : la butée de l'articulation, pas un jeu du corps
                        continue
                    q = controle_mobile(a, b, f, [A[art][2]], [r], (f"{art}_{k}",), "jambe, articulation seule")
                    R += q
    return R


def debut_contact(a, b, pose, plage):
    """Premier angle en contact en partant de 0 dans chaque sens, au degré."""
    A, B, o = fcl.CollisionObject(a.bvh, fcl.Transform()), fcl.CollisionObject(b.bvh, fcl.Transform()), []
    for s, m in ((1, plage[1]), (-1, -plage[0])):
        for x in np.arange(0, m + 0.5, 1.0):
            A.setTransform(fcl.Transform(*pose(s * x)))
            if fcl.collide(A, B, fcl.CollisionRequest(), fcl.CollisionResult()):
                o.append(s * x); break
    return o


def jambes_combinees(I, cotes="GD", pas=5.0, pas_genou=20.0):
    """Contacts jambe / corps : hanches combinées (pas 5°), puis avec genou et cheville (pas 20°). Un résultat par segment et par côté."""
    R = []; F = corps_fixe(I.values()); B = fcl.CollisionObject(fusion("corps", F), fcl.Transform())
    seuls = [(o, fcl.CollisionObject(o.bvh, fcl.Transform())) for o in F]; g = lambda p, q: np.linspace(p[0], p[1], int(np.ceil((p[1] - p[0]) / q)) + 1)
    touche = lambda A, C: fcl.collide(A, C, fcl.CollisionRequest(), fcl.CollisionResult()) > 0
    for k in cotes:
        A = articulations(k)
        for mode, segs, axes in (("hanches", ORDRE[:3], [g(A[a][2], pas) for a in ORDRE[:3]]), ("hanches, genou, cheville", ORDRE[3:], [g(A[a][2], pas_genou) for a in ORDRE])):
            for seg in segs:
                lv = ORDRE.index(seg); ob = [I[f"{n}_{k}"] for n in MENE[seg]]; M = fcl.CollisionObject(fusion(seg, ob), fcl.Transform()); nb = 0; T = []; qui = {}
                for ang in itertools.product(*axes[:lv + 1]):
                    nb += 1; M.setTransform(fcl.Transform(*pose_jambe(A, ang, lv)))
                    if touche(M, B): T.append(ang)
                pire = sorted(T, key=lambda x: sum(abs(y) for y in x))
                for ang in pire[::max(1, len(pire) // 150)]:
                    M.setTransform(fcl.Transform(*pose_jambe(A, ang, lv)))
                    for o, C in seuls:
                        if touche(M, C): qui.setdefault(o.nom, ang)
                det = f"{nb} poses, pas {pas if mode == 'hanches' else pas_genou:.0f}°"
                if T:
                    det += " ; plus petite combinaison en contact " + "/".join(f"{x:+.0f}" for x in pire[0]) + "° (" + "/".join(ORDRE[:lv + 1]).replace("hanche_", "") + ") ; touche " + ", ".join(f"{n} dès {'/'.join(f'{x:+.0f}' for x in w)}" for n, w in qui.items())
                R.append(Resultat(MODULE, "jambe, combiné", f"{seg}_{k} ({', '.join(MENE[seg][:3])}) / corps", f"poses en contact ({mode})", round(100 * len(T) / nb, 2), "%", 0.0, "<=", detail=det))
    return R


# ------------------------------------------------------------------ module
def lot(nom):
    """Un groupe de contrôles, dans son propre processus. Une exception donne NON EXÉCUTÉ."""
    I = inventaire(); L = list(I.values()); t = time.time(); R = []
    for n, f in {"neutre": (("neutre", lambda: neutre(L)),),
                 "mouvement": (("cou et tête", lambda: mouvement_cou(L)), ("boucles", boucles), ("jambes seules", lambda: jambes_seules(I)), ("jambes combinées", lambda: jambes_combinees(I)), ("maillage", lambda: precision(I)))}[nom]:
        try:
            R += f()
        except Exception as e:
            R.append(Resultat(MODULE, n, "tout le contrôle", "exécution", None, "", verdict="NON EXÉCUTÉ", detail=f"{type(e).__name__} : {e}"))
        print(f"  {n} : {time.time() - t:.0f} s", file=sys.stderr, flush=True); t = time.time()
    return R


def precision(I):
    return [Resultat(MODULE, "maillage", n, "écart mesuré au modèle exact", round(erreur_maillage(I[n], 1), 3), "mm", ERR, "<=", detail="plus grand triangle de chaque face courbe") for n in c.CORPS + c.TETE]


def controles():
    from concurrent.futures import ProcessPoolExecutor
    for o in inventaire().values(): o.maille                       # remplit le cache une seule fois
    with ProcessPoolExecutor(2) as x:
        return [r for l in x.map(lot, ("neutre", "mouvement")) for r in l]


def autotest():
    """Défauts volontaires passés dans les mêmes fonctions que les vrais contrôles ; les cas sains ne doivent rien signaler."""
    import corps
    P = lambda n, nature="piece", groupe="fixe", dz=(0, 0, 0): Objet(n, nature, c.piece(n).translate(V(*dz)), groupe)
    cube = lambda n, x, y, z, a=4.0, nature="piece", groupe="fixe": Objet(n, nature, cq.Solid.makeBox(a, a, a, V(x - a / 2, y - a / 2, z - a / 2)), groupe)
    ech = lambda R, ctl: [r for r in R if r.juge().verdict == "ÉCHEC" and r.controle == ctl]
    signale = lambda R: [r for r in R if r.juge().verdict in ("ÉCHEC", "NON EXÉCUTÉ")]
    T = []
    bas, pla, cou, cha = P("bassin"), P("platine"), P("cou", groupe="cou"), P("chaise_cou")
    e = ech(controle_paire(bas, P("platine", dz=(0, 0, -1))), "interférence"); T.append(("pièce : platine enfoncée de 1 mm dans le bassin", bool(e) and e[0].valeur > 100))
    f = Objet("fil", "cable", cq.Solid.makeCylinder(1.0, 30, V(0, 45, 25), V(0, 1, 0)))
    e = ech(controle_paire(bas, f), "interférence"); T.append(("câble : fil de 2 mm à travers le flanc du bassin", bool(e) and e[0].valeur > 3))
    f = Objet("fil", "cable", cq.Solid.makeCylinder(1.0, 30, V(0, 60, 25), V(0, 1, 0))); T.append(("sain : le même fil dehors n'est pas signalé", not signale(controle_paire(bas, f))))
    A = cube("a", 0, 0, 0, 10)
    e = ech(controle_paire(A, cube("b", 10.1, 0, 0, 10)), "jeu fixe"); T.append(("jeu fixe de 0,1 mm", bool(e) and abs(e[0].valeur - 0.1) < 0.01))
    T.append(("sain : jeu fixe de 0,3 mm non signalé", not signale(controle_paire(A, cube("b", 10.3, 0, 0, 10)))))
    e = ech(controle_paire(A, cube("dedans", 0, 0, 0, 3)), "interférence"); T.append(("pièce entièrement contenue dans une autre (surfaces disjointes)", bool(e) and abs(e[0].valeur - 27) < 0.1))
    pf = Objet("platine", "piece", pla.forme.translate(V(0, 0, 0)))      # appui vrai en z, jeu latéral trop faible ailleurs
    d = Objet("bassin", "piece", bas.forme.fuse(cq.Solid.makeBox(8, 3, 3, V(-4, -56.0 + PLAT_EPAULE(pla), 43.5))).clean())
    e = ech(controle_paire(d, pf), "jeu fixe"); T.append(("appui voulu platine / bassin, mais jeu latéral de 0,1 mm ajouté", bool(e) and 0.05 < e[0].valeur < 0.15))
    T.append(("sain : la vraie paire platine / bassin n'est pas signalée", not signale(controle_paire(bas, pla))))
    tr = c.piece("trappe_batterie").translate(V(2.0, 0, 0)); e = ech(controle_paire(pla, Objet("trappe_batterie", "piece", tr)), "serrage voulu")
    T.append(("serrage voulu dépassé : trappe avancée de 2 mm dans ses crans", bool(e)))
    class Casse(Objet):
        @property
        def maille(self): raise RuntimeError("noyau en panne")
    r = controle_paire(A, Casse("b", "piece", A.forme)); T.append(("exception du noyau : NON EXÉCUTÉ, jamais OK", [x.juge().verdict for x in r] == ["NON EXÉCUTÉ"]))
    # mouvement : un petit cube près du bras gauche du cou (point extérieur du bras à y = 27,5)
    m = lambda b, a=cou, plage=c.PLAGE_COU: controle_mobile(a, b, lambda t: pose_cou(t), [plage], [rayon(a, (corps.COU_X, 0, corps.COU_Z + corps.REHAUSSE), (0, 1, 0))], ("tangage",), "mouvement du cou")
    y = c.bornes(cou.forme)[3]; e = ech(m(cube("butoir", corps.COU_X, y + 0.3 + 2, corps.COU_Z + 15)), "mouvement du cou")
    T.append(("jeu mobile de 0,3 mm contre le bras du cou", bool(e) and abs(e[0].valeur - 0.3) < 0.03))
    q = pose_cou(48.0); p = q[0] @ np.array([corps.COU_X + 8, y - 3, corps.COU_Z + 32]) + q[1]; b = cube("obstacle", *p, 3); e = ech(m(b), "mouvement du cou")
    T.append(("collision du cou seulement vers +48° : vue dans le balayage", bool(e) and e[0].valeur == 0)); T.append(("... et absente à la position neutre", distance_maille(cou, b)[0] > 2))
    T.append(("sain : cube à 1 mm du bras non signalé", not signale(m(cube("loin", corps.COU_X, y + 1 + 2, corps.COU_Z + 15)))))
    # obstacle étroit entre 2 pas de 5°, que la grille seule manquerait
    q = pose_cou(12.5); l = Objet("lame", "piece", cq.Workplane("XY").sphere(0.6).val().translate(V(*(q[0] @ np.array([corps.COU_X, 0, corps.COU_Z + 90.0]) + q[1])))); tige = Objet("tige", "piece", cq.Solid.makeCylinder(0.5, 60, V(corps.COU_X, 0, corps.COU_Z + 30), V(0, 0, 1)), "cou")
    s = [distance_maille(tige, l, fcl.Transform(*pose_cou(t)))[0] for t in np.arange(-40, 56, 5.0)]; e = ech(m(l, tige), "mouvement du cou")
    T.append(("obstacle étroit à +12,5°, manqué par des pas de 5° seuls", min(s) > 0.5 and bool(e) and e[0].valeur == 0))
    s = P("tete_socle", groupe="tete"); q = pose_cou(30, 60); p = q[0] @ np.array([corps.COU_X - 25, 0, corps.COU_Z + 38.0]) + q[1]
    e = ech(controle_mobile(s, cube("angle", *p, 5), pose_cou, [c.PLAGE_COU, c.PLAGE_TETE], [110, 70], ("tangage", "lacet"), "mouvement de la tête", fin=0.7), "mouvement de la tête")
    T.append(("collision de la tête à tangage et lacet combinés", bool(e)))
    # même convention d'angles que commun.bouge
    k = 0
    for t, w in ((-40, 0), (55, 90), (20, -35)):
        x1 = np.array(deplacee(s.forme, pose_cou(t, w)).Center().toTuple()); x2 = np.array(c.bouge(s.forme, "tete", t, w).Center().toTuple()); k = max(k, np.linalg.norm(x1 - x2))
    T.append(("poses identiques à commun.bouge", k < 1e-6))
    # jambe : cube placé là où passe la cuisse gauche à roulis +20°
    I = {"cuisse_G": Objet("cuisse_G", "jambe", c.jambes()["cuisse_G"])}; A = articulations("G"); a = I["cuisse_G"]; f = lambda x: autour(*A["hanche_roulis"][:2], x)
    v = a.maille[0]; o = f(20)[0] @ v[np.argmax(v[:, 1])] + f(20)[1]; b = cube("mur", *o, 2); e = ech(controle_mobile(a, b, f, [A["hanche_roulis"][2]], [rayon(a, *A["hanche_roulis"][:2])], ("roulis",), "jambe, articulation seule"), "jambe, articulation seule")
    T.append(("jambe : contact au roulis seulement, début trouvé", bool(e) and 10 < max(debut_contact(a, b, f, A["hanche_roulis"][2]), default=0) <= 21))
    return T


def PLAT_EPAULE(pla):
    """y (depuis -56) du nez ajouté par l'autotest pour finir à 0,1 mm du flanc droit de la platine."""
    return c.bornes(pla.forme)[2] + 56.0 - 0.1 - 3.0


if __name__ == "__main__":
    c.principal(MODULE, controles, autotest)
