"""eprouvettes.py — petites pièces d'essai du Bbot, découpées dans les vraies pièces (corps.py, tete.py) pour régler les jeux avant d'imprimer.

  python eprouvettes.py                 # découpe, contrôle, exporte step/ et stl/ (+ plateau.stl : tout, déjà placé)
  python eprouvettes.py --retouche      # deuxième tournée, plateau_retouche.stl
  python eprouvettes.py --sans-export   # découpe et contrôle seulement
Rien n'est redessiné de ce qui est à essayer : chaque morceau est l'intersection de la vraie pièce et d'une boîte. Sont ajoutés ici : semelles,
étiquettes, guides, et les variantes de diamètre (le vrai trou est rebouché puis repercé). Une découpe qui ne contient plus ce qui est attendu arrête tout.
"""
import json
import os
import sys

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface

ICI = os.path.dirname(os.path.abspath(__file__))
for d in ("corps", "tete", "verif"):
    sys.path.insert(0, os.path.join(ICI, "..", d))
import corps as C                                   # noqa: E402
import tete as T                                    # noqa: E402
from corps import V, boite, cyl_dir, coin_xz        # noqa: E402

# ------------------------------------------------------------------ réglages des éprouvettes
VAR_INSERT = (-0.1, 0.0, 0.2)       # écarts sur INS_M3
VAR_TARAUD = (-0.1, 0.0, 0.1)       # écarts sur les avant-trous autotaraudés
SEM, GRAV, H_TXT = 1.6, 0.6, 5.2    # épaisseur des semelles, profondeur et hauteur des repères
PROF_SERVO = 2.0                    # hauteur de paroi gardée autour du servo
PLATEAU, ESPACE = 115.0, 4.0        # plateau utile ; écart entre pièces
R_ = C.REHAUSSE


# ------------------------------------------------------------------ outils
def decoupe(piece, b, quoi, vmin, vmax, n=1):
    """Morceau de la vraie pièce dans la boîte b ; échoue si le volume ou le nombre de solides n'est plus celui attendu."""
    w = piece.intersect(boite(*b)); s = w.solids().vals(); v = sum(q.Volume() for q in s)
    assert len(s) == n and vmin <= v <= vmax, f"découpe « {quoi} » : {len(s)} solide(s), {v:.0f} mm3 ; attendu {n} solide(s), {vmin} à {vmax} mm3. La pièce a changé d'endroit ou de forme : revoir la boîte {np.round(b, 1)}"
    return cq.Workplane(obj=s[0] if n == 1 else cq.Compound.makeCompound(s))


def trous(w, p, n):
    """Cylindres creux ou pleins d'axe (p, n) : {diamètre: (début, fin)} le long de n."""
    p, n = np.array(p, float), np.array(n, float); r = {}
    for f in w.faces("%CYLINDER").vals():
        g = BRepAdaptor_Surface(f.wrapped).Cylinder(); a = g.Axis(); d = np.array([a.Direction().X(), a.Direction().Y(), a.Direction().Z()]); o = np.array([a.Location().X(), a.Location().Y(), a.Location().Z()]) - p
        if abs(abs(d @ n) - 1) < 1e-6 and np.linalg.norm(o - n * (o @ n)) < 1e-3:
            t = [(np.array(q.toTuple()) - p) @ n for q in f.Vertices()]; k = round(2 * g.Radius(), 3); u = r.get(k, (1e9, -1e9)); r[k] = (min(u[0], *t), max(u[1], *t))
    return r


def attend(w, p, n, diam, quoi):
    """Vérifie que la découpe contient bien un trou de ce diamètre sur cet axe ; rend sa longueur."""
    t = trous(w, p, n); k = min(t, key=lambda q: abs(q - diam), default=None)
    assert k is not None and abs(k - diam) < 1e-2, f"« {quoi} » : pas de trou Ø{diam} sur l'axe {np.round(p, 2)} ; trouvés : {sorted(t)}"
    return t[k][1] - t[k][0]


def toit_a_pans(o, n, d, l, haut):
    """Dessus d'un trou couché : pans à 45 degrés tangents au rond, fermés à plat à la hauteur du rayon."""
    r = d / 2; k = r * np.sqrt(.5); t = r * (np.sqrt(2) - 1)
    return cq.Workplane(cq.Plane(origin=tuple(o), xDir=tuple(np.cross(haut, n)), normal=tuple(n))).polyline([(-k, k), (-t, r), (t, r), (k, k)]).close().extrude(l)


def variante(w, p, n, diam, ecart, quoi, haut=None):
    """Rebouche le trou Ø diam et le reperce à diam + ecart, sur la même longueur ; haut : le trou est couché, son dessus est à pans comme dans la vraie pièce."""
    attend(w, p, n, diam, quoi)
    if not ecart:
        return w
    a, b = trous(w, p, n)[min(trous(w, p, n), key=lambda q: abs(q - diam))]; o = tuple(np.array(p, float) + np.array(n, float) * a)
    w = w.union(cyl_dir(o, n, diam * 1.2 if haut else diam + 0.06, b - a)).cut(cyl_dir(o, n, diam + ecart, b - a))
    if haut:
        w = w.cut(toit_a_pans(o, n, diam + ecart, b - a, haut))
    attend(w, p, n, diam + ecart, quoi); return w


def autotaraude(w, p, n, vis, quoi):
    """Diamètre du trou autotaraudé lu sur la vraie pièce (le Ø2,5 de la carte servos n'a pas de nom dans corps.py) : le plus grand trou sous la vis."""
    t = [k for k in trous(w, p, n) if 0.7 * vis < k < vis]
    assert len(t) == 1, f"« {quoi} » : trous trouvés sur l'axe {sorted(trous(w, p, n))}, un seul attendu entre {0.7 * vis:.1f} et {vis}"
    return t[0]


def imprime(w, module, nom):
    """Tourne la découpe comme la vraie pièce sur le plateau."""
    if nom in module.IMPRESSION:
        ax, a = module.IMPRESSION[nom]; w = w.rotate((0, 0, 0), ax, a)
    return w


def pose(w, x, y, z=0.0):
    """Coin bas de l'encombrement en (x, y, z)."""
    b = w.val().BoundingBox(); return w.translate((x - b.xmin, y - b.ymin, z - b.zmin))


def texte(t, x, y, z, h=H_TXT):
    """Chiffres gras de hauteur h, centrés en (x, y), à graver sous le niveau z."""
    f = lambda s: cq.Workplane("XY").text(t, s, GRAV + 1, kind="bold", combine=False)
    k = cq.Workplane("XY").text("0", 10, 1, kind="bold", combine=False).combine().val().BoundingBox().ylen; w = f(10 * h / k); b = cq.Compound.makeCompound(w.vals()).BoundingBox()
    return w.translate((x - b.center.x, y - b.center.y, z - GRAV))


GRAVER = True                       # False : sans repères, pour mesurer les parois sans compter les creux des chiffres


def graver(w, marques):
    if not GRAVER:
        return w
    for m in marques:
        for s in texte(*m).vals():
            w = w.cut(cq.Workplane(obj=s))
    return w


def un(w, nom):
    s = w.solids().vals(); assert len(s) == 1 and s[0].isValid(), f"{nom} : {len(s)} solide(s), valide = {[q.isValid() for q in s]}"
    return cq.Workplane(obj=s[0])


def barre(morceaux, noms, pas=11.6):
    """Morceaux posés sur le plateau tous les `pas`, reliés par une bande qui porte les repères."""
    w = boite(0, pas * len(morceaux), 0, H_TXT + 2.4, 0, SEM); m = []
    for i, (q, t) in enumerate(zip(morceaux, noms)):
        l = q.val().BoundingBox().xlen; w = w.union(pose(q, pas * (i + .5) - l / 2, H_TXT + 1.4, 0)); m.append((t, pas * (i + .5), H_TXT / 2 + .7, SEM))
    return graver(w, m)


fr = lambda d: f"{d:.1f}"


# ------------------------------------------------------------------ les éprouvettes (dans l'orientation d'impression)
def e1_insert(p):
    """Poteau du cou de la platine : insert M3 vertical, trou vers le haut."""
    x, y = C.POTEAUX_COU[0]; zh = C.Z_CHAISE + R_; r = []; L = C.INS_M3_P
    b = (x - 4.8, x + 4.8, C.BAT_Y - 1, y + 7, zh - L - 2.3, zh + 1)
    for e in VAR_INSERT:
        q = decoupe(p["platine"], b, "poteau d'insert de la platine", 400, 900)
        assert abs(attend(q, (x, y, zh), (0, 0, 1), C.INS_M3, "insert M3") - L) < .02, "profondeur d'insert inattendue"
        r.append(imprime(variante(q, (x, y, zh), (0, 0, 1), C.INS_M3, e, "insert M3"), C, "platine"))
    return barre(r, [fr(C.INS_M3 + e) for e in VAR_INSERT])


def e2_m3(p):
    """Plot de la carte servos (support_cartes) : M3 autotaraudée, trou horizontal, 45 degrés dessous."""
    x, z = C.URT[0]; b = (x - 3.6, x + 3.6, 0, C.Y_CLOISON, z - 3.2, z + 5.3); r = []; n = (0, 1, 0)
    for e in VAR_TARAUD:
        q = decoupe(p["support_cartes"], b, "plot de la carte servos", 180, 330); d = autotaraude(q, (x, 0, z), n, 3.0, "M3 carte servos")
        r.append(imprime(variante(q, (x, 0, z), n, d, e, "M3 carte servos", (0, 0, -1)), C, "support_cartes"))
    return barre(r, [fr(d + e) for e in VAR_TARAUD])


def e2_pi(p):
    """Pied du montant du Pi (support_cartes) : M2 autotaraudée, trou horizontal."""
    y, z = C.PI[2]; xf = C.PI_X - 1.4; b = (xf - 6.5, xf + .5, min(y, 33 * np.sign(y)) - 4, max(y, 33 * np.sign(y)) + 4, z - 3.0, z + 4.4); r = []; n = (1, 0, 0)
    for e in VAR_TARAUD:
        q = decoupe(p["support_cartes"], b, "montant du Pi", 180, 330)
        q = imprime(variante(q, (0, y, z), n, C.TROU_M2, e, "M2 du Pi", (0, 0, -1)), C, "support_cartes"); r.append(q.rotate((0, 0, 0), (0, 0, 1), 90))
    return barre(r, [fr(C.TROU_M2 + e) for e in VAR_TARAUD])


def axes(w, zone, d0, d1):
    """Axes (x, y, diamètre) des trous verticaux de diamètre d0 à d1 dans la zone (x0, x1, y0, y1)."""
    r = set()
    for f in w.faces("%CYLINDER").vals():
        g = BRepAdaptor_Surface(f.wrapped).Cylinder(); a = g.Axis(); o = a.Location(); d = 2 * g.Radius()
        if abs(a.Direction().Z()) > 1 - 1e-6 and d0 < d < d1 and zone[0] < o.X() < zone[1] and zone[2] < o.Y() < zone[3]:
            r.add((round(o.X(), 3), round(o.Y(), 3), round(d, 3)))
    return sorted(r)


def e2_m2(p):
    """Vis arrière de la centrale inertielle, dans l'épaisseur de la platine : M2 autotaraudée, trou vertical, avec son bossage s'il y en a un."""
    t = axes(p["platine"], (C.IMU_X - 16, C.IMU_X, C.IMU_Y - 16, C.IMU_Y + 16), 1.4, 2.0); assert t, "trou M2 de la centrale introuvable dans la platine"
    x, y, d = t[0]; z0, z1 = C.Z_BASSIN + R_, C.Z_PLAT + R_; r = []
    bord = C.IMU_X - C.IMU_l / 2 - 0.2 + 1.4 - x                  # jusqu'au jour sous le circuit
    assert 2.0 < bord < 6.0, f"trou M2 de la centrale à {bord:.1f} mm du jour sous le circuit"
    for e in VAR_TARAUD:
        q = decoupe(p["platine"], (x - 2.7, x + bord, y - 3.2, y + 3.2, z0 - 1, z1 + 6), "trou M2 de la centrale", 35, 160)
        r.append(imprime(variante(q, (x, y, 0), (0, 0, 1), d, e, "M2 centrale"), C, "platine"))
    return barre(r, [fr(d + e) for e in VAR_TARAUD])


def e3_m3(p):
    """Oreille de la chaise du cou : passage et logement de tête M3."""
    x, y = C.POTEAUX_COU[0]; z = C.Z_CHAISE + R_; zs = C.COU_Z - 12.6 + R_
    q = decoupe(p["chaise_cou"], (x - 4.8, x + 4.8, y - 5.2, y + 5.2, z - 1, zs + 2), "oreille de la chaise", 180, 520)
    attend(q, (x, y, 0), (0, 0, 1), C.PAS_M3, "passage M3"); attend(q, (x, y, 0), (0, 0, 1), C.TETE_M3, "tête M3")
    q = pose(imprime(q, C, "chaise_cou"), 0, 0); b = q.val().BoundingBox()
    return graver(q.union(boite(b.xmin + 1, b.xmin + 8.6, -H_TXT - 1.6, 1.2, 0, SEM)), [("3", 4.8, -H_TXT / 2 - .7, SEM)])


def e4_servo(p):
    """Tranche du logement du servo de lacet gauche dans le bassin : fond, 4 trous M2 et leurs logements de tête, PROF_SERVO de paroi."""
    x0, x1, h = C.SX0 - C.JEU, C.SX1 + C.JEU, C.SL + C.JEU; y = C.Y_LACET; zt = C.SZ_HAUT + 2.3 + 0.8; ep = 1.7
    b = (x0 - ep, x1 + ep, y - h - ep, y + h + ep, C.SZ_HAUT - PROF_SERVO, zt)
    q = decoupe(p["bassin"], b, "logement du servo", 900, 4000)
    for xv in (-32.8, -8.3):
        for s in (-1, 1):
            attend(q, (xv, y + s * 10.2, 0), (0, 0, 1), C.PAS_M2, "passage M2"); attend(q, (xv, y + s * 10.2, 0), (0, 0, 1), C.TETE_M2, "tête M2")
    # les parois que les passages de fils entaillent sont complétées tout autour, avec l'outil qui creuse le vrai logement
    f = C.poche_servo(); m = C.SZ_HAUT + 0.1
    q = q.union(boite(*b[:4], b[4], m).cut(f)).union(boite(*b[:4], m, zt).cut(boite(x0, x1, y - h, y + h, 0, 99)).cut(f))
    q = pose(imprime(q, C, "bassin"), 0, 0)
    return graver(q.union(boite(22, 30, -H_TXT - 1.6, 1.0, 0, SEM)), [("4", 26, -H_TXT / 2 - .7, SEM)])


def e4b_anneau(jeu, nom):
    """Logement du servo sur 10 mm de haut, sans fond : le premier e4 ne tenait le boîtier que sur 1,5 mm, il paraissait plus lâche que le vrai logement."""
    garde = C.JEU; C.JEU = jeu
    try: f = C.poche_servo()
    finally: C.JEU = garde
    y, e = C.Y_LACET, 1.7; x0, x1, h = C.SX0 - jeu - e, C.SX1 + jeu + e, C.SL + jeu + e; z = 12.0
    w = boite(x0, x1, y - h, y + h, z, z + 10).edges("|Z").chamfer(1.0).cut(f).union(boite(x0 - 9, x0 + .5, y - 4.2, y + 4.2, z, z + SEM))
    return graver(pose(w, 0, 0), [(nom, 4.4, h, SEM)])


def e6_bis(p):
    """Patte de trappe au cran plus serré (rampe 0,3 mm plus en arrière)."""
    garde = C.PATTE_X; C.PATTE_X = .6      # 8 : retenue au contre-essai, c'est maintenant la valeur de la vraie trappe
    try: return e6_patte(dict(p, trappe_batterie=C.trappe()), "8")
    finally: C.PATTE_X = garde


def e5_palonniers(p):
    """Gabarit en U à la cote Y_PAL - Y_FOU : 2 plaques de 2,4 mm et les 4 perçages, reliées par une barre hors du servo.
    Dessiné aux cotes de tete.py (un bras du cou découpé seul demanderait un support) ; la vraie pièce est découpée à côté pour vérifier qu'elle est à la même cote."""
    c, x = T.COU_Z, T.COU_X; e = 2.4; k = 4.95; m = 7.6; zb = c + 12.4 + 0.8; perce = [(x + i * k, c + j * k) for i in (-1, 1) for j in (-1, 1)]
    g = decoupe(p["cou"], (x - 7.6, x + T.X_POSE + 1, T.Y_PAL - 1, T.Y_PAL + 3, c - 7.6, zb - 1.5), "bras gauche du cou", 350, 1500)
    d = decoupe(p["cou"], (x - 7.6, x + T.X_POSE + 1, T.Y_FOU - 5.8, T.Y_FOU + 1, c - 7.6, zb - 1.5), "bras droit du cou", 900, 2500)
    for xx, zz in perce:
        for w, yy in ((g, T.Y_PAL), (d, T.Y_FOU)):
            attend(w, (xx, 0, zz), (0, 1, 0), C.PAS_M3, "vis du palonnier")
    a, b = d.val().BoundingBox().ymax, g.val().BoundingBox().ymin
    if GRAVER and max(abs(a - T.Y_FOU), abs(b - T.Y_PAL)) > 1e-3:
        print(f"ATTENTION : portées du vrai cou à y = {a:.2f} et {b:.2f}, soit {b - a:.2f} mm d'écart ; paramètres Y_FOU = {T.Y_FOU}, Y_PAL = {T.Y_PAL}, soit {T.Y_PAL - T.Y_FOU:.2f}. Le gabarit suit les paramètres.")
    w = boite(x + m - 2.4, x + m, T.Y_FOU - e, T.Y_PAL + e, zb, zb + 6.6)
    for y0, n in ((T.Y_FOU - e, -1), (T.Y_PAL, 1)):
        q = boite(x - m, x + m, y0, y0 + e, c - m, c + m).union(boite(x + m - 6, x + m, y0, y0 + e, c, zb + 6.6)).cut(cyl_dir((x, y0 - 1, c), (0, 1, 0), 6.5, e + 2))
        for xx, zz in perce:
            q = q.cut(cyl_dir((xx, y0 - 1, zz), (0, 1, 0), C.PAS_M3, e + 2))
        w = w.union(q)
    w = pose(imprime(w, T, "cou"), 0, 0); q = w.val().BoundingBox()
    return graver(w, [("5", q.xmax - 3.3, q.center.y, 2.4)])


def bloc_clips(p):
    """6-7 : paroi gauche du logement (platine) avec le cran de la trappe et celui de la cale ; plancher rebouché, rail et butée ajoutés."""
    z1 = C.Z_PLAT + R_; by = C.BAT_Y; ye = by + 4.4
    a = decoupe(p["platine"], (C.BAT_X0, -24.0, by + 1.9, ye, z1 - .5, z1 + 15), "cran de la trappe", 250, 700)
    b = decoupe(p["platine"], (-24.5, C.CRAN_CALE[1] + 2.8, by, by + C.EP_PAROI, z1 - .5, z1 + 5.4), "cran de la cale", 80, 300)
    w = boite(C.BAT_X0, C.CRAN_CALE[1] + 2.8, 24.4, ye + H_TXT + 1.2, z1 - SEM, z1).union(a).union(b).union(boite(-24.5, C.CRAN_CALE[0], by, by + 1.5, z1 - .5, z1 + 1.1))      # pied de la paroi, entaillé par le passage de câbles
    w = w.union(boite(C.BAT_X0, X_BUTEE, 24.4, Y_LANGUE - .15, z1 - .5, z1 + 4)).union(boite(X_BUTEE, C.CRAN_CALE[1] + 2.8, 25.4, 27.6 - .15, z1 - .5, z1 + 4))
    return pose(graver(w, [("6", -33.0, ye + H_TXT / 2 + .5, z1), ("7", -13.0, ye + H_TXT / 2 + .5, z1)]), 0, 0)


Y_LANGUE, X_LANGUE = 26.0, -30.0            # langue rigide ajoutée à la patte de trappe : elle glisse contre le rail (dans le robot, c'est l'autre patte qui réagit)
X_BUTEE = X_LANGUE + 0.1                    # fin de course, à la place de la languette du bas


H_PATTE = 16.4                              # la patte est coupée là, juste au-dessus de son cran : elle est un peu plus souple que la vraie


def e6_patte(p, nom="6"):
    """Patte gauche de la trappe et sa bande de dos ; langue de guidage ajoutée."""
    z1 = C.Z_PLAT + R_; by = C.BAT_Y; zt = z1 + H_PATTE
    q = decoupe(p["trappe_batterie"], (-60, -20, Y_LANGUE, by + 6, z1 + .4, zt), "patte de la trappe", 500, 1700)
    f = [k for k in q.faces("|Y").vals() if abs(k.Center().y - (by + 1.9)) < .01]; assert f, "patte de la trappe : face extérieure introuvable à BAT_Y + 1,9"
    zp = q.val().BoundingBox().zmax; xm = X_LANGUE - (zp - z1 - 14)                       # zp : face posée sur le plateau
    l = coin_xz(Y_LANGUE, Y_LANGUE + 2.4, [(-43.6, z1 + .4), (X_LANGUE, z1 + .4), (X_LANGUE, z1 + 14), (xm, zp), (-43.6, zp)] if xm > -43.6 else
                [(-43.6, z1 + .4), (X_LANGUE, z1 + .4), (X_LANGUE, z1 + 14), (-43.6, z1 + 14 + X_LANGUE + 43.6)])
    x0 = q.val().BoundingBox().xmin
    w = q.union(l).union(boite(x0, -34.0, Y_LANGUE - 9, by + 1.0, zp - SEM, zp)).union(boite(-43.4, -41.0, Y_LANGUE, by + 1.0, z1 + 8, zp))      # pied : tient sur le plateau, sert de poignée ; la patte reste libre
    w = pose(imprime(w, C, "trappe_batterie"), 0, 0); k = w.val().BoundingBox()
    return graver(w, [(nom, k.xmin + 5.5, k.ymax - 4.2, SEM)])


def e7_verrou(p):
    """Côté gauche de la cale 2x850 : languette à dent, patte à pincer, longeron."""
    z1 = C.Z_PLAT + R_
    q = decoupe(p["cale_2x850"], (-60, 60, 27.6, C.BAT_Y + 3, z1, z1 + 30), "verrou de la cale", 600, 1500)
    assert q.val().BoundingBox().ymax > C.BAT_Y + .8, "dent du verrou absente de la découpe"
    b = q.val().BoundingBox(); e = b.zmin
    q = q.union(boite(b.xmax - 1.5, b.xmax + 7.5, 27.6, C.BAT_Y - .4, e, e + SEM))      # languette du repère, dans la largeur du passage
    q = pose(q, 0, 0); b = q.val().BoundingBox()
    return graver(q, [("7", b.xmax - 3.9, 3.3, SEM)])


def vraies_pieces():
    p = C.pieces(["bassin", "platine", "chaise_cou", "trappe_batterie", "support_cartes", "cale_2x850"]); p["cou"] = T.cou(); return p


def eprouvettes(p, graver_=True):
    global GRAVER
    GRAVER = graver_
    f = dict(e1_insert_M3=e1_insert, e2_taraud_M3=e2_m3, e2_taraud_Pi=e2_pi, e2_taraud_M2=e2_m2, e3_tete_M3=e3_m3, e4_servo=e4_servo, e5_palonniers=e5_palonniers,
             e6_7_platine=bloc_clips, e6_patte_trappe=e6_patte, e7_verrou_cale=e7_verrou)
    return {n: un(g(p), n) for n, g in f.items()}


def retouche(p, graver_=True):
    """Deuxième tournée : seulement ce que la première a fait changer."""
    global GRAVER
    GRAVER = graver_
    f = dict(e2_taraud_M3=e2_m3, e2_taraud_Pi=e2_pi, e4_logement_1_serre=lambda p: e4b_anneau(.10, "1"), e4_logement_2_actuel=lambda p: e4b_anneau(.25, "2"), e6_7_platine=bloc_clips, e6_patte_trappe=e6_patte, e6_patte_serree=e6_bis, e7_verrou_cale=e7_verrou)
    return {n: un(g(p), n) for n, g in f.items()}


# ------------------------------------------------------------------ plateau
def ranger(P):
    """Rangées, de la plus profonde à la moins profonde."""
    r = {}; x = y = h = 0.0
    for n in sorted(P, key=lambda n: -P[n].val().BoundingBox().ylen):
        b = P[n].val().BoundingBox()
        if x and x + b.xlen > PLATEAU - 6:            # 3 mm de bordure possibles de chaque côté
            x, y, h = 0.0, y + h + ESPACE, 0.0
        r[n] = pose(P[n], x, y); x += b.xlen + ESPACE; h = max(h, b.ylen)
    q = cq.Compound.makeCompound([w.val() for w in r.values()]); b = q.BoundingBox()
    assert b.xlen <= PLATEAU and b.ylen <= PLATEAU, f"ne tient pas sur un plateau : {b.xlen:.0f} x {b.ylen:.0f}"
    return r, q


# ------------------------------------------------------------------ contrôles (fonctions de verif/verif_geometrie.py)
CIEL_ = 0.5
HERITE = {"e2_taraud_M2": (CIEL_, .34, "paroi de 0,4 mm entre la vis et la centrale, comme sur la platine : la tête de vis doit mordre sur le circuit")}                         # écarts acceptés exprès : nom -> (mm en l'air, paroi mini, raison) ; vide : une vraie pièce qui a un défaut le montre ici
CIEL = CIEL_                          # mm : haut des trous ronds couchés, sans gravité jusque-là (Ø6,5 : 0,49)


def controler(P, P0):
    """P : éprouvettes ; P0 : les mêmes sans repères gravés, pour l'épaisseur des parois (sous un repère il reste SEM - GRAV)."""
    import verif_geometrie as G
    import trimesh
    bon = True; R = {}
    print(f"{'éprouvette':17} {'x':>6} {'y':>6} {'z':>5} {'cm3':>5} | étanche corps | en l'air  pente  îlot  pont | paroi mini")
    for n, w in P.items():
        s = w.val(); v, f = s.tessellate(0.02, 0.1); m = trimesh.Trimesh([q.toTuple() for q in v], f, process=False); m.merge_vertices(digits_vertex=5)
        e = G.etat_maille(m); K = G.couches(m); S = G.surplombs(K); b = s.BoundingBox()
        en = max([q["val"] for q in S if q["type"] == "encorbellement"], default=0); pe = max([q["val"] for q in S if q["type"] == "pente"], default=0); il = sum(q["aire"] for q in S if q["type"] == "îlot"); po = max([q["val"] for q in S if q["type"].startswith("pont")], default=0)
        v, f = P0[n].val().tessellate(0.02, 0.1); m0 = trimesh.Trimesh([q.toTuple() for q in v], f, process=False); m0.merge_vertices(digits_vertex=5)
        F, N, Ep, par = G.rayons_parois(m0); ep = float(Ep[par].min()); le, lp, h = HERITE.get(n, (CIEL, .84, "")); k = par & (Ep < lp)
        if k.any():                 # même règle que verif_geometrie.res_parois : moins de 1 mm2 d'un seul tenant, c'est une pointe de biseau
            i = np.where(k)[0]; am = G.amas(F[i]); u = m0.area / len(F) / 2
            for j in range(am.max() + 1):
                if (am == j).sum() * u < 1: k[i[am == j]] = False
        ok = e["etanche"] and e["corps"] == 1 and G.ecart_couches(m, K) < 2 and il == 0 and en <= le and po <= 20 and not k.any(); bon &= ok
        R[n] = dict(m=m, C=K)
        print(f"{n:17} {b.xlen:6.1f} {b.ylen:6.1f} {b.zlen:5.1f} {s.Volume() / 1000:5.2f} | {str(e['etanche']):7} {e['corps']:5} | {en:7.2f} {pe:6.2f} {il:5.1f} {po:5.1f} | {ep:5.2f}  {'À VOIR' if not ok else 'OK' if not h else 'OK, hérité : ' + h}")
        if not ok:
            print(f"      étanche {e['etanche']}, corps {e['corps']}, volume des couches à {G.ecart_couches(m, K):.2f} % de la maille")
            for g in G.groupe([q for q in S if q["type"] != "pont"]):
                print("     ", g[0]["type"], G.resume(g)["t"], f"dépasse de {G.resume(g)['val']:.2f}")
            if k.any():
                print("      parois trop fines :", int(k.sum()), "points, mini", round(float(Ep[k].min()), 2), "vers", np.round(np.median(F[k], axis=0), 1))
    return bon, R


if __name__ == "__main__":
    nouv = "--retouche" in sys.argv; jeu, plat = (retouche, "plateau_retouche") if nouv else (eprouvettes, "plateau")
    p = vraies_pieces(); P = jeu(p); bon, _ = controler(P, jeu(p, False)); P, q = ranger(P); b = q.BoundingBox()
    print(f"plateau : {b.xlen:.1f} x {b.ylen:.1f} mm ; volume {sum(w.val().Volume() for w in P.values()) / 1000:.1f} cm3 ; contrôles {'tous bons' if bon else 'À VOIR'}")
    if "--sans-export" not in sys.argv:
        for d in ("step", "stl"):
            os.makedirs(f"{ICI}/{d}", exist_ok=True)
        for n, w in P.items():
            s = pose(w, 0, 0).val(); cq.exporters.export(cq.Workplane(obj=s), f"{ICI}/step/{n}.step"); s.exportStl(f"{ICI}/stl/{n}.stl", 0.02, 0.1, relative=False)
        cq.exporters.export(cq.Workplane(obj=q), f"{ICI}/step/{plat}.step"); q.exportStl(f"{ICI}/stl/{plat}.stl", 0.02, 0.1, relative=False)
    sys.exit(0 if bon else 1)
