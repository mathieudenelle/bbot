"""Résistance des pièces imprimées : éléments finis avec contact (elements_finis.py) et formules pour les vis, inserts et verrous.

  python cad/verif/verif_resistance.py                          tous les cas, voxels de 1,2 mm (2 processus)
  python cad/verif/verif_resistance.py --cas chaise --pas 0.9   un seul groupe, autre finesse ; groupes : voir GROUPES
  python cad/verif/verif_resistance.py --autotest               défauts volontaires seulement
  --reprendre : relit les groupes déjà calculés dont ni les pièces ni le code n'ont changé (gardés dans .cache) ; --rapide : sans la 2e finesse

HYPOTHÈSES (toutes « supposé », aucune éprouvette cassée) :
  PETG imprimé, buse 0,4, bien séché : E 1700 MPa, nu 0,38 ; limite dans la couche 40 MPa ; entre couches 24 MPa (abattement 0,6).
  Critère : utilisation = max(von Mises / 40 ; racine(traction² + 3 cisaillement²) entre couches / 24) ; marge = 1 / utilisation,
    moyennée sur la moitié la plus chargée de la matière dans 1,5 mm. C'est la première fissure, pas la ruine.
  Remplissage : parois de n x 0,42 mm et 1,0 mm dessus/dessous pleins ; au coeur, raideur x taux**1,5 (0,16 à 30 %, 0,46 à 60 %).
  Efforts statiques équivalents (150 N, 300 N : cas imposés) ; pas de fatigue, de fluage ni d'effet de vitesse.
"""
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time

import numpy as np

import commun
import elements_finis as ef
import corps as c
import tete as t
from commun import Resultat, V, piece
from elements_finis import Corps, Modele

SEUIL = commun.SEUILS["marge"]
PETG = dict(E=1700.0, nu=0.38, couche=40.0, inter=24.0)
REGLAGES = {"chaise_cou": (6, 0.60), "cou": (5, 0.40), "cale_2x850": (3, 0.15), "cale_titan": (3, 0.15)}      # (parois, remplissage) des README ; 4 parois, 30 % ailleurs
CORDON, DESSUS = 0.42, 1.0
G = 9.81
MASSE, CHUTE = 1.497, 0.35                       # kg (README du corps), m
M_BAT, DECEL = 0.260, 300.0                      # batterie la plus lourde ; décélération supposée, m/s2 (31 g) -> 78 N
RQ = 0.7071


# ------------------------------------------------------------------ fabrique
def axe(nom):
    r = commun.orientation(nom)
    if not r:
        return (0, 0, 1)
    import cadquery as cq
    z = cq.Vertex.makeVertex(0, 0, 1).rotate(V(0, 0, 0), V(*r[0]), -r[1]); return (z.X, z.Y, z.Z)


def imprime(nom, forme=None):
    n, x = REGLAGES.get(nom, (4, 0.30)); return Corps(nom, piece(nom) if forme is None else forme, PETG, axe(nom), n * CORDON, DESSUS, x)


def dur(nom, *w):                                # servo, vis : indéformable
    return Corps(nom, ef.trimesh.util.concatenate([ef.maillage(q) for q in w]), None)


def fixe(nom, forme=None):                       # pièce voisine, rigide et immobile
    return Corps(nom, piece(nom) if forme is None else forme, None)


def portee(x, y, z, r1=2.8, s=1):                # dessous d'une tête de vis d'axe Z
    return lambda p, n: (np.hypot(p[:, 0] - x, p[:, 1] - y) < r1) & (abs(p[:, 2] - z) < .06) & (n[:, 2] * s > .9)


def effort(F, sens, centre, corps, rayon=12, **k):
    return [dict(F=F, sens=sens, centre=centre, corps=corps, rayon=rayon, **k)]


# ------------------------------------------------------------------ modèles : chacun rend (modèle, [(nom du cas, effort affiché, charges)])
SENS = {"arrière": (-1, 0, 0), "avant": (1, 0, 0), "côté droit": (0, -1, 0), "côté gauche": (0, 1, 0)}


def g_chaise(pas, chaise=None, platine=None, cas=None):
    """Bassin rigide ; platine tenue par ses 8 vis et posée sur le bassin ; chaise sur 4 vis + contact ; servo indéformable tenu par 4 M2
    (serrage axial, appui latéral après 0,15 mm de jeu) et par les parois de la chaise ; effort à z = 160, 70 mm au-dessus de l'axe."""
    zt, zi, X, Z = c.Z_CHAISE + c.FOND_CHAISE, c.Z_CHAISE - 5.7, c.COU_X, c.COU_Z
    vis = [w for x, y in c.POTEAUX_COU for w in (c.cyl(x, y, zt, zt + 3, 5.5), c.cyl(x, y, zi, zt + .1, 2.9), c.cyl(x, y, zi, c.Z_CHAISE, 4.0))]
    sv = [commun.servo_cou(), c.boite(9, 21, -6, 6, Z + 10, 162)]
    for dz in (-10.2, 10.2):
        for x, s in ((X - 29, 1), (X - 32.8, -1)):
            sv += [c.cyl_dir((x, 12 * s, Z + dz), (0, s, 0), 2, 6.3), c.cyl_dir((x, 18.2 * s, Z + dz), (0, s, 0), 3.8, 1.3)]
    M = Modele([imprime("platine", platine), imprime("chaise_cou", chaise)] + [dur(f"vis{i}", *vis[3 * i:3 * i + 3]) for i in range(4)] + [dur("servo", *sv)], pas, verbeux=True)
    for i, (x, y) in enumerate(c.VIS_PLATINE):
        for s in (-1, 1):
            M.lie("platine", sel=portee(x, s * y, c.Z_PLAT if i < 2 else c.Z_BASSIN + c.FOND_VIS), nom=f"vis platine {i}{'DG'[s > 0]}")
    M.contact("platine", fixe("bassin"), .3)
    for i in range(4):
        M.lie(f"vis{i}", "platine", nom=f"insert poteau {i}", gmax=.1)
        M.lie(f"vis{i}", "chaise_cou", lambda p, n: (n[:, 2] < -.9) & (abs(p[:, 2] - zt) < .06), gmax=.1, nom=f"vis chaise {i}")
    for x, s in ((X - 29, 1), (X - 32.8, -1)):
        for dz in (-10.2, 10.2):
            M.lie("servo", "chaise_cou", lambda p, n: (abs(p[:, 1] * s - 18.2) < .06) & (abs(n[:, 1]) > .9) & (np.hypot(p[:, 0] - x, p[:, 2] - Z - dz) < 3), mode="normal", gmax=.15, nom=f"M2 {'DG'[s > 0]}{'bh'[dz > 0]}")
    M.contact("chaise_cou", "platine", .3); M.contact("servo", "chaise_cou", .6)
    q = lambda F, d: [dict(corps="servo", F=F, sens=SENS[d], sel=lambda p, n: (p[:, 2] > 158) & (abs(n[:, 2]) < .5))]
    L = [(f"150 N tête bloquée, {d}", "150 N à z 160", q(150, d)) for d in SENS] + [(f"servo qui patine 2,94 N.m, {d}", "42 N à z 160", q(42, d)) for d in ("arrière", "avant")]
    return M, [L[i] for i in cas] if cas else L


COQUE = {"arête du toit avant": ((-RQ, 0, -RQ), (38, 0, 78), "coque_avant"), "arête du toit arrière": ((RQ, 0, -RQ), (-40, 0, 78), "coque_arriere"),
         "arête du toit, flanc avant": ((0, -RQ, -RQ), (12, 49.5, 78), "coque_avant"), "arête du toit, flanc arrière": ((0, -RQ, -RQ), (-15, 49.5, 78), "coque_arriere"),
         "coin haut avant": ((-.58, -.58, -.58), (32, 38, 75), "coque_avant"), "coin haut arrière": ((.58, -.58, -.58), (-34, 40, 75), "coque_arriere"),
         "coin bas avant": ((-.77, -.64, 0), (33, 44, 56), "coque_avant"), "coin bas arrière": ((.74, -.67, 0), (-37, 47, 56), "coque_arriere"),
         "bord du cou, avant": ((0, 0, -1), (35, 0, 84), "coque_avant"), "bord du cou, côté": ((0, 0, -1), (8, 33, 84), "coque_avant"), "bord du cou, arrière": ((0, 0, -1), (-33, 0, 84), "coque_arriere")}


def g_coques(pas, ar=None, av=None, cas=None, chaise=True, F=300.0):
    """2 coques séparées, en contact par leur languette ; vis latérales bloquées sur la platine ; platine et bassin rigides, avec leurs jeux ;
    chaise du cou déformable (vissée, posée sur la platine rigide) sur laquelle la coque vient s'appuyer. Trappe ignorée (prudent)."""
    L = [imprime("coque_avant", av), imprime("coque_arriere", ar)] + ([imprime("chaise_cou")] if chaise else []); M = Modele(L, pas, verbeux=True)
    for i, p in enumerate(c.VIS_COQUE):
        o, m = c.normale(p); o = np.array([*(o - m * c.H_TETE), c.Z_VIS_COQUE]); m = np.array([*m, 0.0])
        def tete_vis(p_, n, o=o, m=m):
            d = p_ - o; h = d @ m; return (np.linalg.norm(d - h[:, None] * m, axis=1) < 2.8) & (abs(h) < .15) & (n @ m > .9)
        M.lie("coque_avant" if o[0] > 0 else "coque_arriere", sel=tete_vis, nom=f"vis coque {i}")
    pl, ba = fixe("platine"), fixe("bassin")
    for n in ("coque_avant", "coque_arriere"):
        M.contact(n, pl, .8); M.contact(n, ba, .4)
        if chaise: M.contact(n, "chaise_cou", 1.0)
    M.contact("coque_arriere", "coque_avant", .8)
    if chaise:
        for i, (x, y) in enumerate(c.POTEAUX_COU): M.lie("chaise_cou", sel=portee(x, y, c.Z_CHAISE + c.FOND_CHAISE), nom=f"vis chaise {i}")
        M.contact("chaise_cou", pl, .3)
    return M, [(n, f"{F:.0f} N", effort(F, d, o, q)) for n, (d, o, q) in COQUE.items() if not cas or n in cas]


def g_cou(pas, forme=None):
    """Palonnier moteur bloqué, palonnier fou libre de tourner autour de Y ; vis par la face d'appui de leur tête ; mât indéformable à la place de la tête."""
    X, Z, h = c.COU_X, c.COU_Z, c.COU_Z + t.H_COU; S4 = [(a, b) for a in (-4.95, 4.95) for b in (-4.95, 4.95)]
    tan = lambda y, s: [c.cyl_dir((X, y - 2 * s, Z), (0, s, 0), 20, 2)] + [w for a, b in S4 for w in (c.cyl_dir((X + a, y - s, Z + b), (0, s, 0), 2.9, 5.1), c.cyl_dir((X + a, y + (4 - (s > 0 > b)) * s, Z + b), (0, s, 0), 5.4, 2.5))]
    mat = [c.cyl(X, 0, h, 162, 18)] + [w for a, b in S4 for w in (c.cyl(X + a, b, h - 3.7, h + 1, 2.9), c.cyl(X + a, b, h - 6.6, h - 3.6, 5.4))]
    M = Modele([imprime("cou", forme), dur("moteur", *tan(t.Y_PAL, 1)), dur("fou", *tan(t.Y_FOU, -1)), dur("mat", *mat)], pas, verbeux=True)
    M.lie("moteur", sel=lambda p, n: p[:, 1] < t.Y_PAL - 1.9, nom="palonnier moteur", k=5e4)
    M.lie("fou", sel=lambda p, n: (abs(n[:, 1]) < .1) & (p[:, 1] > t.Y_FOU + .5) & (np.hypot(p[:, 0] - X, p[:, 2] - Z) > 9), mode="normal", nom="palonnier fou, radial")
    M.lie("fou", sel=lambda p, n: p[:, 1] > t.Y_FOU + 1.9, mode="normal", nom="palonnier fou, axial")
    M.lie("moteur", "cou", lambda p, n: (n[:, 1] < -.9) & (abs(p[:, 1] - t.Y_PAL - np.where(p[:, 2] < Z, 3, 4)) < .06), gmax=.15, nom="vis palonnier moteur")
    M.lie("fou", "cou", lambda p, n: (n[:, 1] > .9) & (abs(p[:, 1] - t.Y_FOU + 4) < .06), gmax=.15, nom="vis palonnier fou")
    M.lie("mat", "cou", lambda p, n: (n[:, 2] > .9) & (abs(p[:, 2] - h + 3.6) < .06), gmax=.15, nom="vis palonnier lacet")
    for q in ("moteur", "fou", "mat"): M.contact(q, "cou", .4)
    q = lambda F, d: [dict(corps="mat", F=F, sens=d, sel=lambda p, n: (p[:, 2] > 158) & (abs(n[:, 2]) < .5))]
    return M, [(f"150 N tête bloquée, {d}", "150 N à z 160", q(150, s)) for d, s in SENS.items()] + [("servo qui patine 2,94 N.m, arrière", "42 N à z 160", q(42, SENS["arrière"])), ("servo qui patine 2,94 N.m, avant", "42 N à z 160", q(42, SENS["avant"])), ("300 N sur la tête, vers le bas", "300 N", q(300, (0, 0, -1)))]


def g_bassin(pas, forme=None, cas=None):
    """Bassin tenu par ses 8 inserts, appuyé sous la platine rigide. Servos de lacet absents pour les chocs (prudent)."""
    M = Modele([imprime("bassin", forme)], pas, verbeux=True)
    for i, (x, y) in enumerate(c.VIS_PLATINE):
        for s in (-1, 1): M.lie("bassin", sel=lambda p, n: (abs(np.hypot(p[:, 0] - x, p[:, 1] - s * y) - 2) < .1) & (p[:, 2] > c.Z_BASSIN - 5.7), nom=f"insert bassin {i}{'DG'[s > 0]}")
    M.contact("bassin", fixe("platine"), .3)
    L = [("chanfrein avant, 45°", (-RQ, 0, RQ), (36, 0, 21)), ("avant, horizontal", (-1, 0, 0), (41, 0, 33)), ("arrière, horizontal", (1, 0, 0), (-45, 0, 33)), ("flanc", (0, -1, 0), (-5, 53, 34)), ("flanc bas", (0, -1, 0), (-12, 46, 16)),
         ("dessous avant", (0, 0, 1), (22, 0, 3)), ("coin avant", (-RQ, -RQ, 0), (31, 45, 37))]
    return M, [(n, "300 N", effort(300, d, o, "bassin", portee=20)) for n, d, o in L if not cas or n in cas]


def g_lacet(pas, forme=None):
    """Bassin + servo de lacet gauche indéformable dans sa poche : 4 M2 (la tête tire, le fond de poche pousse, 0,15 mm de jeu latéral) et contact avec les parois."""
    zs = c.SZ_HAUT + 2.3; sv = [commun.jambes()["servo_lacet_G"]]
    for x in (-32.8, -8.3):
        for s in (-1, 1): sv += [c.cyl(x, c.Y_LACET + 10.2 * s, 30, zs + .1, 2.0), c.cyl(x, c.Y_LACET + 10.2 * s, zs, zs + 1.3, 3.8)]
    M = Modele([imprime("bassin", forme), dur("servo", *sv)], pas, verbeux=True)
    for i, (x, y) in enumerate(c.VIS_PLATINE):
        for s in (-1, 1): M.lie("bassin", sel=lambda p, n: (abs(np.hypot(p[:, 0] - x, p[:, 1] - s * y) - 2) < .1) & (p[:, 2] > c.Z_BASSIN - 5.7), nom=f"insert bassin {i}{'DG'[s > 0]}")
    M.contact("bassin", fixe("platine"), .3)
    M.contact("servo", "bassin", .6, sel=lambda p, n: abs(n[:, 2]) < .7); M.contact("servo", "bassin", .4, sel=lambda p, n: abs(n[:, 2]) > .9, jeu=0)      # boîtier serré contre le fond de poche, têtes M2 contre leur lamage
    tout = lambda p, n: np.ones(len(p), bool)
    return M, [("chute sur un pied, vers le haut", "300 N", [dict(corps="servo", F=300, sens=(0, 0, 1), sel=tout)]), ("jambe tirée vers le bas", "100 N", [dict(corps="servo", F=100, sens=(0, 0, -1), sel=tout)])] + \
        [(f"couple de {n} au patinage", "2,94 N.m", [dict(corps="servo", couple=v)]) for n, v in (("roulis", (2940, 0, 0)), ("tangage", (0, 2940, 0)), ("lacet", (0, 0, 2940)))]


def g_tete(pas, capot=None, socle=None, cas=None):
    """Socle vissé (4 M2) sous le servo de lacet immobile, capot tenu par 4 M3 ; visage libre dans sa rainure (contact, jeu réel)."""
    X, z = c.COU_X, t.Z0; vis = [[c.cyl(X + x, s * y, z + t.Z_MIL - 7.5, z + t.Z_MIL - 4.5, 5.5), c.cyl(X + x, s * y, z + t.Z_MIL - 4.6, z + t.Z_MIL + 5.8, 2.9), c.cyl(X + x, s * y, z + t.Z_MIL + .1, z + t.Z_MIL + 5.8, 4.0)] for x, y in t.VIS_TETE for s in (-1, 1)]
    M = Modele([imprime("tete_socle", socle), imprime("tete_capot", capot), imprime("tete_visage")] + [dur(f"vis{i}", *w) for i, w in enumerate(vis)], pas, verbeux=True, faible=.5); M.depart = .3
    for i, x in enumerate((8.3, 29.0)):
        for s in (-1, 1): M.lie("tete_socle", sel=portee(X + x, s * 10.25, z + .2, 2.0, -1), nom=f"M2 tête {i}{'DG'[s > 0]}")
    M.contact("tete_socle", fixe("servo", commun.servo_tete()), .5)
    for i in range(4):
        M.lie(f"vis{i}", "tete_socle", lambda p, n: (n[:, 2] > .9) & (abs(p[:, 2] - z - t.Z_MIL + 4.5) < .06), gmax=.1, nom=f"vis tête {i}"); M.lie(f"vis{i}", "tete_capot", gmax=.1, nom=f"insert tête {i}")
    M.contact("tete_capot", "tete_socle", .6); M.contact("tete_visage", "tete_capot", .5); M.contact("tete_visage", "tete_socle", .5); M.contact("tete_capot", fixe("servo", commun.servo_tete()), .8)
    L = [("haut", (0, 0, -1), (20, 0, 181), "tete_capot"), ("avant, bord de la visière", (-1, 0, 0), (68, 0, 178), "tete_capot"), ("avant, bord du socle", (-1, 0, 0), (65, 0, 134), "tete_socle"),
         ("arête avant haute, 45°", (-RQ, 0, -RQ), (66, 0, 179), "tete_capot"), ("côté, pointe", (0, -1, 0), (30, 50, 156), "tete_capot"), ("côté, chanfrein du haut", (0, -RQ, -RQ), (25, 44, 172), "tete_capot"), ("arrière", (1, 0, 0), (-17, 0, 165), "tete_capot")]
    return M, [(n, "300 N", effort(300, d, o, q)) for n, d, o, q in L if not cas or n in cas]


def g_trappe(pas, forme=None):
    """Trappe tenue par contact seulement : rainure du bassin, crans de la platine, bord de la coque arrière (tous rigides)."""
    M = Modele([imprime("trappe_batterie", forme)], pas, verbeux=True, faible=.3)
    for q in ("bassin", "platine", "coque_arriere"): M.contact("trappe_batterie", fixe(q), .8)
    for s in (-1, 1):                            # rampe à 45 degrés du bossage contre l'arête arrière du cran de la platine (x = -34,25)
        M.appui("trappe_batterie", lambda p, n: (abs(p[:, 0] + 34.25) < .3) & (p[:, 1] * s > c.BAT_Y + 1.6) & (n[:, 0] < -.5) & (n[:, 1] * s > .3), nom=f"cran {'DG'[s > 0]}")
    dedans = lambda p, n: (n[:, 0] > .5) & (p[:, 0] < -36) & (abs(p[:, 1]) < 34) & (p[:, 2] > 50) & (p[:, 2] < 72)
    return M, [("batterie poussée (verrous de cale lâchés)", f"{M_BAT * DECEL:.0f} N", [dict(corps="trappe_batterie", F=M_BAT * DECEL, sens=(-1, 0, 0), sel=dedans)]),
               ("choc sur le dos, milieu", "300 N", effort(300, (1, 0, 0), (-45, 0, 52), "trappe_batterie")), ("tirage à la poignée", "40 N", effort(40, (-1, 0, 0), (-44.6, 0, 67), "trappe_batterie"))]


def g_clips(pas, forme=None):
    """Patte de la trappe : corps de la trappe bloqué (x < -42), effort de 10 N sur le bossage ; ramené à la course du clic."""
    M = Modele([imprime("trappe_batterie", forme)], pas, verbeux=True); M.lie("trappe_batterie", sel=lambda p, n: (p[:, 0] < -42.0), nom="corps")
    return M, [("patte au clic", "10 N", [dict(corps="trappe_batterie", F=10, sens=(0, -1, 0), sel=lambda p, n: (p[:, 1] > c.BAT_Y + 2.5) & (p[:, 0] > -34) & (p[:, 0] < -33) & (n[:, 1] > .9))])]


def g_verrou(pas, forme=None):
    """Cale 2x850 bloquée par ses traverses ; 1) effort latéral sur la dent, 2) sur la patte à pincer, 3) batterie qui pousse sur l'arrêt arrière, dents dans les crans."""
    M = Modele([imprime("cale_2x850", forme)], pas, verbeux=True); M.lie("cale_2x850", sel=lambda p, n: (abs(p[:, 1]) < 28) & (p[:, 0] > -27), nom="cale")
    return M, [("dent au clic", "5 N", [dict(corps="cale_2x850", F=5, sens=(0, -1, 0), sel=lambda p, n: (p[:, 1] > 35.7))]),
               ("patte pincée", "5 N", [dict(corps="cale_2x850", F=5, sens=(0, -1, 0), sel=lambda p, n: (p[:, 1] > 34.1) & (p[:, 0] < -37) & (n[:, 1] > .9))])]


def g_batterie(pas, forme=None):
    """Cale posée dans la platine rigide, tenue par ses 2 dents dans leurs crans. 2 batteries indéformables, guidées tout droit
    par le logement, poussent l'arrêt arrière et empêchent la cale de se soulever."""
    bt = commun.batteries("2x850"); M = Modele([imprime("cale_2x850", forme)] + [dur(n, s) for n, s in bt.items()], pas, verbeux=True, faible=.3); M.depart = .5
    M.contact("cale_2x850", fixe("platine"), .7)
    for n in bt: M.lie(n, sel=lambda p, q: abs(q[:, 0]) < .1, mode="normal", nom=f"guidage {n}", k=5.0); M.contact(n, "cale_2x850", .8)
    F = M_BAT * DECEL
    return M, [("batteries lancées vers l'arrière", f"{F:.0f} N", [dict(corps=n, F=F / 2, sens=(-1, 0, 0), sel=lambda p, n: n[:, 0] > .9) for n in bt])]


GROUPES = dict(chaise=g_chaise, coques=g_coques, cou=g_cou, bassin=g_bassin, lacet=g_lacet, tete=g_tete, trappe=g_trappe, clips=g_clips, verrou=g_verrou, batterie=g_batterie)


def calcule(groupe, pas, **k):
    M, L = GROUPES[groupe](pas, **k); R = M.resoudre_tous([(n, q) for n, _, q in L])
    for r, (n, f, _) in zip(R, L):
        r.update(cas=n, effort=f, pas=pas); print(resume(r), flush=True)
    return R


def resume(r):
    if "erreur" in r: return f"  {r['cas']} : NON EXÉCUTÉ, {r['erreur']}"
    return f"  {r['cas']:44.44} marge {r['marge']:.2f} flèche {r['fleche']} stable {r['stable']}\n" + "\n".join(f"      {n:16} {z['marge']:5.2f} en {z['xyz']} vm {z['vm']} entre couches {z['inter']} pic {z['pic']}" for n, q in r["zones"].items() for z in q[:3]) + f"\n      liaisons {r['reactions']}\n      contacts {r['contacts']}  moyenne simple 2 mm {r['simple']}"


# ------------------------------------------------------------------ exécution en processus séparés, 2 au plus
# groupe : (voxel, cas : None = tous, voxel de contrôle, cas de contrôle), pièces dont il dépend
PLAN = {"chaise": (1.2, None, 0.9, "0"), "coques": (1.2, None, 0.9, "arête du toit avant|arête du toit arrière|bord du cou, arrière"), "cou": (1.2, None, 0.8, None), "bassin": (1.2, None, 0.9, "chanfrein avant, 45°|avant, horizontal|dessous avant"),
        "lacet": (1.2, None, 0.9, None), "tete": (1.2, None, 0.9, "haut|avant, bord de la visière"), "trappe": (0.8, None, 0.6, None), "clips": (0.8, None, 0.5, None), "verrou": (0.8, None, 0.5, None), "batterie": (0.8, None, 0.6, None)}
DEPEND = {"chaise": ["chaise_cou", "platine", "bassin"], "coques": ["coque_avant", "coque_arriere", "chaise_cou", "platine", "bassin"], "cou": ["cou"], "bassin": ["bassin", "platine"], "lacet": ["bassin", "platine"], "tete": ["tete_socle", "tete_capot", "tete_visage"],
          "trappe": ["trappe_batterie", "bassin", "platine", "coque_arriere"], "clips": ["trappe_batterie"], "verrou": ["cale_2x850"], "batterie": ["cale_2x850", "platine", "chaise_cou"]}


def fichier(g, pas):
    """Résultat gardé tant que ni les pièces du groupe ni le code n'ont changé."""
    h = hashlib.sha1("".join(inspect.getsource(f) for f in (GROUPES[g], imprime, dur, fixe, portee, effort, calcule)).encode()); h.update(open(ef.__file__, "rb").read()); h.update(repr((PETG, REGLAGES, CORDON, DESSUS, M_BAT * DECEL, SENS, COQUE, PLAN[g])).encode())
    for n in DEPEND[g]:
        s = piece(n); k = s.CenterOfMass if hasattr(s, "CenterOfMass") else s.Center(); h.update(f"{s.Volume():.2f} {s.Area():.2f} {k.x:.3f} {k.y:.3f} {k.z:.3f}".encode())
    return os.path.join(commun.CACHE, f"resistance_{g}_{pas}_{h.hexdigest()[:10]}.json")


def commande(g, pas):
    return f"python cad/verif/verif_resistance.py --cas {g} --pas {pas}"


def lance(travaux):
    """travaux : [(groupe, pas)] ; rend {(groupe, pas): résultats ou texte d'erreur}."""
    a_faire = [k for k in travaux if not ("--reprendre" in sys.argv and os.path.exists(fichier(*k)))]; cours = {}; err = {}
    while a_faire or cours:
        while a_faire and len(cours) < 2:
            k = a_faire.pop(0); j = open(os.path.join(commun.CACHE, f"resistance_{k[0]}_{k[1]}.log"), "w", encoding="utf8")
            if os.path.exists(fichier(*k)): os.remove(fichier(*k))
            cours[k] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), "--cas", k[0], "--pas", str(k[1])], stdout=j, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf8"}), j, time.time())
        for k, (p, j, t0) in list(cours.items()):
            if p.poll() is not None:
                j.close(); del cours[k]; print(f"  {k[0]} {k[1]} mm : {time.time() - t0:.0f} s", flush=True)
                if p.returncode: err[k] = open(j.name, encoding="utf8").read()[-300:]
        time.sleep(.5)
    return {k: json.load(open(fichier(*k), encoding="utf8")) if os.path.exists(fichier(*k)) else err.get(k, "aucun résultat") for k in travaux}


# ------------------------------------------------------------------ formules
CISAIL = PETG["inter"] / 3 ** .5                 # 13,9 MPa


def insert(L, D=4.6, plein=0.5):
    """Arrachement d'un insert M3 à chaud : cisaillement du cylindre de plastique, molette remplie à moitié (supposé). N"""
    return np.pi * D * L * CISAIL * plein


def autotaraudee(L, d=3.0, plein=0.6):
    return np.pi * d * L * CISAIL * plein


def poinconne(e, d=5.5):
    return np.pi * d * e * CISAIL


COURSE_CLIP = 0.6                                # bossage de la patte (BAT_Y + 2,6) contre la paroi de la platine (BAT_Y + 2)
COURSE_VERROU = 35.8 - c.BAT_Y                   # dent de la cale (35,8) contre la paroi (34,6)


def marge_course(z, F, fleche, course):
    """Marge quand la déformation est imposée : l'effort calculé est ramené à la course."""
    return z * fleche / course, F * course / fleche


# ------------------------------------------------------------------ contrôles
def _lignes(g, R, R2):
    """Une ligne par cas et par pièce ; la marge retenue est la plus faible des 2 finesses."""
    pas = PLAN[g][0]; r = []
    if isinstance(R, str): return [Resultat("", "éléments finis", g, "marge", None, "", SEUIL, verdict="NON EXÉCUTÉ", detail=R, commande=commande(g, pas))]
    fins = {q["cas"]: q for q in R2} if isinstance(R2, list) else {}
    for q in R:
        if "erreur" in q: r.append(Resultat("", "éléments finis", g, q["cas"], None, "", SEUIL, verdict="NON EXÉCUTÉ", detail=q["erreur"], commande=commande(g, pas))); continue
        f = fins.get(q["cas"]); f = None if f and "erreur" in f else f
        for n, z in q["zones"].items():
            m, w, p = z[0]["marge"], z[0], pas; t_ = f"voxel {pas} mm"
            if f and f["zones"].get(n):
                w2 = f["zones"][n][0]; t_ += f" : {m:.2f}, {f['pas']} mm : {w2['marge']:.2f} ({w2['marge'] / m - 1:+.0%})"
                if w2["marge"] < m: m, w, p = w2["marge"], w2, f["pas"]
            C = {"clips": (10, COURSE_CLIP), "verrou": (5, COURSE_VERROU)}.get(g)
            if C and "pincée" not in q["cas"]:
                b = f if p != pas else q; m, F = marge_course(m, C[0], b["fleche"][0], C[1]); t_ += f" ; à la course de {C[1]:.1f} mm, effort {F:.1f} N ; contraintes données pour l'effort d'essai"
            elif C: continue
            anc = q["simple"][n] * 1.125 * (q["fleche"][0] / C[1] if C else 1); t_ += f" ; ancien critère (45/28 MPa, moyenne simple 2 mm) : {anc:.2f}"
            if not q["stable"]: t_ += " ; CONTACT NON STABILISÉ"
            r.append(Resultat("", "éléments finis", n, f"{q['cas']} ({q['effort']})", round(float(m), 2), "", SEUIL, detail=f"en {tuple(w['xyz'])}, von Mises {w['vm']} MPa, entre couches {w['inter']} MPa, {t_}", nature="calculé", commande=commande(g, p)))
    return r


def _tirage(R, prefixe):
    """Plus grand effort axial (Z) d'une famille de vis, et le cas."""
    v = [(abs(f[2]), q["cas"]) for q in R if "erreur" not in q for n, f in q["reactions"].items() if n.startswith(prefixe)]; return max(v) if v else (None, "")


def formules(D):
    r = []; cmd = "python cad/verif/verif_resistance.py --reprendre"
    def ajoute(objet, cas, cap, dem, det):
        r.append(Resultat("", "vis et inserts", objet, cas, None if dem is None else round(float(cap / dem), 2), "", SEUIL, detail=(f"tient {cap:.0f} N (supposé, à mesurer sur éprouvette), demande {dem:.0f} N ; {det}" if dem else "demande non calculée"), commande=cmd))
    ch, ba, la = (D[k] if isinstance(D[k], list) else [] for k in (("chaise", 1.2), ("bassin", 1.2), ("lacet", 1.2)))
    d, q = _tirage(ch, "insert poteau"); ajoute("insert M3 x 5,7, poteau de la platine", "arrachement", insert(5.7), d, q); ajoute("fond de 2 mm sous tête, chaise", "poinçonnement", poinconne(c.FOND_CHAISE), d, q)
    d, q = _tirage(ch, "vis platine"); ajoute("insert M3 x 5,7, bassin", "arrachement (tête 150 N)", insert(5.7), d, q)
    d2 = [_tirage(ch, f"vis platine {i}")[0] for i in range(4)]; ajoute("fond de 1,6 mm sous tête, platine", "poinçonnement", poinconne(c.FOND_VIS), max(d2[2:]) if d2[2] else None, "paires 2 et 3"); ajoute("fond de 3 mm sous tête, platine", "poinçonnement", poinconne(3), max(d2[:2]) if d2[0] else None, "paires 0 et 1")
    d, q = _tirage(ba + la, "insert bassin"); ajoute("insert M3 x 5,7, bassin", "arrachement (chocs du bassin)", insert(5.7), d, q)
    co = D[("coques", 1.2)]; v = [(np.linalg.norm(f), q["cas"]) for q in (co if isinstance(co, list) else []) if "erreur" not in q for n, f in q["reactions"].items() if n.startswith("vis coque")]
    d, q = max(v) if v else (None, ""); ajoute("insert M3 x 4, coques", "arrachement, résultante", insert(4.0), d, q + " ; résultante prise toute en traction : prudent")
    te = D[("tete", 1.2)]; d, q = _tirage(te if isinstance(te, list) else [], "insert tête"); ajoute("insert M3 x 5,7, capot", "arrachement", insert(5.7), d, q)
    a = DECEL; ajoute("autotaraudée M3 x 8, support des cartes", "arrachement", autotaraudee(8 - c.FOND_VIS), .080 * a / 3 * 2, f"cartes et support 80 g (supposé) à {a:.0f} m/s2, réparti sur 3 vis, x 2")
    ajoute("M2 x 8, Pi", "arrachement", autotaraudee(8 - 1.4, 2.0), .015 * a, "Pi 15 g sur une seule vis"); ajoute("autotaraudée M3 x 8, FE-URT-2", "arrachement", autotaraudee(5.0), .020 * a, "carte 20 g sur une seule vis"); ajoute("autotaraudée M2 x 4, IMU", "arrachement", autotaraudee(3.4 - 1.6, 2.0), .005 * a, "5 g")
    aire = 1.2 * 3.2; ajoute("dent du verrou de cale", "écrasement de la face d'arrêt", aire * PETG["couche"], M_BAT * DECEL / 2, f"face {aire:.1f} mm2, 2 dents")
    ajoute("dent du verrou de cale", "cisaillement au pied", 3.4 * 3.2 * CISAIL, M_BAT * DECEL / 2, "pied 3,4 x 3,2 mm")
    return r


def realisme(D):
    """Force de pointe d'une chute : énergie m g h = F²/2k. Aucun cas ni seuil n'en dépend."""
    def k(cle, cas, F):
        R = D.get(cle); v = [q["fleche"][0] for q in R if q["cas"] == cas and "erreur" not in q] if isinstance(R, list) else []
        return F / v[0] if v else None
    r = []; coq = k(("coques", 1.2), "arête du toit arrière", 300); bas = k(("bassin", 1.2), "chanfrein avant, 45°", 300); a, b = k(("chaise", 1.2), "150 N tête bloquée, arrière", 150), k(("cou", 1.2), "150 N tête bloquée, arrière", 150)
    for n, s in (("coque, arête du toit arrière", coq), ("bassin, chanfrein avant", bas), ("tête, par le cou et la chaise", 1 / (1 / a + 1 / b) if a and b else None)):
        if not s: continue
        for h, t_ in ((CHUTE, "chute libre de 0,35 m"), (CHUTE * .4, "bascule, 40 % de l'énergie")):
            E = MASSE * G * h; F = (2 * E * s * 1000) ** .5; r.append(Resultat("", "réalisme", n, "force de pointe, " + t_, round(F), "N", None, None, "supposé", f"{E:.1f} J, raideur {s:.0f} N/mm calculée ; sol, jambes, glissement et servos ignorés : borne haute", cmd_real))
    return r


cmd_real = "python cad/verif/verif_resistance.py --reprendre"


def fusible(L):
    """Décision de l'utilisateur (30/12/2026) : la chaise du cou est le fusible d'un choc de 150 N sur la tête, servo bloqué. Elle peut rester sous 1,5 dans ces
    cas ; la platine et le cou doivent alors tenir 1,5 fois l'effort qui la casse. Aucun autre cas n'est concerné (servo qui patine, chocs sur les coques)."""
    essai = lambda q: "150 N tête bloquée" in q.grandeur and q.valeur is not None; ch = {q.grandeur: q.valeur for q in L if q.objet == "chaise_cou" and essai(q)}; r = []
    for q in L:
        r.append(q)
        if not essai(q): continue
        if q.objet == "chaise_cou":
            q.verdict = "OK" if q.valeur >= SEUIL else "ACCEPTÉ"; q.detail = "FUSIBLE, pièce de rechange ; " + q.detail
        elif ch.get(q.grandeur):
            q.seuil = q.sens = None; m = ch[q.grandeur]
            r.append(Resultat("", "fusible", q.objet, "tenue / tenue de la chaise, " + q.grandeur, round(q.valeur / m, 2), "", SEUIL, detail=f"marge {q.valeur:.2f} contre {m:.2f} pour la chaise, qui fissure la première vers {150 * m:.0f} N", commande=q.commande))
    return r


def controles():
    T = [(g, PLAN[g][0]) for g in PLAN] + [(g, PLAN[g][2]) for g in PLAN if "--rapide" not in sys.argv]
    T.sort(key=lambda k: -{"chaise": 9, "coques": 8, "bassin": 6, "tete": 7}.get(k[0], 1)); D = lance(T); r = []
    for g in PLAN: r += _lignes(g, D[(g, PLAN[g][0])], D.get((g, PLAN[g][2])))
    return fusible(r) + formules(D) + realisme(D)


# ------------------------------------------------------------------ défauts volontaires
def equerre(conge):
    """Équerre 3 mm imprimée à plat, pied bloqué, 28 N en bout d'une aile de 20 mm."""
    import cadquery as cq
    w = cq.Workplane("XZ").polyline([(0, 0), (30, 0), (30, 4), (4, 4), (4, 30), (0, 30)]).close().extrude(12)
    if conge: w = w.edges(cq.selectors.NearestToPointSelector((4, -6, 4))).fillet(conge)
    M = Modele([Corps("équerre", w, PETG, (0, 1, 0))], 0.6); M.lie("équerre", sel=lambda p, n: p[:, 2] > 20, ecarte=2.5)
    return M.resoudre("équerre", [dict(corps="équerre", F=28, sens=(0, 0, 1), sel=lambda p, n: (p[:, 0] > 27) & (n[:, 2] < -.9))])["marge"]


def autotest():
    r = []
    q = ef.console(3.0); r.append((f"cas analytique sain : poutre de 3 mm, flèche {q['fleche'] / q['fleche_th'] - 1:+.1%}, marge {q['marge'] / q['marge_th'] - 1:+.1%} de la théorie (tolérance 8 %)", abs(q["fleche"] / q["fleche_th"] - 1) < .08 and abs(q["marge"] / q["marge_th"] - 1) < .08))
    q = ef.console(2.4, angle=30, pas=.8); r.append((f"poutre inclinée de 30° : flèche {q['fleche'] / q['fleche_th'] - 1:+.1%}, marge {q['marge'] / q['marge_th'] - 1:+.1%}", abs(q["fleche"] / q["fleche_th"] - 1) < .08 and abs(q["marge"] / q["marge_th"] - 1) < .08))
    a, b = ef.console(3.0, F=10)["marge"], ef.console(3.0, F=20)["marge"]; r.append((f"charge doublée : marge {a:.2f} -> {b:.2f}", a >= SEUIL > b))
    a, b = ef.console(3.0, F=10)["marge"], ef.console(2.0, F=10)["marge"]; r.append((f"paroi amincie de 3 à 2 mm : marge {a:.2f} -> {b:.2f}", a >= SEUIL > b))
    a, b = equerre(5), equerre(0); r.append((f"congé de 5 mm supprimé : marge {a:.2f} -> {b:.2f}", a >= SEUIL > b))
    p = piece("bassin"); f = p.cut(c.boite(-60, 60, -60, 60, 0, 60).cut(c.ventre(1.2)).intersect(c.boite(-60, -30, -30, 30, 5, 40)).val())
    def dos(forme): M, L = g_bassin(1.2, forme, ["arrière, horizontal"]); M.v = False; return M.resoudre(L[0][0], L[0][2])["marge"]
    a, b = dos(None), dos(f); r.append((f"dos du bassin aminci de 1,2 mm (vraie pièce) : marge {a:.2f} -> {b:.2f}", a >= SEUIL > b))
    F = 290.0; a, b = insert(5.7) / F, insert(2.5) / F; r.append((f"insert de 2,5 mm au lieu de 5,7 : marge {a:.2f} -> {b:.2f}", a >= SEUIL > b))
    # contact : une poutre arrêtée par une butée à 1 mm ne descend pas plus bas
    m = ef.trimesh.creation.box((60, 20, 3)); m.apply_translation((30, 0, 0)); bu = ef.trimesh.creation.box((6, 20, 3)); bu.apply_translation((57, 0, -4)); M = Modele([Corps("p", m, dict(PETG, nu=0.0))], 1.2)
    M.lie("p", sel=lambda p, n: p[:, 0] < 1e-6); M.contact("p", Corps("butée", bu, None), 1.5); d = M.resoudre("butée", [dict(corps="p", F=20, sens=(0, 0, -1), sel=lambda p, n: p[:, 0] > 59.99)])["fleche"][0]
    r.append((f"butée à 1 mm : la poutre s'arrête à {d:.2f} mm (12 mm sans butée)", .95 < d < 1.2))
    return r


if __name__ == "__main__":
    if "--cas" in sys.argv:
        g = sys.argv[sys.argv.index("--cas") + 1]; p = float(sys.argv[sys.argv.index("--pas") + 1]) if "--pas" in sys.argv else PLAN[g][0]; t0 = time.time(); choix = PLAN[g][3] if p == PLAN[g][2] else PLAN[g][1]
        k = {} if not choix else dict(cas=[int(i) for i in choix.split(",")] if choix[0].isdigit() else choix.split("|"))
        R = calcule(g, p, **k); json.dump(R, open(fichier(g, p), "w", encoding="utf8"), default=float); print(f"{time.time() - t0:.0f} s")
    else:
        commun.principal("resistance", controles, autotest)
