"""Socle commun des contrôles de la CAO du Bbot : pièces, positions, seuils, format des résultats.

Repère : celui de `assemblage Bbot.step` (X avant, Y gauche, Z haut, mm). Aucun module ne modifie une pièce.
Chaque module `verif_*.py` expose :
    controles() -> list[Resultat]          les contrôles réels
    autotest()  -> list[(defaut, bool)]    un défaut volontaire par type de contrôle ; True = détecté
et se termine par `if __name__ == "__main__": commun.principal("nom", controles, autotest)`.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import cadquery as cq

VERIF = os.path.dirname(os.path.abspath(__file__))
CAD = os.path.dirname(VERIF)
CACHE = os.path.join(VERIF, ".cache")
RESULTATS = os.path.join(VERIF, "resultats")
for d in ("corps", "tete"):
    if os.path.join(CAD, d) not in sys.path:
        sys.path.insert(0, os.path.join(CAD, d))
V = cq.Vector

# ------------------------------------------------------------------ seuils : fixés avant les mesures, ne pas les assouplir
SEUILS = {
    "plateau": 115.0,            # mm, plateau utile (mission)
    "paroi_mini": 0.84,          # mm, 2 cordons de 0,42 (buse 0,4 à confirmer)
    "matiere_insert": 1.6,       # mm de plastique autour d'un insert M3
    "matiere_vis": 1.2,          # mm autour d'un trou de vis
    "surplomb": 45.0,            # degrés par rapport à la verticale (mission)
    "pont": 20.0,                # mm, portée d'un pont en PETG
    "volume_commun": 0.0,        # mm3 hors serrages voulus (mission)
    "bruit_volume": 0.05,        # mm3, bruit numérique du noyau CAO : au-dessous, compté comme zéro
    "jeu_fixe": 0.2,             # mm (mission)
    "jeu_mobile": 0.5,           # mm (mission)
    "prise_insert": 3.0,         # mm de filet M3 engagé dans l'insert (1 diamètre)
    "prise_autotaraudee": 2.0,   # diamètres engagés dans le plastique
    "fond_de_trou": 0.5,         # mm libres au bout de la vis
    "marge": 1.5,                # résistance / contrainte (mission)
}


# ------------------------------------------------------------------ résultats
@dataclass
class Resultat:
    module: str
    controle: str                # ex. "parois"
    objet: str                   # pièce, paire ou vis
    grandeur: str                # ce qui est mesuré
    valeur: object
    unite: str = ""
    seuil: object = None
    sens: str = ">="             # ">=", "<=", "==" ; None = information
    nature: str = "calculé"      # calculé, simulé, supposé, à mesurer
    detail: str = ""             # endroit (x, y, z), hypothèses
    commande: str = ""
    verdict: str = ""            # rempli par juge() ; "NON EXÉCUTÉ" à poser à la main si le contrôle n'a pas tourné

    def juge(self):
        if self.verdict in ("NON EXÉCUTÉ", "ACCEPTÉ"):      # ACCEPTÉ : sous le seuil, mais décision explicite de l'utilisateur ; toujours affiché
            return self
        if self.sens is None or self.seuil is None:
            self.verdict = "INFO"
        elif self.valeur is None:
            self.verdict = "NON EXÉCUTÉ"
        else:
            v, s = self.valeur, self.seuil
            self.verdict = "OK" if {">=": lambda: v >= s, "<=": lambda: v <= s, "==": lambda: v == s}[self.sens]() else "ÉCHEC"
        return self


def ecrire(nom, res, tests=()):
    os.makedirs(RESULTATS, exist_ok=True)
    f = os.path.join(RESULTATS, nom + ".json")
    json.dump({"module": nom, "sources": empreinte(), "resultats": [asdict(r) for r in res],
               "autotest": [{"defaut": d, "detecte": bool(b)} for d, b in tests]}, open(f, "w", encoding="utf8"), ensure_ascii=False, indent=1, default=float)
    return f


def table(res, tout=False):
    for r in res:
        if tout or r.verdict != "OK":
            v = f"{r.valeur:.3g}" if isinstance(r.valeur, float) else str(r.valeur)
            print(f"{r.verdict:13}{r.controle:18.18}{r.objet:44.44}{r.grandeur:30.30}{v:>9} {r.unite:5}{r.sens or '':3}{r.seuil if r.seuil is not None else '':<6} {r.nature} {r.detail}")
    c = {}
    for r in res:
        c[r.verdict] = c.get(r.verdict, 0) + 1
    print("bilan :", c)


def principal(nom, controles, autotest):
    """--autotest : seulement les défauts volontaires ; --tout : affiche aussi les OK."""
    t = time.time(); tests = autotest(); rate = [d for d, b in tests if not b]
    for d, b in tests:
        print(("détecté     " if b else "NON DÉTECTÉ ") + d)
    res = []
    if "--autotest" not in sys.argv:
        for r in controles():
            r.module = nom; r.commande = r.commande or f"python cad/verif/{os.path.basename(sys.argv[0])}"; res.append(r.juge())
        table(res, "--tout" in sys.argv); print("écrit :", ecrire(nom, res, tests))
    print(f"{time.time() - t:.0f} s")
    sys.exit(2 if rate else 1 if any(r.verdict in ("ÉCHEC", "NON EXÉCUTÉ") for r in res) else 0)


# ------------------------------------------------------------------ pièces imprimées
def empreinte():
    h = hashlib.sha1()
    for f in ("corps/corps.py", "corps/composants.py", "corps/cablage.py", "corps/cables.json", "tete/tete.py"):
        h.update(open(os.path.join(CAD, f), "rb").read())
    return h.hexdigest()[:12]


def _cache(cle, fabrique):
    """Formes gardées en BREP, tant que les sources n'ont pas changé."""
    d = os.path.join(CACHE, empreinte()); os.makedirs(d, exist_ok=True)
    open(os.path.join(CACHE, ".gitignore"), "w").write("*\n")
    f = os.path.join(d, cle + ".brep")
    if not os.path.exists(f):
        for n, s in fabrique().items():
            t = os.path.join(d, f"{n}.{os.getpid()}.tmp"); s.exportBrep(t); os.replace(t, os.path.join(d, n + ".brep"))
    return cq.Shape.importBrep(f)


def _forme(w):
    return w.val() if len(w.vals()) == 1 else cq.Compound.makeCompound(w.vals())


CORPS = ["bassin", "platine", "chaise_cou", "support_cartes", "trappe_batterie", "coque_avant", "coque_arriere", "cale_2x850", "cale_titan"]
TETE = ["cou", "tete_socle", "tete_capot", "tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet"]


@lru_cache(None)
def piece(nom):
    """Pièce recalculée depuis le source, à sa place dans le robot."""
    def corps_():
        import corps
        g = [nom] if not nom.startswith("coque_") else ["coque_avant", "coque_arriere"]
        return {n: _forme(w) for n, w in corps.pieces(g).items()}

    def tete_():
        import tete
        f = {"cou": tete.cou, "tete_socle": lambda: tete.T(tete.socle()), "tete_capot": lambda: tete.T(tete.capot()), "tete_visage": lambda: tete.T(tete.visage())}
        return {nom: _forme(f[nom]() if nom in f else tete.T(getattr(tete, nom)()))}
    return _cache(nom, corps_ if nom in CORPS else tete_)


def orientation(nom):
    import corps
    import tete
    return (corps if nom in CORPS else tete).IMPRESSION.get(nom)


def posee(nom, forme=None):
    """Pièce dans son orientation d'impression, centrée, posée à z = 0 (même transformation que les STL du dépôt)."""
    s = forme or piece(nom); r = orientation(nom)
    if r:
        s = s.rotate(V(0, 0, 0), V(*r[0]), r[1])
    b = s.BoundingBox()
    return s.translate(V(-b.center.x, -b.center.y, -b.zmin))


def stl(nom):
    return os.path.join(CAD, "corps" if nom in CORPS else "tete", "stl", nom + ".stl")


def step(nom):
    return os.path.join(CAD, "corps" if nom in CORPS else "tete", "step", nom + ".step")


# ------------------------------------------------------------------ ce qui n'est pas imprimé ici
_G = ["equerre_lacet_G", "equerre_tangage_G", "cuisse_G", "tibia_G", "pied_G", "semelle_G"]
_S = ["servo_lacet_G", "servo_roulis_G", "servo_tangage_G", "servo_genou_G", "servo_cheville_G"]
_D = lambda l: [n[:-1] + "D" for n in l]
# ordre des solides du STEP ; les 3 derniers sont les volumes provisoires (batterie, cartes) de l'ancien corps, ignorés
JAMBES = _S + _G + _D(_G) + _D(_S)


@lru_cache(None)
def jambes():
    """{nom: solide} des jambes, référence fixe, dans l'ordre des solides du STEP."""
    d = os.path.join(CACHE, "jambes"); f = [os.path.join(d, n + ".brep") for n in JAMBES]
    if not all(map(os.path.exists, f)):
        os.makedirs(d, exist_ok=True); s = cq.importers.importStep(os.path.join(CAD, "assemblage Bbot.step")).solids().vals()
        assert len(s) == 25, f"assemblage changé : {len(s)} solides, revoir JAMBES"
        assert all(abs(q.Volume() - 36215) < 5 for q, n in zip(s, JAMBES) if n.startswith("servo")), "ordre des solides changé"
        for a, b in zip(f, s):
            t = f"{a}.{os.getpid()}.tmp"; b.exportBrep(t); os.replace(t, a)
    return {n: cq.Shape.importBrep(a) for n, a in zip(JAMBES, f)}


def servo_cou():
    import corps
    return jambes()["servo_lacet_G"].moved(corps.servo_cou_loc())


def servo_tete():
    import corps
    return jambes()["servo_lacet_G"].rotate(V(0, 0, 0), V(0, 0, 1), 180).translate(V(corps.COU_X, corps.Y_LACET, corps.COU_Z + corps.REHAUSSE + 44.0))


@lru_cache(None)
def electronique():
    import cablage
    return {n: s for n, s, _ in cablage.electronique() + cablage.fiches()}


@lru_cache(None)
def cables():
    import cablage
    return {n: s for n, s, _ in cablage.cables()}


def batteries(modele="2x850"):
    import composants
    return {n: w.val() for n, w, _ in composants.batterie(modele)}


# ------------------------------------------------------------------ mouvement du cou et de la tête
PLAGE_COU, PLAGE_TETE = (-40, 55), (-90, 90)       # degrés ; tangage positif = tête vers l'avant
MOBILE_COU = {"cou"}                                # suit le tangage
MOBILE_TETE = {"tete_socle", "tete_capot", "tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet", "servo_tete"}      # suit tangage + lacet


def bouge(forme, groupe, tangage=0.0, lacet=0.0):
    """groupe : "cou" ou "tete"."""
    import corps
    x, z = corps.COU_X, corps.COU_Z + corps.REHAUSSE
    if groupe == "tete" and lacet:
        forme = forme.rotate(V(x, 0, 0), V(x, 0, 1), lacet)
    return forme.rotate(V(x, 0, z), V(x, 1, z), tangage) if tangage else forme


# ------------------------------------------------------------------ outils
def bornes(s):
    b = s.BoundingBox(); return (b.xmin, b.xmax, b.ymin, b.ymax, b.zmin, b.zmax)


def proches(a, b, d=0.0):
    p, q = bornes(a), bornes(b)
    return all(p[2 * k] < q[2 * k + 1] + d and q[2 * k] < p[2 * k + 1] + d for k in range(3))


def volume_commun(a, b):
    """mm3 ; le bruit numérique est ramené à 0. Lève une exception si le noyau échoue : ne pas la transformer en OK."""
    if not proches(a, b):
        return 0.0
    i = a.intersect(b); v = i.Volume() if i else 0.0
    return v if v > SEUILS["bruit_volume"] else 0.0


def jeu(a, b):
    """Distance mini entre 2 formes (0 si elles se touchent ou se traversent)."""
    return a.distance(b)


def maille(s, tol=0.05, ang=0.2):
    import trimesh
    v, t = s.tessellate(tol, ang); m = trimesh.Trimesh([p.toTuple() for p in v], t); m.merge_vertices(); return m


if __name__ == "__main__":
    for n in CORPS + TETE:
        s = piece(n); print(f"{n:16}{s.isValid()} {len(s.Solids())} solide(s) {s.Volume() / 1000:6.1f} cm3", [round(q, 1) for q in bornes(s)], flush=True)
    print(len(jambes()), "solides de jambes ;", len(electronique()), "composants ;", len(cables()), "câbles ;", list(batteries()), "; empreinte", empreinte())
