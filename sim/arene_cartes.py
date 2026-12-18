"""
arene_cartes.py — le monde de l'arène : sol en relief (heightfield 9 x 9 m, 1 cm) + objets physiques, et le
générateur de cartes.

Objets (réserves fixes dans le XML ; ceux qu'une carte n'utilise pas sont « garés » : invisibles, sans collision) :
  débris        boîtes, planches, tubes, plaques, rochers posés librement (le robot les pousse, marche dessus...)
  plateformes   dalles 30 x 30 cm et une grande bascule 1 m, sur pivot à ressort, dans une fosse (affleurantes)
  tapis         2 tapis roulants 1,2 x 0,4 m (lames de 6 cm qui défilent), dans une fosse (affleurants)
  balles        4 balles qu'on lance sur le robot

Cartes : chacune est générée par (graine, difficulté 1-10) ; le niveau 0 du sol est z = 0, les fosses et les
cuvettes descendent jusqu'à -PROF.

Collisions (contype / conaffinity) : sol 1/4, robot 1/1, débris 11/2, plateaux et lames 1/8, balles 1/5,
plan des débris 2/0 -> les débris ne touchent que le plan invisible z = 0 (pas le heightfield, trop de contacts),
les plateaux et lames ne touchent ni le sol ni entre eux.

Le sol garde le nom « sol » : les environnements reconnaissent donc ses appuis sans modification.
"""
import os
import re

import mujoco
import numpy as np

import terrain_playground as TP

ICI = os.path.dirname(os.path.abspath(__file__))
XML_SOURCE = os.path.join(ICI, "proto_v5.xml")
XML_ARENE = "arene_monde.xml"            # écrit à côté de proto_v5.xml (chemins des maillages)

DEMI = 4.5           # m : demi-côté du terrain
RES = 0.01           # m : pas de la grille
N = int(round(2 * DEMI / RES)) + 1
PROF = 0.20          # m : profondeur max sous le niveau 0 (fosses, cuvettes)
ZMAX = 0.55          # m : hauteur représentable (de -PROF à ZMAX - PROF)
BASE = 0.05          # m : épaisseur sous le fond
TEX = 1600           # px : texture du sol
PARC = np.array([0.0, 0.0, -2.0])  # où l'on gare les objets inutilisés

assert N == TP.N and DEMI == TP.DEMI, "grille différente de terrain_playground"

# ---------------------------------------------------------------------------------------------- objets
#  nom, type MuJoCo, demi-tailles (m), masse (kg), couleur, nombre en réserve, rayon d'encombrement (m)
DEBRIS = [
    ("caillou", "box", (0.015, 0.015, 0.010), 0.02, (0.55, 0.50, 0.45), 10, 0.03),
    ("brique", "box", (0.030, 0.020, 0.015), 0.08, (0.75, 0.35, 0.25), 8, 0.04),
    ("planche", "box", (0.100, 0.020, 0.005), 0.05, (0.80, 0.65, 0.40), 8, 0.11),
    ("tube", "cylinder", (0.012, 0.040), 0.03, (0.35, 0.55, 0.85), 8, 0.05),
    ("plaque", "box", (0.060, 0.060, 0.003), 0.06, (0.62, 0.62, 0.68), 6, 0.09),
    ("rocher", "ellipsoid", (0.045, 0.035, 0.018), 0.60, (0.45, 0.42, 0.38), 6, 0.06),
]
#  nom, demi-longueur (x, pivot transversal), demi-largeur, masse, débattement (°), nombre
PLATEAUX = [
    ("dalle", 0.15, 0.15, 0.30, 15.0, 5),
    ("bascule", 0.50, 0.17, 0.80, 6.5, 1),
]
EP_PLATEAU = 0.010               # m : demi-épaisseur des plateaux
JEU = 0.004                      # m : jeu entre un objet encastré et le bord de sa fosse (pas de collision)
PROF_FOSSE_PLATEAU = 0.065
N_TAPIS, L_TAPIS, DL_TAPIS = 2, 1.20, 0.20     # nombre, longueur, demi-largeur
N_LAMES = 20
PAS_LAME = L_TAPIS / N_LAMES
PROF_FOSSE_TAPIS = 0.025
N_BALLES, R_BALLE = 4, 0.025


def _xml_objets():
    """Corps des objets, ajoutés à la fin de <worldbody> (après le robot : ses qpos ne bougent pas)."""
    L = []
    x0, y0, z0 = PARC
    for i, (nom, typ, taille, masse, coul, n, _r) in enumerate(DEBRIS):
        t = " ".join(f"{v:g}" for v in taille)
        rgba = " ".join(f"{v:g}" for v in coul) + " 1"
        orient = ' euler="90 0 0"' if typ == "cylinder" else ""        # tube couché
        for k in range(n):
            L.append(f'    <body name="deb_{nom}_{k}" pos="{x0 + 0.3 * i:g} {y0 + 0.3 * k:g} {z0:g}">'
                     f'<freejoint name="deb_{nom}_{k}" />'
                     f'<geom name="deb_{nom}_{k}" type="{typ}" size="{t}" mass="{masse:g}"{orient} rgba="{rgba}" '
                     f'friction="0.8 0.005 0.0001" contype="11" conaffinity="2" /></body>')
    for i, (nom, hx, hy, masse, deb, n) in enumerate(PLATEAUX):
        for k in range(n):
            L.append(f'    <body name="plat_{nom}_{k}" pos="{x0 - 1 - i:g} {y0 + 1.2 * k:g} {z0:g}">'
                     f'<joint name="plat_{nom}_{k}" type="hinge" axis="0 1 0" range="{-deb:g} {deb:g}" '
                     f'stiffness="10" damping="0.1" armature="0" frictionloss="0" />'
                     f'<geom name="plat_{nom}_{k}" type="box" size="{hx:g} {hy:g} {EP_PLATEAU:g}" '
                     f'pos="0 0 {-EP_PLATEAU:g}" mass="{masse:g}" rgba="0.95 0.85 0.25 1" contype="1" conaffinity="8" /></body>')
    for k in range(N_TAPIS):
        L.append(f'    <body name="tapis_{k}" pos="{x0 + 3:g} {y0 + 2 * k:g} {z0:g}">')
        for j in range(N_LAMES):
            x = -L_TAPIS / 2 + PAS_LAME * (j + 0.5)
            g = 0.15 + 0.10 * (j % 2)
            L.append(f'      <body name="lame_{k}_{j}" pos="{x:g} 0 0"><joint name="lame_{k}_{j}" type="slide" '
                     f'axis="1 0 0" damping="0" armature="0" frictionloss="0" />'
                     f'<geom name="lame_{k}_{j}" type="box" size="{PAS_LAME / 2 - 0.001:g} {DL_TAPIS:g} 0.005" '
                     f'pos="0 0 -0.007" mass="10" rgba="{g:g} {g:g} {g + 0.05:g} 1" '
                     f'friction="1.2 0.005 0.0001" contype="1" conaffinity="8" /></body>')
        L.append('    </body>')
    for k in range(N_BALLES):
        L.append(f'    <body name="balle_{k}" pos="{x0 + 4:g} {y0 + 0.3 * k:g} {z0:g}"><freejoint name="balle_{k}" />'
                 f'<geom name="balle_{k}" type="sphere" size="{R_BALLE:g}" mass="0.1" rgba="0.9 0.15 0.15 1" '
                 f'solref="0.01 0.5" contype="1" conaffinity="5" /></body>')
    # plan invisible au niveau 0, touché par les seuls débris (un débris sur le heightfield = des dizaines de
    # contacts) : les débris ne sont donc posés que sur des zones plates
    L.append(f'    <geom name="plan_debris" type="plane" size="{DEMI:g} {DEMI:g} 0.1" rgba="0 0 0 0" '
             'contype="2" conaffinity="0" group="3" />')
    return "\n".join(L) + "\n"


def ecrire_xml():
    """proto_v5.xml + sol heightfield + texture + objets -> arene_monde.xml (même dossier). Renvoie son nom."""
    with open(XML_SOURCE, encoding="utf-8") as f:
        s = f.read()
    actifs = (f'    <hfield name="terrain" nrow="{N}" ncol="{N}" size="{DEMI} {DEMI} {ZMAX} {BASE}" />\n'
              f'    <texture name="tex_sol" type="2d" builtin="flat" width="{TEX}" height="{TEX}" rgb1=".7 .7 .7" />\n'
              '    <material name="mat_sol" texture="tex_sol" texrepeat="1 1" texuniform="false" reflectance="0" />\n'
              '    <texture name="ciel" type="skybox" builtin="gradient" rgb1=".55 .7 .9" rgb2=".15 .2 .3"'
              ' width="256" height="256" />\n')
    s = s.replace("</asset>", actifs + "  </asset>", 1)
    s, n = re.subn(r'<geom name="sol"[^>]*/>',
                   f'<geom name="sol" type="hfield" hfield="terrain" material="mat_sol" pos="0 0 {-PROF:g}" '
                   'friction="1 0.005 0.0001" contype="1" conaffinity="4" />', s, count=1)
    assert n == 1, "sol introuvable dans proto_v5.xml"
    s = re.sub(r'<light pos="0 0 1.5" dir="0 0 -1" />',
               '<light directional="true" pos="0 0 3" dir="-0.35 -0.25 -1" diffuse=".75 .75 .75" '
               'specular=".1 .1 .1" castshadow="false" />\n'
               '    <light pos="0 0 1.5" dir="0 0 -1" diffuse=".3 .3 .3" />', s, count=1)
    s = re.sub(r"\s*<keyframe>.*?</keyframe>", "", s, flags=re.S)     # tailles de qpos changées
    s = s.replace("</worldbody>", _xml_objets() + "  </worldbody>", 1)
    s = s.replace('<mujoco model="proto_v5">', '<mujoco model="arene">', 1)
    s = s.replace("<default>", '<size memory="64M" />\n  <visual><map znear="0.005" zfar="60" />'
                  '<quality shadowsize="0" /><global offwidth="1280" offheight="800" /></visual>\n  <default>', 1)
    with open(os.path.join(ICI, XML_ARENE), "w", encoding="utf-8") as f:
        f.write(s)
    return XML_ARENE


# ---------------------------------------------------------------------------------------------- géométrie
_AX = np.linspace(-DEMI, DEMI, N)
X, Y = np.meshgrid(_AX, _AX)             # [iy, ix]


def local(x0, y0, lacet, x=X, y=Y):
    """Coordonnées (s, l) dans le repère (x0, y0, lacet) : s vers l'avant, l vers la gauche."""
    c, s_ = np.cos(lacet), np.sin(lacet)
    dx, dy = x - x0, y - y0
    return c * dx + s_ * dy, -s_ * dx + c * dy


def rect(x0, y0, lacet, hx, hy):
    s, l = local(x0, y0, lacet)
    return (np.abs(s) <= hx) & (np.abs(l) <= hy)


def couloir(x0, y0, lacet, larg=0.8, bord=0.2):
    """(s, l, poids latéral) d'un couloir partant de (x0, y0) dans la direction lacet."""
    s, l = local(x0, y0, lacet)
    w = np.clip(1.0 - (np.abs(l) - larg / 2) / bord, 0, 1)
    return s, l, w


def bruit(rng, pas):
    return TP._bruit(rng, pas)


def zone_depart(h, x0, y0, r=0.35, raccord=0.30):
    """Rend le sol plat (à sa hauteur au départ) dans un disque autour du point de départ."""
    d = np.hypot(X - x0, Y - y0)
    w = np.clip((d - r) / raccord, 0, 1)
    i, j = int(round((y0 + DEMI) / RES)), int(round((x0 + DEMI) / RES))
    h0 = h[i, j]
    return h0 + (h - h0) * w


class Carte:
    """Ce qu'une carte demande : relief de surface, fosses, objets, départ."""

    def __init__(self, nom, description):
        self.nom, self.description = nom, description
        self.h = np.zeros((N, N))           # surface sur laquelle on marche (m), fosses exclues
        self.fosses = []                    # (x, y, lacet, hx, hy, profondeur)
        self.debris = []                    # (i_type, x, y, lacet)
        self.plateaux = []                  # (i_type, x, y, lacet, raideur N·m/rad, amortissement)
        self.tapis = []                     # (x, y, lacet, vitesse m/s)
        self.depart = (0.0, 0.0, 0.0)
        self.arrivee = None                 # (x, y, lacet) d'une ligne d'arrivée, facultatif
        self.longueur = None                # longueur du parcours (m), facultatif

    def ajouter_plateau(self, i, x, y, lacet, raideur, amorti):
        _, hx, hy, *_ = PLATEAUX[i]
        self.plateaux.append((i, x, y, lacet, raideur, amorti))
        self.fosses.append((x, y, lacet, hx + JEU, hy + JEU, PROF_FOSSE_PLATEAU))

    def ajouter_tapis(self, x, y, lacet, v):
        self.tapis.append((x, y, lacet, v))
        # fosse plus courte d'une lame : les lames qui en sortent passent sous le sol (pas de collision avec lui),
        # 2 mm sous la surface : la fosse est toujours entièrement couverte, sans trou aux extrémités
        self.fosses.append((x, y, lacet, (L_TAPIS - PAS_LAME) / 2, DL_TAPIS + JEU, PROF_FOSSE_TAPIS))

    def semer_debris(self, rng, n, poids, dedans, libre=()):
        """n débris tirés selon poids (par type, dans la limite des réserves) ; dedans(x, y) -> bool ;
        libre : disques (x, y, r) à laisser vides. Rejet si trop près d'un autre débris."""
        reste = [t[5] - sum(1 for d in self.debris if d[0] == i) for i, t in enumerate(DEBRIS)]
        places = [(d[1], d[2], DEBRIS[d[0]][6]) for d in self.debris] + list(libre)
        for _ in range(n):
            p = np.array([w if r > 0 else 0.0 for w, r in zip(poids, reste)], float)
            if p.sum() <= 0:
                return
            i = int(rng.choice(len(p), p=p / p.sum()))
            r = DEBRIS[i][6]
            for _essai in range(60):
                x, y = rng.uniform(-DEMI + 0.3, DEMI - 0.3, 2)
                if dedans(x, y) and all(np.hypot(x - a, y - b) > r + rb + 0.02 for a, b, rb in places):
                    self.debris.append((i, float(x), float(y), float(rng.uniform(0, 2 * np.pi))))
                    places.append((x, y, r))
                    reste[i] -= 1
                    break

    def champ_hauteur(self):
        """Heightfield complet (surface + fosses), en m par rapport au niveau 0."""
        hf = self.h.copy()
        for x, y, lacet, hx, hy, p in self.fosses:
            m = rect(x, y, lacet, hx, hy)
            hf[m] = np.minimum(hf[m], -p)
        return np.clip(hf, -PROF, ZMAX - PROF)


# ---------------------------------------------------------------------------------------------- cartes
def _k(diff):
    return (np.clip(diff, 1, 10) - 1) / 9.0


def carte_plat(rng, diff):
    c = Carte("Bac à sable", "sol plat : balles, poussées, essais libres")
    return c


def carte_debris(rng, diff):
    k = _k(diff)
    c = Carte("Champ de débris", f"{int(10 + 38 * k)} débris en vrac (cailloux, briques, planches, tubes, plaques, rochers)")
    poids = [1.0, 0.8, 0.3 + 0.7 * k, 0.2 + 0.8 * k, 0.2 + 0.8 * k, 0.1 + 0.9 * k]
    c.semer_debris(rng, int(10 + 38 * k), poids, lambda x, y: 0.45 < np.hypot(x, y) < 1.9)
    return c


def carte_accidente(rng, diff):
    k = _k(diff)
    amp = 0.006 + 0.034 * k
    collines = 0.01 + 0.07 * k
    n_roc = int(30 * k)
    c = Carte("Terrain accidenté", f"relief aléatoire {amp * 100:.1f} cm + collines {collines * 100:.0f} cm"
              + (f", {n_roc} rochers" if n_roc else ""))
    h = amp * (0.5 * bruit(rng, 0.6) + 0.3 * bruit(rng, 0.2) + 0.2 * bruit(rng, 0.06))
    h += collines * bruit(rng, 1.5)
    for _ in range(n_roc):                       # rochers fixes : demi-ellipsoïdes dans le relief
        r = rng.uniform(0.6, 3.5)
        a = rng.uniform(0, 2 * np.pi)
        x, y, lac = r * np.cos(a), r * np.sin(a), rng.uniform(0, np.pi)
        s, l = local(x, y, lac)
        rx, ry, hz = rng.uniform(0.04, 0.10), rng.uniform(0.03, 0.07), rng.uniform(0.01, 0.015 + 0.03 * k)
        e = 1 - (s / rx) ** 2 - (l / ry) ** 2
        h = h + hz * np.sqrt(np.clip(e, 0, 1))
    c.h = zone_depart(h, 0, 0) - h[N // 2, N // 2]
    return c


def _escalier(s, hauts, girons):
    """Hauteur d'un escalier le long de s : marche i de hauteur hauts[i] (cumul), profondeur girons[i]."""
    bords = np.cumsum(girons)
    niveaux = np.concatenate([[0.0], np.cumsum(hauts)])
    return niveaux[np.clip(np.searchsorted(bords, s, side="right"), 0, len(hauts))]


def carte_escaliers(rng, diff):
    k = _k(diff)
    hm = 0.005 + 0.025 * k
    c = Carte("Escaliers", f"4 couloirs : réguliers, irréguliers, cuvette, pas japonais — marches {hm * 100:.1f} cm")
    h = np.zeros((N, N))
    R0 = 0.5
    # 0° : escalier régulier, 6 marches de 18 cm, palier de 40 cm, 6 marches en descente
    s, l, w = couloir(R0, 0, 0.0)
    g = [0.18] * 6 + [0.40] + [0.18] * 6
    hh = [hm] * 6 + [0.0] + [-hm] * 6
    h = np.maximum(h, np.where((s >= 0) & (s < sum(g) + 0.3), _escalier(s, hh, g), 0) * w)
    # 90° : irrégulier (hauteurs et profondeurs aléatoires)
    s, l, w = couloir(0, R0, np.pi / 2)
    hs = hm * rng.uniform(0.4, 1.4, 6)
    g = list(rng.uniform(0.12, 0.24, 6)) + [0.35] + list(rng.uniform(0.12, 0.24, 6))
    hh = list(hs) + [0.0] + list(-hs[::-1])
    h = np.maximum(h, np.where((s >= 0) & (s < sum(g) + 0.3), _escalier(s, hh, g), 0) * w)
    # 180° : cuvette : 5 marches en descente, fond, 5 en montée
    s, l, w = couloir(-R0, 0, np.pi)
    g = [0.18] * 5 + [0.5] + [0.18] * 5
    hh = [-hm] * 5 + [0.0] + [hm] * 5
    creux = np.where((s >= 0) & (s < sum(g) + 0.3), _escalier(s, hh, g), 0) * w
    h = np.where(creux < 0, np.minimum(h, creux), h)
    # 270° : pas japonais : dalles surélevées de 14 cm, écart croissant
    s, l, w = couloir(0, -R0, -np.pi / 2)
    ecart = 0.02 + 0.08 * k
    pas = 0.14 + ecart
    dans = (s >= 0.1) & (s < 0.1 + 12 * pas) & (np.abs(l) <= 0.30)
    sur_dalle = ((s - 0.1) % pas) < 0.14
    cote = (np.abs(l) % 0.16) < 0.14                       # 2 rangées (gauche / droite)
    h = np.where(dans & sur_dalle & cote, np.maximum(h, 1.5 * hm), h)
    c.h = h
    return c


def carte_bascules(rng, diff):
    k = _k(diff)
    raideur = 60.0 * 0.665 ** (diff - 1)
    amorti = 0.03 + 0.3 * (1 - k)
    c = Carte("Plateformes basculantes", f"5 dalles (raideur {raideur:.1f} N·m/rad) vers +x, grande bascule vers -x")
    c.h = 0.0015 * bruit(rng, 0.2)
    c.h = zone_depart(c.h, 0, 0)
    for j in range(5):
        lacet = 0.0 if (k < 0.3 or rng.random() < 0.5) else np.pi / 2      # pivot transversal ou longitudinal
        c.ajouter_plateau(0, 0.70 + 0.34 * j, 0.0, lacet, raideur, amorti)
    c.ajouter_plateau(1, -1.20, 0.0, 0.0, 3.0 * raideur, 3.0 * amorti)
    return c


def carte_tapis(rng, diff):
    k = _k(diff)
    v = 0.03 + 0.12 * k
    c = Carte("Tapis roulants", f"vers +x : tapis à contre-sens ({v:.2f} m/s) ; vers -x : tapis transversal")
    c.h = 0.0015 * bruit(rng, 0.2)
    c.h = zone_depart(c.h, 0, 0)
    c.ajouter_tapis(1.20, 0.0, 0.0, -v)
    c.ajouter_tapis(-1.00, 0.0, np.pi / 2, v)
    return c


def carte_mixte(rng, diff):
    k = _k(diff)
    hm = 0.005 + 0.02 * k
    c = Carte("Parcours mixte", "rugueux, débris, escalier, dalles, tapis transversal, dévers, bosses — vers +x")
    x0 = -3.8
    s, l, w = couloir(x0, 0, 0.0, larg=1.0)
    h = np.zeros((N, N))
    # rugueux
    h += np.where((X > -3.4) & (X < -2.4), (0.005 + 0.02 * k) * bruit(rng, 0.05) * w, 0)
    # escalier : 3 montées, palier, 3 descentes
    xs = X + 1.4
    g = [0.18] * 3 + [0.3] + [0.18] * 3
    h += np.where((xs >= 0) & (xs < sum(g) + 0.2), _escalier(xs, [hm] * 3 + [0] + [-hm] * 3, g), 0) * w
    # dévers (pente de côté) puis bosses
    a = np.radians(4 + 8 * k)
    sd = np.clip((X - 1.6) / 0.6, 0, 1) * np.clip((2.8 - X) / 0.3, 0, 1)
    h += np.tan(a) * sd * np.clip(Y + 0.5, 0, 1.0) * w
    amp = 0.01 + 0.03 * k
    h += np.where((X > 2.9) & (X < 3.9), amp * (0.5 - 0.5 * np.cos(2 * np.pi * (X - 2.9) / 0.5)), 0) * w
    c.h = zone_depart(h, x0, 0, r=0.3, raccord=0.2)
    # débris
    c.semer_debris(rng, int(6 + 12 * k), [1, 1, 0.5 + k, 0.5 + k, 0.5, 0.3 + k],
                   lambda x, y: -2.3 < x < -1.65 and abs(y) < 0.45)
    # dalles basculantes
    raideur = 60.0 * 0.665 ** (diff - 1)
    for j in range(3):
        c.ajouter_plateau(0, -0.05 + 0.34 * j, 0.0, 0.0 if j != 1 or k < 0.4 else np.pi / 2, raideur,
                          0.03 + 0.3 * (1 - k))
    c.ajouter_tapis(1.15, 0.0, np.pi / 2, 0.03 + 0.09 * k)
    c.depart = (x0, 0.0, 0.0)
    c.arrivee = (4.1, 0.0, 0.0)
    c.longueur = 4.1 - x0
    return c


def carte_playground(rng, diff):
    c = Carte("Playground v1", "les 6 zones de playground.py (rugueux, pentes, marches, barres, bosses, dévers)")
    c.h = TP.Terrain(int(rng.integers(1000))).h.copy()
    return c


CARTES = [
    ("debris", carte_debris),
    ("accidente", carte_accidente),
    ("escaliers", carte_escaliers),
    ("bascules", carte_bascules),
    ("tapis", carte_tapis),
    ("mixte", carte_mixte),
    ("playground", carte_playground),
    ("plat", carte_plat),
]
NOMS_CARTES = {"debris": "Champ de débris", "accidente": "Terrain accidenté", "escaliers": "Escaliers",
               "bascules": "Plateformes basculantes", "tapis": "Tapis roulants", "mixte": "Parcours mixte",
               "playground": "Playground v1", "plat": "Bac à sable"}


def generer(cle, graine=0, diff=5):
    f = dict(CARTES)[cle]
    c = f(np.random.default_rng(graine), diff)
    c.cle, c.graine, c.diff = cle, graine, diff
    return c


# ---------------------------------------------------------------------------------------------- texture
def texture(carte, hf):
    """Image RGB (TEX x TEX) : relief ombré et teinté selon la hauteur, damier 10 cm, grille 1 m, fosses sombres."""
    idx = np.round(np.linspace(0, N - 1, TEX)).astype(int)
    h = hf[np.ix_(idx, idx)]
    gy, gx = np.gradient(hf, RES)
    gx, gy = gx[np.ix_(idx, idx)], gy[np.ix_(idx, idx)]
    lum = np.array([-0.45, -0.35, 0.82])
    lum /= np.linalg.norm(lum)
    ombre = (-gx * lum[0] - gy * lum[1] + lum[2]) / np.sqrt(gx ** 2 + gy ** 2 + 1)
    ombre = 0.55 + 0.45 * np.clip(ombre, 0, 1) / lum[2]
    ax = np.linspace(-DEMI, DEMI, TEX)
    XX, YY = np.meshgrid(ax, ax)
    damier = (np.floor(XX / 0.1) + np.floor(YY / 0.1)) % 2
    t = np.clip(h / 0.08, -1, 1)[..., None]                   # -1 (creux) .. 0 .. 1 (haut)
    sable, haut, bas = np.array([0.74, 0.71, 0.64]), np.array([0.58, 0.70, 0.46]), np.array([0.45, 0.55, 0.75])
    coul = np.where(t >= 0, sable + (haut - sable) * t, sable + (bas - sable) * (-t))
    img = coul * (0.94 + 0.06 * damier[..., None]) * ombre[..., None]
    img[h < -0.015] *= 0.35                                    # fosses
    grille = (np.abs((XX + 0.5) % 1.0 - 0.5) < 0.006) | (np.abs((YY + 0.5) % 1.0 - 0.5) < 0.006)
    img[grille] *= 0.6
    x0, y0, _ = carte.depart
    img[np.abs(np.hypot(XX - x0, YY - y0) - 0.25) < 0.01] = (1.0, 1.0, 1.0)
    if carte.arrivee is not None:
        xa, ya, la = carte.arrivee
        s, l = local(xa, ya, la, XX, YY)
        img[(np.abs(s) < 0.02) & (np.abs(l) < 0.6)] = (0.95, 0.2, 0.2)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------- monde
class Monde:
    """Applique une carte à un modèle chargé et anime les objets (tapis, balles) entre deux pas de contrôle."""

    def __init__(self, m):
        self.m = m
        self.hid = m.hfield("terrain").id
        self.tid = m.texture("tex_sol").id
        self.sol = m.geom("sol").id
        self.plan = m.geom("plan_debris").id
        racine_robot = m.body_rootid[m.body("torse").id]
        robot = m.body_rootid[m.jnt_bodyid] == racine_robot
        self.qadr_obj = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + _nq(m, j))
                                        for j in np.where(~robot)[0]]).astype(int)
        self.dadr_obj = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + _nv(m, j))
                                        for j in np.where(~robot)[0]]).astype(int)
        self.geoms_robot = np.where(m.body_rootid[m.geom_bodyid] == racine_robot)[0]
        self.est_robot = np.zeros(m.ngeom, bool)
        self.est_robot[self.geoms_robot] = True

        def libre(nom):
            b = m.body(nom).id
            j = m.body_jntadr[b]
            return dict(corps=b, geom=m.geom(nom).id, qadr=m.jnt_qposadr[j], dadr=m.jnt_dofadr[j], actif=False)
        self.debris = [[libre(f"deb_{t[0]}_{k}") for k in range(t[5])] for t in DEBRIS]
        self.balles = [libre(f"balle_{k}") for k in range(N_BALLES)]
        self.plateaux = [[dict(corps=m.body(f"plat_{t[0]}_{k}").id, geom=m.geom(f"plat_{t[0]}_{k}").id,
                               jnt=m.joint(f"plat_{t[0]}_{k}").id, dadr=m.jnt_dofadr[m.joint(f"plat_{t[0]}_{k}").id],
                               qadr=m.jnt_qposadr[m.joint(f"plat_{t[0]}_{k}").id], actif=False)
                          for k in range(t[5])] for t in PLATEAUX]
        self.tapis = []
        for k in range(N_TAPIS):
            lames = [dict(geom=m.geom(f"lame_{k}_{j}").id, qadr=m.jnt_qposadr[m.joint(f"lame_{k}_{j}").id],
                          dadr=m.jnt_dofadr[m.joint(f"lame_{k}_{j}").id],
                          x0=float(m.body_pos[m.body(f"lame_{k}_{j}").id][0])) for j in range(N_LAMES)]
            self.tapis.append(dict(corps=m.body(f"tapis_{k}").id, lames=lames, v=0.0, actif=False))
        self.rgba = m.geom_rgba.copy()
        self.ct0, self.ca0 = m.geom_contype.copy(), m.geom_conaffinity.copy()
        self.carte = None
        self.surface = np.zeros((N, N))
        self.facteur_tapis = 1.0              # multiplicateur réglé dans le panneau
        self.balles_vol = []                  # (balle, instant de fin)
        self.params = {}                      # paramètres à réappliquer après un reset d'environnement
        self.dadr_libres = np.array([o["dadr"] + i for liste in self.debris + [self.balles] for o in liste
                                     for i in range(6)]
                                    + [la["dadr"] for t in self.tapis for la in t["lames"]], int)
        self.reappliquer()

    # ------------------------------------------------------------------ requêtes
    def hauteur(self, x, y):
        """Surface (fosses exclues), bilinéaire."""
        fx = np.clip((x + DEMI) / RES, 0, N - 1.001)
        fy = np.clip((y + DEMI) / RES, 0, N - 1.001)
        ix, iy = int(fx), int(fy)
        ax, ay = fx - ix, fy - iy
        h = self.surface
        return float((h[iy, ix] * (1 - ax) + h[iy, ix + 1] * ax) * (1 - ay)
                     + (h[iy + 1, ix] * (1 - ax) + h[iy + 1, ix + 1] * ax) * ay)

    def hauteur_max(self, x, y, r=0.12):
        i0, i1 = [int(np.clip((v + DEMI) / RES, 0, N - 1)) for v in (x - r, x + r)]
        j0, j1 = [int(np.clip((v + DEMI) / RES, 0, N - 1)) for v in (y - r, y + r)]
        return float(self.surface[j0:j1 + 1, i0:i1 + 1].max())

    # ------------------------------------------------------------------ objets
    def _montrer(self, g, oui):
        m = self.m
        m.geom_contype[g] = self.ct0[g] if oui else 0
        m.geom_conaffinity[g] = self.ca0[g] if oui else 0
        m.geom_rgba[g] = self.rgba[g] if oui else (0, 0, 0, 0)

    def _garer_libre(self, o, d):
        o["actif"] = False
        self.m.body_gravcomp[o["corps"]] = 1.0
        self._montrer(o["geom"], False)
        d.qpos[o["qadr"]:o["qadr"] + 7] = [*(PARC + [0.25 * o["corps"] % 4, 0, 0]), 1, 0, 0, 0]
        d.qvel[o["dadr"]:o["dadr"] + 6] = 0.0

    def _poser_libre(self, o, d, pos, quat, vel=None):
        o["actif"] = True
        self.m.body_gravcomp[o["corps"]] = 0.0
        self._montrer(o["geom"], True)
        d.qpos[o["qadr"]:o["qadr"] + 7] = [*pos, *quat]
        d.qvel[o["dadr"]:o["dadr"] + 6] = 0.0 if vel is None else vel

    def appliquer(self, carte, d):
        """Installe la carte : relief, texture (le visualiseur doit les recharger), objets."""
        m = self.m
        self.carte = carte
        hf = carte.champ_hauteur()
        self.surface = np.clip(carte.h, -PROF, ZMAX - PROF)
        adr = m.hfield_adr[self.hid]
        m.hfield_data[adr:adr + N * N] = ((hf + PROF) / ZMAX).astype(np.float32).ravel()
        img = texture(carte, hf)[::-1]                    # ligne 0 de la texture = y min (vérifié au rendu)
        adr = m.tex_adr[self.tid]
        nc = int(m.tex_nchannel[self.tid]) if hasattr(m, "tex_nchannel") else 3
        if nc == 4:
            img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
        m.tex_data[adr:adr + img.size] = img.ravel()
        # débris
        for liste in self.debris:
            for o in liste:
                self._garer_libre(o, d)
        utilises = [0] * len(DEBRIS)
        for i, x, y, lacet in carte.debris:
            o = self.debris[i][utilises[i]]
            utilises[i] += 1
            dz = DEBRIS[i][2][2] if DEBRIS[i][1] != "cylinder" else DEBRIS[i][2][0]
            z = self.hauteur_max(x, y, 0.05) + dz + 0.002
            self._poser_libre(o, d, (x, y, z), (np.cos(lacet / 2), 0, 0, np.sin(lacet / 2)))
        # plateaux
        self.params = {"amorti": [], "masse_balle": self.params.get("masse_balle", 0.1)}
        for liste in self.plateaux:
            for o in liste:
                o["actif"] = False
                m.body_pos[o["corps"]] = PARC + [-1.0, 0.5 * o["corps"] % 3, 0]
                self._montrer(o["geom"], False)
                d.qpos[o["qadr"]] = 0.0
                d.qvel[o["dadr"]] = 0.0
        utilises = [0] * len(PLATEAUX)
        for i, x, y, lacet, raideur, amorti in carte.plateaux:
            o = self.plateaux[i][utilises[i]]
            utilises[i] += 1
            o["actif"] = True
            m.body_pos[o["corps"]] = (x, y, 0.0)
            m.body_quat[o["corps"]] = (np.cos(lacet / 2), 0, 0, np.sin(lacet / 2))
            m.jnt_stiffness[o["jnt"]] = raideur
            self.params["amorti"].append((o["dadr"], amorti))
            self._montrer(o["geom"], True)
        # tapis
        for t in self.tapis:
            t["actif"], t["v"] = False, 0.0
            m.body_pos[t["corps"]] = PARC + [3.0, 2.0 * self.tapis.index(t), 0]
            for la in t["lames"]:
                self._montrer(la["geom"], False)
                d.qpos[la["qadr"]] = d.qvel[la["dadr"]] = 0.0
        for t, (x, y, lacet, v) in zip(self.tapis, carte.tapis):
            t["actif"], t["v"] = True, v
            m.body_pos[t["corps"]] = (x, y, 0.0)
            m.body_quat[t["corps"]] = (np.cos(lacet / 2), 0, 0, np.sin(lacet / 2))
            for la in t["lames"]:
                self._montrer(la["geom"], True)
        # balles
        for b in self.balles:
            self._garer_libre(b, d)
        self.balles_vol = []
        self.reappliquer()

    def reappliquer(self):
        """Ce que le reset d'un environnement écrase (amortissements, masses nominales) : à refaire après."""
        m = self.m
        for dadr, a in self.params.get("amorti", []):
            m.dof_damping[dadr] = a
        mb = self.params.get("masse_balle", 0.1)
        for b in self.balles:
            m.body_mass[b["corps"]] = mb
            m.body_inertia[b["corps"]] = 0.4 * mb * R_BALLE ** 2
        # objets libres et lames : pas d'amortissement / frottement articulaire (le défaut <joint> du robot
        # s'applique aussi à leurs joints, et le reset remet les valeurs nominales)
        m.dof_damping[self.dadr_libres] = 0.0
        m.dof_frictionloss[self.dadr_libres] = 0.0
        m.dof_armature[self.dadr_libres] = 0.0

    def regler_masse_balle(self, mb):
        self.params["masse_balle"] = float(mb)
        self.reappliquer()

    def sauver(self, d):
        return d.qpos[self.qadr_obj].copy(), d.qvel[self.dadr_obj].copy()

    def restaurer(self, d, etat):
        d.qpos[self.qadr_obj], d.qvel[self.dadr_obj] = etat

    def degager(self, d, x, y, r=0.20):
        """Écarte les débris posés à moins de r de (x, y) (avant de poser le robot)."""
        for liste in self.debris:
            for o in liste:
                if not o["actif"]:
                    continue
                q = d.qpos[o["qadr"]:o["qadr"] + 3]
                v = q[:2] - (x, y)
                dist = float(np.hypot(*v))
                if dist < r:
                    u = v / dist if dist > 1e-6 else np.array([1.0, 0.0])
                    q[:2] = np.array([x, y]) + u * (r + 0.03)
                    q[2] = self.hauteur_max(q[0], q[1], 0.05) + 0.05
                    d.qvel[o["dadr"]:o["dadr"] + 6] = 0.0

    def lancer_balle(self, d, cible, angle, vitesse, rng, t_fin):
        """Balle tirée de 0,9 m (direction angle, repère monde) vers cible, trajectoire balistique."""
        libres = [b for b in self.balles if not b["actif"]]
        b = libres[0] if libres else min(self.balles_vol, key=lambda bv: bv[1])[0]
        self.balles_vol = [bv for bv in self.balles_vol if bv[0] is not b]
        D = 0.9
        dep = np.array([cible[0] + D * np.cos(angle), cible[1] + D * np.sin(angle),
                        cible[2] + float(rng.uniform(0.0, 0.08))])
        t = D / vitesse
        vxy = (np.asarray(cible[:2]) - dep[:2]) / t
        vz = (cible[2] - dep[2] + 0.5 * 9.81 * t * t) / t
        self._poser_libre(b, d, dep, (1, 0, 0, 0), np.array([vxy[0], vxy[1], vz, 0, 0, 0]))
        self.balles_vol.append((b, t_fin))
        return b

    def pas(self, d, t_sim):
        """À chaque pas de contrôle : défilement des tapis, balles qui retournent au parc."""
        for t in self.tapis:
            if not t["actif"]:
                continue
            v = t["v"] * self.facteur_tapis
            for la in t["lames"]:
                d.qvel[la["dadr"]] = v
                x = la["x0"] + d.qpos[la["qadr"]]
                if x > L_TAPIS / 2:
                    d.qpos[la["qadr"]] -= L_TAPIS
                elif x < -L_TAPIS / 2:
                    d.qpos[la["qadr"]] += L_TAPIS
        for b, fin in list(self.balles_vol):
            if t_sim >= fin:
                self._garer_libre(b, d)
                self.balles_vol.remove((b, fin))
        for liste in self.debris + [self.balles]:          # objets garés : immobiles
            for o in liste:
                if not o["actif"]:
                    d.qvel[o["dadr"]:o["dadr"] + 6] = 0.0

    def contacts_pieds(self, d, geoms_pieds):
        """(contact bool, force normale N) entre chaque pied et tout ce qui n'est pas le robot."""
        f = np.zeros(len(geoms_pieds))
        f6 = np.zeros(6)
        for i in range(d.ncon):
            g1, g2 = d.contact.geom[i]
            for k, gp in enumerate(geoms_pieds):
                autre = g2 if g1 == gp else (g1 if g2 == gp else -1)
                if autre >= 0 and not self.est_robot[autre]:
                    mujoco.mj_contactForce(self.m, d, i, f6)
                    f[k] += f6[0]
        return f > 0.05, f


def _nq(m, j):
    return {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]


def _nv(m, j):
    return {0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])]
