"""
terrain_playground.py — terrain du playground : sol en relief (heightfield 9 x 9 m, 1 cm) + 6 zones d'épreuves.

Les zones partent en étoile du point de départ (rayon 1 m, tous les 60°), chacune large de 0,7 m, de difficulté
croissante le long de la zone :
   0°  Sol rugueux   bosses aléatoires de 2 mm à 2 cm
  60°  Pentes        montée 3° / 6° / 9° / 12° (+21 cm), palier, descente à 12°
 120°  Marches       contremarches 0,5 / 1 / 1,5 / 2 cm (+5 cm), palier, puis on redescend
 180°  Obstacles     barres de 3 cm de large, hautes de 0,5 à 2,5 cm, tous les 50 cm
 240°  Bosses        vagues de 50 cm, de 0,5 à 4 cm de haut
 300°  Dévers        pente de côté 0° -> 10° -> 0°

Le sol garde le nom « sol » : les environnements reconnaissent donc les appuis sans modification.
"""
import os
import re

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
XML_SOURCE = os.path.join(ICI, "proto_v5.xml")
XML_PG = "playground_terrain.xml"           # écrit à côté de proto_v5.xml (chemins des maillages)

DEMI = 4.5          # m : demi-côté du terrain
RES = 0.01          # m : pas de la grille
N = int(round(2 * DEMI / RES)) + 1
ZMAX = 0.30         # m : hauteur max représentable
BASE = 0.05         # m : épaisseur sous le niveau 0
R0, LARG, BORD = 1.0, 0.7, 0.20   # départ des zones, largeur, raccord sur les côtés
TEX = 2048          # px : texture du sol


def _pentes(s, l):
    pts = [0, 0.4, 0.8, 1.2, 1.6, 2.0, 3.0]
    h = np.cumsum([0] + [0.4 * np.tan(np.radians(a)) for a in (3, 6, 9, 12)])
    return np.interp(s, pts, list(h) + [h[-1], 0.0])


def _marches(s, l):
    bords = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]
    hauts = [0.0, 0.005, 0.015, 0.030, 0.050, 0.050, 0.030, 0.015, 0.005, 0.0]
    return np.asarray(hauts)[np.clip(np.searchsorted(bords, s, side="right"), 0, len(hauts) - 1)]


def _obstacles(s, l):
    h = np.zeros_like(s)
    for k, hb in enumerate((0.005, 0.010, 0.015, 0.020, 0.025)):
        h = np.where(np.abs(s - (0.4 + 0.5 * k)) <= 0.015, hb, h)
    return h


def _bosses(s, l, L=3.0):
    amp = 0.005 + (0.04 - 0.005) * np.clip(s / L, 0, 1)
    return amp * (0.5 - 0.5 * np.cos(2 * np.pi * s / 0.5))


def _devers(s, l, L=3.0):
    a = np.radians(10.0) * (1.0 - np.abs(2 * s / L - 1.0))
    return np.tan(a) * np.clip(l + LARG / 2, 0, LARG)


ZONES = [  # nom, angle (°), longueur (m), profil, couleur, ce qu'on teste
    ("Sol rugueux", 0, 2.8, None, (0.70, 0.52, 0.36), "bosses aléatoires 2 mm -> 2 cm"),
    ("Pentes", 60, 3.0, _pentes, (0.42, 0.72, 0.42), "montée 3-12°, descente 12°"),
    ("Marches", 120, 3.0, _marches, (0.42, 0.56, 0.88), "marches de 0,5 à 2 cm"),
    ("Obstacles", 180, 2.8, _obstacles, (0.88, 0.45, 0.40), "barres de 0,5 à 2,5 cm"),
    ("Bosses", 240, 3.0, _bosses, (0.96, 0.72, 0.34), "vagues de 0,5 à 4 cm"),
    ("Dévers", 300, 3.0, _devers, (0.66, 0.50, 0.82), "pente de côté jusqu'à 10°"),
]


def coord_zone(x, y, k):
    """(s, l) : distance le long de la zone k depuis son départ, écart latéral (gauche > 0)."""
    a = np.radians(ZONES[k][1])
    return x * np.cos(a) + y * np.sin(a) - R0, -x * np.sin(a) + y * np.cos(a)


def _bruit(rng, pas=0.04):
    """Champ aléatoire lissé dans [0, 1] (interpolation bilinéaire d'une grille grossière)."""
    n = int(2 * DEMI / pas) + 2
    g = rng.random((n, n))
    t = np.linspace(0, n - 1.001, N)
    i = t.astype(int)
    f = t - i
    a = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
    b = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


class Terrain:
    def __init__(self, graine=0):
        ax = np.linspace(-DEMI, DEMI, N)
        X, Y = np.meshgrid(ax, ax)                    # [iy, ix]
        self.h = np.zeros((N, N))
        self.id_zone = np.full((N, N), -1, np.int8)
        bruit = _bruit(np.random.default_rng(graine))
        for k, (nom, ang, L, prof, _, _) in enumerate(ZONES):
            s, l = coord_zone(X, Y, k)
            dedans_s = (s >= 0) & (s <= L)
            if not dedans_s.any():
                continue
            lb = np.clip(l, -LARG / 2, LARG / 2)      # valeur au bord, puis raccord linéaire sur BORD
            if prof is None:                          # sol rugueux : dépend du point exact
                amp = 0.002 + (0.02 - 0.002) * np.clip(s / L, 0, 1)
                hz = amp * bruit
            else:
                hz = prof(np.clip(s, 0, L), lb)
            cote = np.clip(1.0 - (np.abs(l) - LARG / 2) / BORD, 0, 1)
            hz = np.where(dedans_s, hz * cote, 0.0)
            self.h = np.maximum(self.h, hz)
            self.id_zone[dedans_s & (np.abs(l) <= LARG / 2)] = k
        self.h = np.clip(self.h, 0, ZMAX)

    # ------------------------------------------------------------------ requêtes
    def hauteur(self, x, y):
        fx = np.clip((x + DEMI) / RES, 0, N - 1.001)
        fy = np.clip((y + DEMI) / RES, 0, N - 1.001)
        ix, iy = int(fx), int(fy)
        ax, ay = fx - ix, fy - iy
        h = self.h
        return float((h[iy, ix] * (1 - ax) + h[iy, ix + 1] * ax) * (1 - ay)
                     + (h[iy + 1, ix] * (1 - ax) + h[iy + 1, ix + 1] * ax) * ay)

    def hauteur_max(self, x, y, r=0.12):
        i0, i1 = [int(np.clip((v + DEMI) / RES, 0, N - 1)) for v in (x - r, x + r)]
        j0, j1 = [int(np.clip((v + DEMI) / RES, 0, N - 1)) for v in (y - r, y + r)]
        return float(self.h[j0:j1 + 1, i0:i1 + 1].max())

    def zone(self, x, y):
        """(k, s, l) si le point est dans une zone, sinon None."""
        for k, z in enumerate(ZONES):
            s, l = coord_zone(x, y, k)
            if -0.3 <= s <= z[2] + 0.3 and abs(l) <= LARG / 2 + 0.1:
                return k, float(s), float(l)
        return None

    # ------------------------------------------------------------------ texture
    def texture(self):
        """Image RGB (TEX x TEX) : damier 10 cm, grille 1 m, zones colorées, repères tous les 50 cm."""
        ax = np.linspace(-DEMI, DEMI, TEX)
        X, Y = np.meshgrid(ax, ax)
        damier = ((np.floor(X / 0.1) + np.floor(Y / 0.1)) % 2)
        img = np.zeros((TEX, TEX, 3))
        img[:] = 0.70
        img += (damier * 0.05)[..., None]
        for k, (nom, ang, L, prof, coul, _) in enumerate(ZONES):
            s, l = coord_zone(X, Y, k)
            dans = (s >= 0) & (s <= L) & (np.abs(l) <= LARG / 2)
            teinte = np.asarray(coul) * (0.85 + 0.15 * damier[..., None])
            img = np.where(dans[..., None], teinte, img)
            repere = dans & (np.abs((s + 0.25) % 0.5 - 0.25) < 0.008)
            img[repere] = 1.0
            depart = (np.abs(s) < 0.02) & (np.abs(l) <= LARG / 2)
            img[depart] = (1.0, 1.0, 1.0)
        grille = (np.abs((X + 0.5) % 1.0 - 0.5) < 0.006) | (np.abs((Y + 0.5) % 1.0 - 0.5) < 0.006)
        img[grille] *= 0.55
        centre = np.hypot(X, Y)
        img[np.abs(centre - 0.25) < 0.01] = (0.95, 0.95, 0.95)    # cercle de départ
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def ecrire_xml():
    """proto_v5.xml + sol heightfield + texture + lumières -> playground_terrain.xml (même dossier)."""
    with open(XML_SOURCE, encoding="utf-8") as f:
        s = f.read()
    actifs = (f'    <hfield name="terrain" nrow="{N}" ncol="{N}" size="{DEMI} {DEMI} {ZMAX} {BASE}" />\n'
              f'    <texture name="tex_sol" type="2d" builtin="flat" width="{TEX}" height="{TEX}" rgb1=".7 .7 .7" />\n'
              '    <material name="mat_sol" texture="tex_sol" texrepeat="1 1" texuniform="false" reflectance="0" />\n'
              '    <texture name="ciel" type="skybox" builtin="gradient" rgb1=".55 .7 .9" rgb2=".15 .2 .3"'
              ' width="256" height="256" />\n')
    s = s.replace("</asset>", actifs + "  </asset>", 1)
    s, n = re.subn(r'<geom name="sol"[^>]*/>',
                   '<geom name="sol" type="hfield" hfield="terrain" material="mat_sol" '
                   'friction="1 0.005 0.0001" />', s, count=1)
    assert n == 1, "sol introuvable dans proto_v5.xml"
    s = re.sub(r'<light pos="0 0 1.5" dir="0 0 -1" />',
               '<light directional="true" pos="0 0 3" dir="-0.35 -0.25 -1" diffuse=".75 .75 .75" '
               'specular=".1 .1 .1" castshadow="false" />\n'
               '    <light pos="0 0 1.5" dir="0 0 -1" diffuse=".3 .3 .3" />', s, count=1)
    s = s.replace('<mujoco model="proto_v5">', '<mujoco model="playground">', 1)
    if "<visual>" not in s:
        s = s.replace("<default>", '<visual><map znear="0.005" zfar="60" /><quality shadowsize="0" />'
                      '<global offwidth="1280" offheight="800" /></visual>\n  <default>', 1)
    with open(os.path.join(ICI, XML_PG), "w", encoding="utf-8") as f:
        f.write(s)
    return XML_PG


def installer(m, terrain):
    """Copie le relief et la texture dans un modèle chargé (avant toute création de fenêtre/rendu)."""
    hid = m.hfield("terrain").id
    adr = m.hfield_adr[hid]
    m.hfield_data[adr:adr + N * N] = (terrain.h / ZMAX).astype(np.float32).ravel()
    tid = m.texture("tex_sol").id
    adr = m.tex_adr[tid]
    img = terrain.texture()[::-1]                               # ligne 0 de la texture = y min (vérifié au rendu)
    nc = int(m.tex_nchannel[tid]) if hasattr(m, "tex_nchannel") else 3
    if nc == 4:
        img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
    m.tex_data[adr:adr + img.size] = img.ravel()
