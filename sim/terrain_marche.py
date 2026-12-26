"""
terrain_marche.py — terrains d'entraînement de la marche v17 : un relief NEUF à chaque épisode (heightfield 6 x 6 m).

Types (difficulté 0 -> 1, à l'échelle du robot : jambe ~13 cm, pied 62 x 52 mm) :
  plat       sol plat
  rugueux    bosses aléatoires lissées, jusqu'à 2,5 cm crête à crête
  pente      montées / descentes / dévers jusqu'à 15° (pyramide orientée au hasard : tous les angles d'attaque)
  marches    escaliers qui montent puis redescendent (ou l'inverse), contremarches jusqu'à 2,5 cm, giron 9-16 cm
  blocs      pavés posés au hasard, jusqu'à 2,5 cm
  vagues     ondulations de 45-80 cm, jusqu'à 4 cm (pente max ~15° ; 30-60 cm avant : 23°)
  mixte      pente douce + rugueux + blocs (le « vrai » terrain)
Centre plat (rayon ~10 cm) à la hauteur 0 : le robot y démarre. Le sol garde le nom « sol ».
"""
import os
import re

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
XML_SOURCE, XML_TERRAIN = os.path.join(ICI, "proto_v6.xml"), "proto_v6_terrain.xml"
DEMI, RES = 3.0, float(os.environ.get("TERRAIN_RES", 0.02))
N = int(round(2 * DEMI / RES)) + 1
ZMAX, BASE = 0.60, 0.05
# montées (_m) et descentes (_d) séparées : à 105 M la montée progressait, la descente non, et elles partageaient un niveau
TYPES = ("plat", "rugueux", "pente_m", "pente_d", "marches_m", "marches_d", "blocs", "vagues", "mixte")
_ax = np.linspace(-DEMI, DEMI, N, dtype=np.float32)
_X, _Y = np.meshgrid(_ax, _ax)
_R = np.hypot(_X, _Y)


def ecrire_xml():
    """proto_v6.xml (corps, cou et tête de la CAO, 1,50 kg) avec un sol en relief -> proto_v6_terrain.xml (à côté : chemins des maillages)."""
    with open(XML_SOURCE, encoding="utf-8") as f:
        s = f.read()
    s = s.replace("</asset>", f'  <hfield name="terrain" nrow="{N}" ncol="{N}" size="{DEMI} {DEMI} {ZMAX} {BASE}" />\n'
                  "  </asset>", 1)
    s, n = re.subn(r'<geom name="sol"[^>]*/>', f'<geom name="sol" type="hfield" hfield="terrain" pos="0 0 {-ZMAX / 2}" '
                   'friction="1 0.005 0.0001" rgba="0.6 0.7 0.6 1" />', s, count=1)
    assert n == 1
    p = os.path.join(ICI, XML_TERRAIN)
    if not os.path.exists(p) or open(p, encoding="utf-8").read() != s:
        with open(f"{p}.{os.getpid()}", "w", encoding="utf-8") as f:
            f.write(s)
        os.replace(f"{p}.{os.getpid()}", p)                   # 16 processus démarrent en même temps
    return XML_TERRAIN


def _bruit(r, maille):
    n = int(2 * DEMI / maille) + 2
    g = r.random((n, n), dtype=np.float32)
    t = np.linspace(0, n - 1.001, N, dtype=np.float32)
    i = t.astype(int)
    f = t - i
    a = g[i][:, i] * (1 - f) + g[i][:, i + 1] * f
    b = g[i + 1][:, i] * (1 - f) + g[i + 1][:, i + 1] * f
    return a * (1 - f)[:, None] + b * f[:, None]


def _pyramide(r):
    """Distance « carrée » au centre, dans des axes tournés au hasard."""
    a = r.uniform(0, np.pi / 2)
    c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
    return np.maximum(np.abs(c * _X + s * _Y), np.abs(-s * _X + c * _Y))


def _blocs(r, haut, n):
    h = np.zeros((N, N), np.float32)
    for _ in range(n):
        x, y = r.uniform(-DEMI, DEMI, 2)
        a, b = r.uniform(0.03, 0.20, 2)
        i0, i1 = np.clip(((np.array([x - a, x + a]) + DEMI) / RES).astype(int), 0, N)
        j0, j1 = np.clip(((np.array([y - b, y + b]) + DEMI) / RES).astype(int), 0, N)
        h[j0:j1, i0:i1] = haut * r.uniform(0.3, 1.0)
    return h


def generer(typ, x, r):
    """Relief (m), type et difficulté x dans [0, 1], générateur r. Centre à 0."""
    if typ == "plat" or x <= 0:
        return np.zeros((N, N), np.float32)
    signe = r.choice([-1.0, 1.0])
    if typ[-2:] in ("_m", "_d"):
        signe, typ = (1.0 if typ[-1] == "m" else -1.0), typ[:-2]
    if typ == "rugueux":
        h = 0.025 * x * _bruit(r, r.uniform(0.04, 0.10))
    elif typ == "pente":
        L = r.uniform(0.5, 1.0)                               # longueur d'une rampe, puis palier, puis l'inverse
        p = np.maximum(_pyramide(r) - 0.15, 0) % (2 * L + 0.4)
        h = signe * np.tan(np.radians(15.0 * x)) * np.interp(p, [0, L, L + 0.2, 2 * L + 0.2], [0, L, L, 0]).astype(np.float32)
    elif typ == "marches":
        giron, k = r.uniform(0.09, 0.16), int(r.integers(3, 8))
        n = np.floor(np.maximum(_pyramide(r) - 0.13, 0) / giron + 1e-6) % (2 * k + 2)
        h = signe * 0.025 * x * np.minimum(np.minimum(n, k), 2 * k + 1 - n)
    elif typ == "blocs":
        h = _blocs(r, 0.025 * x, 300)
    elif typ == "vagues":
        a, lam = r.uniform(0, np.pi), r.uniform(0.45, 0.8)
        h = 0.04 * x * (0.5 - 0.5 * np.cos(2 * np.pi * (np.cos(a) * _X + np.sin(a) * _Y) / lam))
        if r.random() < 0.5:
            h = 0.5 * (h + 0.04 * x * (0.5 - 0.5 * np.cos(2 * np.pi * (-np.sin(a) * _X + np.cos(a) * _Y) / lam)))
    elif typ == "mixte":
        h = generer("pente", 0.6 * x, r) + 0.015 * x * _bruit(r, 0.06) + _blocs(r, 0.015 * x, 150)
    else:
        raise ValueError(typ)
    h = np.asarray(h, np.float32)
    c = h[N // 2, N // 2]
    fondu = np.clip((_R - 0.10) / 0.05, 0, 1)                 # centre plat
    return np.clip((h - c) * fondu, -ZMAX / 2, ZMAX / 2)
