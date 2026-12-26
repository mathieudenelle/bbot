"""
corps_vers_sim.py — reporte le corps, le cou et la tête de la CAO dans la simulation : proto_v5.xml -> proto_v6.xml.

Les jambes, les servos, les noms, l'ordre des articulations et des actionneurs, l'origine du torse et les poses sont repris de la
v5 sans changement. Masses, centres et inerties du torse, du cou et de la tête sont calculés sur les pièces de la CAO.
Il faut CadQuery (lecture des STEP) :   python corps_vers_sim.py            # après toute modification de cad/corps ou cad/tete
"""
import os
import re
import sys

import cadquery as cq
import numpy as np
import trimesh

ICI = os.path.dirname(os.path.abspath(__file__))
CAD = os.path.join(ICI, "..", "cad")
MAILLES = os.path.join(ICI, "cad", "export", "meshes")
sys.path.insert(0, os.path.join(CAD, "corps"))
import composants as Q                  # noqa: E402
import corps                            # noqa: E402

Z_TORSE = 40.0                          # origine du torse : 40 mm au-dessus des faces de lacet (repère CAO, mm), comme la v5
PETG, TPU = 1.27e-3, 1.21e-3            # g/mm3, pièces comptées pleines
SERVO = 54.32                           # g, comme les jambes de la v5
# masses supposées, à remplacer par des pesées (g)
MASSE = dict(batterie=75.0, pi=10.0, carte_servos=15.0, imu=3.0, regulateur=4.0, condensateur=3.0, cables=20.0, visserie=25.0)
COU = np.array([corps.COU_X, 0.0, corps.COU_Z + corps.REHAUSSE])     # axe de tangage du cou
TETE = COU + [0, 0, 44.0]                                            # palonnier du servo de lacet de la tête
LIMITES_COU = (-40, 55)


def step(dossier, nom):
    return cq.importers.importStep(os.path.join(CAD, dossier, "step", nom + ".step")).val()


def inertie(solide, masse):
    """(masse, centre, inertie au centre) d'un solide homogène ; g et mm."""
    v = solide.Volume()
    return masse, np.array(solide.Center().toTuple()), np.array(cq.Shape.matrixOfInertia(solide)) * masse / v


def somme(L):
    m = sum(q[0] for q in L)
    c = sum(q[0] * q[1] for q in L) / m
    I = np.zeros((3, 3))
    for mi, ci, Ii in L:
        r = ci - c
        I += Ii + mi * (r @ r * np.eye(3) - np.outer(r, r))
    return m, c, I


def maille(solides, nom):
    """STL en mètres/1000 dans le repère du corps de simulation (origine déjà retirée)."""
    L = []
    for s, o in solides:
        v, f = s.tessellate(0.08, 0.25)
        L.append(trimesh.Trimesh(np.array([p.toTuple() for p in v]) - o, f))
    m = trimesh.util.concatenate(L)
    m.export(os.path.join(MAILLES, nom + ".stl"))
    return m


def enveloppe(m, n=90):
    """Contact : enveloppe convexe réduite aux points les plus saillants dans n directions."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    d = np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z]
    v = m.vertices
    p = np.unique(np.round(v[np.unique(np.argmax(v @ d.T, axis=0))] / 1000, 5), axis=0)
    return p, abs((v @ d.T).max(0) - (p * 1000 @ d.T).max(0)).max()


def inertial(q, o):
    m, c, I = q
    c = (c - o) / 1000
    I = I * 1e-9
    return (f'<inertial pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" mass="{m / 1000:.5f}" '
            f'fullinertia="{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} {I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}" />')


def boite(nom, solide, o, rgba):
    b = solide.BoundingBox()
    c = (np.array(b.center.toTuple()) - o) / 1000
    t = np.array([b.xlen, b.ylen, b.zlen]) / 2000
    return (f'<geom name="{nom}" class="masse" size="{t[0]:.5f} {t[1]:.5f} {t[2]:.5f}" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
            f'mass="0" group="3" rgba="{rgba}" />')


def composes(L):
    return cq.Compound.makeCompound([s for _, w, _ in L for s in w.vals()])


def construire():
    O = np.array([0, 0, Z_TORSE])
    # ------------------------------------------------ torse
    pieces = {n: step("corps", n) for n in list(corps.COUL) + ["cale_2x850"]}
    T = [inertie(s, s.Volume() * (TPU if "TPU" in n else PETG)) for n, s in pieces.items()]
    imprime = sum(q[0] for q in T)
    boitier = corps.boite(corps.SX0, corps.SX1, -corps.SL, corps.SL, 0, corps.SZ_HAUT).val()      # servo de lacet, axe à l'origine
    V = cq.Vector
    for s in (1, -1):
        T.append(inertie(boitier.translate(V(0, s * 25.0, 0)), SERVO))
    couche = boitier.translate(V(0, 0, -17.3)).rotate(V(0, 0, 0), V(1, 0, 0), 90).translate(V(*COU))
    T.append(inertie(couche, SERVO))
    bat = []
    for x0, x1, y0, y1, h in corps.BATTERIES["2x850"]["boites"]:
        z = Q.Z_CHAISE - 0.4
        bat.append(corps.boite(x0, x1, y0, y1, z - h, z).val())
        T.append(inertie(bat[-1], MASSE["batterie"]))
    reg, cond = Q.alimentation()
    cartes = dict(pi=composes(Q.pi_zero()), carte_servos=composes(Q.adaptateur()), imu=composes(Q.imu()),
                  regulateur=composes([reg]), condensateur=composes([cond]))
    T += [inertie(s, MASSE[n]) for n, s in cartes.items()]
    T.append(inertie(corps.boite(-38, 25, -30, 30, 40, 56).val(), MASSE["cables"]))
    T.append(inertie(corps.boite(-35, 32, -40, 40, 45, 88).val(), MASSE["visserie"]))
    torse = somme(T)
    # ------------------------------------------------ cou et tête
    pc = step("tete", "cou")
    cou = inertie(pc, pc.Volume() * PETG)
    pt = {n: step("tete", n) for n in ("tete_socle", "tete_capot", "tete_visage", "oeil_bague", "oeil_pupille", "oeil_reflet")}
    H = [inertie(s, s.Volume() * PETG) for s in pt.values()]
    boitier_t = boitier.rotate(V(0, 0, 0), V(0, 0, 1), 180).translate(V(*TETE))
    H.append(inertie(boitier_t, SERVO))
    tete = somme(H)
    # ------------------------------------------------ maillages
    ext = [s for n, s in pieces.items() if n.startswith(("bassin", "coque", "trappe", "plot"))]
    noir = [pieces[n] for n in ("platine", "chaise_cou", "support_cartes")]
    m_corps = maille([(s, O) for s in ext], "corps_v6")
    maille([(s, O) for s in noir], "interieur_v6")
    maille([(pc, COU)], "cou_v6")
    m_tete = maille([(pt[n], TETE) for n in ("tete_socle", "tete_capot")], "tete_v6")
    maille([(pt["tete_visage"], TETE)], "visage_v6")
    maille([(pt["oeil_bague"], TETE), (pt["oeil_reflet"], TETE)], "oeil_v6")
    maille([(pt["oeil_pupille"], TETE)], "pupille_v6")
    e_corps, d1 = enveloppe(m_corps)
    e_tete, d2 = enveloppe(m_tete)
    print(f"contact : torse {len(e_corps)} sommets (écart {d1:.1f} mm), tête {len(e_tete)} sommets (écart {d2:.1f} mm)")
    # ------------------------------------------------ XML
    with open(os.path.join(ICI, "proto_v5.xml"), encoding="utf-8") as f:
        s = f.read()

    def remplacer(motif, par):
        nonlocal s
        s, n = re.subn(motif, lambda _: par, s, count=1, flags=re.S)
        assert n == 1, motif

    remplacer(r'<mujoco model="proto_v5">', '<mujoco model="proto_v6">\n  <!-- proto_v6 = proto_v5 + corps, cou et tête de la CAO, '
              'écrit par corps_vers_sim.py (ne pas modifier à la main) -->')
    vis = lambda nom, coul: (f'<geom name="cao_{nom}" type="mesh" mesh="{nom}_v6" mass="0" contype="0" conaffinity="0" group="1" rgba="{coul}" />')
    OR, NO = "0.95 0.6 0.2 1", "0.15 0.15 0.15 1"
    a = "".join(f'    <mesh name="{n}_v6" file="{n}_v6.stl" scale="0.001 0.001 0.001" inertia="shell" />\n'
                for n in ("corps", "interieur", "cou", "tete", "visage", "oeil", "pupille"))
    a += "".join(f'    <mesh name="contact_{n}" vertex="{"  ".join(" ".join(f"{x:.5f}" for x in p) for p in e)}" />\n'
                 for n, e in (("torse", e_corps), ("tete", e_tete)))
    remplacer(r"  </asset>", a + "  </asset>")
    imu = np.array([corps.IMU_X, corps.IMU_Y, Q.Z_IMU + 2.6]) - O
    i = "\n      "
    remplacer(r'<geom name="torse".*?(?=<body name="cou")', i.join([
        inertial(torse, O),
        '<geom name="torse" type="mesh" mesh="contact_torse" mass="0" group="3" rgba="0.3 0.5 0.8 0.4" />',
        boite("batterie", cq.Compound.makeCompound(bat), O, "0.48 0.31 0.69 1"),
        boite("pi5", cartes["pi"], O, "0.1 0.6 0.2 1"),
        '<geom name="srv_lacet_G" class="servo" size="0.0226 0.01235 0.0159" pos="-0.0124  0.025 -0.0241" mass="0" group="3" />',
        '<geom name="srv_lacet_D" class="servo" size="0.0226 0.01235 0.0159" pos="-0.0124 -0.025 -0.0241" mass="0" group="3" />',
        boite("srv_cou_tangage", couche, O, "0.1 0.1 0.1 1").replace('group="3"', 'group="1"'),
        vis("corps", OR), vis("interieur", NO),
        f'<site name="imu" pos="{imu[0] / 1000:.5f} {imu[1] / 1000:.5f} {imu[2] / 1000:.5f}" />']) + i)
    p, h = (COU - O) / 1000, (TETE - COU) / 1000
    remplacer(r'<body name="cou".*?(?=<body name="hanche_lacet_G")', f'''<body name="cou" pos="{p[0]:.4f} 0 {p[2]:.4f}">
        <joint name="cou_tangage" axis="0 1 0" range="{LIMITES_COU[0]} {LIMITES_COU[1]}" />
        {inertial(cou, COU)}
        {vis("cou", NO)}
        <body name="tete" pos="0 0 {h[2]:.4f}">
          <joint name="cou_lacet" axis="0 0 1" range="-90 90" />
          {inertial(tete, TETE)}
          {boite("srv_cou_lacet", boitier_t, TETE, "0.1 0.1 0.1 1").replace('group="3"', 'group="1"')}
          <geom name="tete" type="mesh" mesh="contact_tete" mass="0" group="3" rgba="0.95 0.95 0.95 1" />
          {vis("tete", OR)}
          {vis("visage", NO)}
          {vis("oeil", "0.95 0.93 0.88 1")}
          {vis("pupille", "0.03 0.03 0.04 1")}
        </body>
      </body>
      ''')
    # servos de lacet : leur masse est déjà dans celle du torse
    for n in ("1", "6"):
        remplacer(rf'(?<=name="cao_STS3215_03a_v1_v10_{n}" type="mesh" mesh="sts3215" )(pos="[^"]*" quat="[^"]*") mass="[^"]*"',
                  re.search(rf'name="cao_STS3215_03a_v1_v10_{n}" type="mesh" mesh="sts3215" (pos="[^"]*" quat="[^"]*")', s).group(1) + ' mass="0"')
    with open(os.path.join(ICI, "proto_v6.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"pièces imprimées du corps {imprime:.0f} g")
    for n, q in (("torse", torse), ("cou", cou), ("tete", tete)):
        print(f"{n:6} {q[0]:6.1f} g   centre CAO {np.round(q[1], 1)} mm")


if __name__ == "__main__":
    construire()
