"""
fusion_to_sim.py — assemble le modèle de simulation à partir de l'export CAO (cad/export, script export_bbot).

Garde de proto_v4.xml : structure, noms, articulations, actionneurs, torse (coque, batterie, Pi), cou, tête,
                        géométries de CONTACT simples (semelles en boîte, segments en capsule).
Prend de la CAO       : masse + inertie + centre de masse de chaque segment (pièces + servos, d'après les
                        maillages, densité uniforme par pièce), maillages STL pour l'AFFICHAGE.
Vérifie               : que les axes et positions des articulations de la CAO coïncident avec proto_v4,
                        et que les limites (après conversion de signe) sont identiques.

Usage (depuis sim/) :
  python fusion_to_sim.py                       # cad/export/bbot.json + proto_v4.xml -> proto_v5.xml
  python fusion_to_sim.py --facteur_masse 0.8   # pièces imprimées plus légères que pleines (servos inchangés)
Ensuite : GETUP_XML=proto_v5.xml pour l'utiliser ($env:GETUP_XML="proto_v5.xml" sous PowerShell).
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

# point (0,0,0) de la CAO = axe de lacet au niveau du palonnier -> dans proto_v4 (torse à 0,2 m) : z = 0,16 m
DECALAGE_CAO = np.array([0.0, 0.0, 0.16])
# articulation de la simulation -> corps qui la porte dans proto_v4
CORPS_DE = {"hanche_lacet": "hanche_lacet", "hanche_roulis": "hanche_roulis", "hanche_tangage": "cuisse",
            "genou": "tibia", "cheville": "pied"}
AXE_SIM = {"hanche_lacet": 2, "hanche_roulis": 0, "hanche_tangage": 1, "genou": 1, "cheville": 1}


def classer(liaison, T):
    """Nom de l'articulation simulée d'après l'axe et la position (repère CAO)."""
    v = np.array(liaison["axe_vecteur"])
    k = int(np.argmax(np.abs(v)))
    o = np.array((liaison.get("geo1") or {}).get("origine") or [0, 0, 0])
    if k == 2:
        base = "hanche_lacet"
    elif k == 0:
        base = "hanche_roulis"
    else:
        z = o[2]
        base = "hanche_tangage" if z > -0.04 else ("genou" if z > -0.10 else "cheville")
    return base, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="cad/export")
    ap.add_argument("--base", default="proto_v4.xml")
    ap.add_argument("--sortie", default="proto_v5.xml")
    ap.add_argument("--pied_reference", default="D", choices=["G", "D", "chacun"],
                    help="semelle de contact ajustée sur le pied D (miroir pour G), G, ou chaque pied le sien")
    ap.add_argument("--facteur_masse", type=float, default=1.0,
                    help="multiplie la masse des pièces imprimées (Fusion les compte pleines)")
    args = ap.parse_args()

    data = json.load(open(os.path.join(args.export, "bbot.json"), encoding="utf-8"))
    comps = {c["nom"]: c for c in data["composants"]}
    T = {n: np.array(c["transformation"]) for n, c in comps.items()}

    # ---------------------------------------------------------------- segments (groupes rigides)
    groupe = {n: n for n in comps}                       # composant -> représentant de son groupe
    for g in data["groupes_rigides"]:
        membres = [n for n in g["composants"] if n in comps]
        for n in membres:
            groupe[n] = membres[0]
    fixe = [n for n, c in comps.items() if c.get("fixe")]
    assert len(fixe) == 1, f"il faut exactement un composant fixé (le torse) : {fixe}"
    racine = groupe[fixe[0]]

    # ---------------------------------------------------------------- liaisons -> articulations simulées
    liaisons = [j for j in data["liaisons"] if j.get("revolution") and not j.get("supprimee")]
    adj = {}
    for j in liaisons:
        a, b = groupe[j["occ1"]], groupe[j["occ2"]]
        adj.setdefault(a, []).append((b, j))
        adj.setdefault(b, []).append((a, j))
    corps_du_groupe = {racine: "torse"}
    rapport = []
    pile = [racine]
    while pile:
        parent = pile.pop()
        for enfant, j in adj.get(parent, []):
            if enfant in corps_du_groupe:
                continue
            base, k = classer(j, T)
            cote = "G" if (np.array(comps[j["occ1"]]["centre_masse"])[1] +
                           np.array(comps[j["occ2"]]["centre_masse"])[1]) > 0 else "D"
            nom = f"{base}_{cote}"
            # sens : Fusion fait tourner occ1 par rapport à occ2 ; si occ1 est le parent, l'axe s'inverse
            v = np.array(j["axe_vecteur"])
            if groupe[j["occ1"]] != enfant:
                v = -v
            signe = np.sign(v[AXE_SIM[base]])
            lims = sorted([signe * np.degrees(j["min"]), signe * np.degrees(j["max"])])
            corps_du_groupe[enfant] = f"{CORPS_DE[base]}_{cote}"
            rapport.append((nom, j["nom"], lims))
            pile.append(enfant)

    # ---------------------------------------------------------------- modèle de base
    m0 = mujoco.MjModel.from_xml_path(args.base)
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = 0
    d0.qpos[2] = 0.2
    d0.qpos[3] = 1
    mujoco.mj_forward(m0, d0)
    monde = {m0.body(b).name: d0.xpos[b].copy() for b in range(m0.nbody)}

    print("Articulations CAO -> simulation (limites en degrés, convention de la simulation) :")
    ecarts = []
    for nom, nom_fusion, lims in sorted(rapport):
        jid = m0.joint(nom).id
        r = np.degrees(m0.jnt_range[jid])
        ok = np.allclose(lims, r, atol=0.5)
        ecarts.append(not ok)
        print(f"  {nom:18} <- {nom_fusion:16} CAO {lims[0]:+7.1f} / {lims[1]:+7.1f}   proto {r[0]:+7.1f} / {r[1]:+7.1f}"
              f"   {'OK' if ok else '<- DIFFÉRENT (la CAO est appliquée)'}")
    # positions des axes
    for j in liaisons:
        # Fusion donne le point de liaison d'une PIÈCE dans le repère du monde, celui d'un servo (composant
        # lié, imbriqué) dans le repère du servo : on prend le côté pièce
        g = j.get("geo1") if not j["occ1"].startswith("STS3215") else j.get("geo2")
        if not g or g.get("origine") is None:
            continue
        o = np.array(g["origine"]) + DECALAGE_CAO
        base, k = classer(dict(j, geo1=g), T)
        cote = "G" if o[1] > 0 else "D"
        b = f"{CORPS_DE[base]}_{cote}"
        diff = (o - monde[b]).copy()
        diff[k] = 0.0                                           # le long de l'axe : sans importance
        if np.linalg.norm(diff) > 0.001:
            print(f"  ATTENTION axe {base}_{cote} décalé de {np.round(diff * 1000, 2)} mm par rapport à proto_v4")

    # ---------------------------------------------------------------- écriture du XML
    arbre = ET.parse(args.base)
    racine_xml = arbre.getroot()
    comp_el = racine_xml.find("compiler")
    comp_el.set("meshdir", os.path.join(args.export, "meshes").replace("\\", "/"))
    asset = racine_xml.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        racine_xml.insert(list(racine_xml).index(racine_xml.find("worldbody")), asset)
    corps_xml = {b.get("name"): b for b in racine_xml.iter("body")}
    joints_xml = {j.get("name"): j for j in racine_xml.iter("joint")}
    for (nom, nom_fusion, lims), diff in zip(sorted(rapport), ecarts):
        if diff:                                            # la CAO fait foi pour les butées
            joints_xml[nom].set("range", f"{lims[0]:.1f} {lims[1]:.1f}")

    # géométries remplacées par la CAO : masse 0 et cachées (groupe 3) ; contacts conservés
    remplaces = {"torse": ["srv_lacet_G", "srv_lacet_D"]}
    for b in set(corps_du_groupe.values()) - {"torse"}:
        remplaces[b] = [g.get("name") for g in corps_xml[b].findall("geom")]
    for b, noms in remplaces.items():
        for g in corps_xml[b].findall("geom"):
            if g.get("name") in noms:
                g.set("mass", "0")
                g.set("group", "3")

    deja = set()
    total = 0.0
    for n, c in comps.items():
        if n not in groupe or groupe[n] not in corps_du_groupe or not c.get("stl"):
            continue
        b = corps_du_groupe[groupe[n]]
        if b == "torse" and c.get("fixe"):
            continue                                   # bloc de torse provisoire : on garde celui de proto_v4
        servo = n.startswith("STS3215")
        mesh = "sts3215" if servo else os.path.splitext(os.path.basename(c["stl"]))[0]
        if mesh not in deja:
            ET.SubElement(asset, "mesh", name=mesh, file=os.path.basename(c["stl"]), scale="0.001 0.001 0.001",
                          inertia="exact")
            deja.add(mesh)
        Tm = T[n]
        pos = Tm[:3, 3] + DECALAGE_CAO - monde[b]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Tm[:3, :3].flatten())
        masse = c["masse"] * (1.0 if servo else args.facteur_masse)
        total += masse
        nom_geom = "cao_" + "".join(ch if ch.isalnum() else "_" for ch in n)
        ET.SubElement(corps_xml[b], "geom", name=nom_geom, type="mesh", mesh=mesh,
                      pos=" ".join(f"{x:.6f}" for x in pos), quat=" ".join(f"{x:.6f}" for x in q),
                      mass=f"{masse:.5f}", contype="0", conaffinity="0", group="1",
                      rgba="0.15 0.15 0.15 1" if servo else "0.95 0.6 0.2 1")

    racine_xml.set("model", "proto_v5")
    commentaire = ET.Comment(f" proto_v5 = proto_v4 + segments de jambe de la CAO ({data['document']}) via fusion_to_sim.py ;"
                             f" facteur masse pièces = {args.facteur_masse} ")
    racine_xml.insert(0, commentaire)
    ET.indent(arbre, space="  ")
    arbre.write(args.sortie, encoding="utf-8", xml_declaration=False)

    ajuster_semelles(args.sortie, args.pied_reference)

    # ---------------------------------------------------------------- contrôle
    m1 = mujoco.MjModel.from_xml_path(args.sortie)
    d1 = mujoco.MjData(m1)
    d1.qpos[:] = 0
    d1.qpos[2] = 0.2
    d1.qpos[3] = 1
    mujoco.mj_forward(m1, d1)
    print(f"\n{args.sortie} écrit. Masse totale {m1.body_subtreemass[1]:.3f} kg (proto_v4 {m0.body_subtreemass[1]:.3f})")
    print(f"{'corps':16} {'masse v4':>9} {'masse v5':>9}   centre de masse v4 -> v5 (mm, repère du corps)")
    for b in range(1, m1.nbody):
        nb = m1.body(b).name
        b0 = m0.body(nb).id
        print(f"{nb:16} {m0.body_mass[b0] * 1000:8.1f}g {m1.body_mass[b] * 1000:8.1f}g   "
              f"{np.round(m0.body_ipos[b0] * 1000, 1)} -> {np.round(m1.body_ipos[b] * 1000, 1)}")
    if any(ecarts):
        print("\nATTENTION : des limites diffèrent de proto_v4 (voir plus haut).")


def ajuster_semelles(fichier, reference):
    """Recale la boîte de contact de chaque pied sur la face d'appui du maillage CAO (repère de la boîte)."""
    m = mujoco.MjModel.from_xml_path(fichier)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    res = {}
    for c in "GD":
        gm = [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"cao_pied_{c}")][0]
        gb = m.geom(f"pied_{c}").id
        mid = m.geom_dataid[gm]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        monde = (d.geom_xmat[gm].reshape(3, 3) @ v.T).T + d.geom_xpos[gm]
        b = m.geom_bodyid[gb]
        Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        corps = (Rb.T @ (monde - pb).T).T                       # repère du corps pied
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[gb])
        Rg = Rg.reshape(3, 3)
        loc = (Rg.T @ corps.T).T                                # repère de la boîte (z = normale de semelle)
        zmin = loc[:, 2].min()
        appui = loc[loc[:, 2] < zmin + 0.0008]
        cx, cy = appui[:, 0].mean(), appui[:, 1].mean()
        demi = [np.ptp(appui[:, 0]) / 2, np.ptp(appui[:, 1]) / 2]
        hz = m.geom_size[gb][2]
        centre_boite = Rg @ np.array([cx, cy, zmin + hz])        # repère du corps
        res[c] = dict(centre=centre_boite, demi=demi, hz=hz)
    if reference in ("G", "D"):
        autre = "G" if reference == "D" else "D"
        r = res[reference]
        res[autre] = dict(centre=r["centre"] * np.array([1, -1, 1]), demi=r["demi"], hz=r["hz"])
    arbre = ET.parse(fichier)
    for g in arbre.getroot().iter("geom"):
        for c in "GD":
            if g.get("name") == f"pied_{c}":
                r = res[c]
                g.set("pos", " ".join(f"{x:.5f}" for x in r["centre"]))
                g.set("size", f"{r['demi'][0]:.5f} {r['demi'][1]:.5f} {r['hz']:.4f}")
    arbre.write(fichier, encoding="utf-8", xml_declaration=False)
    for c in "GD":
        r = res[c]
        print(f"semelle {c} : {2 * r['demi'][0] * 1000:.1f} x {2 * r['demi'][1] * 1000:.1f} mm, "
              f"centre (repère cheville) {np.round(r['centre'] * 1000, 1)} mm")


if __name__ == "__main__":
    main()
