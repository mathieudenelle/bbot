"""
voir_collisions.py — parcourir les problèmes trouvés par collisions.py dans la fenêtre MuJoCo.

Pour chaque cas : le robot est mis dans la pose fautive (torse fixe, en l'air), les deux pièces en cause
sont en ROUGE (collision) ou ORANGE (frottement / trop proche), le reste est grisé, les points de contact
sont des petites sphères, et le texte en haut à gauche donne la paire, le contexte et les angles.

Touches : flèche droite / gauche = cas suivant / précédent, Début = premier cas.
Usage (depuis sim/) :
  python voir_collisions.py                    # le pire cas de chaque problème (résumé)
  python voir_collisions.py --tous             # tous les cas enregistrés
  python voir_collisions.py --type collision   # seulement les collisions
"""
import argparse
import json
import time

import mujoco
import mujoco.viewer
import numpy as np

SUIV, PREC, DEBUT = 262, 263, 268


def charger_cas(fichier, tous, filtre):
    r = json.load(open(fichier, encoding="utf-8"))
    cas = []
    for cat, titre in (("base", "pose de référence"), ("balayages", "balayage"), ("reel", "marche")):
        if tous:
            cas += [dict(k, categorie=titre) for k in r[cat]]
        else:
            cas += [dict(s["pire"], categorie=titre, n=s["n"]) for s in r["resume"][cat]]
    if filtre:
        cas = [k for k in cas if k["type"] == filtre]
    return cas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapport", default="runs/collisions/rapport.json")
    ap.add_argument("--xml", default="proto_v5.xml")
    ap.add_argument("--tous", action="store_true")
    ap.add_argument("--type", choices=["collision", "frottement", "proche"])
    args = ap.parse_args()

    cas = charger_cas(args.rapport, args.tous, args.type)
    if not cas:
        raise SystemExit("Aucun cas à afficher.")
    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    m.opt.gravity[:] = 0
    noms = [m.actuator(i).name for i in range(m.nu)]
    qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    cao = [g for g in range(m.ngeom) if m.geom(g).name.startswith("cao_")]
    couleur0 = m.geom_rgba.copy()
    for g in range(m.ngeom):                       # géométries de contact simplifiées : cachées
        if m.geom_group[g] == 3:
            m.geom_rgba[g, 3] = 0.0
    etat = {"i": 0, "change": True}

    def touche(k):
        if k == SUIV:
            etat["i"] = (etat["i"] + 1) % len(cas)
        elif k == PREC:
            etat["i"] = (etat["i"] - 1) % len(cas)
        elif k == DEBUT:
            etat["i"] = 0
        etat["change"] = True

    print(f"{len(cas)} cas — flèches droite/gauche pour naviguer")
    with mujoco.viewer.launch_passive(m, d, key_callback=touche) as v:
        v.cam.distance = 0.45
        while v.is_running():
            if etat["change"]:
                etat["change"] = False
                k = cas[etat["i"]]
                d.qpos[:] = 0
                d.qpos[2] = 0.35
                d.qpos[3] = 1.0
                d.qpos[qadr] = k["q"]
                mujoco.mj_forward(m, d)
                for g in cao:
                    m.geom_rgba[g] = [0.75, 0.75, 0.75, 0.25]
                col = [1, 0.1, 0.1, 1] if k["type"] == "collision" else [1, 0.55, 0, 1]
                for nom in (k["a"], k["b"]):
                    m.geom_rgba[m.geom(nom).id] = col
                pts = np.array(k["points"])
                v.user_scn.ngeom = 0
                for p in pts[:200]:
                    if v.user_scn.ngeom >= v.user_scn.maxgeom:
                        break
                    mujoco.mjv_initGeom(v.user_scn.geoms[v.user_scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([0.0015, 0, 0]), np.asarray(p, float) + [0, 0, 0.35 - 0.5],
                                        np.eye(3).flatten(), np.array([0, 0, 0, 1], np.float32))
                    v.user_scn.ngeom += 1
                if len(pts):
                    v.cam.lookat[:] = pts.mean(0) + [0, 0, 0.35 - 0.5]
                angles = " ".join(f"{n.replace('hanche_', 'h_')}={np.degrees(a):.0f}"
                                  for n, a in zip(noms, k["q"]) if not n.startswith("cou"))
                texte = (f"[{etat['i'] + 1}/{len(cas)}] {k['type'].upper()} : {k['paire']}\n"
                         f"{k['categorie']} — {k['contexte']}" + (f"  ({k['n']} cas)" if "n" in k else "") + "\n"
                         + (f"distance {k['dist'] * 1000:.2f} mm\n" if k["type"] == "proche" else "") + angles)
                print("\n" + texte)
                if hasattr(v, "set_texts"):
                    try:
                        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                     texte, ""))
                    except Exception:
                        pass
            v.sync()
            time.sleep(0.03)
