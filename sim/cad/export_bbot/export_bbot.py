"""
export_bbot.py — script Fusion 360 : exporte Bbot_mouvement pour la simulation.

À lancer dans Fusion, document Bbot_mouvement ouvert, robot en POSITION ZÉRO (jambes tendues, verticales) :
  UTILITAIRES > Compléments > Scripts et compléments > « + » à côté de « Mes scripts » > choisir ce dossier
  puis sélectionner export_bbot > Exécuter.

Écrit dans  sim\\cad\\export\\  :
  meshes\\<composant>.stl   un STL par composant de premier niveau (avec ses sous-composants)
  bbot.json                 composants (masse, centre de masse, transformation), groupes rigides, liaisons
                            (origine, axe, limites, angle actuel), tout en unités SI (m, kg, rad)
Rien n'est modifié dans le document.
"""
import json
import os
import traceback

import adsk.core
import adsk.fusion

DOSSIER = os.path.join(os.path.expanduser("~"), "Documents", "AI", "biped-robot", "sim", "cad", "export")
CM = 0.01   # unités internes Fusion : cm


def nom_fichier(nom):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in nom)


def point(p):
    return [p.x * CM, p.y * CM, p.z * CM] if p is not None else None


def vecteur(v):
    return [v.x, v.y, v.z] if v is not None else None


def essai(f, defaut=None):
    try:
        return f()
    except Exception:
        return defaut


def geometrie(g):
    """JointGeometry ou JointOrigin -> origine et axes (repère du monde)."""
    if g is None:
        return None
    if hasattr(g, "geometry") and not hasattr(g, "primaryAxisVector"):     # JointOrigin
        g = essai(lambda: g.geometry)
        if g is None:
            return None
    return {
        "origine": essai(lambda: point(g.origin)),
        "axe_x": essai(lambda: vecteur(g.primaryAxisVector)),
        "axe_y": essai(lambda: vecteur(g.secondaryAxisVector)),
        "axe_z": essai(lambda: vecteur(g.thirdAxisVector)),
    }


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        root = design.rootComponent
        os.makedirs(os.path.join(DOSSIER, "meshes"), exist_ok=True)
        em = design.exportManager
        data = {"document": app.activeDocument.name, "unites": "m, kg, rad (repère du monde)",
                "composants": [], "groupes_rigides": [], "liaisons": [], "erreurs": []}

        # ---------------- composants de premier niveau (avec leurs sous-composants)
        for occ in root.occurrences:
            c = {"nom": occ.name, "chemin": occ.fullPathName, "composant": occ.component.name,
                 "fixe": essai(lambda: occ.isGrounded), "visible": essai(lambda: occ.isLightBulbOn)}
            pp = essai(lambda: occ.getPhysicalProperties(adsk.fusion.CalculationAccuracy.HighCalculationAccuracy))
            if pp is not None:
                c["masse"] = pp.mass
                c["centre_masse"] = point(pp.centerOfMass)
                c["volume_m3"] = pp.volume * 1e-6
            m = essai(lambda: occ.transform2.asArray())
            if m is not None:
                c["transformation"] = [list(m[i * 4:i * 4 + 4]) for i in range(4)]
                for i in range(3):
                    c["transformation"][i][3] *= CM
            # STL : uniquement s'il y a de la géométrie solide
            nb = occ.component.bRepBodies.count + sum(o.component.bRepBodies.count
                                                     for o in occ.component.allOccurrences)
            c["corps"] = nb
            if nb > 0:
                fichier = os.path.join(DOSSIER, "meshes", nom_fichier(occ.name) + ".stl")
                try:
                    opt = em.createSTLExportOptions(occ, fichier)
                    opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
                    opt.sendToPrintUtility = False
                    em.execute(opt)
                    c["stl"] = "meshes/" + nom_fichier(occ.name) + ".stl"
                except Exception as e:
                    data["erreurs"].append(f"STL {occ.name}: {e}")
            data["composants"].append(c)

        # ---------------- groupes rigides
        for rg in essai(lambda: root.allRigidGroups, []) or []:
            data["groupes_rigides"].append({"nom": rg.name,
                                            "composants": [o.name for o in rg.occurrences]})

        # ---------------- liaisons (normales et « réelles »)
        listes = [("liaison", essai(lambda: root.allJoints, [])),
                  ("liaison_reelle", essai(lambda: root.allAsBuiltJoints, []))]
        for genre, liste in listes:
            for j in liste or []:
                d = {"nom": j.name, "genre": genre,
                     "occ1": essai(lambda: j.occurrenceOne.name),
                     "occ2": essai(lambda: j.occurrenceTwo.name),
                     "supprimee": essai(lambda: j.isSuppressed)}
                jm = essai(lambda: j.jointMotion)
                d["type"] = essai(lambda: jm.jointType)
                if genre == "liaison":
                    d["geo1"] = essai(lambda: geometrie(j.geometryOrOriginOne))
                    d["geo2"] = essai(lambda: geometrie(j.geometryOrOriginTwo))
                else:
                    d["geo1"] = essai(lambda: geometrie(j.geometry))
                if jm is not None and d["type"] == adsk.fusion.JointTypes.RevoluteJointType:
                    d["revolution"] = True
                    d["axe_direction"] = essai(lambda: jm.rotationAxis)
                    d["axe_vecteur"] = essai(lambda: vecteur(jm.rotationAxisVector))
                    d["angle"] = essai(lambda: jm.rotationValue)
                    lim = essai(lambda: jm.rotationLimits)
                    if lim is not None:
                        d["min"] = lim.minimumValue if essai(lambda: lim.isMinimumValueEnabled) else None
                        d["max"] = lim.maximumValue if essai(lambda: lim.isMaximumValueEnabled) else None
                data["liaisons"].append(d)

        with open(os.path.join(DOSSIER, "bbot.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        ui.messageBox(f"Export terminé : {len(data['composants'])} composants, "
                      f"{len(data['liaisons'])} liaisons, {len(data['groupes_rigides'])} groupes rigides.\n"
                      f"Erreurs : {len(data['erreurs'])}\n\n{DOSSIER}")
    except Exception:
        ui.messageBox("Échec :\n" + traceback.format_exc())
