"""Contrôle complet de la CAO du Bbot, en une commande :
    python cad/verif.py                    régénère STEP et STL, puis lance tous les modules de cad/verif/
    python cad/verif.py --sans-regenerer   garde les fichiers actuels
(résistance : seuls les groupes dont une pièce ou le code a changé sont recalculés, jusqu'à 1 h 30 si tout a changé)
Il faut CadQuery, trimesh, scipy, shapely, pyvista. Code de sortie 0 : aucun échec et chaque autotest réussi."""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "verif"))
ENV = dict(os.environ, PYTHONIOENCODING="utf8", PYTHONDONTWRITEBYTECODE="1")


def lance(f, *a):
    r = subprocess.run([sys.executable, f, *a], cwd=os.path.dirname(f), env=ENV, capture_output=True, text=True, encoding="utf8", errors="replace")
    return f, r


def main():
    faux = False
    if "--sans-regenerer" not in sys.argv:
        with ThreadPoolExecutor(3) as x:
            for f, r in x.map(lambda n: lance(os.path.join(ICI, n)), ("corps/corps.py", "corps/cablage.py", "tete/tete.py")):
                print(("régénéré  " if r.returncode == 0 else "ÉCHEC     ") + os.path.relpath(f, ICI), "" if r.returncode == 0 else r.stderr[-600:])
                faux |= r.returncode != 0
    lance(os.path.join(ICI, "verif", "commun.py"))          # remplit le cache une seule fois
    mods = sorted(glob.glob(os.path.join(ICI, "verif", "verif_*.py")))
    with ThreadPoolExecutor(4) as x:
        for f, r in x.map(lambda f: lance(f, *(["--reprendre"] if "resistance" in f else [])), mods):
            print(f"\n===== {os.path.basename(f)} (code {r.returncode})\n{r.stdout[-6000:]}{r.stderr[-1500:] if r.returncode not in (0, 1) else ''}"); faux |= r.returncode != 0
    import commun
    import cotes
    ech, tot = {}, {}
    for m in mods:
        j = os.path.join(commun.RESULTATS, os.path.basename(m)[6:-3] + ".json")
        d = json.load(open(j, encoding="utf8")) if os.path.exists(j) else None
        if not d or d["sources"] != commun.empreinte():
            print("NON EXÉCUTÉ :", os.path.basename(m)); faux = True; continue
        for r in d["resultats"]:
            tot[r["verdict"]] = tot.get(r["verdict"], 0) + 1
    print("\nbilan général :", tot)
    for p, c in cotes.bloquees().items():
        print(f"NE PAS IMPRIMER  {p:16} cote supposée : {', '.join(c)}")
    sys.exit(1 if faux or cotes.bloquees() else 0)


if __name__ == "__main__":
    main()
