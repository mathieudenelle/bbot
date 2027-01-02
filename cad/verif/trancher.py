"""Tranche les STL avec OrcaSlicer en ligne de commande (vraie durée, masse, supports, avertissements). Ne modifie aucun profil et n'imprime rien.
    python cad/verif/trancher.py [pièce ...]        sans nom : tout, éprouvettes comprises
Les profils de l'utilisateur (Voron 0.1, 0,20 mm) sont copiés dans un dossier temporaire ; aucun profil PETG personnel trouvé : « Generic PETG @System ».
Écrit resultats/tranchage.json."""
import glob, json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
VERIF = os.path.dirname(os.path.abspath(__file__)); CAD = os.path.dirname(VERIF)
ORCA = r"C:\Program Files\OrcaSlicer"; USER = os.path.join(os.environ.get("APPDATA", ""), "OrcaSlicer", "user", "default")
MACHINE, PROCESS, FIL = "Voron 0.1 0.4 nozzle - Copy", "0.20mm Standard @Voron - Copy", "PETG Bbot"
# pièce : (parois, remplissage %, support, bordure mm) ; les mêmes valeurs que cad/IMPRESSION.md et verif_resistance.REGLAGES
REGLAGES = {"chaise_cou": (6, 60, 0, 0), "cou": (5, 40, 0, 0), "cale_2x850": (3, 15, 0, 0), "cale_titan": (3, 15, 0, 0), "trappe_batterie": (4, 30, 0, 5), "support_cartes": (4, 30, 1, 3), "plateau_retouche": (4, 30, 0, 3)}
DEFAUT = (4, 30, 0, 0)


def lit(f):
    d = json.load(open(f, encoding="utf8")); d["instantiation"] = "true"; d.pop("print_host", None); return d


def tranche(nom, stl, racine, support=None):
    p, x, s, b = REGLAGES.get(nom, DEFAUT); s = s if support is None else support
    data = os.path.join(racine, f"{nom}_{s}"); u = os.path.join(data, "user", "default"); out = os.path.join(data, "out")
    for d in ("machine", "process", "filament"): os.makedirs(os.path.join(u, d), exist_ok=True)
    os.makedirs(os.path.join(data, "system")); os.makedirs(out)
    for n in ("Voron.opc", "OrcaFilamentLibrary.opc"): shutil.copy(os.path.join(ORCA, "resources", "profiles", n), os.path.join(data, "system"))
    m = dict(lit(os.path.join(USER, "machine", MACHINE + ".json")), type="machine")
    q = dict(lit(os.path.join(USER, "process", PROCESS + ".json")), type="process", wall_loops=str(p), sparse_infill_density=f"{x}%", enable_support=str(int(s)), top_shell_layers="5", bottom_shell_layers="5",
             brim_type="outer_only" if b else "no_brim", brim_width=str(b), sparse_infill_pattern="gyroid" if x > 20 else "supportcubic", support_threshold_angle="40", wall_generator="arachne", elefant_foot_compensation="0.15")
    f = dict(type="filament", instantiation="true", **{"from": "User"}, inherits="Generic PETG @System", name=FIL, filament_settings_id=[FIL], version="2.3.1.10")
    F = []
    for t, n, d in (("machine", MACHINE, m), ("process", PROCESS, q), ("filament", FIL, f)):
        F.append(os.path.join(u, t, n + ".json")); json.dump(d, open(F[-1], "w", encoding="utf8"))
    r = subprocess.run([os.path.join(ORCA, "orca-slicer.exe"), "--datadir", data, "--debug", "3", "--slice", "0", "--load-settings", ";".join(F[:2]), "--load-filaments", F[2], "--outputdir", out, stl], capture_output=True, text=True, encoding="utf8", errors="replace", timeout=300)
    g = glob.glob(out + "/*.gcode"); log = (r.stdout + r.stderr).strip()
    if r.returncode or not g: return dict(piece=nom, erreur=log[-600:] or f"code {r.returncode}")
    t = open(g[0], encoding="utf8", errors="replace").read(); c = lambda k: (re.search(rf"^; {k} = (.*)$", t, re.M) or [None, None])[1]
    y = {}; typ = ""; e = 0.0                                             # mm de filament par type de tracé (extrusion relative)
    for l in t.splitlines():
        if l.startswith(";TYPE:"): typ = l[6:]
        elif l.startswith("G1 ") and " E" in l and ("X" in l or "Y" in l):
            v = float(re.search(r" E(-?[\d.]+)", l)[1]); y[typ] = y.get(typ, 0) + max(v, 0)
    tot = sum(y.values()); masse = float(c("total filament used \\[g\\]") or 0)
    return dict(piece=nom, duree=c("estimated printing time \\(normal mode\\)"), masse_g=masse, couches=len(re.findall(r"^;LAYER_CHANGE", t, re.M)), support=bool(s), support_g=round(masse * sum(v for k, v in y.items() if "upport" in k) / tot, 2), pont_g=round(masse * sum(v for k, v in y.items() if "ridge" in k) / tot, 2),
                surplomb_paroi_g=round(masse * y.get("Overhang wall", 0) / tot, 2), reglages=dict(parois=p, remplissage=x, bordure=b), extrusion_relative="M83" in t, avertissements=log[-1200:], stl=os.path.relpath(stl, CAD))


def secondes(s):
    return sum(int(a) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[b] for a, b in re.findall(r"(\d+)([dhms])", s or ""))


if __name__ == "__main__":
    L = {os.path.basename(f)[:-4]: f for f in glob.glob(CAD + "/corps/stl/*.stl") + glob.glob(CAD + "/tete/stl/*.stl") + glob.glob(CAD + "/eprouvettes/stl/plateau*.stl")}
    if sys.argv[1:]: L = {n: L[n] for n in sys.argv[1:]}
    with tempfile.TemporaryDirectory() as racine, ThreadPoolExecutor(3) as ex:
        R = list(ex.map(lambda k: tranche(k[0], k[1], racine), L.items()))
        A = dict(zip(L, ex.map(lambda k: tranche(k[0], k[1], racine, 1) if not REGLAGES.get(k[0], DEFAUT)[2] else None, L.items())))      # ce qu'Orca ajouterait avec les supports automatiques
    for r in R:
        a = A[r["piece"]]; r["support_auto_g"] = a.get("support_g") if a else r.get("support_g")
        print(r["piece"].ljust(17), r.get("erreur") or f"{r['duree']:>12} {r['masse_g']:6.1f} g {r['couches']:4} couches  support {r['support_g']:4.1f} g (automatique {r['support_auto_g']} g)  pont {r['pont_g']} g  {r['avertissements'][-200:]}")
    print(f"total : {sum(secondes(r.get('duree')) for r in R) / 3600:.1f} h, {sum(r.get('masse_g', 0) for r in R):.0f} g")
    os.makedirs(os.path.join(VERIF, "resultats"), exist_ok=True); json.dump(R, open(os.path.join(VERIF, "resultats", "tranchage.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    sys.exit(any("erreur" in r for r in R))
