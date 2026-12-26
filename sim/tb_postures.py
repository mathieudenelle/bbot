"""
tb_postures.py — courbes TensorBoard de train_postures.py, tirées de tests.txt (n'interrompt pas le run).
  python tb_postures.py                       # suit runs/postures, écrit runs/postures/tb (abscisse = numéro du tour)
  python tb_postures.py --une_fois            # convertit puis s'arrête
"""
import argparse
import datetime
import os
import re
import shutil
import time
from zoneinfo import ZoneInfo

from torch.utils.tensorboard import SummaryWriter

N = r"([-+]?\d+(?:\.\d+)?)"


def lire(ligne, tour):
    """(tour, {courbe: valeur}) d'une ligne de tests.txt."""
    txt, v = ligne[12:], {}
    if m := re.match(r"tour (\d+) : (.*)", txt):
        tour = int(m[1])
        a = m[2].split()
        v = {f"difficulte/{t}": float(d) for t, d in zip(a[::2], a[1::2])}
    elif m := re.match(rf"\s+(\w+)\s+{N} \((\d+) gén\.\) : avance {N} -> {N}, sans chute {N} -> {N} % \| gain {N} ± {N} (\w+)", txt):
        t = m[1]
        v = {f"recherche_gain/{t}": float(m[8]), f"recherche_sans_chute/{t}": float(m[7]), f"recherche_avance/{t}": float(m[5]),
             f"recherche_generations/{t}": float(m[3])}
    elif m := re.match(rf"\s+note {N} -> {N} (ADOPTÉ|refusé) \| avance {N} -> {N} \| plat {N} -> {N}", txt):
        ok = m[3] == "ADOPTÉ"
        v = {"modele/note": float(m[2] if ok else m[1]), "modele/avance_terrains": float(m[5] if ok else m[4]),
             "modele/plat_randomise": float(m[7] if ok else m[6]), "modele/adopte": float(ok), "candidat/note": float(m[2])}
    elif re.match(r"\s+note .*rugueux", txt):
        for m in re.finditer(rf"(\w+) {N}%/{N}% {N}%/{N}%", txt):
            for k, d in ((2, "moyen"), (4, "max")):
                v[f"candidat_sans_chute_{d}/{m[1]}"], v[f"candidat_avance_{d}/{m[1]}"] = float(m[k]), float(m[k + 1])
    return tour, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/postures")
    ap.add_argument("--une_fois", action="store_true")
    a = ap.parse_args()
    src, dst = os.path.join(a.run, "tests.txt"), os.path.join(a.run, "tb")
    shutil.rmtree(dst, ignore_errors=True)                   # tout est relu depuis le début : pas de points en double
    w, lu, tour = SummaryWriter(dst, flush_secs=10), 0, 0
    while True:
        if os.path.exists(src):
            with open(src, encoding="utf-8") as f:
                lignes = [x for x in f.read().splitlines(keepends=True) if x.endswith("\n")]
            for x in lignes[lu:]:
                tour, v = lire(x, tour)
                h = datetime.datetime.strptime(f"{datetime.date.today().year} {x[:11]}", "%Y %d/%m %H:%M")
                h = h.replace(tzinfo=ZoneInfo("Europe/Paris")).timestamp()
                for k, y in v.items():
                    w.add_scalar(k, y, tour, walltime=h)
            lu = len(lignes)
            w.flush()
        if a.une_fois:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
