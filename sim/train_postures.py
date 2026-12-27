"""
train_postures.py — suite de la marche v17 quand PPO plafonne (gradient = bruit) : recherche directe de gestes + distillation.

  python train_postures.py --base runs/marche_v17/best_model.zip --out runs/postures --fin 2026-12-29T08:00     # heure de PARIS
  touch runs/postures/STOP                                                                                    # finir avant

Un TOUR :
  1. CMA-ES sur une correction de l'action valable sur TOUS les terrains (postures.py ; --faibles N : aussi terrain par terrain) ;
  2. chaque correction est jugée sur des terrains et robots neufs, avec / sans ; gardée si le gain dépasse 2 erreurs types
     (un gain de 1 à 4 erreurs types est d'abord rejugé sur 4 fois plus de terrains) ;
  3. l'acteur apprend les corrections gardées (distillation), sans savoir sur quel terrain il est ;
  4. ancien et nouveau réseau passent le même test ; le nouveau remplace l'ancien seulement s'il fait mieux.
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from zoneinfo import ZoneInfo

import postures as P                                         # en premier : fixe le modèle à sol en relief
import numpy as np

import train_marche_v17 as T

PARIS = ZoneInfo("Europe/Paris")
FAIBLES = ("pente_d", "marches_m", "marches_d")


def melange(diff):
    """Tous les terrains à leur difficulté utile, les plus faibles deux fois, et du plat."""
    return [(t, diff[t]) for t in (*T.TYPES, *FAIBLES)] + [("plat", 0.0)] * 2


def avance(s):
    return np.mean([min(1.0, s[(t, d)][1]) for t in T.TYPES for d in (0.5, 1.0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/marche_v17/best_model.zip")
    ap.add_argument("--out", default="runs/postures")
    ap.add_argument("--fin", default="2026-12-29T08:00", help="heure de Paris")
    ap.add_argument("--minutes", type=float, default=28.0, help="durée de chaque recherche")
    ap.add_argument("--faibles", type=int, default=0, help="terrains travaillés séparément à chaque tour")
    ap.add_argument("--juges", type=int, default=80, help="traversées pour juger une correction")
    ap.add_argument("--exemples", type=int, default=80_000, help="exemples par passe de distillation (3 passes)")
    ap.add_argument("--essais", type=int, default=24)
    ap.add_argument("--tours", type=int, default=10_000)
    a = ap.parse_args()
    fin = datetime.datetime.fromisoformat(a.fin).replace(tzinfo=PARIS).timestamp()
    os.makedirs(a.out, exist_ok=True)
    f_etat, arret = os.path.join(a.out, "etat.json"), os.path.join(a.out, "STOP")
    finir = lambda: time.time() >= fin or os.path.exists(arret)

    def ecrire(txt):
        ligne = f"{datetime.datetime.now(PARIS):%d/%m %H:%M} {txt}"
        print(ligne, flush=True)
        with open(os.path.join(a.out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")

    def garder(z, e):
        shutil.copy(z, os.path.join(a.out, "best_model.zip"))
        shutil.copy(T.vecnorm(z), os.path.join(a.out, "best_vecnormalize.pkl"))
        e["modele"] = z

    def sauver(e):
        with open(f_etat + ".tmp", "w", encoding="utf-8") as f:
            json.dump(e, f)
        os.replace(f_etat + ".tmp", f_etat)

    if os.path.exists(f_etat):
        with open(f_etat, encoding="utf-8") as f:
            e = json.load(f)
        ecrire(f"reprise au tour {e['tour'] + 1}, modèle {e['modele']}")
    else:
        z = os.path.join(a.out, "tour_000.zip")
        shutil.copy(a.base, z)
        shutil.copy(T.vecnorm(a.base), T.vecnorm(z))
        e = dict(tour=0, diff={t: 0.6 for t in T.TYPES}, score={t: 0.0 for t in T.TYPES}, vus={t: 0 for t in T.TYPES})
        garder(z, e)
        sauver(e)
        ecrire(f"départ : {a.base}")

    with Pool(os.cpu_count()) as p:
        while not finir() and e["tour"] < a.tours:
            k, z, g = e["tour"] + 1, e["modele"], 10_000_000 + 100_000 * e["tour"]
            # difficulté utile = celle où il tombe à peu près une fois sur deux
            for t in T.TYPES:
                part, ok = P.bilan(p, z, None, t, e["diff"][t], g + 50_000, 24)
                e["score"][t] = e["diff"][t] * (0.5 + 0.25 * min(part, 1.0) + 0.25 * ok / 100)
                if ok > 70 and part > 0.7:
                    e["diff"][t] = min(1.0, e["diff"][t] + 0.1)
                elif ok < 25:
                    e["diff"][t] = max(0.2, e["diff"][t] - 0.1)
            # les plus faibles d'abord, sans rester bloqué sur un terrain qui ne progresse plus
            choix = sorted(T.TYPES, key=lambda t: e["score"][t] + 0.05 * e["vus"][t])[:a.faibles]
            for t in T.TYPES:
                e["vus"][t] = e["vus"][t] + 1 if t in choix else max(0, e["vus"][t] - 1)
            ecrire(f"tour {k} : " + " ".join(f"{t} {e['diff'][t]:.1f}" for t in T.TYPES))
            thetas = {}
            for i, t in enumerate([*choix, "tout"]):
                cas, d = (melange(e["diff"]), 0.0) if t == "tout" else ([(t, e["diff"][t])], e["diff"][t])
                par = 1 if t == "tout" else 8
                x, gen = P.chercher(p, z, cas, 60 * a.minutes, par=par, x0=np.array(e["x0"]) if t == "tout" and e.get("x0") else None, graine=1000 * k + i, quand=lambda *_: finir())
                if finir():
                    break
                n = max(a.juges, 15 * len(cas)) if t == "tout" else a.juges
                gain, se, av, ap_ = P.comparer(p, z, x.reshape(3, -1), cas, g + 10_000 * i, n)
                if se < gain < 4 * se:                       # prometteur mais incertain : rejugé seul sur 4 fois plus de terrains neufs
                    ecrire(f"   (1er avis {gain:+.3f} ± {se:.3f}, on rejuge)")
                    gain, se, av, ap_ = P.comparer(p, z, x.reshape(3, -1), cas, g + 10_000 * i + 5_000, 4 * n)
                pris = gain > 2 * se and ap_[0] > 0.85 * av[0]           # plus sûr, mais pas en s'arrêtant
                ecrire(f"   {t:9s} {d:.1f} ({gen} gén.) : avance {av[0]:.2f} -> {ap_[0]:.2f}, sans chute {av[1]:.0f} -> {ap_[1]:.0f} % "
                       f"| gain {gain:+.3f} ± {se:.3f} {'gardé' if pris else 'rejeté'}")
                if t == "tout":
                    e["x0"] = x.tolist() if gain > 0 else None       # sans gain : on repart de zéro au lieu de dériver
                if pris:
                    thetas[t] = (x.reshape(3, -1), d)
            if finir():
                break
            if thetas:
                z2 = os.path.join(a.out, f"tour_{k:03d}.zip")
                niv = [e["diff"] | {"plat": 1.0}, 1.0, 0.9]
                ecart = P.distiller(p, z, thetas, niv, z2, n=a.exemples, graine=100_000 * k)
                s = T.tester([z, z2], a.essais, g0=20_000_000 + 1000 * k, pool=p)
                n1, n2 = s[z]["note"], s[z2]["note"]
                # garde-fous par rapport au meilleur passé, pour ne pas perdre un peu de vitesse à chaque tour
                pl, av = [s[q][("plat7", True)][0] for q in (z, z2)], [avance(s[q]) for q in (z, z2)]
                e["plat_ref"], e["av_ref"] = max(e.get("plat_ref", 0.0), float(pl[0])), max(e.get("av_ref", 0.0), float(av[0]))
                mieux = n2 > n1 and pl[1] > e["plat_ref"] - 0.04 and av[1] > e["av_ref"] - 0.05
                ecrire(f"   note {n1:.1f} -> {n2:.1f} {'ADOPTÉ' if mieux else 'refusé'} | avance {av[0]:.2f} -> {av[1]:.2f} | plat {pl[0]:.2f} -> {pl[1]:.2f} | écart d'imitation {ecart:.3f}")
                ecrire("   " + T.phrase(s[z2]))
                if mieux:
                    garder(z2, e)
                    e["x0"] = None                           # correction absorbée par le réseau
                else:
                    os.remove(z2)
                    os.remove(T.vecnorm(z2))
            e["tour"] = k
            sauver(e)
    ecrire(f"fin : {e['tour']} tours, meilleur modèle = {e['modele']}")


if __name__ == "__main__":
    main()
