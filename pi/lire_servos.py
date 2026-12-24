"""
lire_servos.py — qui est sur le bus, avec quels réglages, et où ? AUCUN MOUVEMENT (lecture seule).

  python3 lire_servos.py scan            # IDs présents, tension, température, réglages comparés à ceux du banc
  python3 lire_servos.py direct          # angles en direct : bouger chaque articulation à la main (Ctrl+C pour finir)
  python3 lire_servos.py vitesse         # durée d'une lecture des servos présents (budget 20 ms par pas)
"""
import argparse
import time

from bus_lecture import RAD_PAR_PAS, BusLecture
from politique import Politique

# réglages validés au banc le 17/12 : registre -> (octets, valeur)
ATTENDU = {"P": (21, 1, 64), "D": (22, 1, 64), "accel 41": (41, 1, 0), "accel max 85": (85, 1, 254),
           "mult. accel 86": (86, 1, 0), "retour 7": (7, 1, 0)}

ap = argparse.ArgumentParser()
ap.add_argument("commande", choices=("scan", "direct", "vitesse"))
ap.add_argument("--port", default=None)
args = ap.parse_args()

noms = dict(enumerate(Politique().noms, 1))
bus = BusLecture(args.port)
presents = [i for i in range(1, 21) if bus.ping(i) or bus.ping(i)]
print(f"{bus.nom} : {len(presents)} servo(s) -> {presents}")
if not presents:
    raise SystemExit("rien ne répond : alimentation 12 V allumée ? câble de données ? débit 1 Mbit/s ?")

if args.commande == "scan":
    manquants = [f"{i} {noms[i]}" for i in noms if i not in presents]
    for i in presents:
        e = bus.lire_tous([i]).get(i)
        ecarts = []
        for nom, (adr, n, val) in ATTENDU.items():
            v = bus.lire(i, adr, n)
            if v != val:
                ecarts.append(f"{nom} = {v} (attendu {val})")
        couple = bus.lire(i, 40)
        etat = f"{e['pos']:5d} pas  {e['tension']:4.1f} V  {e['temp']:3d} °C  erreur {e['erreur']}" if e else "lecture ratée"
        print(f"{i:3d} {noms.get(i, 'rechange / inconnu'):18s} {etat}  couple {'ACTIF' if couple else 'coupé'}  "
              + ("réglages OK" if not ecarts else "À RÉGLER : " + ", ".join(ecarts)))
    print("absents :", ", ".join(manquants) if manquants else "aucun, les 12 sont là")
elif args.commande == "direct":
    print("angle par rapport à 2048 pas, SANS signe ni zéro du robot (calibration à l'étape suivante)")
    try:
        while True:
            r = bus.lire_tous(presents)
            print("  ".join(f"{i}:{(r[i]['pos'] - 2048) * RAD_PAR_PAS * 57.29578:+6.1f}°" if i in r else f"{i}:  ----"
                            for i in presents), end="   \r", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
else:
    t, rates = [], 0
    for _ in range(500):
        t0 = time.perf_counter()
        rates += len(bus.lire_tous(presents)) != len(presents)
        t.append(1000 * (time.perf_counter() - t0))
    t.sort()
    print(f"500 lectures de {len(presents)} servo(s) : médiane {t[250]:.2f} ms, 99 % {t[495]:.2f} ms, pire {t[-1]:.2f} ms, "
          f"incomplètes {rates}")
