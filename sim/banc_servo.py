"""
banc_servo.py — banc de test des servos Feetech STS3215 (12 V) : mise en route + mesures pour la simulation.

Matériel : FE-URT-2 en USB, servo(s) sur le bus, alimentation 12 V (labo limitée à ~2 A, ou LiPo 3S + fusible).
Logiciel : pip install feetech-servo-sdk pyserial
Toutes les mesures sont enregistrées en CSV dans banc/ (nom = test_idN_date.csv) pour l'identification.

Commandes (depuis sim/) — ajouter --simu pour essayer SANS matériel (servo simulé) :
  python banc_servo.py ports                         # liste des ports série (trouver COMx)
  python banc_servo.py scan --port COM5              # servos présents : ID, modèle, tension, température
  python banc_servo.py config --port COM7                       # TOUS les servos, un par un : ID + 85=254, 86=0,
                                                               #   P=64, D=64, retour 0 (--liste 3-7 pour une partie)
  python banc_servo.py id --port COM5 --de 1 --vers 3          # changer un ID (UN SEUL servo branché !)
  python banc_servo.py infos --port COM5 --id 3                # réglages (P, D, I, limites...) + état
  python banc_servo.py centre --port COM5 --id 3               # aller doucement à 2048 (monter le palonnier)
  python banc_servo.py latence --port COM5 --ids 3             # temps d'un aller-retour sur le bus
  python banc_servo.py bruit --port COM5 --id 3                # bruit de position / vitesse, servo immobile
  python banc_servo.py echelon --port COM5 --id 3 --amp 0.3 --charge "bras100 vide"
  python banc_servo.py vitesse --port COM5 --id 3              # vitesse max (grand échelon)
  python banc_servo.py jeu --port COM5 --id 3                  # jeu mécanique : pousser le bras à la main
  python banc_servo.py couple --port COM5 --id 3 --bras 0.10   # (alim de labo) charge croissante au bout du bras
  python banc_servo.py chauffe --port COM5 --id 3 --duree 300  # (alim de labo) échauffement sous charge
  python banc_servo.py lire --port COM5 --id 3 --adr 85 --octets 2          # lire un registre quelconque
  python banc_servo.py ecrire --port COM5 --id 3 --adr 85 --octets 2 --val 254   # écrire (EEPROM déverrouillée)
  python banc_servo.py accel --port COM5 --id 3                # accélération max (comme LeRobot : 41 et 85 à 254)
  Options d'échelon : --accel N (registre 41 ; défaut 0) ; --vcons N (registre 46, vitesse de consigne en pas/s)

IDs proposés = ordre des actionneurs de la sim + 1 :
  1 cou_tangage, 2 cou_lacet, 3-7 gauche (hanche lacet, roulis, tangage, genou, cheville), 8-12 droite, 13 rechange.
Sécurité : arrêt automatique au-delà de TEMP_STOP °C ; couple coupé en fin de test (sauf --garder) ;
ne jamais laisser un servo bloqué plus de quelques secondes.

Registres (STS3215, table mémoire Feetech ; à vérifier sur la doc de ta version) : voir REG.
"""
import argparse
import collections
import csv
import json
import math
import os
import time

import numpy as np

REG = dict(MODELE=3, ID=5, BAUD=6, RETOUR=7, ANGLE_MIN=9, ANGLE_MAX=11, TEMP_MAX=13, V_MAX=14, V_MIN=15,
           COUPLE_MAX=16, P=21, D=22, I=23, COUPLE_ACTIF=40, ACCEL=41, CONSIGNE=42, TEMPS=44, VITESSE_CONS=46,
           LIMITE_COUPLE=48, VERROU=55, POSITION=56, VITESSE=58, CHARGE=60, TENSION=62, TEMP=63, MOUVEMENT=66,
           COURANT=69)
UN_OCTET = {"ID", "BAUD", "RETOUR", "TEMP_MAX", "V_MAX", "V_MIN", "P", "D", "I", "COUPLE_ACTIF", "ACCEL", "VERROU",
            "TENSION", "TEMP", "MOUVEMENT"}
PAS = 2 * math.pi / 4096          # rad par pas de position
CENTRE = 2048
TEMP_STOP = 65
MA_PAR_PAS = 6.5                  # courant : ~6,5 mA par unité (à confirmer)
DOSSIER = "banc"


def signe(v, bit):
    """Format signe + valeur de Feetech (le bit `bit` = signe)."""
    return -(v & ~(1 << bit)) if v & (1 << bit) else v


# ====================================================================== bus réel
class Bus:
    def __init__(self, port, baud=1_000_000):
        import scservo_sdk as S
        self.S = S
        self.port = S.PortHandler(port)
        self.ph = S.PacketHandler(0)                 # 0 = STS / SMS (little-endian)
        self.baud = baud
        if not self.port.openPort() or not self.port.setBaudRate(baud):
            raise SystemExit(f"impossible d'ouvrir {port} à {baud} bauds")

    def reouvrir(self, delai=15.0):
        """Rouvre le port série (il disparaît si la carte est coupée/rebranchée)."""
        try:
            self.port.closePort()
        except Exception:
            pass
        fin = time.time() + delai
        while time.time() < fin:
            try:
                self.port.is_open = False
                if self.port.openPort() and self.port.setBaudRate(self.baud):
                    time.sleep(0.2)
                    self.port.ser.reset_input_buffer()
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise SystemExit("port série introuvable : rebranche l'USB puis relance avec --liste <ID restants>")

    def _ok(self, res, err, quoi):
        if res != self.S.COMM_SUCCESS:
            raise IOError(f"{quoi} : {self.ph.getTxRxResult(res)}")
        return True

    def ping(self, i):
        modele, res, err = self.ph.ping(self.port, i)
        return modele if res == self.S.COMM_SUCCESS else None

    def lire1(self, i, a):
        v, res, err = self.ph.read1ByteTxRx(self.port, i, a)
        self._ok(res, err, f"lecture id {i} @{a}")
        return v

    def lire2(self, i, a):
        v, res, err = self.ph.read2ByteTxRx(self.port, i, a)
        self._ok(res, err, f"lecture id {i} @{a}")
        return v

    def ecrire1(self, i, a, v):
        res, err = self.ph.write1ByteTxRx(self.port, i, a, int(v))
        self._ok(res, err, f"écriture id {i} @{a}")

    def ecrire2(self, i, a, v):
        res, err = self.ph.write2ByteTxRx(self.port, i, a, int(v))
        self._ok(res, err, f"écriture id {i} @{a}")

    def etat(self, i):
        """Position, vitesse, charge, tension, température, mouvement, courant : UNE seule transaction (56..70)."""
        d, res, err = self.ph.readTxRx(self.port, i, REG["POSITION"], 15)
        self._ok(res, err, f"état id {i}")
        w = lambda k: d[k] | (d[k + 1] << 8)
        return dict(pos=w(0), vit=signe(w(2), 15), charge=signe(w(4), 10), tension=d[6] / 10.0, temp=d[7],
                    mouvement=d[10], courant=signe(w(13), 15))

    def sync_positions(self, ids):
        g = self.S.GroupSyncRead(self.port, self.ph, REG["POSITION"], 4)
        for i in ids:
            g.addParam(i)
        res = g.txRxPacket()
        self._ok(res, 0, "lecture groupée")
        return [(g.getData(i, REG["POSITION"], 2), signe(g.getData(i, REG["VITESSE"], 2), 15)) for i in ids]

    def sync_consignes(self, ids, positions):
        g = self.S.GroupSyncWrite(self.port, self.ph, REG["CONSIGNE"], 2)
        for i, p in zip(ids, positions):
            g.addParam(i, [int(p) & 0xFF, (int(p) >> 8) & 0xFF])
        res = g.txPacket()
        self._ok(res, 0, "écriture groupée")


# ====================================================================== bus simulé (--simu)
class BusSimu:
    """Servo imaginaire (PD + saturation + latence de bus ~0,6 ms) pour essayer le script sans matériel."""
    def __init__(self, *a, **k):
        self.s = {1: self._servo()}
        self.t = time.perf_counter()

    @staticmethod
    def _servo():
        return dict(q=0.0, w=0.0, cible=0.0, couple=False, regs={"P": 32, "D": 32, "I": 0, "LIMITE_COUPLE": 1000,
                                                                 "ACCEL": 0, "VITESSE_CONS": 0, "VERROU": 1})

    def _avance(self):
        t = time.perf_counter()
        dt, self.t = t - self.t, t
        for s in self.s.values():
            for _ in range(max(1, int(dt / 0.0005))):
                h = min(dt, 0.0005)
                tau = 0.0
                if s["couple"]:
                    tau = 8.0 * (s["cible"] - s["q"]) - 0.25 * s["w"]
                    tau = float(np.clip(tau, -2.9, 2.9) * s["regs"]["LIMITE_COUPLE"] / 1000)
                tau -= 0.6 * s["w"] + 0.02 * 9.81 * 0.1 * math.cos(s["q"])
                s["w"] += h * tau / 0.004
                s["q"] += h * s["w"]
        time.sleep(0.0006)

    def ping(self, i):
        self._avance()
        return 777 if i in self.s else None

    def lire1(self, i, a):
        return self.lire2(i, a)

    def lire2(self, i, a):
        self._avance()
        s = self.s[i]
        nom = next((k for k, v in REG.items() if v == a), a)
        if nom == "POSITION":
            return int(round(CENTRE + s["q"] / PAS)) % 4096
        if nom == "TENSION":
            return 120
        if nom == "TEMP":
            return 30
        if nom == "MODELE":
            return 777
        if nom == "COUPLE_ACTIF":
            return int(s["couple"])
        if nom == "ID":
            return i
        return s["regs"].get(nom, 0)

    def ecrire1(self, i, a, v):
        self.ecrire2(i, a, v)

    def ecrire2(self, i, a, v):
        self._avance()
        s = self.s[i]
        nom = next((k for k, v_ in REG.items() if v_ == a), a)
        if nom == "CONSIGNE":
            s["cible"] = (v - CENTRE) * PAS
        elif nom == "COUPLE_ACTIF":
            s["couple"] = bool(v)
        elif nom == "ID":
            self.s[int(v)] = self.s.pop(i)
        else:
            s["regs"][nom] = v

    def etat(self, i):
        self._avance()
        s = self.s[i]
        return dict(pos=int(round(CENTRE + s["q"] / PAS)), vit=int(round(s["w"] / PAS)), charge=0, tension=12.0,
                    temp=30, mouvement=int(abs(s["w"]) > 0.05), courant=int(abs(s["w"]) * 20))

    def sync_positions(self, ids):
        return [(self.etat(i)["pos"], self.etat(i)["vit"]) for i in ids]

    def sync_consignes(self, ids, positions):
        for i, p in zip(ids, positions):
            self.ecrire2(i, REG["CONSIGNE"], p)


# ====================================================================== outils
def fichier(test, i, extra=""):
    os.makedirs(DOSSIER, exist_ok=True)
    return os.path.join(DOSSIER, f"{test}_id{i}{extra}_{time.strftime('%Y%m%d_%H%M%S')}.csv")


def ecrire_csv(chemin, lignes, entete):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(entete)
        w.writerows(lignes)
    print(f"-> {chemin} ({len(lignes)} lignes)")


ACCEL_TEST = 0                    # remplacé par --accel
VCONS_TEST = 0                    # remplacé par --vcons (registre 46, pas/s ; 0 = valeur par défaut du servo)


def preparer(bus, i, limite):
    """Accélération (--accel) et vitesse de consigne (0 = max), limite de couple, couple activé."""
    bus.ecrire1(i, REG["ACCEL"], ACCEL_TEST)
    bus.ecrire2(i, REG["VITESSE_CONS"], VCONS_TEST)
    bus.ecrire2(i, REG["LIMITE_COUPLE"], limite)
    bus.ecrire1(i, REG["COUPLE_ACTIF"], 1)


def aller(bus, i, cible, duree=1.0):
    """Va à `cible` (pas) en douceur : rampe de consignes sur `duree` s."""
    p0 = bus.etat(i)["pos"]
    n = max(2, int(duree / 0.02))
    for k in range(1, n + 1):
        bus.ecrire2(i, REG["CONSIGNE"], round(p0 + (cible - p0) * k / n))
        time.sleep(0.02)


_TEMPS = collections.deque(maxlen=31)


def surveiller(e):
    """Arrêt sur la MÉDIANE des dernières lectures : le capteur sort des pics isolés (43, 60, 150 °C...)."""
    _TEMPS.append(e["temp"])
    t_med = int(np.median(_TEMPS))
    if len(_TEMPS) >= 5 and t_med >= TEMP_STOP:
        raise SystemExit(f"ARRÊT : {t_med} °C (médiane)")


def enregistrer(bus, i, duree, t0, cmd, lignes):
    """Lit l'état aussi vite que possible pendant `duree` s ; ajoute (t, consigne, état) à lignes."""
    fin = time.perf_counter() + duree
    while time.perf_counter() < fin:
        e = bus.etat(i)
        lignes.append([round(time.perf_counter() - t0, 5), cmd, e["pos"], e["vit"], e["courant"], e["charge"],
                       e["tension"], e["temp"]])
    surveiller(e)


ENTETE = ["t_s", "consigne", "pos", "vit_brute", "courant_brut", "charge_brute", "tension_V", "temp_C"]


# ====================================================================== commandes
def cmd_lire(a, bus):
    v = bus.lire1(a.id, a.adr) if a.octets == 1 else bus.lire2(a.id, a.adr)
    print(f"id {a.id} registre {a.adr} ({a.octets} octet(s)) = {v}")


def cmd_ecrire(a, bus):
    avant = bus.lire1(a.id, a.adr) if a.octets == 1 else bus.lire2(a.id, a.adr)
    bus.ecrire1(a.id, REG["VERROU"], 0)                 # déverrouille l'EEPROM (sans effet sur la RAM)
    try:
        (bus.ecrire1 if a.octets == 1 else bus.ecrire2)(a.id, a.adr, a.val)
    except IOError as e:                                # l'écriture en EEPROM peut retarder la réponse
        print(f"  (réponse manquante : {e} ; on vérifie en relisant)")
    time.sleep(0.15)                                    # la réponse tardive arrive ici...
    bus.port.ser.reset_input_buffer()                   # ...on la jette, sinon elle est lue comme une donnée
    for essai in range(5):                              # reverrouiller, même après une réponse manquante
        try:
            bus.ecrire1(a.id, REG["VERROU"], 1)
            break
        except IOError:
            time.sleep(0.05)
    time.sleep(0.05)
    bus.port.ser.reset_input_buffer()
    apres = bus.lire1(a.id, a.adr) if a.octets == 1 else bus.lire2(a.id, a.adr)
    print(f"id {a.id} registre {a.adr} : {avant} -> {apres}")


def cmd_accel(a, bus):
    """Réglage LeRobot pour STS3215 : Maximum_Acceleration (85, caché) et Acceleration (41) à 254."""
    for adr, n in ((85, 2), (41, 1)):
        a.adr, a.octets, a.val = adr, n, 254
        cmd_ecrire(a, bus)


def cmd_ports(a, bus):
    from serial.tools import list_ports
    for p in list_ports.comports():
        print(f"{p.device:8s} {p.description}")


def cmd_scan(a, bus):
    print("ID  modèle  tension  temp  position")
    for i in range(0, a.max + 1):
        m = bus.ping(i)
        if m is not None:
            e = bus.etat(i)
            print(f"{i:2d}  {m:6d}  {e['tension']:5.1f} V  {e['temp']:3d} °C  {e['pos']:5d}")


def cmd_id(a, bus):
    presents = [i for i in range(0, 21) if bus.ping(i) is not None]
    if presents != [a.de]:
        raise SystemExit(f"servos présents : {presents} — il faut UN SEUL servo, d'ID {a.de}")
    bus.ecrire1(a.de, REG["VERROU"], 0)                 # déverrouille l'EEPROM
    bus.ecrire1(a.de, REG["ID"], a.vers)                # le servo répond maintenant à son nouvel ID
    bus.ecrire1(a.vers, REG["RETOUR"], 0)               # réponse immédiate (latence de bus minimale)
    bus.ecrire1(a.vers, REG["VERROU"], 1)               # reverrouille l'EEPROM
    print(f"ID {a.de} -> {a.vers} : {'OK' if bus.ping(a.vers) is not None else 'ÉCHEC'} (étiquette le servo !)")


NOMS_ID = {1: "cou_tangage", 2: "cou_lacet",
           3: "hanche_lacet_G", 4: "hanche_roulis_G", 5: "hanche_tangage_G", 6: "genou_G", 7: "cheville_G",
           8: "hanche_lacet_D", 9: "hanche_roulis_D", 10: "hanche_tangage_D", 11: "genou_D", 12: "cheville_D",
           13: "rechange"}


def vider(bus, attente=0.0):
    """Jette les octets en attente (réponse tardive d'une écriture EEPROM, sinon lue comme une donnée)."""
    time.sleep(attente)
    ser = getattr(getattr(bus, "port", None), "ser", None)
    if ser is not None:
        ser.reset_input_buffer()


def essai(f, *args, n=5):
    """Écriture tolérante : l'EEPROM répond parfois en retard (« no status packet »)."""
    for k in range(n):
        try:
            return f(*args)
        except IOError:
            vider(bus_global, 0.15)
    raise IOError(f"échec après {n} essais : {f.__name__}{args}")


def lire_reg(bus, i, adr, octets):
    vider(bus)
    return bus.lire1(i, adr) if octets == 1 else bus.lire2(i, adr)


def chercher_seul(bus):
    """IDs présents : 0-20 d'abord (rapide), puis 0-253 si rien."""
    for plage in (range(0, 21), range(21, 254)):
        presents = [i for i in plage if bus.ping(i) is not None]
        if presents:
            return presents
    return []


def cmd_config(a, bus):
    """Configure les servos UN PAR UN : ID, profil d'accélération coupé (85 = 254, 86 = 0), gains P/D, retour 0."""
    global bus_global
    bus_global = bus
    ids = []
    for morceau in a.liste.split(","):
        de, _, vers = morceau.partition("-")
        ids += list(range(int(de), int(vers or de) + 1))
    cibles = [("ACCEL_MAX", 85, 254), ("MULT_ACCEL", 86, 0), ("P", REG["P"], a.kp_fw), ("D", REG["D"], a.kd_fw),
              ("RETOUR", REG["RETOUR"], 0)]
    os.makedirs(DOSSIER, exist_ok=True)
    journal = os.path.join(DOSSIER, "config_servos.csv")
    k = 0
    while k < len(ids):
        n = ids[k]
        nom = NOMS_ID.get(n, "?")
        rep = input(f"\n=== ID {n} ({nom}) : branche CE servo SEUL sur la carte, alim allumée, puis Entrée"
                    f" (s = sauter, q = quitter) : ").strip().lower()
        if rep == "q":
            break
        if rep == "s":
            k += 1
            continue
        presents = chercher_seul(bus)
        if len(presents) != 1:
            print(f"  ✗ servos détectés : {presents or 'aucun'} — il en faut exactement UN. On recommence.")
            continue
        ancien = presents[0]
        if ancien != n:
            essai(bus.ecrire1, ancien, REG["VERROU"], 0)
            try:
                bus.ecrire1(ancien, REG["ID"], n)          # répond (ou pas) déjà avec le nouvel ID
            except IOError:
                pass
            vider(bus, 0.2)
            if bus.ping(n) is None:
                print(f"  ✗ le servo ne répond pas à l'ID {n} après changement (ancien {ancien}). On recommence.")
                continue
            print(f"  ID {ancien} -> {n}")
        essai(bus.ecrire1, n, REG["VERROU"], 0)
        for _, adr, val in cibles:
            try:
                bus.ecrire1(n, adr, val)
            except IOError:
                pass                                       # vérifié à la relecture
            vider(bus, 0.05)
        essai(bus.ecrire1, n, REG["VERROU"], 1)
        vider(bus, 0.05)
        input("  écrit. COUPE l'alim 5 s (le registre 85/86 n'agit qu'au redémarrage), rallume, puis Entrée...")
        if hasattr(bus, "reouvrir"):
            bus.reouvrir()                                 # le port a pu disparaître pendant la coupure
        vider(bus, 0.3)
        if bus.ping(n) is None:
            time.sleep(1.0)
        if bus.ping(n) is None:
            print(f"  ✗ ID {n} ne répond pas après redémarrage. On recommence ce servo.")
            continue
        lus, ok = {}, True
        for nom_r, adr, val in cibles:
            try:
                lus[nom_r] = lire_reg(bus, n, adr, 1)
            except IOError:
                lus[nom_r] = None
            ok &= lus[nom_r] == val
        lus["ID"] = lire_reg(bus, n, REG["ID"], 1)
        ok &= lus["ID"] == n
        e = bus.etat(n)
        print("  " + "  ".join(f"{c}={v}" for c, v in lus.items())
              + f"  | {e['tension']:.1f} V {e['temp']} °C pos {e['pos']}")
        nouveau = not os.path.exists(journal)
        with open(journal, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nouveau:
                w.writerow(["date", "id", "nom", "ancien_id"] + list(lus) + ["ok"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), n, nom, ancien] + list(lus.values()) + [int(ok)])
        if ok:
            print(f"  ✓ ID {n} configuré — ÉTIQUETTE-LE « {n} {nom} »")
            k += 1
        else:
            print("  ✗ une valeur ne correspond pas : on recommence ce servo.")
    print(f"\nJournal : {journal}")


def cmd_infos(a, bus):
    out = {}
    for nom, adr in REG.items():
        try:
            out[nom] = bus.lire1(a.id, adr) if nom in UN_OCTET else bus.lire2(a.id, adr)
        except IOError as e:
            out[nom] = str(e)
    for k, v in out.items():
        print(f"  {k:14s} {v}")
    os.makedirs(DOSSIER, exist_ok=True)
    chemin = os.path.join(DOSSIER, f"infos_id{a.id}.json")
    json.dump(out, open(chemin, "w"), indent=1)
    print(f"-> {chemin}")


def cmd_centre(a, bus):
    preparer(bus, a.id, a.limite)
    aller(bus, a.id, CENTRE, 2.0)
    time.sleep(0.5)
    print(f"position {bus.etat(a.id)['pos']} (cible {CENTRE}) : monte le palonnier maintenant")


def cmd_latence(a, bus):
    ids = [int(x) for x in a.ids.split(",")]
    res = {}
    def chrono(nom, f):
        t = []
        for _ in range(a.n):
            t0 = time.perf_counter()
            f()
            t.append(1000 * (time.perf_counter() - t0))
        t = np.array(t)
        res[nom] = t
        print(f"  {nom:34s} moyenne {t.mean():6.2f} ms   p95 {np.percentile(t, 95):6.2f}   max {t.max():6.2f}")
    print(f"{a.n} répétitions, servos {ids} :")
    chrono("lecture état complet (1 servo)", lambda: bus.etat(ids[0]))
    chrono("lecture position (1 servo)", lambda: bus.lire2(ids[0], REG["POSITION"]))
    chrono(f"lecture groupée pos+vit ({len(ids)} servos)", lambda: bus.sync_positions(ids))
    pos = [p for p, _ in bus.sync_positions(ids)]
    chrono(f"écriture groupée consignes ({len(ids)})", lambda: bus.sync_consignes(ids, pos))
    chrono("cycle complet (écriture + lecture)", lambda: (bus.sync_consignes(ids, pos), bus.sync_positions(ids)))
    cyc = res["cycle complet (écriture + lecture)"]
    print(f"\nboucle à 50 Hz = 20 ms par pas : le bus en prend {cyc.mean():.1f} ms en moyenne "
          f"({100 * cyc.mean() / 20:.0f} %), {cyc.max():.1f} ms au pire. Avec 12 servos, relancer avec --ids 1,...,12.")
    ecrire_csv(fichier("latence", ids[0], f"_n{len(ids)}"), list(zip(*[np.round(v, 3) for v in res.values()])),
               list(res.keys()))


def cmd_bruit(a, bus):
    preparer(bus, a.id, a.limite)
    time.sleep(0.5)
    lignes = []
    t0 = time.perf_counter()
    for _ in range(a.n):
        e = bus.etat(a.id)
        lignes.append([round(time.perf_counter() - t0, 5), -1, e["pos"], e["vit"], e["courant"], e["charge"],
                       e["tension"], e["temp"]])
    p = np.array([l[2] for l in lignes], float)
    v = np.array([l[3] for l in lignes], float)
    dt = np.diff([l[0] for l in lignes]).mean()
    dp = np.diff(p) * PAS / dt
    print(f"position : écart-type {p.std():.2f} pas = {math.degrees(p.std() * PAS):.3f}° "
          f"(min {p.min():.0f}, max {p.max():.0f}) — sim : 0,5°")
    print(f"vitesse lue : écart-type {v.std():.2f} (unité brute) ; vitesse par différence : {dp.std():.3f} rad/s"
          f" — sim : 0,3 rad/s ; période de lecture {1000 * dt:.2f} ms")
    ecrire_csv(fichier("bruit", a.id), lignes, ENTETE)


def cmd_echelon(a, bus):
    preparer(bus, a.id, a.limite)
    aller(bus, a.id, CENTRE, 1.0)
    time.sleep(1.0)
    amp = round(a.amp / PAS)
    lignes, t0 = [], time.perf_counter()
    enregistrer(bus, a.id, 0.3, t0, CENTRE, lignes)
    for r in range(a.rep):
        for cible in (CENTRE + amp, CENTRE, CENTRE - amp, CENTRE):
            bus.ecrire2(a.id, REG["CONSIGNE"], cible)
            enregistrer(bus, a.id, a.duree, t0, cible, lignes)
    ecrire_csv(fichier("echelon", a.id, f"_{a.amp:.2f}rad"), lignes, ENTETE + [f"charge: {a.charge}"])
    analyser_echelons(lignes, amp)


def analyser_echelons(lignes, amp):
    L = np.array([l[:3] for l in lignes], float)
    t, c, p = L[:, 0], L[:, 1], L[:, 2]
    debuts = np.where(np.diff(c) != 0)[0] + 1
    print("\n  sens   temps mort  montée 10-90 %  dépassement  erreur finale  vitesse max")
    for k, d in enumerate(debuts):
        f = debuts[k + 1] if k + 1 < len(debuts) else len(t)
        p0, cible = p[d - 1], c[d]
        sens = np.sign(cible - p0)
        if sens == 0:
            continue
        x = (p[d:f] - p0) * sens / abs(cible - p0)       # 0 -> 1
        tt = t[d:f] - t[d]
        bouge = np.where(x > 0.03)[0]
        t_mort = tt[bouge[0]] if len(bouge) else np.nan
        i10, i90 = np.where(x > 0.1)[0], np.where(x > 0.9)[0]
        montee = tt[i90[0]] - tt[i10[0]] if len(i10) and len(i90) else np.nan
        tf, pf = t[d:f], p[d:f]                          # vitesse sur des fenêtres de 10 ms (sinon bruit de
        j = np.searchsorted(tf, tf + 0.01)               # quantification : 1 pas / 1 ms = 1,5 rad/s)
        ok = j < len(tf)
        vmax = np.max(np.abs(pf[j[ok]] - pf[ok]) / (tf[j[ok]] - tf[ok])) * PAS if ok.any() else np.nan
        print(f"  {'+' if sens > 0 else '-'}{abs(cible - p0) * PAS:.2f}  {1000 * t_mort:7.1f} ms  {1000 * montee:9.1f} ms"
              f"  {100 * (x.max() - 1):8.1f} %  {math.degrees((cible - p[f - 1]) * PAS):8.2f}°  {vmax:7.2f} rad/s")


def cmd_vitesse(a, bus):
    a.rep, a.duree, a.charge = 1, 1.2, a.charge
    a.amp = a.amp_v
    cmd_echelon(a, bus)


def cmd_jeu(a, bus):
    """Guidé : repos, pousse d'un côté, relâche, pousse de l'autre, relâche (Entrée pour démarrer)."""
    preparer(bus, a.id, a.limite)
    aller(bus, a.id, CENTRE, 1.0)
    time.sleep(0.5)
    ref = bus.etat(a.id)["pos"]
    phases = [("repos", "NE TOUCHE À RIEN", 2.0),
              ("pousse+", "POUSSE le bras dans UN sens (ferme, sans forcer) et TIENS", a.t_pousse),
              ("lache1", "RELÂCHE", 2.0),
              ("pousse-", "POUSSE dans L'AUTRE sens et TIENS", a.t_pousse),
              ("lache2", "RELÂCHE", 2.0)]
    print(f"Test du jeu : {len(phases)} phases, ~{sum(p[2] for p in phases):.0f} s. Les consignes s'affichent en direct.")
    input("Prêt ? Main près du bras, puis Entrée...")
    lignes, res, t0 = [], {}, time.perf_counter()
    for nom, msg, duree in phases:
        print(f"\n>>> {msg}")
        tp, pts = time.perf_counter(), []
        while (reste := duree - (time.perf_counter() - tp)) > 0:
            e = bus.etat(a.id)
            d = e["pos"] - ref
            pts.append((time.perf_counter() - tp, d, e["charge"]))
            lignes.append([round(time.perf_counter() - t0, 4), ref, e["pos"], e["vit"], e["courant"], e["charge"],
                           e["tension"], e["temp"], nom])
            print(f"\r  {reste:4.1f} s   écart {d:+4d} pas ({math.degrees(d * PAS):+6.2f}°)   PWM {e['charge'] / 10:+6.1f} %   ",
                  end="")
            surveiller(e)
            time.sleep(0.01)
        P = np.array(pts, float)
        tenu = P[P[:, 0] > 0.4 * duree] if len(P) > 5 else P          # on ignore le début de la phase
        res[nom] = (tenu[:, 1].mean(), np.abs(tenu[:, 1]).max(), tenu[:, 2].mean())
    print("\n\n  phase     écart moyen     PWM moyen")
    for nom, (moy, mx, pwm) in res.items():
        print(f"  {nom:8s}  {math.degrees(moy * PAS):+6.2f}°     {pwm / 10:+6.1f} %")
    dp, dm = res["pousse+"][0], res["pousse-"][0]
    if dp * dm > 0:
        print("  ⚠ les deux poussées sont du même côté : recommence en poussant bien dans deux sens opposés")
    print(f"\n  débattement sous la main : {math.degrees(abs(dp - dm) * PAS):.2f}° crête à crête")
    print(f"  retour au repos : {math.degrees(res['lache1'][0] * PAS):+.2f}° / {math.degrees(res['lache2'][0] * PAS):+.2f}°"
          "  (≠ 0 : frottement / zone morte)")
    ecrire_csv(fichier("jeu", a.id), lignes, ENTETE + ["phase"])


def cmd_couple(a, bus):
    bus.ecrire1(a.id, REG["COUPLE_ACTIF"], 0)
    input("Couple coupé : mets le bras À L'HORIZONTALE à la main, puis Entrée...")
    ref = bus.etat(a.id)["pos"]
    preparer(bus, a.id, 1000)
    bus.ecrire2(a.id, REG["CONSIGNE"], ref)
    lignes = []
    print("Accroche une masse au bout du bras, tape sa masse en g (bras compris si --m_bras 0), Entrée vide = fin.")
    while True:
        s = input("masse (g) : ").strip()
        if not s:
            break
        m = float(s) / 1000 + a.m_bras
        tau = m * 9.81 * a.bras
        mes = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            e = bus.etat(a.id)
            mes.append(e)
            surveiller(e)
            if abs(e["pos"] - ref) * PAS > math.radians(20):
                break
        err = np.mean([x["pos"] - ref for x in mes[-20:]]) * PAS
        cede = abs(err) > math.radians(10)
        lignes.append([round(tau, 4), round(math.degrees(err), 2), np.mean([x["courant"] for x in mes[-20:]]),
                       np.mean([x["charge"] for x in mes[-20:]]), mes[-1]["tension"], mes[-1]["temp"], int(cede)])
        print(f"  couple {tau:.3f} N·m : affaissement {math.degrees(err):+.2f}°, courant ~"
              f"{abs(lignes[-1][2]) * MA_PAR_PAS:.0f} mA, {mes[-1]['tension']:.1f} V, {mes[-1]['temp']} °C"
              + ("   -> A CÉDÉ (couple max atteint)" if cede else ""))
        if cede:
            bus.ecrire1(a.id, REG["COUPLE_ACTIF"], 0)
            break
    ecrire_csv(fichier("couple", a.id), lignes,
               ["couple_Nm", "affaissement_deg", "courant_brut", "charge_brute", "tension_V", "temp_C", "cede"])


def cmd_chauffe(a, bus):
    preparer(bus, a.id, 1000)
    ref = bus.etat(a.id)["pos"]
    bus.ecrire2(a.id, REG["CONSIGNE"], ref)
    lignes, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < a.duree:
        e = bus.etat(a.id)
        lignes.append([round(time.perf_counter() - t0, 1), ref, e["pos"], e["vit"], e["courant"], e["charge"],
                       e["tension"], e["temp"]])
        print(f"\r  {lignes[-1][0]:5.0f} s  {e['temp']} °C  courant ~{abs(e['courant']) * MA_PAR_PAS:4.0f} mA  "
              f"affaissement {math.degrees((e['pos'] - ref) * PAS):+5.2f}°  {e['tension']:.1f} V", end="")
        surveiller(e)
        time.sleep(1.0)
    print()
    ecrire_csv(fichier("chauffe", a.id), lignes, ENTETE)


# ====================================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commande", choices=["ports", "scan", "id", "infos", "centre", "latence", "bruit", "echelon",
                                         "vitesse", "jeu", "couple", "chauffe", "lire", "ecrire", "accel", "config"])
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--simu", action="store_true", help="servo simulé (aucun matériel)")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--ids", default="1")
    ap.add_argument("--de", type=int, default=1)
    ap.add_argument("--vers", type=int, default=1)
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--amp", type=float, default=0.3, help="rad")
    ap.add_argument("--amp_v", type=float, default=1.5, help="rad (test vitesse)")
    ap.add_argument("--rep", type=int, default=3)
    ap.add_argument("--duree", type=float, default=1.0, help="s par échelon (chauffe : durée totale)")
    ap.add_argument("--liste", default="1-13", help="config : IDs à configurer, ex. 1-13 ou 3,5,8-12")
    ap.add_argument("--kp_fw", type=int, default=64, help="config : gain P (registre 21)")
    ap.add_argument("--kd_fw", type=int, default=64, help="config : gain D (registre 22)")
    ap.add_argument("--t_pousse", type=float, default=4.0, help="jeu : s par phase de poussée")
    ap.add_argument("--charge", default="vide", help="description de la charge (noté dans le CSV)")
    ap.add_argument("--bras", type=float, default=0.10, help="m : longueur du bras (couple)")
    ap.add_argument("--m_bras", type=float, default=0.0, help="kg : masse du bras ramenée au bout")
    ap.add_argument("--limite", type=int, default=1000, help="limite de couple 0-1000")
    ap.add_argument("--garder", action="store_true", help="laisser le couple activé à la fin")
    ap.add_argument("--adr", type=int, default=85, help="lire/ecrire : adresse du registre")
    ap.add_argument("--octets", type=int, default=2, choices=[1, 2])
    ap.add_argument("--val", type=int, default=254)
    ap.add_argument("--accel", type=int, default=0, help="registre 41 pendant les tests (0 = max selon la doc)")
    ap.add_argument("--vcons", type=int, default=0, help="registre 46 pendant les tests (pas/s, ex. 3400)")
    a = ap.parse_args()
    ACCEL_TEST = a.accel
    VCONS_TEST = a.vcons
    if a.commande == "chauffe" and a.duree == 1.0:
        a.duree = 300.0
    bus = None if a.commande == "ports" else (BusSimu() if a.simu else Bus(a.port))
    try:
        globals()["cmd_" + a.commande](a, bus)
    finally:
        if bus is not None and not a.garder and a.commande not in ("ports", "scan", "id", "infos", "centre", "lire",
                                                                   "ecrire", "accel", "config"):
            for i in ([int(x) for x in a.ids.split(",")] if a.commande == "latence" else [a.id]):
                try:
                    bus.ecrire1(i, REG["COUPLE_ACTIF"], 0)
                except Exception:
                    pass
