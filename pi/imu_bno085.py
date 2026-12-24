"""
imu_bno085.py — IMU BNO085 en SPI (protocole SHTP), sans autre bibliothèque que spidev et lgpio.

  python3 imu_bno085.py test       # carte posée IMMOBILE ~5 s : liaison, cadence, bruit, cohérence -> OK / À VOIR
  python3 imu_bno085.py direct     # valeurs en direct : incliner et tourner la carte à la main (Ctrl+C pour finir)

Câblage (n° physiques du Pi) : VCC 17, GND 25, SCL 23, SDA 21, ADD/ADO 19, CS 24, INT 22, RST 18, PS0 et PS1 -> 1 (3,3 V).
Donne, dans les axes de la CARTE (l'orientation dans le torse sera réglée à la calibration) :
  gravité  : direction du bas, norme 1. Carte à plat, composants vers le haut : [0, 0, -1]. Sans magnétomètre.
  gyro     : vitesse de rotation, rad/s.
"""
import math
import struct
import sys
import time

INT, RST = 25, 24                         # GPIO (BCM)
BLOC = 64                                 # octets par échange ; un message plus long arrive en plusieurs morceaux
ACCEL, GYRO, ROTATION = 0x01, 0x02, 0x08  # rotation « game » : fusion accéléro + gyro, sans magnétomètre
LONGUEUR = {0x01: 10, 0x02: 10, 0x03: 10, 0x04: 10, 0x05: 14, 0x06: 10, 0x08: 12, 0xFB: 5, 0xFA: 5}


CAUSE = {1: "coupure d'ALIMENTATION -> fils VCC (17) ou GND (25)", 2: "redémarrage interne", 3: "chien de garde interne",
         4: "impulsion sur RST -> fil RST (18)", 5: "autre"}


class ErreurIMU(Exception):
    pass


def gravite_de_quaternion(x, y, z, w):
    """Direction du bas vue par la carte (quaternion carte -> monde, z du monde vers le haut)."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return (-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y)))


class BNO085:
    def __init__(self, hz=100, vitesse_spi=1_000_000):
        import lgpio
        import spidev
        self.g = lgpio
        self.puce = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_input(self.puce, INT, lgpio.SET_PULL_UP)
        lgpio.gpio_claim_output(self.puce, RST, 1)
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)
        self.spi.mode = 3
        self.spi.max_speed_hz = vitesse_spi
        self.periode_us = int(1e6 / hz)
        self.gravite = self.gyro = self.accel = None
        self.compte = {ACCEL: 0, GYRO: 0, ROTATION: 0}
        self.version, self.t_mesure = None, 0.0
        self.en_marche, self.pannes, self.cause = False, [], None
        self.demarrer()

    def fermer(self):
        self.spi.close()
        self.g.gpiochip_close(self.puce)

    # ------------------------------------------------------------- liaison
    def pret(self):
        return self.g.gpio_read(self.puce, INT) == 0

    def attendre(self, delai):
        fin = time.perf_counter() + delai
        while not self.pret():
            if time.perf_counter() > fin:
                return False
            time.sleep(0.0002)
        return True

    def _echange(self):
        """Un échange SPI : envoie le message en attente (s'il y en a un) et reçoit en même temps."""
        sortie = [0] * BLOC
        if self.a_envoyer:
            canal, donnees = self.a_envoyer.pop(0)
            m = struct.pack("<HBB", len(donnees) + 4, canal, self.seq[canal]) + bytes(donnees)
            self.seq[canal] = (self.seq[canal] + 1) & 0xFF
            sortie[:len(m)] = m
        reveillee = self.pret()
        r = bytes(self.spi.xfer2(sortie))
        self.dernier = r
        if len(self.journal) < 60:
            self.journal.append((time.perf_counter() - self.t_reset, reveillee, bytes(sortie[:12]), r[:16]))
        long, canal = struct.unpack("<HB", r[:3])
        suite, long = bool(long & 0x8000), long & 0x7FFF
        if long < 4 or long == 0x7FFF or canal > 5:            # rien à dire, ou ligne muette (tout à 0 ou à 255)
            return
        self.recus += 1
        if not suite:
            self.partiel[canal] = b""
        self.partiel[canal] = self.partiel.get(canal, b"") + r[4:min(long, BLOC)]
        if long <= BLOC:
            self._message(canal, self.partiel.pop(canal))

    def _message(self, canal, d):
        if canal == 2 and len(d) >= 16 and d[0] == 0xF8 and self.cause is None:
            self.cause = d[1]
            if self.toute_seule:                               # réponse après un redémarrage qu'on n'a pas demandé
                self.pannes.append(CAUSE.get(d[1], f"cause {d[1]}"))
            self.version = f"{d[2]}.{d[3]}.{struct.unpack('<H', d[12:14])[0]} (pièce {struct.unpack('<I', d[4:8])[0]})"
        elif canal == 0:
            self.presentee = True                              # fin de la présentation envoyée au démarrage
            if self.en_marche:                                 # elle vient de redémarrer TOUTE SEULE : on réactive tout
                self.seq, self.cause, self.toute_seule = [0] * 6, None, True
                self.a_envoyer = [(2, b"\xF9\x00")]
                for q in (GYRO, ROTATION, ACCEL):
                    self._activer(q)
        elif canal in (3, 4):
            i = 0
            while i < len(d):
                n = LONGUEUR.get(d[i])
                if n is None or i + n > len(d):
                    break
                if d[i] in self.compte:
                    self._mesure(d[i], d[i:i + n])
                i += n

    def _mesure(self, quoi, d):
        v = struct.unpack("<" + "h" * ((len(d) - 4) // 2), d[4:])
        if quoi == ACCEL:
            self.accel = tuple(a / 256 for a in v)             # m/s²
        elif quoi == GYRO:
            self.gyro = tuple(a / 512 for a in v)              # rad/s
        else:
            self.gravite = gravite_de_quaternion(*v)
        self.compte[quoi] += 1
        self.t_mesure = time.perf_counter()

    # ------------------------------------------------------------- mise en route
    def _activer(self, quoi):
        self.a_envoyer.append((2, struct.pack("<BBBHIII", 0xFD, quoi, 0, 0, self.periode_us, 0, 0)))

    def demarrer(self, silencieux=False):
        cause, self.en_marche, self.toute_seule = "", False, False
        for essai_n in range(4):
            self.a_envoyer, self.partiel, self.seq = [], {}, [0] * 6
            self.recus, self.dernier, self.presentee, self.journal, self.cause = 0, b"", False, [], None
            self.gravite = self.gyro = self.accel = None
            self.g.gpio_write(self.puce, RST, 0)
            time.sleep(0.02)
            self.g.gpio_write(self.puce, RST, 1)
            self.t_reset = time.perf_counter()
            if not self.attendre(1.0):
                cause = "INT ne descend jamais après le redémarrage : alimentation (VCC, GND), fils INT ou RST"
                continue
            # Sans capteur actif la puce s'endort et IGNORE les ordres. On les glisse donc dans les échanges qu'ELLE
            # demande (INT bas), dès la fin de sa présentation ; un essai sur deux : dès le tout premier échange.
            fin, t_ordres = time.perf_counter() + 2.0, None
            while time.perf_counter() < fin:
                bas, t = self.attendre(0.05), time.perf_counter()
                if (self.presentee or essai_n % 2) and not self.a_envoyer and (t_ordres is None or t - t_ordres > 0.4):
                    t_ordres = t
                    for q, vu in ((GYRO, self.gyro), (ROTATION, self.gravite), (ACCEL, self.accel)):
                        if vu is None:
                            self._activer(q)
                    if self.version is None:
                        self.a_envoyer.append((2, b"\xF9\x00"))
                if bas or (self.a_envoyer and t - t_ordres > 0.2):   # dernier recours : envoi sans invitation
                    self._echange()
                if self.gravite and self.gyro and self.accel:
                    self.compte = dict.fromkeys(self.compte, 0)
                    self.en_marche, self.t_mesure = True, time.perf_counter()
                    return
            if self.recus == 0:
                cause = (f"INT réagit mais les données sont illisibles ({self.dernier[:8].hex(' ')}) : "
                         "PS0 ET PS1 au 3,3 V ? fils SDA (21), SCL (23), CS (24) ?")
            else:
                cause = f"l'IMU parle ({self.recus} messages) mais n'obéit pas. Envoie-moi tout le journal ci-dessus."
        for t, bas, tx, rx in ([] if silencieux else self.journal):
            print(f"{1000 * t:7.1f} ms  INT {'bas ' if bas else 'HAUT'}  envoyé {tx.hex(' ') if any(tx) else '-':35s}  reçu {rx.hex(' ')}")
        raise ErreurIMU(cause)

    def lire(self, delai=0.03, relance=False):
        """Vide les mesures en attente ; False si l'IMU est restée muette pendant `delai` s.
        relance=True : après 0,15 s sans mesure, la redémarre (bloque ~0,3 s, à ne pas faire en plein mouvement)."""
        ok = self.attendre(delai)
        for _ in range(8 if ok else 0):
            self._echange()
            if not self.attendre(0.0005):
                break
        if relance and time.perf_counter() - self.t_mesure > 0.15:
            avant = dict(self.compte)
            self._echange()                                    # elle parle encore, sans que INT le signale ?
            parle = self.compte != avant
            muet = len(set(self.dernier)) == 1
            self.pannes.append("elle parle mais INT ne bouge plus -> fil INT (22)" if parle else
                               f"muette, INT {'BAS' if self.pret() else 'haut'}, reçu {self.dernier[:4].hex(' ')} -> "
                               + ("SCL (23), SDA (21), CS (24) ou alimentation" if self.pret() or not muet
                                  else "endormie ou débranchée : VCC, GND, RST"))
            self.demarrer(silencieux=True)
            return False
        return ok


# ====================================================================== essais
def moyenne(L):
    return [sum(c) / len(c) for c in zip(*L)]


def essai(imu, duree=5.0):
    print(f"liaison OK, version {imu.version or 'non reçue'}. Ne touche pas la carte pendant {duree:.0f} s...")
    time.sleep(0.5)
    imu.lire()
    imu.compte = dict.fromkeys(imu.compte, 0)
    G, W, A, muet, pire = [], [], [], 0, 0.0
    t0 = avant = time.perf_counter()
    while time.perf_counter() - t0 < duree:
        n = imu.compte[GYRO]
        if not imu.lire():
            muet += 1
            continue
        if imu.compte[GYRO] != n:
            t = time.perf_counter()
            pire, avant = max(pire, t - avant), t
            G.append(imu.gravite); W.append(imu.gyro); A.append(imu.accel)
    dt = time.perf_counter() - t0
    if len(G) < 20:
        raise ErreurIMU(f"seulement {len(G)} mesures en {dt:.0f} s : faux contact ?")
    g, w, a = moyenne(G), moyenne(W), moyenne(A)
    na = math.sqrt(sum(x * x for x in a))
    ecart = math.degrees(math.acos(max(-1, min(1, -sum(x * y for x, y in zip(g, a)) / na))))
    bruit = math.sqrt(sum((x - m) ** 2 for v in W for x, m in zip(v, w)) / (3 * len(W)))
    hz = {q: c / dt for q, c in imu.compte.items()}
    lignes = [
        ("cadence", min(hz.values()) > 80, f"rotation {hz[ROTATION]:.0f}, gyro {hz[GYRO]:.0f}, accéléro {hz[ACCEL]:.0f} Hz (demandé 100)"),
        ("trous", pire < 0.03 and muet == 0 and not imu.pannes, f"plus long silence {1000 * pire:.0f} ms, lectures vides {muet}, coupures {len(imu.pannes)}"),
        ("gyro immobile", max(map(abs, w)) < 0.03 and bruit < 0.03, f"moyenne {max(map(abs, w)):.4f}, bruit {bruit:.4f} rad/s"),
        ("accéléromètre", 9.3 < na < 10.3, f"norme {na:.2f} m/s² (attendu 9,81)"),
        ("cohérence", ecart < 4, f"{ecart:.1f}° entre la gravité calculée et l'accéléromètre")]
    for nom, ok, txt in lignes:
        print(f"  {'OK    ' if ok else 'À VOIR'}  {nom:14s} {txt}")
    print("gravité (axes de la carte) : [" + ", ".join(f"{x:+.3f}" for x in g) + "]")
    print("=> IMU BONNE" if all(l[1] for l in lignes) else "=> À VOIR : envoie toute cette sortie")


def direct(imu):
    print("À plat, composants vers le haut : gravité ≈ [0, 0, -1]. Incline et tourne la carte. Ctrl+C pour finir.")
    t, vues, t0 = 0.0, 0, time.perf_counter()
    while True:
        try:
            imu.lire(0.05, relance=True)
        except ErreurIMU as e:
            print(f"\n{time.perf_counter() - t0:6.1f} s  ne redémarre pas : {e}")
            continue
        for p in imu.pannes[vues:]:
            print(f"\n{time.perf_counter() - t0:6.1f} s  COUPURE n°{vues + 1} : {p}")
            vues += 1
        if time.perf_counter() - t > 0.1 and imu.gravite and imu.gyro:
            t = time.perf_counter()
            g, w = imu.gravite, imu.gyro
            print(f"gravité [{g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f}]   incliné {math.degrees(math.acos(max(-1, min(1, -g[2])))):5.1f}°   "
                  f"gyro °/s [{' '.join(f'{math.degrees(x):+6.0f}' for x in w)}]   coupures {vues}    ", end="\r", flush=True)


if __name__ == "__main__":
    commande = sys.argv[1] if len(sys.argv) > 1 else "test"
    if commande not in ("test", "direct"):
        raise SystemExit(__doc__)
    try:
        imu = BNO085()
    except ErreurIMU as e:
        raise SystemExit(f"IMU INJOIGNABLE : {e}")
    except ImportError as e:
        raise SystemExit(f"{e} -> sudo apt install -y python3-spidev python3-lgpio")
    try:
        (essai if commande == "test" else direct)(imu)
    except ErreurIMU as e:
        raise SystemExit(f"À VOIR : {e}")
    except KeyboardInterrupt:
        print()
    finally:
        imu.fermer()
