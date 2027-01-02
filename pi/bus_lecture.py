"""
bus_lecture.py — lecture des servos STS3215 par la carte FE-URT-2 (pyserial seulement).

LECTURE SEULE : ce fichier ne sait envoyer que PING, READ et SYNC READ. Il ne contient aucune fonction d'écriture,
il ne peut donc ni activer le couple ni faire bouger un servo.
"""
import glob
import time

PING, READ, SYNC_READ = 0x01, 0x02, 0x82
TOUS = 0xFE
RAD_PAR_PAS = 2 * 3.141592653589793 / 4096


def trouver_port():
    """Adaptateur USB s'il y en a un, sinon le port série des broches 8 et 10 du Pi."""
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")) + glob.glob("/dev/serial0")
    if not ports:
        raise SystemExit("aucun port trouvé. Par les broches : enable_uart=1 dans la configuration du Pi, puis redémarrer. "
                         "Par USB : port « USB » du Pi (pas PWR IN) + adaptateur OTG ?")
    return ports[0]


def signe(v, bit=15):
    return -(v & ~(1 << bit)) if v & (1 << bit) else v


class BusLecture:
    def __init__(self, port=None, baud=1_000_000, attente=0.01):
        import serial
        self.nom = port or trouver_port()
        self.s = serial.Serial(self.nom, baud, timeout=attente)
        time.sleep(0.05)

    def _envoyer(self, i, inst, params=()):
        corps = [i, len(params) + 2, inst, *params]
        self.s.reset_input_buffer()
        self.s.write(bytes([0xFF, 0xFF, *corps, ~sum(corps) & 0xFF]))

    def _recevoir(self, i, n):
        """Réponse d'un servo : FF FF id long erreur données somme. None si absente ou abîmée."""
        r = self.s.read(6 + n)
        if len(r) != 6 + n or r[0] != 0xFF or r[1] != 0xFF or r[2] != i or r[3] != n + 2:
            return None
        return r[4], r[5:5 + n] if (~sum(r[2:-1]) & 0xFF) == r[-1] else None

    def ping(self, i):
        self._envoyer(i, PING)
        return self._recevoir(i, 0) is not None

    def lire(self, i, adr, n=1):
        """n octets à partir du registre adr (1 ou 2 -> entier, sinon bytes)."""
        self._envoyer(i, READ, (adr, n))
        r = self._recevoir(i, n)
        if r is None or r[1] is None:
            return None
        return int.from_bytes(r[1], "little") if n <= 2 else r[1]

    def lire_tous(self, ids):
        """{id: dict(pos, vit, tension, temp, erreur)} en une transaction ; un servo muet est absent du dictionnaire."""
        n = 8                                                  # registres 56 à 63
        self._envoyer(TOUS, SYNC_READ, (56, n, *ids))
        res = {}
        for i in ids:
            r = self._recevoir(i, n)
            if r is None or r[1] is None:
                break                                          # flux décalé : les suivants ne sont plus fiables
            w = lambda k: r[1][k] | r[1][k + 1] << 8
            res[i] = dict(pos=signe(w(0)), vit=signe(w(2)), tension=r[1][6] / 10, temp=r[1][7], erreur=r[0])
        return res
