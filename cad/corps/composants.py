"""Composants électroniques du Bbot avec leurs prises, fiches et place des fils (repère de l'ensemble, mm).
Cotes relevées sur plans ou photos cotées ; les hauteurs marquées (~) sont à vérifier sur les vraies pièces."""
import cadquery as cq
import corps
from corps import (boite, cyl, cyl_dir, V, URT_X1, URT_Z0, URT_Y, URT, PI_X, PI_Z0, IMU_X, IMU_Y, IMU_L, IMU_l, IMU_EP, COU_X, BATTERIES, REHAUSSE)
Z_IMU, COU_Z, Z_CHAISE = corps.Z_IMU + REHAUSSE, corps.COU_Z + REHAUSSE, corps.Z_CHAISE + REHAUSSE      # hauteurs réelles

NOIR, BLANC, OR_, VERT, BLEU, METAL, JAUNE = (.08, .08, .09), (.93, .91, .84), (.85, .65, .2), (.18, .62, .31), (.15, .4, .7), (.75, .76, .78), (.95, .8, .1)


def adaptateur():
    """Feetech FE-URT-2, 55,8 x 37,6 mm, 13 mm au plus haut (mesuré, attribué au bornier) ; composants vers la droite (-Y), prises TTL en haut, bornier derrière. a = distance au bord avant."""
    y = URT_Y - 1.6
    b = lambda a0, a1, h0, h1, ep, y0=0.0: boite(URT_X1 - a1, URT_X1 - a0, y - ep, y - y0, URT_Z0 + h0, URT_Z0 + h1)
    pcb = boite(URT_X1 - 55.8, URT_X1, y, URT_Y, URT_Z0, URT_Z0 + 37.6).edges("|Y").fillet(2.5)
    for x, z in URT:
        pcb = pcb.cut(cyl_dir((x, y - 1, z), (0, 1, 0), 3.0, 4))
    return [("carte", pcb, (.07, .08, .1)), ("prise_servo_1", b(28.8, 38.9, 31.5, 39.6, 6.0), BLANC), ("prise_servo_2", b(39.3, 49.2, 31.5, 39.6, 6.0), BLANC),
            ("usb_c", b(9.0, 18.0, -1.3, 6.2, 3.3), METAL), ("rs485_1", b(23.3, 36.3, -3.2, 7.0, 6.5), BLANC), ("rs485_2", b(36.6, 48.9, -3.2, 7.0, 6.5), BLANC),
            ("bornier", b(49.0, 57.5, 7.6, 29.0, 11.4), (.1, .3, .75)), ("uart", b(-2.5, 4.0, 8.0, 21.2, 2.6), NOIR), ("puces", b(12, 44, 10, 28, 2.5), (.15, .15, .17)), ("interrupteur", b(7.4, 15.0, 22.2, 35.6, 5.5), METAL)]


def fiches_adaptateur():
    """2 fiches servo + coude des fils, 2 fils dans le bornier, 3 fils soudés sur les broches UART."""
    y = URT_Y - 1.6
    b = lambda a0, a1, h0, h1, e0, e1: boite(URT_X1 - a1, URT_X1 - a0, y - e1, y - e0, URT_Z0 + h0, URT_Z0 + h1)
    return [("fiche_jambe_G", b(28.85, 38.85, 39.6, 45.7, 0.7, 5.7), BLANC), ("fiche_jambe_D", b(39.25, 49.25, 39.6, 45.7, 0.7, 5.7), BLANC),
            ("coude_fiches", b(28.85, 49.25, 45.7, 48.4, 0.7, 5.7), None), ("fils_bornier", b(57.5, 61.8, 18.0, 28.0, 3.0, 8.0), None),
            ("fils_uart", b(-3.9, -2.5, 8.0, 21.2, 0.0, 2.6), None)]


def pi_zero():
    """Raspberry Pi Zero 2 W debout en travers, composants et broches vers l'arrière, broches en haut, carte SD à gauche."""
    x = PI_X - 1.4
    b = lambda a0, a1, h0, h1, ep, x0=0.0: boite(x - ep, x - x0, 32.5 - a1, 32.5 - a0, PI_Z0 + h0, PI_Z0 + h1)
    pcb = boite(x, PI_X, -32.5, 32.5, PI_Z0, PI_Z0 + 30).edges("|X").fillet(3)
    for a in (-29, 29):
        for z in (3.5, 26.5):
            pcb = pcb.cut(cyl_dir((x - 1, a, PI_Z0 + z), (1, 0, 0), 2.7, 4))
    return [("carte", pcb, (.16, .5, .28)), ("processeur", b(19, 34, 8, 23, 1.6), METAL), ("carte_sd", b(-2.5, 14, 9.5, 21.5, 1.5), NOIR), ("mini_hdmi", b(6.8, 18.0, -0.5, 7.2, 3.3), METAL),
            ("usb", b(37.6, 45.2, -0.5, 5.0, 2.9), METAL), ("alim_usb", b(50.2, 57.8, -0.5, 5.0, 2.9), METAL), ("broches", b(7.1, 57.9, 24.0, 29.0, 8.5), NOIR),
            ("soudures_broches", boite(PI_X, PI_X + 1.6, -25.4, 25.4, PI_Z0 + 24.4, PI_Z0 + 28.6), METAL)]


def fiches_pi():
    x = PI_X - 1.4
    return [("connecteurs_broches_3_a_26", boite(x - 16.6, x - 2.5, -7.7, 22.9, PI_Z0 + 23.9, PI_Z0 + 29.1), NOIR), ("coude_fils_pi", boite(x - 19.6, x - 16.6, -7.7, 22.9, PI_Z0 + 24.5, PI_Z0 + 28.5), None)]


def imu():
    z = Z_IMU + 1.8
    return [("carte", boite(IMU_X - IMU_l / 2, IMU_X + IMU_l / 2, IMU_Y - IMU_L / 2, IMU_Y + IMU_L / 2, z, z + IMU_EP), (.35, .2, .55)), ("puce", boite(IMU_X - 3, IMU_X + 3, IMU_Y - 4, IMU_Y + 4, z - 1.6, z), NOIR),
            ("fils_imu", boite(IMU_X - 6.2, IMU_X + 6.2, IMU_Y - 11.5, IMU_Y + 11.5, z - 3.0, z), None),
            *[(f"vis_imu_{k}", cyl(IMU_X + s * (IMU_l / 2 + 1.5), IMU_Y, z + IMU_EP, z + IMU_EP + 1.3, 3.8), METAL) for k, s in enumerate((-1, 1))]]


REG = (3.8, -46.7, 59.9)                       # régulateur 5 V du robot, 32,5 x 18,2 (photo avec règle, ± 0,5) x 6 (SUPPOSÉ) : centre ; couché dans l'épaule droite, côté composants vers la batterie
REG_DIM, REG_ANGLES = (32.5, 6.0, 18.2), (-2.9, -3.4)      # longueur, épaisseur, largeur ; rotations autour de X puis Z : il suit la coque
COND = (-11.0, 9.0, 45.0, 57.0)                 # condensateur, Ø13 x 20 mesuré, couché : x0, x1, y, z ; flanc gauche, calé sur de la mousse collée
D_COND = 13.0


def regulateur():
    l, e, h = REG_DIM
    return cq.Workplane("XY").box(l, e, h).rotate((0, 0, 0), (1, 0, 0), REG_ANGLES[0]).rotate((0, 0, 0), (0, 0, 1), REG_ANGLES[1]).translate(REG)


def alimentation():
    x0, x1, y, z = COND
    return [("regulateur_5V", regulateur(), (.12, .3, .6)), ("condensateur", cyl_dir((x0, y, z), (1, 0, 0), D_COND, x1 - x0), (.1, .12, .3))]


# prises des servos : (centre, normale vers l'extérieur, sens de la rangée) au niveau du dos du boîtier
def fiche(c, n, u, h0=0.0, h1=6.1, l=10.0, e=5.0):      # 10 x 5 mesurés, à ras de la prise ; h1 = place gardée pour le départ droit des fils
    p = cq.Plane(origin=tuple(c[i] + n[i] * h0 for i in range(3)), xDir=tuple(u), normal=tuple(n))
    return cq.Workplane(p).rect(l, e).extrude(h1 - h0)


LACET = {(s, k): ((-14.0, s * 25.0 + k * 5.2, 36.4), (0, 0, 1), (0, 1, 0)) for s in (1, -1) for k in (-1, 1)}
COU = {k: ((COU_X - 14.0, -17.7, COU_Z + k * 5.2), (0, -1, 0), (0, 0, 1)) for k in (-1, 1)}
TETE = {k: ((COU_X + 14.0, k * 5.2, COU_Z + 44 + 36.4), (0, 0, 1), (0, 1, 0)) for k in (-1, 1)}
JAMBE = {"roulis_1": ((-17.7, 19.8, -32.0), (-1, 0, 0), (0, 1, 0)), "roulis_2": ((-17.7, 30.2, -32.0), (-1, 0, 0), (0, 1, 0)),
         "tangage_1": ((2.8, 90.1, -32.7), (0, 1, 0), (.859, 0, .512)), "tangage_2": ((11.7, 90.1, -27.4), (0, 1, 0), (.859, 0, .512)),
         "genou_1": ((9.4, 54.7, -62.7), (0, -1, 0), (.512, 0, -.859)), "genou_2": ((14.7, 54.7, -71.6), (0, -1, 0), (.512, 0, -.859)),
         "cheville_1": ((-5.2, 54.7, -116.3), (0, -1, 0), (1, 0, 0))}


def batterie(nom="2x850"):
    z = Z_CHAISE - 0.4
    return [(f"batterie_{k + 1}", boite(b[0], b[1], b[2], b[3], z - b[4], z), (.48, .31, .69)) for k, b in enumerate(BATTERIES[nom]["boites"])]
