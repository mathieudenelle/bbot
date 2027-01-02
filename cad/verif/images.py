"""Images de la notice : corps/apercu.png et corps/cablage.png, dessinées depuis les pièces et cables.json.   python cad/verif/images.py"""
import os
import numpy as np, pyvista as pv
import commun as c, cablage, corps as C, tete as T, composants as Q
from PIL import Image, ImageDraw, ImageFont
pv.OFF_SCREEN = True; ICI = os.path.join(c.CAD if hasattr(c, "CAD") else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), "corps")
OR, NOIR = (1.0, .62, .15), (.12, .12, .13)


def pd(s, tol=.03, ang=.1):
    v, f = s.tessellate(tol, ang); return pv.PolyData(np.array([q.toTuple() for q in v]), np.c_[np.full(len(f), 3), np.array(f)].ravel())


def vue(L, dirs, w, h, fond="white", cadre=None):
    """L : [(maillage, couleur, opacité)] ; une image par direction (azimut, élévation)."""
    r = []
    for az, el in dirs:
        p = pv.Plotter(off_screen=True, window_size=(w, h)); p.set_background(fond)
        for m, k, o in L: p.add_mesh(m, color=k, opacity=o, smooth_shading=False, specular=.1)
        a, e = np.radians(az), np.radians(el); d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        p.camera_position = [tuple(d * 900), (0, 0, 0), (1, 0, 0) if el > 85 else (0, 0, 1)]; p.reset_camera(bounds=cadre); p.camera.zoom(1.25); p.enable_anti_aliasing("ssaa")
        r.append(Image.fromarray(p.screenshot(return_img=True))); p.close()
    return r


def colle(I, n, titres=(), bas=0):
    w, h = I[0].size; o = Image.new("RGB", (w * n, h * -(-len(I) // n) + bas), "white"); d = ImageDraw.Draw(o); f = ImageFont.truetype("segoeuib.ttf", 30)
    for i, m in enumerate(I):
        o.paste(m, (w * (i % n), h * (i // n)))
        if i < len(titres): d.text((w * (i % n) + 24, h * (i // n) + 16), titres[i], fill=(30, 30, 30), font=f)
    return o


if __name__ == "__main__":
    corps = [n for n in ("bassin", "coque_avant", "coque_arriere", "trappe_batterie")]; tete = [n for n in T.COUL]
    coul = {"tete_visage": (.13, .14, .15), "oeil_bague": (.95, .93, .86), "oeil_pupille": (.05, .05, .06), "oeil_reflet": (1.0, 1.0, 1.0), "chaise_cou": (.24, .25, .27)}
    M = {n: pd(c.piece(n)) for n in [*corps, "chaise_cou", *tete]}; J = {n: pd(s) for n, s in c.jambes().items()}; SC, ST = pd(c.servo_cou()), pd(c.servo_tete())
    noir = lambda n: any(k in n for k in ("servo", "palonnier"))
    L = [(m, coul.get(n, OR), 1) for n, m in M.items()] + [(m, NOIR if noir(n) else OR, 1) for n, m in J.items()] + [(SC, NOIR, 1)]
    colle(vue(L, [(32, 12), (0, 4), (90, 3), (212, 14)], 620, 900, (.92, .93, .94)), 4).save(os.path.join(ICI, "apercu.png"))
    K = {n: (pd(s), k, 1) for n, s, k in cablage.cables()}; E = [(pd(s), k or (.8, .78, .7), 1) for n, s, k in cablage.electronique() + cablage.fiches()]
    dedans = [k for n, k in K.items() if n.startswith(("bus_carte", "bat", "alim", "fils", "serie", "imu", "bus_cou_bas")) or n.endswith("haut")]; K = list(K.values()); bas = [e for e in E if e[0].center[2] > 5 and e[0].center[2] < 80]
    servo = [(m, NOIR, .75) for n, m in J.items() if "servo_lacet" in n]; clair = lambda N: [(M[n], (.95, .75, .45), .22) for n in N]
    cad = (-46, 46, -58, 58, 0, 90)
    A = vue(clair(corps) + bas + dedans + servo, [(142, 32)], 990, 840, cadre=cad) + vue(bas + dedans + servo, [(0, 90)], 990, 840, cadre=cad)
    A += vue(clair([*corps, *[n for n in tete if "oeil" not in n]]) + [(SC, NOIR, .8), (ST, NOIR, .8)] + E + K, [(215, 14)], 990, 840, cadre=(-46, 66, -58, 58, 20, 182))
    A += vue([(m, NOIR if noir(n) else (.95, .75, .45), .8 if noir(n) else .25) for n, m in J.items()] + E + K, [(150, 12)], 990, 840, cadre=(-60, 60, -95, 95, -200, 50))
    o = colle(A, 2, ("Corps, vu de l'arrière gauche", "Corps, vu de dessus (avant en haut)", "Cou et tête, vus de l'arrière droit", "Jambes, vues de l'arrière gauche"), 190); d = ImageDraw.Draw(o); f = ImageFont.truetype("segoeui.ttf", 30)
    N = dict(bus_lacet_roulis_G="Servos, jambe gauche", bus_lacet_roulis_D="Servos, jambe droite", bus_cou_bas="Servos, cou et tête", bat_plus="Batterie +", bat_moins="Batterie −", alim_regulateur="12 V : régulateur, condensateur", alim_pi_5V="5 V vers le Pi", serie_pi_carte="UART Pi ↔ carte servos", imu_pi="Centrale inertielle ↔ Pi")
    k = {n: q for n, _, q in cablage.cables()}
    for i, (n, t) in enumerate(N.items()):
        x, y = 40 + 655 * (i % 3), 1695 + 56 * (i // 3); d.rounded_rectangle((x, y + 12, x + 60, y + 28), 8, fill=tuple(int(255 * q) for q in k[n][:3])); d.text((x + 78, y), t, fill=(30, 30, 30), font=f)
    o.save(os.path.join(ICI, "cablage.png"))
