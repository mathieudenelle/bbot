"""
rapport_collisions.py — rapport HTML autonome (images incluses) à partir de runs/collisions/rapport.json.

Usage (depuis sim/) :  python rapport_collisions.py      -> runs/collisions/rapport.html
"""
import argparse
import base64
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

CATS = [("base", "Poses de référence (zéro et repos)"), ("reel", "Pendant la marche (politique et démarche de base)"),
        ("balayages", "Balayages des plages articulaires")]
COUL = {"collision": "#d62728", "frottement": "#ff7f0e", "proche": "#ffbf00"}


def image(m, d, qadr, k, max_tri=6000):
    d.qpos[:] = 0
    d.qpos[2] = 0.5
    d.qpos[3] = 1.0
    d.qpos[qadr] = k["q"]
    mujoco.mj_kinematics(m, d)
    pts = np.array(k["points"]) if k["points"] else np.zeros((0, 3))
    centre = pts.mean(0) if len(pts) else d.xpos[1]
    fig = plt.figure(figsize=(9, 4.2))
    vues = [(15, -60), (15, 30)]
    for n, (el, az) in enumerate(vues):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        for g in range(m.ngeom):
            nom = m.geom(g).name
            if not nom.startswith("cao_"):
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            if np.linalg.norm(w.mean(0) - centre) > 0.12:
                continue
            implique = nom in (k["a"], k["b"])
            if len(f) > max_tri:
                f = f[np.random.default_rng(0).choice(len(f), max_tri, replace=False)]
            pc = Poly3DCollection(w[f], facecolor=COUL[k["type"]] if implique else "#9a9a9a",
                                  alpha=0.85 if implique else 0.12, linewidth=0)
            ax.add_collection3d(pc)
        if len(pts):
            ax.scatter(*pts.T, c="k", s=6)
        r = 0.06
        ax.set_xlim(centre[0] - r, centre[0] + r)
        ax.set_ylim(centre[1] - r, centre[1] + r)
        ax.set_zlim(centre[2] - r, centre[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(el, az)
        ax.set_axis_off()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapport", default="runs/collisions/rapport.json")
    ap.add_argument("--xml", default="proto_v5.xml")
    ap.add_argument("--sortie", default="runs/collisions/rapport.html")
    args = ap.parse_args()
    r = json.load(open(args.rapport, encoding="utf-8"))
    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    noms = [m.actuator(i).name for i in range(m.nu)]
    qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])

    h = ["<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Collisions Bbot</title><style>",
         "body{font-family:system-ui,sans-serif;max-width:1100px;margin:auto;padding:1em;color:#222}",
         "table{border-collapse:collapse;width:100%;margin:.5em 0 1.5em}td,th{border:1px solid #ccc;padding:4px 8px;"
         "text-align:left;font-size:14px}th{background:#f2f2f2}.collision{color:#d62728;font-weight:600}"
         ".frottement{color:#ff7f0e;font-weight:600}.proche{color:#b38600;font-weight:600}"
         "img{max-width:100%;border:1px solid #ddd}.cas{margin:1em 0 2em}</style></head><body>",
         "<h1>Collisions entre pièces — Bbot (proto_v5)</h1>",
         "<p>Maillages CAO exacts (FCL). Ignoré : pièces d'un même segment, contact palonnier/roulement entre un servo "
         "et la pièce qu'il entraîne (faces de montage, rayon ≤ 10,5 mm ; moyeu coaxial ≤ 9 mm). "
         "<b>Frottement</b> = la pièce touche le boîtier du servo sur sa face de montage au-delà du palonnier "
         "(jeu nul). <b>Proche</b> = moins de 1 mm entre deux pièces non voisines. Le torse est provisoire "
         "(seuls les servos de lacet sont réels).</p>"]

    h.append("<h2>Plages utilisables (une articulation à la fois)</h2><table><tr><th>articulation</th>"
             "<th>butées du modèle</th><th>libre depuis la pose zéro</th><th>libre depuis la pose de repos</th></tr>")
    pl = r["plages"]
    for n in pl.get("repos", {}):
        mod = pl["repos"][n]["modele"]
        z = pl.get("zéro (jambes tendues)", {}).get(n, {}).get("libre", ["?", "?"])
        rp = pl["repos"][n]["libre"]

        def fmt(v, lim):
            txt = f"{v[0]:+.0f} / {v[1]:+.0f}°"
            bloque = abs(v[0] - lim[0]) > 1.5 or abs(v[1] - lim[1]) > 1.5
            return f"<span class='collision'>{txt}</span>" if bloque else txt
        h.append(f"<tr><td>{n}</td><td>{mod[0]:+.0f} / {mod[1]:+.0f}°</td><td>{fmt(z, mod)}</td>"
                 f"<td>{fmt(rp, mod)}</td></tr>")
    h.append("</table>")

    for cat, titre in CATS:
        res = r["resume"][cat]
        h.append(f"<h2>{titre}</h2>")
        if not res:
            h.append("<p>Aucun problème.</p>")
            continue
        h.append("<table><tr><th>type</th><th>pièces</th><th>nombre de cas</th><th>contextes</th></tr>")
        for s in res:
            h.append(f"<tr><td class='{s['type']}'>{s['type']}</td><td>{s['paire']}</td><td>{s['n']}</td>"
                     f"<td>{'<br>'.join(s['contextes'][:6])}</td></tr>")
        h.append("</table>")
        for s in res[:12]:
            k = s["pire"]
            angles = ", ".join(f"{n}={np.degrees(a):.0f}°" for n, a in zip(noms, k["q"]) if not n.startswith("cou"))
            h.append(f"<div class='cas'><h3><span class='{k['type']}'>{k['type']}</span> — {k['paire']}</h3>"
                     f"<p>{k['contexte']}" + (f" — distance {k['dist'] * 1000:.2f} mm" if k["type"] == "proche" else "")
                     + f"<br><small>{angles}</small></p><img src='data:image/png;base64,{image(m, d, qadr, k)}'></div>")
    h.append("</body></html>")
    with open(args.sortie, "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    print("->", args.sortie)
