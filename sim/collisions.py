"""
collisions.py — détection de collisions entre pièces du robot (maillages CAO exacts, non convexes).

Moteur : python-fcl sur les maillages « cao_* » de proto_v5.xml, placés par la cinématique MuJoCo.
  - paires testées : toutes les pièces de segments différents ;
  - pièces d'un même segment (groupe rigide) : ignorées (elles sont assemblées) ;
  - servo + pièce qu'il entraîne (segments voisins) : le contact autour de l'axe de l'articulation
    (palonnier, roulement, rayon R_AXE) est normal et ignoré, tout contact plus loin de l'axe est signalé ;
  - « proche » : distance < MARGE entre pièces non voisines.

Usage en bibliothèque :
  c = Collisions("proto_v5.xml"); evts = c.verifier(q)      # q : 12 angles (rad), ordre des actionneurs
Usage en ligne de commande (depuis sim/) :
  python collisions.py                 # toutes les analyses -> runs/collisions/ (rapport.json + rapport.html)
  python collisions.py --rapide        # pas plus grossiers (vérification rapide)
"""
import argparse
import json
import os
import time

import re

import fcl
import mujoco
import numpy as np

R_PALONNIER = 0.0105  # m : sur une face de montage, contact normal jusqu'à ce rayon (palonnier Ø20, roulement)
TOL_PLAN = 0.0006     # m : épaisseur d'une face de montage le long de l'axe
R_MOYEU = 0.009       # m : hors des faces, moyeu du palonnier / vis / roulement coaxiaux (facettes qui se chevauchent)
MARGE = 0.001       # m : en dessous, « trop proche »


SERVOS = {1: "servo lacet G", 2: "servo roulis G", 3: "servo tangage G", 4: "servo genou G",
          5: "servo cheville G", 6: "servo lacet D", 7: "servo roulis D", 8: "servo tangage D",
          9: "servo genou D", 10: "servo cheville D"}


def nom_lisible(geom_name):
    n = geom_name.replace("cao_", "")
    s = re.match(r"STS3215_03a_v1_v10_(\d+)$", n)
    if s:
        return SERVOS.get(int(s.group(1)), f"servo #{s.group(1)}")
    return re.sub(r"_1$", "", n)


class Collisions:
    def __init__(self, xml="proto_v5.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.geoms = [g for g in range(m.ngeom) if m.geom(g).name.startswith("cao_")]
        self.objets, self.aabb_loc = {}, {}
        for g in self.geoms:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]].astype(np.int32)
            bvh = fcl.BVHModel()
            bvh.beginModel(len(v), len(f))
            bvh.addSubModel(v, f)
            bvh.endModel()
            self.objets[g] = fcl.CollisionObject(bvh, fcl.Transform())
            lo, hi = v.min(0), v.max(0)
            self.aabb_loc[g] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.corps = {g: m.geom_bodyid[g] for g in self.geoms}
        self.noms = [m.actuator(i).name for i in range(m.nu)]
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.paires = []
        for i, a in enumerate(self.geoms):
            for b in self.geoms[i + 1:]:
                ca, cb = self.corps[a], self.corps[b]
                if ca == cb:
                    continue
                voisin = None
                if m.body_parentid[cb] == ca:
                    voisin = cb
                elif m.body_parentid[ca] == cb:
                    voisin = ca
                self.paires.append((a, b, voisin))
        self.req_col = fcl.CollisionRequest(num_max_contacts=300, enable_contact=True)
        self.req_voisins = fcl.CollisionRequest(num_max_contacts=6000, enable_contact=True)
        self.req_dist = fcl.DistanceRequest(enable_nearest_points=True)
        # faces de montage servo / pièce entraînée : plans (le long de l'axe) où ils se touchent en pose zéro
        self.plans = {}
        self.poser(np.zeros(m.nu))
        for a, b, voisin in self.paires:
            if voisin is None:
                continue
            res = fcl.CollisionResult()
            fcl.collide(self.objets[a], self.objets[b], self.req_voisins, res)
            if res.is_collision:
                p0, u, _ = self.axe(voisin)
                ax = (np.array([k.pos for k in res.contacts]) - p0) @ u
                self.plans[(a, b)] = np.unique(np.round(ax / 0.0005) * 0.0005)

    # ------------------------------------------------------------------ cinématique
    def poser(self, q):
        d = self.d
        d.qpos[:] = 0
        d.qpos[2] = 0.5                       # torse en l'air : pas de sol
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        boites = {}
        for g in self.geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            p = d.geom_xpos[g]
            self.objets[g].setTransform(fcl.Transform(R.copy(), p.copy()))
            c = self.aabb_loc[g] @ R.T + p
            boites[g] = (c.min(0), c.max(0))
        return boites

    def axe(self, corps):
        """Axe (point, direction) de l'articulation qui porte ce corps (repère du monde)."""
        j = self.m.body_jntadr[corps]
        return self.d.xanchor[j].copy(), self.d.xaxis[j].copy(), self.m.joint(j).name

    # ------------------------------------------------------------------ test
    def verifier(self, q, marge=MARGE, distances=True):
        boites = self.poser(q)
        evts = []
        for a, b, voisin in self.paires:
            (la, ha), (lb, hb) = boites[a], boites[b]
            if np.any(la - marge > hb) or np.any(lb - marge > ha):
                continue                                  # boîtes englobantes éloignées
            res = fcl.CollisionResult()
            fcl.collide(self.objets[a], self.objets[b], self.req_voisins if voisin is not None else self.req_col, res)
            if res.is_collision:
                pts = np.array([c.pos for c in res.contacts])
                if voisin is not None:
                    p0, u, _ = self.axe(voisin)
                    r = np.linalg.norm(np.cross(pts - p0, u), axis=1)
                    ax = (pts - p0) @ u
                    plans = self.plans.get((a, b), np.array([]))
                    sur_plan = (np.abs(ax[:, None] - plans[None, :]) < TOL_PLAN).any(axis=1) if len(plans) \
                        else np.zeros(len(pts), bool)
                    frot = sur_plan & (r > R_PALONNIER)
                    vrai = ~sur_plan & (r > R_MOYEU)
                    if frot.any():
                        evts.append(dict(a=a, b=b, type="frottement", dist=0.0, points=pts[frot], voisin=True,
                                         rmax=float(r[frot].max())))
                    if vrai.any():
                        evts.append(dict(a=a, b=b, type="collision", dist=0.0, points=pts[vrai], voisin=True))
                    continue
                evts.append(dict(a=a, b=b, type="collision", dist=0.0, points=pts, voisin=False))
            elif distances and voisin is None:
                dr = fcl.DistanceResult()
                dist = fcl.distance(self.objets[a], self.objets[b], self.req_dist, dr)
                if dist < marge:
                    evts.append(dict(a=a, b=b, type="proche", dist=float(dist),
                                     points=np.array([dr.nearest_points[0], dr.nearest_points[1]]), voisin=False))
        return evts

    def paire(self, e):
        return " / ".join(sorted([nom_lisible(self.m.geom(e["a"]).name), nom_lisible(self.m.geom(e["b"]).name)]))


# ====================================================================== analyses
def poses_reference():
    import getup_env as G
    m = mujoco.MjModel.from_xml_path(G.XML)
    noms = [m.actuator(i).name for i in range(m.nu)]
    rep = {"hanche": "hanche_tangage", "genou": "genou", "cheville": "cheville", "roulis": "hanche_roulis"}
    q_repos = np.zeros(len(noms))
    for k, v in G.POSE_REPOS.items():
        for c, s in (("G", 1), ("D", -1)):
            q_repos[noms.index(f"{rep[k]}_{c}")] = np.radians(v * (s if k == "roulis" else 1))
    return {"zéro (jambes tendues)": np.zeros(len(noms)), "repos": q_repos}


def balayages(c, pas_deg=1.0, pas_grille=3.0):
    """Chaque articulation seule, puis grilles de paires, autour des poses de référence."""
    m = c.m
    lo = m.actuator_ctrlrange[:, 0]
    hi = m.actuator_ctrlrange[:, 1]
    refs = poses_reference()
    cas, plages = [], {}
    jambes = [i for i, n in enumerate(c.noms) if not n.startswith("cou")]

    def enregistrer(q, evts, contexte):
        for e in evts:
            cas.append(dict(q=q.tolist(), paire=c.paire(e), type=e["type"], dist=e["dist"], contexte=contexte,
                            points=e["points"].tolist(), a=c.m.geom(e["a"]).name, b=c.m.geom(e["b"]).name))

    # --- une articulation à la fois : plage utilisable depuis la pose de référence
    for nom_ref, q0 in refs.items():
        for i in jambes:
            n = c.noms[i]
            plage = []
            for sens in (-1, 1):
                libre = q0[i]
                a = q0[i]
                limite = lo[i] if sens < 0 else hi[i]
                while (a - limite) * sens < 0:
                    a = a + sens * np.radians(pas_deg)
                    a = min(a, hi[i]) if sens > 0 else max(a, lo[i])
                    q = q0.copy()
                    q[i] = a
                    ev = [e for e in c.verifier(q, distances=False) if e["type"] == "collision"]
                    if ev:
                        enregistrer(q, ev, f"{n} seule, autres en pose {nom_ref}")
                        break
                    libre = a
                plage.append(np.degrees(libre))
            plages.setdefault(nom_ref, {})[n] = dict(libre=plage, modele=[np.degrees(lo[i]), np.degrees(hi[i])])

    # --- grilles de paires d'articulations (jambe gauche ; la droite est symétrique) + deux jambes ensemble
    q0 = refs["repos"]
    grilles = [("hanche_roulis_G", "hanche_lacet_G"), ("hanche_tangage_G", "genou_G"), ("genou_G", "cheville_G"),
               ("hanche_roulis_G", "hanche_roulis_D"), ("hanche_lacet_G", "hanche_lacet_D")]
    for na, nb in grilles:
        ia, ib = c.noms.index(na), c.noms.index(nb)
        for a in np.arange(lo[ia], hi[ia] + 1e-9, np.radians(pas_grille)):
            for b in np.arange(lo[ib], hi[ib] + 1e-9, np.radians(pas_grille)):
                q = q0.copy()
                q[ia], q[ib] = a, b
                enregistrer(q, c.verifier(q, distances=False), f"grille {na} × {nb} (autres en repos)")
    return cas, plages


def poses_reelles(c, run, pas=2, essais=2):
    """Rejoue la politique de marche (nominal + randomisé) et la démarche de base sur proto_v5."""
    import pickle

    from stable_baselines3 import PPO

    import eval_marche as EM
    from marche_env import MarcheEnv
    from voir_marche import choisir
    cas = []
    pol = None
    if run:
        z, pkl = choisir(run, meilleur=False)
        if z:
            model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
            with open(pkl, "rb") as f:
                vn = pickle.load(f)
            pol = (lambda o: model.predict(np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon),
                                                   -vn.clip_obs, vn.clip_obs).astype(np.float32),
                                           deterministic=True)[0], os.path.basename(z))
    sources = [("démarche de base", lambda o: np.zeros(12), False)]
    if pol:
        sources += [(f"politique {pol[1]}", pol[0], False), (f"politique {pol[1]} + DR", pol[0], True)]
    nb_poses = 0
    for nom, f, dr in sources:
        env = MarcheEnv(dr=dr)
        for cmd in EM.COMMANDES:
            for k in range(essais):
                obs, _ = env.reset(seed=700 + k, options={"cmd": cmd})
                for t in range(400):
                    obs, r, term, trunc, _ = env.step(f(obs))
                    if term:
                        break
                    if t % pas == 0:
                        q = env.q().copy()
                        nb_poses += 1
                        for e in c.verifier(q):
                            cas.append(dict(q=q.tolist(), paire=c.paire(e), type=e["type"], dist=e["dist"],
                                            contexte=f"{nom}, commande {cmd}, t={t * 0.02:.2f} s",
                                            points=e["points"].tolist(), a=c.m.geom(e["a"]).name,
                                            b=c.m.geom(e["b"]).name))
    return cas, nb_poses


def resumer(cas):
    """Regroupe par paire de pièces : nombre de cas, pire distance, contextes."""
    g = {}
    for k in cas:
        s = g.setdefault((k["paire"], k["type"]), dict(paire=k["paire"], type=k["type"], n=0, contextes=set(),
                                                       pire=None))
        s["n"] += 1
        s["contextes"].add(k["contexte"].split(",")[0])
        if s["pire"] is None or len(k["points"]) > len(s["pire"]["points"]) or k["dist"] < s["pire"]["dist"]:
            s["pire"] = k
    out = sorted(g.values(), key=lambda s: (s["type"] != "collision", -s["n"]))
    for s in out:
        s["contextes"] = sorted(s["contextes"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default="proto_v5.xml")
    ap.add_argument("--run", default="runs/marche_v11", help="politique de marche à rejouer (dernier checkpoint)")
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--sortie", default="runs/collisions")
    args = ap.parse_args()
    if not os.path.isdir(args.run) and os.path.isdir("runs/marche_v10"):
        args.run = "runs/marche_v10"
    os.makedirs(args.sortie, exist_ok=True)
    c = Collisions(args.xml)
    print(f"{len(c.geoms)} pièces, {len(c.paires)} paires testées")

    t0 = time.time()
    base = []
    for nom, q in poses_reference().items():
        for e in c.verifier(q):
            base.append(dict(q=q.tolist(), paire=c.paire(e), type=e["type"], dist=e["dist"], contexte=f"pose {nom}",
                             points=e["points"].tolist(), a=c.m.geom(e["a"]).name, b=c.m.geom(e["b"]).name))
    print(f"poses de référence : {len(base)} problème(s) [{time.time() - t0:.0f} s]")

    t0 = time.time()
    bal, plages = balayages(c, *( (3.0, 6.0) if args.rapide else (1.0, 3.0) ))
    print(f"balayages : {len(bal)} cas [{time.time() - t0:.0f} s]")

    t0 = time.time()
    reel, nb = poses_reelles(c, args.run, pas=8 if args.rapide else 4, essais=1)
    print(f"poses réelles : {nb} poses, {len(reel)} cas [{time.time() - t0:.0f} s]")

    resume = dict(base=resumer(base), balayages=resumer(bal), reel=resumer(reel))

    def alleger(liste, n=20, pts=50):
        """Garde au plus n cas par (paire, type) et pts points par cas (le résumé garde les comptes)."""
        vus, out = {}, []
        for k in liste:
            cle = (k["paire"], k["type"])
            vus[cle] = vus.get(cle, 0) + 1
            if vus[cle] <= n:
                out.append(dict(k, points=k["points"][:pts]))
        return out
    for s in resume.values():
        for x in s:
            x["pire"] = dict(x["pire"], points=x["pire"]["points"][:200])
    rapport = dict(base=alleger(base), balayages=alleger(bal), reel=alleger(reel), plages=plages, resume=resume)
    with open(os.path.join(args.sortie, "rapport.json"), "w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("->", os.path.join(args.sortie, "rapport.json"))
