"""
eval_marche.py — vitesses RÉELLEMENT obtenues par une politique de marche, commande par commande.

Pour chaque commande : 3 essais de 10 s (politique déterministe), vitesse moyenne sur les 8 dernières
secondes (dans le repère du robot), temps pieds en l'air, chutes.

Usage (depuis sim/) :
  python eval_marche.py --run runs/marche_v6                 # meilleur modèle (sinon dernier checkpoint)
  python eval_marche.py --run runs/marche_v6 --dernier       # dernier checkpoint
  python eval_marche.py --run runs/marche_v6 --dr            # robots randomisés + poussées
"""
import argparse
import pickle

import numpy as np
from stable_baselines3 import PPO

import choix_env
MarcheEnv = choix_env.module_depuis_argv().MarcheEnv     # marche_env ou marche_env_v14 selon le run
from voir_marche import choisir

COMMANDES = [(0.0, 0.0, 0.0), (0.08, 0.0, 0.0), (0.15, 0.0, 0.0), (0.20, 0.0, 0.0), (-0.08, 0.0, 0.0),
             (0.0, 0.05, 0.0), (0.0, -0.05, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, -0.5), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.10, 0.0, 0.4), (0.15, 0.0, -0.5), (0.03, 0.0, 0.0)]


def cap(env):
    R = env.d.xmat[env.torse].reshape(3, 3)
    return np.arctan2(R[1, 0], R[0, 0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/marche_v12")
    ap.add_argument("--dernier", action="store_true")
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--essais", type=int, default=3)
    ap.add_argument("--poussees", action="store_true", help="test de poussée à l'arrêt (robot nominal)")
    ap.add_argument("--arret", action="store_true", help="test d'arrêt après marche (robot nominal)")
    args = ap.parse_args()

    z, pkl = choisir(args.run, meilleur=not args.dernier)
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    with open(pkl, "rb") as f:
        vn = pickle.load(f)
    print("politique :", z)
    env = MarcheEnv(dr=args.dr)

    print(f"{'commande vx vy wz':>22} | {'obtenu vx':>9} {'vy':>6} {'wz':>6} | air  chutes | pied D devant G (mm)")
    for cmd in COMMANDES:
        res, chutes, airs, decal = [], 0, [], []
        for k in range(args.essais):
            obs, _ = env.reset(seed=500 + k, options={"cmd": cmd})
            air, n = 0, 0
            for t in range(500):
                if t == 100:
                    p0 = env.d.qpos[0:2].copy()
                    R0 = env.d.xmat[env.torse].reshape(3, 3)
                    caps = []
                    vloc = []
                o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
                a, _ = model.predict(o.astype(np.float32), deterministic=True)
                obs, r, term, trunc, _ = env.step(a)
                if t >= 100:
                    caps.append(cap(env))
                    vloc.append(env.vitesse_locale()[0])      # vitesse dans le repère du robot, à chaque instant
                    air += (~env.contacts_pieds()).sum()
                    Rt = env.d.xmat[env.torse].reshape(3, 3)
                    fx = [(Rt.T @ (env.d.geom_xpos[g] - env.d.qpos[0:3]))[0] for g in env.geoms_pieds]
                    decal.append(fx[1] - fx[0])
                    n += 2
                if term:
                    chutes += 1
                    break
            if t >= 400:
                duree = (t - 99) * 0.02
                d = env.d.qpos[0:2] - p0
                c = np.arctan2(R0[1, 0], R0[0, 0])
                vx, vy = np.mean(vloc, axis=0)               # juste aussi en virage (trajectoire en arc)
                caps = np.unwrap(caps)                      # angle cumulé (pas de bouclage à ±π)
                wz = (caps[-1] - caps[0]) / duree
                res.append((vx, vy, wz))
                airs.append(air / max(n, 1))
        if res:
            m = np.mean(res, axis=0)
            print(f"{cmd[0]:+6.2f} {cmd[1]:+6.2f} {cmd[2]:+6.2f}   | {m[0]:+9.3f} {m[1]:+6.3f} {m[2]:+6.2f} | "
                  f"{np.mean(airs):.2f}  {chutes}/{args.essais}   | {1000 * np.mean(decal):+5.0f}")
        else:
            print(f"{cmd[0]:+6.2f} {cmd[1]:+6.2f} {cmd[2]:+6.2f}   |   (chute à chaque essai)          {chutes}/{args.essais}")

    if args.poussees:
        def politique(o):
            o = np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
            return model.predict(o.astype(np.float32), deterministic=True)[0]

        def tient(F, ang, seed):
            e = MarcheEnv(dr=False)
            obs, _ = e.reset(seed=seed, options={"cmd": (0.0, 0.0, 0.0)})
            for t in range(60):
                obs, _, term, _, _ = e.step(politique(obs))
            pas = 0
            for t in range(250):
                e.d.xfrc_applied[e.torse, :3] = [F * np.cos(ang), F * np.sin(ang), 0.0] if t < 5 else 0.0
                obs, _, term, _, _ = e.step(politique(obs))
                pas += int((~e.contacts_pieds()).any())
                if term:
                    return False, pas
            return True, pas
        print("\npoussée max encaissée à l'arrêt (0,1 s sur le torse, 2 essais ; sans politique : ~3,5 N avant/arrière, ~9 N côté)")
        for nom, ang in (("avant", 0.0), ("arrière", np.pi), ("gauche", np.pi / 2), ("droite", -np.pi / 2)):
            F, pas_max = 0.0, 0
            while F < 15:
                res = [tient(F + 0.5, ang, s) for s in range(2)]
                if not all(ok for ok, _ in res):
                    break
                F += 0.5
                pas_max = max(p for _, p in res)
            print(f"  {nom:8} {F:4.1f} N   (pas avec un pied levé au dernier palier : {pas_max})")

    if args.arret:
        def pol_a(o):
            o = np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
            return model.predict(o.astype(np.float32), deterministic=True)[0]
        print("\narrêt après 5 s de marche (robot nominal) : temps avant immobilité (|dq| < 0,15 rad/s), "
              "rattrapage, agitation résiduelle")
        for vit in ((0.08, 0, 0), (0.2, 0, 0), (0, 0.05, 0), (0, 0, 0.8)):
            e = MarcheEnv(dr=False)
            obs, _ = e.reset(seed=3, options={"cmd": vit})
            for t in range(250):
                obs, _, term, _, _ = e.step(pol_a(obs))
            e.fixe = (0.0, 0.0, 0.0)
            e.cmd = np.zeros(3)
            dq, ratt = [], 0
            for t in range(300):
                obs, _, term, _, _ = e.step(pol_a(obs))
                if term:
                    break
                dq.append(np.abs(e.dq()).mean())
                ratt += int(getattr(e, "rattrapage", 0) > 0)
            dq = np.array(dq)
            calme = next((i for i in range(len(dq)) if dq[i:].max() < 0.15), None)
            print(f"  après {str(vit):16} : {'CHUTE' if term else ('immobile en %.1f s' % (calme * 0.02) if calme is not None else 'pas immobile en 6 s')}"
                  f" | rattrapage {100 * ratt / max(len(dq), 1):.0f} % | |dq| final {dq[-50:].mean():.2f} rad/s")

