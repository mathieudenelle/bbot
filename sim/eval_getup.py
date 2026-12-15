"""
eval_getup.py — comparer des politiques de relevage sur les MÊMES chutes.

Pour chaque politique : N chutes (ventre / dos / côté au hasard, mêmes graines pour toutes),
7 s maximum, puis :
  - réussite : posture « debout » (critère de la récompense) tenue 0,5 s d'affilée
  - temps pour se relever (début de ces 0,5 s), sur les réussites
  - couple max d'un servo pendant l'épisode (le vrai STS3215 doit le supporter)
  - choc max tête/torse contre le sol (N) ; couché immobile = 5-7 N, chute franche = 40-100 N
  - au repos (une fois debout) : vitesse articulaire moyenne (vibration) et % du temps avec un servo > 1,5 N·m

  --dr : robots tirés au hasard (masses, frottements, servos, latence, bruit capteurs, poussées)

Usage (depuis sim/) :
  python eval_getup.py --run runs/getup_v4_repos --run runs/getup_libre
  python eval_getup.py --run runs/getup_libre --n 200
  python eval_getup.py --run runs/getup_libre/ppo_12000000_steps.zip     # checkpoint précis
  python eval_getup.py --run runs/getup_robuste --dr                      # robustesse
"""
import argparse
import glob
import os
import re

import numpy as np

import getup_env
from getup_env import GetupEnv

DUREE = 350            # pas de 20 ms -> 7 s, identique pour toutes les politiques
TENUE = 25             # 25 pas = 0,5 s debout d'affilée = réussite
CHUTES = ("ventre", "dos", "aleatoire")


def checkpoint(chemin):
    """Dossier de run -> (modèle .zip, stats .pkl) du dernier checkpoint ; ou un .zip précis."""
    if chemin.endswith(".zip"):
        zp = chemin
    elif os.path.exists(os.path.join(chemin, "final.zip")):
        zp = os.path.join(chemin, "final.zip")
    else:
        zips = glob.glob(os.path.join(chemin, "ppo_*_steps.zip"))
        if not zips:
            raise FileNotFoundError(f"aucun checkpoint dans {chemin}")
        zp = max(zips, key=lambda p: int(re.search(r"ppo_(\d+)_steps", p).group(1)))
    if zp.endswith("final.zip"):
        pkl = os.path.join(os.path.dirname(zp), "vecnormalize.pkl")
    else:
        pkl = zp.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
    return zp, pkl


def charger(chemin, dr=False):
    """Renvoie une fonction obs -> action (déterministe), avec la normalisation du run."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    zp, pkl = checkpoint(chemin)
    vn = VecNormalize.load(pkl, DummyVecEnv([lambda: GetupEnv(dr=dr)]))
    vn.training = False
    model = PPO.load(zp, device="cpu")
    print(f"  {chemin} -> {zp}")
    return lambda obs: model.predict(vn.normalize_obs(obs), deterministic=True)[0]


def evaluer(env, politique, n, graine0=1000):
    reussites, temps, couples, chocs = [], [], [], []
    vib, satur = [], []                   # pas au repos : |vitesse articulaire| moyenne, servo > 1,5 N·m
    for i in range(n):
        depart = CHUTES[i % len(CHUTES)]
        obs, _ = env.reset(seed=graine0 + i, options={"depart": depart})
        serie, t_debout, couple_max, choc_max = 0, None, 0.0, 0.0
        for t in range(DUREE):
            obs, r, term, trunc, info = env.step(politique(obs))
            couple_max = max(couple_max, float(np.max(np.abs(env.d.actuator_force))))
            choc_max = max(choc_max, env.f_choc)
            if info["termes"]["debout"] > 0:
                if t_debout is not None:          # déjà relevé : mesures au repos
                    vib.append(float(np.mean(np.abs(env.dq()))))
                    satur.append(float(np.max(np.abs(env.d.actuator_force)) > 1.5))
                serie += 1
                if serie == TENUE:
                    t_debout = (t - TENUE + 1) * 0.02
            else:
                serie = 0
        reussites.append(t_debout is not None)
        if t_debout is not None:
            temps.append(t_debout)
        couples.append(couple_max)
        chocs.append(choc_max)
    return np.array(reussites), np.array(temps), np.array(couples), np.array(chocs), np.array(vib), np.array(satur)


def resume(nom, reussites, temps, couples, chocs, vib, satur):
    taux = 100 * reussites.mean()
    t = f"{np.mean(temps):.2f} s (médiane {np.median(temps):.2f})" if len(temps) else "—"
    print(f"{nom:<28} réussite {taux:5.1f} %   temps moyen {t}   "
          f"couple max moyen {couples.mean():.2f} N·m (pire {couples.max():.2f})")
    print(f"{'':<28} choc tête/torse : moyen {chocs.mean():.0f} N, pire {chocs.max():.0f} N, "
          f"> 30 N dans {100 * (chocs > 30).mean():.0f} % des relevages")
    if len(vib):
        print(f"{'':<28} au repos : vitesse articulaire moyenne {vib.mean():.3f} rad/s (vibration), "
              f"servo > 1,5 N·m {100 * satur.mean():.0f} % du temps")
    par = "   ".join(f"{d} {100 * reussites[i::len(CHUTES)].mean():.0f} %" for i, d in enumerate(CHUTES))
    print(f"{'':<28} par départ : {par}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="dossier de run ou checkpoint .zip ; répéter --run pour comparer")
    ap.add_argument("--n", type=int, default=100, help="nombre de chutes par politique")
    ap.add_argument("--dr", action="store_true", help="robots randomisés + poussées (test de robustesse)")
    args = ap.parse_args()

    getup_env.EP_LEN = DUREE + 1          # pas de troncature avant la fin de l'évaluation
    env = GetupEnv(dr=args.dr)
    print(f"Évaluation : {args.n} chutes, {DUREE * 0.02:.0f} s max, réussite = debout tenu {TENUE * 0.02:.1f} s"
          + ("   [ROBOTS RANDOMISÉS + POUSSÉES]" if args.dr else ""))
    for chemin in args.run:
        pol = charger(chemin, args.dr)
        resume(os.path.basename(os.path.normpath(chemin)), *evaluer(env, pol, args.n))
