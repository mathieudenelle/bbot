"""
demos_pas.py — génère des DÉMONSTRATIONS DE PAS DE RATTRAPAGE pour l'équilibre (equilibre_env_v4).

Pour chaque poussée (direction x force), une optimisation directe (CMA-ES) cherche une CORRECTION ajoutée aux
actions de la politique de base pendant les 0,5 s qui suivent la poussée (6 points de passage, interpolés), puis
rend la main à la politique. But : rester debout 2,5 s et finir calme. Partir de la politique (correction nulle)
garde ses gestes quand elle s'en sort déjà seule.
Chaque démonstration réussie est rejouée avec d'autres départs (graines) ; on garde celles qui tiennent.
Seules les directions de 0 à 180° sont calculées : les autres s'obtiennent par miroir (fait à l'imitation).

Usage (depuis sim/) :
  python demos_pas.py --base runs/equilibre_v3/ppo_30000000_steps.zip --out runs/demos_pas
  python demos_pas.py ... --part 0/2     # moitié des cas (pour lancer 2 calculs en parallèle)
Sortie : un .npz par cas (observations brutes, actions, réussite) + resume.txt
"""
import argparse
import os
import pickle
import time

import cma
import numpy as np
from stable_baselines3 import PPO

import equilibre_env_v4 as E

NK, PAS_K = 6, 5                 # 6 points de passage, un toutes les 0,1 s
FENETRE = (NK - 1) * PAS_K       # 25 pas = 0,5 s de correction
DUREE = 125                      # 2,5 s après la poussée
DIRECTIONS = np.arange(0, 181, 22.5)
FORCES = [4.5, 6.0, 7.0]
GRAINES_VARIANTES = [1, 2, 3, 4, 5]


def charger(base):
    m = PPO.load(base, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    pkl = base.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")
    vn = pickle.load(open(pkl, "rb"))
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)

    def pol(o):
        return m.predict(np.clip((o - mu) / sd, -10, 10).astype(np.float32), deterministic=True)[0]
    return pol


def rejouer(pol, x, F, ang, graine, garder=False):
    """Retourne (coût, réussite, données). x = correction (NK x 10) avant tanh."""
    corr = 0.8 * np.tanh(np.asarray(x).reshape(NK, 10))
    e = E.MarcheEnv(dr=False, poussees_auto=False)
    obs, _ = e.reset(seed=graine)
    for t in range(50):
        obs, _, term, _, _ = e.step(pol(obs))
    R = e.d.xmat[e.torse].reshape(3, 3)
    f = R @ np.array([F * np.cos(ang), F * np.sin(ang), 0.0])
    f[2] = 0.0
    O, A = [], []
    for t in range(DUREE):
        e.d.xfrc_applied[e.torse, :3] = f if t < 5 else 0.0
        a = pol(obs)
        if t < FENETRE:
            k = t / PAS_K
            i = int(k)
            u = k - i
            a = np.clip(a + (1 - u) * corr[i] + u * corr[min(i + 1, NK - 1)], -1.0, 1.0)
        if garder:
            O.append(obs.copy())
            A.append(a.copy())
        obs, _, term, _, _ = e.step(a)
        if term:
            return -(t + 1) + 100.0 * min(e.distance_capture(), 0.2), False, (O, A)
    v = float(np.linalg.norm(e.d.qvel[:2]))
    cout = -DUREE - 10.0 * (1.0 - min(1.0, 20.0 * e.distance_capture())) + 2.0 * v + 0.002 * float(np.sum(corr ** 2))
    return cout, True, (O, A)


def optimiser(pol, F, ang):
    c0, ok0, _ = rejouer(pol, np.zeros(NK * 10), F, ang, 0)
    if ok0:
        return np.zeros(NK * 10), True, 1
    es = cma.CMAEvolutionStrategy(np.zeros(NK * 10), 0.6, {"popsize": 16, "maxiter": 40, "verbose": -9, "seed": 1})
    meilleur = (c0, np.zeros(NK * 10), False)
    while not es.stop():
        X = es.ask()
        res = [rejouer(pol, x, F, ang, 0) for x in X]
        es.tell(X, [r[0] for r in res])
        for x, r in zip(X, res):
            if r[0] < meilleur[0]:
                meilleur = (r[0], np.array(x), r[1])
        if meilleur[2] and meilleur[0] < -DUREE - 8:      # tenu et fin calme : assez bon
            break
    return meilleur[1], meilleur[2], es.result.evaluations


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/equilibre_v3/ppo_30000000_steps.zip")
    ap.add_argument("--out", default="runs/demos_pas")
    ap.add_argument("--part", default="0/1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pol = charger(args.base)
    k, n = (int(v) for v in args.part.split("/"))
    cas = [(F, d) for F in FORCES for d in DIRECTIONS][k::n]
    for F, d in cas:
        t0 = time.time()
        x, ok, nev = optimiser(pol, F, np.radians(d))
        O, A, graines = [], [], []
        if ok:
            for g in [0] + GRAINES_VARIANTES:
                _, ok_g, (o, a) = rejouer(pol, x, F, np.radians(d), g, garder=True)
                if ok_g:
                    O += o[:FENETRE + 25]                    # fenêtre corrigée + 0,5 s de reprise par la politique
                    A += a[:FENETRE + 25]
                    graines.append(g)
        nom = f"F{F:.1f}_d{d:05.1f}"
        np.savez(os.path.join(args.out, nom + ".npz"), obs=np.array(O), act=np.array(A), ok=ok, x=x,
                 graines=np.array(graines))
        ligne = (f"{nom} : {'RÉUSSI' if ok else 'échec'} ({nev} essais, tenu sur {len(graines)}/6 départs, "
                 f"{len(O)} exemples) [{time.time() - t0:.0f} s]")
        print(ligne, flush=True)
        with open(os.path.join(args.out, "resume.txt"), "a", encoding="utf-8") as f:
            f.write(ligne + "\n")
