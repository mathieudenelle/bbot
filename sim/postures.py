"""
postures.py — recherche directe de gestes (ES) puis distillation dans l'acteur.

Quand le gradient de PPO n'est plus que du bruit, on explore autrement : une petite CORRECTION de l'action, à 21 coefficients,
la même pour les deux jambes, est jouée sur des traversées entières et améliorée par CMA-ES (sans gradient) :
    correction(articulation) = [1, inclinaison, vitesse de tangage, cos(phase), sin(phase), retard genou, retard cheville] . theta
                                                                                                   (hanche, genou, cheville)
26/12 : une correction réglée pour UN terrain n'est apprise qu'à ~30 % (robot aveugle : il ne reconnaît pas le terrain, même
avec 1 s de mémoire). On cherche donc des réflexes valables PARTOUT ; les retards consigne - position sentent un pied qui bute.
"""
import json
import sys
import time
from multiprocessing import Pool

import marche_rapide as MR                                   # en premier (fixe le modèle à sol en relief)
import numpy as np

V = MR.V
ARTIC = ("hanche_tangage", "genou", "cheville")
N_THETA = 7 * len(ARTIC)


class Acteur:
    """Réseau de l'acteur en numpy (déterministe)."""

    def __init__(self, z):
        import pickle
        import torch
        from stable_baselines3 import PPO
        from train_marche_v17 import SANS_LR, vecnorm
        torch.set_num_threads(1)
        pol = PPO.load(z, device="cpu", custom_objects=SANS_LR).policy
        with open(vecnorm(z), "rb") as f:
            vn = pickle.load(f)
        n = V.N_ACTEUR
        self.mu = vn.obs_rms.mean[:n].astype(np.float32)
        self.isd = (1 / np.sqrt(vn.obs_rms.var[:n] + vn.epsilon)).astype(np.float32)
        c = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
        self.W = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in c]

    def __call__(self, o):
        x = np.clip((o[:len(self.mu)] - self.mu) * self.isd, -10, 10)
        for w, b in self.W[:-1]:
            x = x @ w + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x @ self.W[-1][0] + self.W[-1][1]


_e, _a = {}, {}


def env_de(dr=True):
    if dr not in _e:
        _e[dr] = MR.MarcheEnvRapide(dr=dr, niveau_poussee=0.0)
        _e[dr].lancer_poussee = lambda f, a: None
        noms = [_e[dr].noms[i] for i in _e[dr].i_jambes]
        _e["idx"] = np.array([[noms.index(f"{a}_{c}") for a in ARTIC] for c in "GD"])
    return _e[dr]


def correction(o, theta):
    """theta (3, 7) ; ne dépend que de ce que voit l'acteur."""
    out, idx = np.zeros(10), _e["idx"]
    s, c, f = o[39], o[40], min(max(o[36] / 0.6, 0.0), 1.0)  # réglée à 0,12 m/s en avant, nulle à l'arrêt et en arrière
    if f == 0.0:
        return out
    for k, sg in ((0, 1.0), (1, -1.0)):                      # jambe droite : demi-cycle de décalage
        out[idx[k]] = f * theta @ np.array([1.0, 3 * o[0], o[4], sg * c, sg * s, 5 * o[42 + idx[k][1]], 5 * o[42 + idx[k][2]]])
    return out


def jouer(z, theta, typ, diff, graine, vx=0.12, n=400, garder=None):
    if z not in _a:
        while len(_a) > 2:
            _a.pop(next(iter(_a)))
        _a[z] = Acteur(z)
    a, e = _a[z], env_de()
    o, _ = e.reset(seed=graine, options=dict(terrain=(typ, diff), cmd=(vx, 0.0, 0.0)))
    for t in range(n):
        u = a(o)
        if theta is not None:
            u = u + correction(o, theta)
        if garder is not None:
            garder.append((o[:V.N_ACTEUR].copy(), u))
        o, _, te, tr, _ = e.step(np.clip(u, -1, 1))
        if te or tr:
            break
    return max(0.0, e.fait) / (vx * V.V13.CTRL_DT * n), bool(te), (t + 1) / n


def points(r):
    """Ne pas tomber et avancer, à la vitesse demandée ; rester planté devant l'obstacle ne rapporte rien."""
    part, tombe, _ = r
    return min(part, 1.0) - max(0.0, part - 1.1) - (0.8 if tombe else max(0.0, 0.5 - part))


def _note(j):
    z, x, cas = j
    return float(np.mean([points(jouer(z, None if x is None else x.reshape(3, -1), *c)) for c in cas]))


def comparer(p, z, theta, cas_types, g0, n):
    """Mêmes terrains et mêmes robots avec et sans la correction : (gain, erreur type, avant, après)."""
    cas = [(t, d, g0 + i) for i, (t, d) in enumerate(cas_types * -(-n // len(cas_types)))]
    r = p.starmap(jouer, [(z, th, *c) for th in (None, theta) for c in cas], 2)
    k, q = len(cas), np.array([points(x) for x in r])
    g = q[k:] - q[:k]
    res = [(float(np.mean([x[0] for x in a])), 100 * (1 - float(np.mean([x[1] for x in a])))) for a in (r[:k], r[k:])]
    return float(g.mean()), float(g.std() / np.sqrt(k)), *res


def bilan(p, z, theta, typ, diff, g0, n):
    r = p.starmap(jouer, [(z, theta, typ, diff, g0 + g) for g in range(n)], 2)
    return float(np.mean([x[0] for x in r])), 100 * (1 - float(np.mean([x[1] for x in r])))


def chercher(p, z, cas_types, duree_s, x0=None, sigma=0.04, pop=16, par=8, graine=1, quand=None):
    """CMA-ES ; terrains et robots NOUVEAUX à chaque génération (les mêmes pour tous les candidats)."""
    n = N_THETA
    mu = pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    me = 1 / (w ** 2).sum()
    cs, cc = (me + 2) / (n + me + 5), (4 + me / n) / (n + 4 + 2 * me / n)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    cmu = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    ds, chi = 1 + cs, np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, C, ps, pc = np.zeros(n) if x0 is None else x0.copy(), np.eye(n), np.zeros(n), np.zeros(n)
    r, t0, k = np.random.default_rng(graine), time.time(), 0
    while time.time() - t0 < duree_s:
        D, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D, 1e-12))
        Y = (r.standard_normal((pop, n)) * D) @ B.T
        cas = [(t, d, 100_000 + 1000 * k + i) for i, (t, d) in enumerate(cas_types * par)]
        f = np.array(p.map(_note, [(z, m + sigma * y, cas) for y in Y], 1))
        y = Y[np.argsort(-f)[:mu]]
        yw = w @ y
        m = m + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / D))
        h = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (k + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * me) * yw
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (y.T * w) @ y
        sigma *= float(np.exp(min(0.5, cs / ds * (np.linalg.norm(ps) / chi - 1))))
        k += 1
        if quand and quand(k, f, sigma):
            break
    return m, k


# ====================================================================== distillation
def _episodes(j):
    """Joue `eleve` sur des épisodes ordinaires (commandes, terrains, poussées au hasard) ; étiquettes du maître."""
    eleve, maitre, thetas, niveaux, graine, n, force = j
    if "col" not in _e:
        _e["col"] = MR.MarcheEnvRapide(dr=True, niveau=1.0, n_envs=1)
        env_de()
    e, r = _e["col"], np.random.default_rng(graine)
    e.regler_niveaux(niveaux)
    O, A = np.empty((n, V.N_ACTEUR), np.float32), np.empty((n, 10), np.float32)
    lent, fini = np.zeros(10), True
    for t in range(n):
        if fini:
            cor = [k for k in thetas if k != "tout"]
            if cor and r.random() < force:                   # moitié du temps : les terrains corrigés, tout droit
                typ = cor[r.integers(len(cor))]
                d = min(1.0, thetas[typ][1] * r.uniform(0.3, 1.1))
                o, _ = e.reset(seed=int(r.integers(1 << 30)), options=dict(terrain=(typ, d), cmd=(r.uniform(0.06, 0.15), 0.0, 0.0)))
            else:
                o, _ = e.reset(seed=int(r.integers(1 << 30)))
        O[t] = o[:V.N_ACTEUR]
        u = maitre(o)
        if e.typ in thetas:                                  # proportionnelle au relief : le réseau la déduit de l'inclinaison
            th, d0 = thetas[e.typ]
            u = u + min(1.0, e.diff / d0) * correction(o, th)
        if "tout" in thetas:
            u = u + correction(o, thetas["tout"][0])
        A[t] = u
        lent = 0.96 * lent + 0.28 * r.standard_normal(10)
        o, _, a, b, _ = e.step(np.clip(eleve(o) + 0.05 * lent, -1, 1))
        fini = a or b
    return O, A


def distiller(p, z, thetas, niveaux, sortie, tours=3, n=40_000, blocs=16, force=0.5, epoques=6, graine=0, lr=3e-4):
    """DAgger : l'élève joue, le maître (ancien réseau + corrections) étiquette. thetas : {terrain: (theta 3x7, difficulté)}."""
    import copy
    import os
    import shutil
    import torch
    from stable_baselines3 import PPO
    from train_marche_v17 import SANS_LR, vecnorm
    PS = V.PS
    modele = PPO.load(z, device="cpu", custom_objects=SANS_LR)
    maitre, pol = Acteur(z), modele.policy
    eleve = copy.deepcopy(maitre)
    torch.set_num_threads(os.cpu_count() or 1)
    net = torch.nn.Sequential(*pol.mlp_extractor.policy_net, pol.action_net)
    po, so = PS.TABLES_O[V.N_TOTAL]
    po, so = po[:V.N_ACTEUR], so[:V.N_ACTEUR]
    X, Y = [], []
    for t in range(tours):
        d = p.map(_episodes, [(eleve, maitre, thetas, niveaux, graine + 100 * t + i, n // blocs, force) for i in range(blocs)], 1)
        for o, a in d:
            X += [o, o[:, po] * so]                          # chaque exemple et son miroir gauche/droite
            Y += [a, a[:, PS.PERM_A] * PS.SIGNE_A]
        x = torch.from_numpy(np.clip((np.concatenate(X) - maitre.mu) * maitre.isd, -10, 10))
        y = torch.from_numpy(np.concatenate(Y).astype(np.float32))
        pas = epoques * (len(x) // 1024)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pas, lr * 0.05)
        som = 0.0
        for k in range(pas):
            i = torch.randint(len(x), (1024,))
            perte = ((net(x[i]) - y[i]) ** 2).mean()
            opt.zero_grad()
            perte.backward()
            opt.step()
            plan.step()
            som = 0.98 * som + 0.02 * perte.item()
        c = [m for m in net if isinstance(m, torch.nn.Linear)]
        eleve.W = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in c]
    torch.set_num_threads(1)
    modele.save(sortie)
    shutil.copy(vecnorm(z), vecnorm(sortie))
    return som ** 0.5
