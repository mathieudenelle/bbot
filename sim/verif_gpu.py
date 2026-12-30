"""
verif_gpu.py — le simulateur GPU donne-t-il la même marche que MuJoCo sur CPU ? Même politique, mêmes tests, robots randomisés.

  python verif_gpu.py --zip runs/marche_gpu/best_model.zip            # sur le GPU
  python verif_gpu.py --zip ... --device cpu --n 48                   # sans GPU (lent)
"""
import argparse

import marche_gpu as MG                                      # en premier (fixe le modèle)
import numpy as np
import torch

import marche_rapide as MR

V = MG.V
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=256, help="robots GPU par type")
    ap.add_argument("--cpu", type=int, default=12, help="essais CPU par type")
    ap.add_argument("--diff", type=float, default=0.7)
    ap.add_argument("--pas", type=int, default=400)
    ap.add_argument("--types", nargs="+", default=["plat", "marches_d", "pente_d", "mixte"])
    a = ap.parse_args()
    from postures import Acteur
    act = Acteur(a.zip)
    W = [(torch.tensor(w, device=a.device), torch.tensor(b, device=a.device)) for w, b in act.W]
    mu, isd = torch.tensor(act.mu, device=a.device), torch.tensor(act.isd, device=a.device)

    def agir(o):
        x = ((o[:, :len(mu)] - mu) * isd).clamp(-10, 10)
        for w, b in W[:-1]:
            x = torch.nn.functional.elu(x @ w + b)
        return x @ W[-1][0] + W[-1][1]

    k = len(a.types)
    env = MG.MarcheGPU(a.n * k, a.device, variantes=16 if a.device == "cpu" else 64, dr=True, poussees=False)
    env.fixe = torch.tensor([0.12, 0.0, 0.0], device=a.device)
    env.typ[:] = torch.tensor([MG.TYPES.index(t) for t in a.types], device=a.device).repeat_interleave(a.n)
    env.diff[:] = a.diff
    o = env.reset(torch.arange(env.n, device=env.dev), terrain=True)
    vif, S, nb, O = torch.ones(env.n, dtype=torch.bool, device=env.dev), {}, torch.zeros(k, device=env.dev), []
    fait = torch.zeros(env.n, device=env.dev)
    for t in range(a.pas):
        avant = env.fait.clone()
        o, r, tombe, fin, _, T = env.step(agir(o))
        fait = torch.where(vif & ~fin, env.fait, torch.where(vif, avant, fait))
        for c, x in T.items():
            S[c] = S.get(c, 0) + (x * vif).reshape(k, a.n).sum(1)
        nb += vif.reshape(k, a.n).sum(1)
        O.append(o[vif][:64].mean(0))
        vif &= ~tombe
    gpu = {c: (x / nb).cpu().numpy() for c, x in S.items()}
    e, res, OC = MR.MarcheEnvRapide(dr=True, niveau_poussee=0.0), {}, []
    e.lancer_poussee = lambda f, g: None
    for j, typ in enumerate(a.types):
        ch, fa, SC, m = [], [], {}, 0
        for g in range(a.cpu):
            o, _ = e.reset(seed=7000 + g, options=dict(terrain=(typ, a.diff), cmd=(0.12, 0.0, 0.0)))
            for t in range(a.pas):
                o, _, te, tr, info = e.step(np.clip(act(o), -1, 1))
                OC.append(o)
                m += 1
                for c, x in info["termes"].items():
                    SC[c] = SC.get(c, 0.0) + float(x)
                if te or tr:
                    break
            ch.append(te)
            fa.append(e.fait / (0.12 * 0.02 * a.pas))
        s = slice(j * a.n, (j + 1) * a.n)
        fg = fait[s].cpu().numpy() / (0.12 * 0.02 * a.pas)
        print(f"{typ:9s} chutes GPU {100 * float((~vif[s]).float().mean()):3.0f} % CPU {100 * np.mean(ch):3.0f} % | vitesse obtenue GPU "
              f"{fg.mean():.2f} ± {fg.std() / a.n ** 0.5:.2f} CPU {np.mean(fa):.2f} ± {np.std(fa) / a.cpu ** 0.5:.2f}")
        print("          " + " ".join(f"{c} {gpu[c][j]:+.2f}/{SC.get(c, 0) / m:+.2f}" for c in MG.TERMES))
    d = np.abs(torch.stack(O).mean(0).cpu().numpy() - np.mean(OC, 0)) / (np.std(OC, 0) + 1e-3)
    print("observations : plus gros écarts de moyenne (en écarts-types)", [(int(i), round(float(d[i]), 2)) for i in np.argsort(-d)[:8]])
    print("débordements : contacts max", int(env.N.nacon[0]), "/", env.N.dw.naconmax, " contraintes max", int(env.N.nefc.max()), "/ 96")
