"""
train_marche_gpu.py — entraînement de la marche sur GPU : milliers de robots en parallèle (marche_gpu.py), même PPO que la version CPU
(acteur-critique asymétrique, perte miroir, pas adapté à la KL), à partir du meilleur modèle de marche.

  python train_marche_gpu.py --banc                                  # mesure la vitesse et choisit le nombre de robots (2-5 min)
  python train_marche_gpu.py --heures 8 --out runs/marche_gpu        # --auto : reprend où il en était
  touch runs/marche_gpu/STOP                                         # finir avant l'heure

L'apprentissage tourne sur le GPU ; pendant ce temps le processeur fait passer l'EXAMEN de la marche v17 à chaque modèle, dans le MuJoCo
d'origine (autre moteur de contact, robots et terrains jamais vus) : c'est lui, jamais la récompense, qui choisit best_model.
Fichiers identiques à ceux du CPU (ppo_N_steps.zip + ppo_vecnormalize_N_steps.pkl) : viewers, examens et export vers le Pi inchangés.
"""
import argparse
import copy
import glob
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time

import marche_gpu as MG                                      # en premier : fixe le modèle
import numpy as np
import torch
from torch import nn

import politique_asym                                        # noqa: F401  (classes contenues dans les zips)
import politique_sym as PS
from stable_baselines3 import PPO
from train_getup_v4 import vecnorm_de
from train_marche_v17 import SANS_LR, phrase, tester, vecnorm

V, M = MG.V, 1_000_000
STD, STD_FIN, GAMMA, LAM, CLIP, CIBLE_KL = 0.10, 0.04, 0.99, 0.95, 0.2, 0.01
NA, NO = V.N_ACTEUR, V.N_TOTAL


class Stats:
    """Moyenne et variance courantes (comme RunningMeanStd, sur GPU)."""

    def __init__(self, rms, dev, nmax):
        self.m, self.v = (torch.tensor(np.asarray(x), dtype=torch.float64, device=dev) for x in (rms.mean, rms.var))
        self.c, self.nmax = min(float(rms.count), nmax), nmax

    def ajouter(self, x):
        x = x.double()
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        t, d = self.c + n, m - self.m
        self.v = (self.v * self.c + v * n + d ** 2 * self.c * n / t) / t
        self.m = self.m + d * n / t
        self.c = min(t, self.nmax)


class Agent:
    def __init__(self, zip_, dev):
        self.dev = dev
        self.sb3 = PPO.load(zip_, device="cpu", custom_objects=SANS_LR)            # gabarit : sert à réécrire des zips au même format
        with open(vecnorm(zip_), "rb") as f:
            self.vn = pickle.load(f)
        p = self.sb3.policy
        self.pi = nn.Sequential(copy.deepcopy(p.mlp_extractor.policy_net), copy.deepcopy(p.action_net)).to(dev)
        self.vf = nn.Sequential(copy.deepcopy(p.mlp_extractor.value_net), copy.deepcopy(p.value_net)).to(dev)
        self.log_std = nn.Parameter(p.log_std.detach().clone().to(dev))
        for q in (*self.pi.parameters(), *self.vf.parameters(), self.log_std):
            q.requires_grad_(True)
        self.obs, self.ret = Stats(self.vn.obs_rms, dev, 5e7), Stats(self.vn.ret_rms, dev, 5e7)
        self.opt = torch.optim.Adam([*self.pi.parameters(), *self.vf.parameters(), self.log_std], lr=1e-4, eps=1e-5)
        po, so = PS.TABLES_O[NO]
        self.po, self.so = torch.as_tensor(po, device=dev), torch.as_tensor(so, device=dev)
        self.pa, self.sa = torch.as_tensor(PS.PERM_A, device=dev), torch.as_tensor(PS.SIGNE_A, device=dev)
        self.geler()

    def geler(self):
        self.mu, self.isd = self.obs.m.float(), (1 / torch.sqrt(self.obs.v + self.vn.epsilon)).float()

    def normer(self, o):
        return ((o - self.mu) * self.isd).clamp(-10, 10)

    def sauver(self, z, pas):
        p, c = self.sb3.policy, lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
        p.mlp_extractor.policy_net.load_state_dict(c(self.pi[0]))
        p.action_net.load_state_dict(c(self.pi[1]))
        p.mlp_extractor.value_net.load_state_dict(c(self.vf[0]))
        p.value_net.load_state_dict(c(self.vf[1]))
        p.log_std.data.copy_(self.log_std.detach().cpu())
        self.sb3.num_timesteps = int(pas)
        self.sb3.save(z)
        for r, s in ((self.vn.obs_rms, self.obs), (self.vn.ret_rms, self.ret)):
            r.mean, r.var, r.count = s.m.cpu().numpy(), s.v.cpu().numpy(), s.c
        for k in ("venv", "class_attributes", "returns"):  # retirés par VecNormalize à l'écriture : doivent exister
            self.vn.__dict__.setdefault(k, None)
        with open(vecnorm(z), "wb") as f:
            pickle.dump(self.vn, f)

    def charger_poids(self, z):
        b = Agent(z, self.dev)
        self.pi.load_state_dict(b.pi.state_dict())
        self.vf.load_state_dict(b.vf.state_dict())
        self.log_std.data.copy_(b.log_std.data)
        self.obs, self.ret = b.obs, b.ret
        self.opt.state.clear()
        self.geler()


class Entraineur:
    def __init__(self, ag, env, horizon, lots, epoques, lr, tenu):
        self.a, self.e, self.H, self.lots, self.ep, self.lr, self.tenu = ag, env, horizon, lots, epoques, lr, tenu
        n, d = env.n, env.dev
        self.O = torch.zeros((horizon, n, NO), device=d)
        self.A = torch.zeros((horizon, n, 10), device=d)
        self.LP, self.R, self.D, self.VA = (torch.zeros((horizon, n), device=d) for _ in range(4))
        self.obs = env._obs(neuf=True)
        self.lent = torch.randn((n, 10), device=d)
        self.retour = torch.zeros(n, device=d)

    @torch.no_grad()
    def collecter(self):
        a, e, s = self.a, self.e, {}
        phi = math.exp(-V.V13.CTRL_DT / 0.5)                  # part du bruit tenue ~0,5 s : essaie des gestes, pas des tremblements
        std = a.log_std.exp()
        finis, tous = [], torch.empty_like(self.R)
        for t in range(self.H):
            o = self.O[t] = a.normer(self.obs)
            if t == 0:
                bruts = []
            if t % 4 == 0:
                bruts.append(self.obs)                       # échantillon pour la normalisation
            mu = a.pi(o[:, :NA])
            self.lent = phi * self.lent + math.sqrt(1 - phi * phi) * torch.randn_like(self.lent)
            z = math.sqrt(self.tenu) * self.lent + math.sqrt(1 - self.tenu) * torch.randn_like(self.lent)
            self.A[t] = mu + std * z
            self.LP[t] = (-0.5 * z ** 2 - a.log_std - 0.918938533204673).sum(1)
            self.VA[t] = a.vf(o)[:, 0]
            self.obs, r, tombe, fin, obs_fin, T = e.step(self.A[t])
            self.retour = self.retour * GAMMA + r
            tous[t] = self.retour
            self.retour = torch.where(fin, 0.0, self.retour)
            r = (r / math.sqrt(float(a.ret.v) + 1e-8)).clamp(-10, 10)
            if obs_fin is not None:
                i = e.infos["i"]
                r[i] += GAMMA * a.vf(a.normer(obs_fin))[:, 0] * (~tombe[i])           # temps écoulé : l'épisode aurait continué
                finis.append(e.infos)
            self.R[t], self.D[t] = r, fin.float()
            for k, x in T.items():
                s["rew/" + k] = s.get("rew/" + k, 0) + x.mean() / self.H
        der, g = a.vf(a.normer(self.obs))[:, 0], torch.zeros(e.n, device=e.dev)
        self.ADV = torch.empty_like(self.R)
        for t in reversed(range(self.H)):
            suite = der if t == self.H - 1 else self.VA[t + 1]
            vif = 1.0 - self.D[t]
            g = self.R[t] + GAMMA * suite * vif - self.VA[t] + GAMMA * LAM * vif * g
            self.ADV[t] = g
        self.RET = self.ADV + self.VA
        a.ret.ajouter(tous.reshape(-1))
        b = torch.cat(bruts)
        self.brut = torch.cat([b, b[:, a.po] * a.so])
        return s, finis

    def apprendre(self, gele, lr_max):
        a, S = self.a, {}
        N = self.H * self.e.n
        O, A, LP, ADV, RET = self.O.reshape(N, -1), self.A.reshape(N, -1), self.LP.reshape(N), self.ADV.reshape(N), self.RET.reshape(N)
        for q in (*a.pi.parameters(), a.log_std):
            q.requires_grad_(not gele)
        P = [q for q in (*a.pi.parameters(), *a.vf.parameters(), a.log_std) if q.requires_grad]
        self.lr = min(self.lr, lr_max)
        faits = 0
        for ep in range(self.ep):
            kls = []
            for idx in torch.randperm(N, device=O.device).split(math.ceil(N / self.lots)):
                m, o = len(idx), O[idx]
                oo = torch.cat([o, (o[:, a.po] * a.so)])
                mu, v, ls = a.pi(oo[:, :NA]), a.vf(oo)[:, 0], a.log_std
                lp = (-0.5 * ((A[idx] - mu[:m]) * torch.exp(-ls)) ** 2 - ls - 0.918938533204673).sum(1)
                adv = ADV[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                d = lp - LP[idx]
                ratio = d.exp()
                pg = -torch.min(adv * ratio, adv * ratio.clamp(1 - CLIP, 1 + CLIP)).mean()
                vf = ((RET[idx] - v[:m]) ** 2).mean()
                ecart = mu[:m] - mu[m:][:, a.pa] * a.sa
                sa = (ecart ** 2).mean() + ((ls - ls[a.pa]) ** 2).mean()
                sv = ((v[:m] - v[m:]) ** 2).mean()
                perte = (0.0 if gele else pg + sa) + 0.5 * vf + 0.5 * sv
                for g in a.opt.param_groups:
                    g["lr"] = 3e-4 if gele else self.lr
                a.opt.zero_grad(set_to_none=True)
                perte.backward()
                nn.utils.clip_grad_norm_(P, 1.0)
                a.opt.step()
                kls.append((ratio - 1 - d).mean().detach())
                for k, x in (("train/policy_gradient_loss", pg), ("train/value_loss", vf), ("sym/perte_actions", sa),
                             ("train/clip_fraction", ((ratio - 1).abs() > CLIP).float().mean()),
                             ("sym/ecart_relatif", ecart.abs().mean() / (mu.abs().mean() + 1e-6))):
                    S[k] = S.get(k, 0) + x.detach()
                faits += 1
            kl = float(torch.stack(kls).mean())
            if not gele and kl > 2 * CIBLE_KL:                # pas trop grand : on arrête là et on réduit
                self.lr = max(self.lr / 1.5, 1e-6)
                break
        if not gele and kl < 0.7 * CIBLE_KL:
            self.lr = min(self.lr * 1.15, lr_max)
        S = {k: float(x) / faits for k, x in S.items()}
        S.update({"train/approx_kl": kl, "train/learning_rate": self.lr, "train/std": float(a.log_std.exp().mean()),
                  "train/explained_variance": float(1 - (RET - self.VA.reshape(N)).var() / (RET.var() + 1e-9))})
        a.obs.ajouter(self.brut)                              # après la mise à jour : les états de la collecte gardent leur échelle
        a.geler()
        return S


# ---------------------------------------------------------------------- choix du nombre de robots
def banc(args):
    if not torch.cuda.is_available():
        sys.exit("GPU invisible : vérifier « nvidia-smi » puis torch.cuda.is_available()")
    if args.un:
        n = args.un
        e = MG.MarcheGPU(n, "cuda", variantes=8)
        tr = Entraineur(Agent(args.base, e.dev), e, 24, args.lots, args.epoques, 1e-5, 0.5)
        tr.collecter()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            tr.collecter()
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(3):
            tr.apprendre(False, 1e-5)
        torch.cuda.synchronize()
        libre, total = torch.cuda.mem_get_info()
        print("BANC", json.dumps(dict(n=n, fps=72 * n / (time.time() - t0), sim=72 * n / (t1 - t0), vram=(total - libre) / 1e9)), flush=True)
        return
    res = []
    for n in (1024, 2048, 4096, 6144, 8192, 12288):
        p = subprocess.run([sys.executable, __file__, "--banc", "--un", str(n), "--base", args.base], capture_output=True, text=True)
        l = [x for x in p.stdout.splitlines() if x.startswith("BANC")]
        if not l:
            print(f"{n:6d} robots : échec ({(p.stderr.strip().splitlines() or ['?'])[-1][:160]})", flush=True)
            break
        r = json.loads(l[0][5:])
        res.append(r)
        print(f"{n:6d} robots : {r['fps']:8.0f} pas/s au total (simulation seule {r['sim']:.0f}), {r['vram']:.1f} Go", flush=True)
        if len(res) > 1 and r["fps"] < 1.08 * res[-2]["fps"]:
            break
    if not res:
        sys.exit("aucune mesure réussie")
    top = max(r["fps"] for r in res)
    bon = next(r for r in res if r["fps"] > 0.9 * top)        # le plus petit nombre à 90 % du maximum
    with open("gpu_robots.txt", "w") as f:
        f.write(str(bon["n"]))
    print(f"-> {bon['n']} robots ({bon['fps']:.0f} pas/s ; le processeur seul : ~1 600)")


# ---------------------------------------------------------------------- boucle principale
def main(args):
    from torch.utils.tensorboard import SummaryWriter
    dev, out = args.device, args.out
    if dev == "cuda" and not torch.cuda.is_available():
        sys.exit("GPU invisible : vérifier « nvidia-smi » puis relancer serveur/installer_gpu.sh")
    os.makedirs(out, exist_ok=True)
    etats = sorted(glob.glob(os.path.join(out, "etat_*.pt")), key=lambda p: int(re.search(r"etat_(\d+)", p).group(1))) if args.auto else []
    st = None
    for p in reversed(etats):
        try:
            st = torch.load(p, map_location="cpu", weights_only=False)
            break
        except Exception as x:                                # coupure pendant l'écriture : on prend le précédent
            print("illisible :", p, x)
    base = st["zip"] if st else args.base
    n = args.envs or (int(open("gpu_robots.txt").read()) if os.path.exists("gpu_robots.txt") else 4096)
    print(f"{n} robots, départ {base}", flush=True)
    t0 = time.time()
    env = MG.MarcheGPU(n, dev, variantes=args.variantes, graine=int(time.time()) % 10 ** 6)
    ag = Agent(base, env.dev)
    tr = Entraineur(ag, env, args.horizon, args.lots, args.epoques, args.lr, args.bruit_tenu)
    pas, e = 0, dict(meilleur=-1.0, bon=None, mauvais=0, retours=0)
    lr_max, debut, chauffe = args.lr_max, time.time(), args.chauffe
    if st:
        pas, e, tr.lr, chauffe = st["pas"], st["e"], st["lr"], 0
        lr_max = st["lr_max"]
        ag.opt.load_state_dict(st["opt"])
        env.charger(st["niveaux"])
        env.reset(torch.arange(n, device=env.dev))
        tr.obs = env._obs(neuf=True)
        debut = time.time() - st["ecoule"]
    else:
        ag.ret.c = min(ag.ret.c, 1e6)
        ag.obs.c = min(ag.obs.c, 2e7)
    fin = debut + 3600 * args.heures
    tb = SummaryWriter(os.path.join(out, "tb"))
    examen, dernier, it, chrono, pas0 = None, time.time() if st else 0.0, 0, time.time(), pas
    print(f"prêt en {time.time() - t0:.0f} s, fin dans {(fin - time.time()) / 3600:.1f} h", flush=True)

    def ecrire(txt):
        l = f"{time.strftime('%d/%m %H:%M')} {pas / M:7.1f} M {txt}"
        print("TEST " + l, flush=True)
        with open(os.path.join(out, "tests.txt"), "a", encoding="utf-8") as f:
            f.write(l + "\n")

    def checkpoint():
        z = os.path.join(out, f"ppo_{pas}_steps.zip")
        ag.sauver(z, pas)
        p = os.path.join(out, f"etat_{pas}.pt")
        torch.save(dict(zip=z, pas=pas, e=e, lr=tr.lr, lr_max=lr_max, opt=ag.opt.state_dict(), niveaux=env.etat(), ecoule=time.time() - debut), p + ".tmp")
        os.replace(p + ".tmp", p)
        for x in sorted(glob.glob(os.path.join(out, "etat_*.pt")), key=os.path.getmtime)[:-2]:
            os.remove(x)
        return z

    def lancer(z):
        env_ = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        return z, pas, subprocess.Popen([sys.executable, __file__, "--examen", z, "--essais", str(args.essais), "--procs", str(args.procs)], env=env_)

    def resultat(ex):
        """Note de l'examen CPU -> meilleur modèle ; retour en arrière si ça se dégrade nettement 3 fois de suite."""
        nonlocal lr_max
        z, p, _ = ex
        try:
            with open(z.replace(".zip", ".json"), encoding="utf-8") as f:
                s = json.load(f)
        except OSError:
            ecrire(f"examen de {os.path.basename(z)} raté (voir le journal)")
            return
        ecrire(f"examen CPU {p / M:.1f} M : {s['phrase']}")
        tb.add_scalar("test/note", s["note"], p)
        for k, v in s["detail"].items():
            tb.add_scalar("test/" + k, v, p)
        if s["note"] > e["meilleur"]:
            e.update(meilleur=s["note"], bon=z, mauvais=0)
            import shutil
            shutil.copy(z, os.path.join(out, "best_model.zip"))
            shutil.copy(vecnorm(z), os.path.join(out, "best_vecnormalize.pkl"))
            ecrire("   -> meilleur modèle")
        else:
            e["mauvais"] = e["mauvais"] + 1 if s["note"] < e["meilleur"] - 6 else 0
        if e["mauvais"] >= 3 and e["retours"] < 3:
            ecrire(f"!!! dégradation : retour à {e['bon']}, pas d'apprentissage divisé par 2")
            ag.charger_poids(e["bon"])
            lr_max *= 0.5
            tr.lr = min(tr.lr, lr_max)
            e.update(mauvais=0, retours=e["retours"] + 1)

    while True:
        t = time.time()
        if t - dernier > 60 * args.examen_min:
            dernier = t
            z = checkpoint()
            if examen is None:
                examen = lancer(z)
            if it:
                env.nouvelles_cartes()                        # reliefs neufs, tout le monde repart
                env.reset(torch.arange(n, device=env.dev))
                tr.obs = env._obs(neuf=True)
                tr.retour.zero_()
        if examen and examen[2].poll() is not None:
            resultat(examen)
            examen = None
        if time.time() >= fin or os.path.exists(os.path.join(out, "STOP")) or pas >= args.max_pas:
            break
        doux = min(1.0, max(0.0, (fin - time.time()) / (0.15 * 3600 * args.heures)))      # dernière partie : plus fin, plus calme
        std = STD_FIN + (STD - STD_FIN) * doux
        with torch.no_grad():
            ag.log_std.clamp_(math.log(std), math.log(2.5 * std))
        s, finis = tr.collecter()
        t1 = time.time()
        s.update(tr.apprendre(it < chauffe, lr_max * (0.2 + 0.8 * doux)))
        pas, it = pas + args.horizon * n, it + 1
        if not math.isfinite(s["train/value_loss"]):
            sys.exit("valeurs infinies : arrêt (la relance automatique repart du dernier checkpoint)")
        if finis:
            typ, tombe, diff, part, duree = (torch.cat([f[k] for f in finis]).cpu().numpy() for k in ("typ", "tombe", "diff", "part", "duree"))
            s["rollout/ep_len_mean"], s["rollout/chutes"] = duree.mean(), tombe.mean()
            for i, nom in enumerate(MG.TYPES):
                k = typ == i
                if k.any():
                    s[f"terrain/sans_chute_{nom}"] = 1 - tombe[k].mean()
                    if np.isfinite(part[k]).any():
                        s[f"terrain/part_{nom}"] = np.nanmean(part[k])
        for i, nom in enumerate(MG.TYPES[1:], 1):
            s[f"terrain/niveau_{nom}"] = env.niveau_t[env.typ == i].mean()
        s["curriculum/poussee"] = env.niveau_p.mean()
        s["temps/fps"] = (pas - pas0) / (time.time() - chrono)
        s["temps/collecte_s"], s["temps/maj_s"] = t1 - t, time.time() - t1
        s["temps/contraintes_max"], s["temps/contacts"] = float(env.N.nefc.max()), float(env.N.nacon[0]) / env.N.dw.naconmax
        for k, v in s.items():
            tb.add_scalar(k, float(v), pas)
        if it in (1, 5, 20) or it % 50 == 0:
            niv = env.niveau_t[env.typ > 0].mean()
            rec = sum(float(v) for k, v in s.items() if k.startswith("rew/"))
            print(f"{pas / M:7.1f} M  {s['temps/fps']:.0f} pas/s  récompense {rec:.3f}  niveau terrain {niv:.2f}  poussées {float(s['curriculum/poussee']):.2f}  "
                  f"KL {s['train/approx_kl']:.4f}  lr {tr.lr:.1e}  expl.var {s['train/explained_variance']:.2f}", flush=True)
            chrono, pas0 = time.time(), pas

    if examen:
        examen[2].wait()
        resultat(examen)
    z = checkpoint()
    ex = lancer(z)
    ex[2].wait()
    resultat(ex)
    ecrire(f"terminé, meilleur : {e['bon']} (note {e['meilleur']:.1f})")
    tb.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/marche_gpu")
    ap.add_argument("--base", default="modeles/marche_v17_tour034.zip")
    ap.add_argument("--heures", type=float, default=8.0)
    ap.add_argument("--auto", action="store_true", help="reprendre au dernier état")
    ap.add_argument("--envs", type=int, default=0, help="0 : gpu_robots.txt (écrit par --banc), sinon 4096")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--lots", type=int, default=4)
    ap.add_argument("--epoques", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr_max", type=float, default=3e-4)
    ap.add_argument("--bruit_tenu", type=float, default=0.5)
    ap.add_argument("--chauffe", type=int, default=30, help="itérations où seul le critique apprend")
    ap.add_argument("--variantes", type=int, default=64, help="reliefs par type")
    ap.add_argument("--examen_min", type=float, default=15, help="minutes entre deux examens")
    ap.add_argument("--essais", type=int, default=12)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--max_pas", type=float, default=1e12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--banc", action="store_true")
    ap.add_argument("--un", type=int, default=0)
    ap.add_argument("--examen", default="")
    a = ap.parse_args()
    if a.examen:
        torch.set_num_threads(1)
        s = tester([a.examen], a.essais, procs=a.procs)[a.examen]
        d = {f"{t}_{x}": 0.5 * s[(t, x)][0] + 0.5 * min(1.0, s[(t, x)][1]) for t in V.TM.TYPES[1:] for x in (0.5, 1.0)}
        f = a.examen.replace(".zip", ".json")
        with open(f + ".tmp", "w", encoding="utf-8") as h:
            json.dump(dict(note=float(s["note"]), phrase=phrase(s), detail={k: float(v) for k, v in d.items()}), h)
        os.replace(f + ".tmp", f)
    elif a.banc:
        banc(a)
    else:
        main(a)
