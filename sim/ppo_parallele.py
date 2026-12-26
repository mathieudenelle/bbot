"""
ppo_parallele.py — PPO de stable-baselines3 organisé pour un serveur CPU à peu de cœurs.

SubprocVecEnv : 16 processus sur 4 cœurs s'attendent à CHAQUE pas (le plus lent impose son rythme) et le réseau tourne
pendant qu'ils dorment. Ici :
  - un OUVRIER par cœur, avec plusieurs environnements ET une copie numpy de l'acteur : il joue ses 512 pas d'une traite ;
    une seule synchronisation par collecte ;
  - valeurs et log-probabilités calculées ensuite en un seul lot par le processus principal ;
  - mise à jour : perte PPO et perte miroir dans la même passe (avant : états calculés deux fois).
Mêmes pertes, mêmes hyperparamètres, mêmes fichiers (.zip / .pkl) que PPO + VecNormalize. Seule différence : la normalisation
des observations est figée pendant une collecte (512 pas) au lieu d'être mise à jour à chaque pas.
"""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


RHO = np.float32(np.exp(-1 / 25))
CRHO = np.float32(np.sqrt(1 - RHO ** 2))


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def _ouvrier(tuyau, module, classe, kwargs, rangs, graine, bufs, n_max, E, n_obs, n_act):
    try:
        import importlib
        C = getattr(importlib.import_module(module), classe)
        envs = [C(**kwargs) for _ in rangs]
        a, b = rangs[0], rangs[-1] + 1
        vue = {k: np.frombuffer(v, dtype=np.float32).reshape((n_max, E, -1))[:, a:b] for k, v in bufs.items()}
        obs = np.stack([e.reset(seed=graine + r)[0] for e, r in zip(envs, rangs)])
        debut = np.ones(len(envs), np.float32)
        rng = np.random.default_rng([graine, a, 77])
        lent = rng.standard_normal((len(envs), n_act), np.float32)
        ret, lon = np.zeros(len(envs)), np.zeros(len(envs), int)
        tuyau.send(("pret", envs[0].observation_space, envs[0].action_space))
        while True:
            ordre, arg = tuyau.recv()
            if ordre == "jouer":
                n, W, std, mu, isd, clip, tenu = arg
                stats, fins, episodes = {}, [], []
                for t in range(n):
                    # bruit = part « tenue » (mémoire ~0,5 s : essaie des POSTURES) + part blanche ; variance totale 1
                    lent = RHO * lent + CRHO * rng.standard_normal(lent.shape, np.float32)
                    bruit = np.sqrt(tenu) * lent + np.sqrt(1.0 - tenu) * rng.standard_normal(lent.shape, np.float32)
                    x = np.clip((obs[:, :len(mu)] - mu) * isd, -clip, clip)
                    for w, bi in W[:-1]:
                        x = _elu(x @ w + bi)
                    act = (x @ W[-1][0] + W[-1][1] + std * bruit).astype(np.float32)
                    vue["obs"][t], vue["act"][t], vue["debut"][t, :, 0] = obs, act, debut
                    for i, e in enumerate(envs):
                        o, r, fini, tronque, info = e.step(np.clip(act[i], -1.0, 1.0))
                        vue["rec"][t, i, 0] = r
                        ret[i] += r
                        lon[i] += 1
                        for k, v in info["termes"].items():
                            s = stats.setdefault(k, [0.0, 0])
                            s[0] += v
                            s[1] += 1
                        debut[i] = fini or tronque
                        if debut[i]:
                            if tronque and not fini:          # fin par le temps : la valeur de la suite compte
                                fins.append((t, rangs[i], o))
                            info = {k: v for k, v in info.items() if k != "termes"}
                            info["episode"] = dict(r=float(ret[i]), l=int(lon[i]), t=0.0)
                            episodes.append(info)
                            ret[i], lon[i] = 0.0, 0
                            o, _ = e.reset()
                        obs[i] = o
                tuyau.send(("ok", obs.copy(), debut.copy(), stats, fins, episodes))
            elif ordre == "methode":
                nom, args, kw, idx = arg
                tuyau.send(("ok", [getattr(envs[i], nom)(*args, **kw) for i in idx]))
            elif ordre == "attribut":
                tuyau.send(("ok", [getattr(e, arg, None) for e in envs]))
            elif ordre == "remise":
                obs = np.stack([e.reset()[0] for e in envs])
                debut[:] = 1.0
                ret[:], lon[:] = 0.0, 0
                tuyau.send(("ok", obs.copy()))
            else:
                break
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        tuyau.send(("erreur", traceback.format_exc()))


# ---------------------------------------------------------------------- côté principal (importe torch)
import torch as th                                                    # noqa: E402
from stable_baselines3 import PPO                                     # noqa: E402
from stable_baselines3.common.vec_env.base_vec_env import VecEnv      # noqa: E402

import politique_sym as PS                                            # noqa: E402


class VecOuvriers(VecEnv):
    """VecEnv dont les environnements sont répartis sur `ouvriers` processus autonomes."""

    def __init__(self, module, classe, kwargs, n_envs, ouvriers, graine=0, n_max=512):
        import importlib
        e = getattr(importlib.import_module(module), classe)(**kwargs)
        so, sa = e.observation_space, e.action_space
        del e
        ctx = mp.get_context("spawn")
        dims = dict(obs=so.shape[0], act=sa.shape[0], rec=1, debut=1)
        brut = {k: ctx.RawArray("f", n_max * n_envs * d) for k, d in dims.items()}
        self.buf = {k: np.frombuffer(v, dtype=np.float32).reshape(n_max, n_envs, -1) for k, v in brut.items()}
        self.rangs = [list(map(int, r)) for r in np.array_split(np.arange(n_envs), min(ouvriers, n_envs))]
        avant = {k: os.environ.get(k) for k in THREADS}
        os.environ.update(THREADS)                                    # hérité par les ouvriers : 1 thread chacun
        self.tuyaux, self.procs = [], []
        for r in self.rangs:
            ici, la = ctx.Pipe()
            p = ctx.Process(target=_ouvrier, daemon=True, args=(la, module, classe, kwargs, r, graine, brut, n_max, n_envs,
                                                                so.shape[0], sa.shape[0]))
            p.start()
            la.close()
            self.tuyaux.append(ici)
            self.procs.append(p)
        for k, v in avant.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        for t in self.tuyaux:
            self._lire(t)
        self.render_mode = None
        super().__init__(n_envs, so, sa)

    @staticmethod
    def _lire(t):
        r = t.recv()
        if r[0] == "erreur":
            raise RuntimeError("ouvrier en erreur :\n" + r[1])
        return r[1:]

    def _tous(self, ordre, arg=None):
        for t in self.tuyaux:
            t.send((ordre, arg))
        return [self._lire(t) for t in self.tuyaux]

    def jouer(self, *arg):
        r = self._tous("jouer", arg)
        stats = {}
        for x in r:
            for k, (s, n) in x[2].items():
                a = stats.setdefault(k, [0.0, 0])
                a[0] += s
                a[1] += n
        return (np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r]), stats,
                [f for x in r for f in x[3]], [e for x in r for e in x[4]])

    def reset(self):
        return np.concatenate([x[0] for x in self._tous("remise")])

    def env_method(self, nom, *args, indices=None, **kw):
        idx = list(range(self.num_envs)) if indices is None else [int(i) for i in np.atleast_1d(indices)]
        qui = [(t, r, [r.index(i) for i in idx if i in r]) for t, r in zip(self.tuyaux, self.rangs)]
        qui = [q for q in qui if q[2]]
        for t, _, loc in qui:
            t.send(("methode", (nom, args, kw, loc)))
        d = {}
        for t, r, loc in qui:
            d.update({r[i]: v for i, v in zip(loc, self._lire(t)[0])})
        return [d[i] for i in idx]

    def get_attr(self, nom, indices=None):
        v = [y for x in self._tous("attribut", nom) for y in x[0]]
        return v if indices is None else [v[i] for i in np.atleast_1d(indices)]

    def set_attr(self, *a, **k):
        raise NotImplementedError("passer par env_method")

    def step_async(self, actions):
        raise NotImplementedError("collecte par jouer()")

    step_wait = step_async

    def env_is_wrapped(self, classe, indices=None):
        return [False] * self.num_envs

    def close(self):
        for t in self.tuyaux:
            try:
                t.send(("fin", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


class PPOParallele(PPO):
    """À utiliser avec PolitiqueAsym et VecNormalize(VecOuvriers(...))."""
    threads_maj = max(1, os.cpu_count() or 1)
    lr_mult = 1.0
    bruit_tenu = 0.0                                          # part de variance du bruit d'exploration tenue dans le temps

    def _dims(self):
        n = self.policy.n_acteur
        couches = [m for m in self.policy.mlp_extractor.policy_net if isinstance(m, th.nn.Linear)] + [self.policy.action_net]
        return n, [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in couches]

    # ------------------------------------------------------------------ collecte
    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        vn, ve, B, n = env, env.venv, rollout_buffer, n_rollout_steps
        t0 = time.time()
        callback.on_rollout_start()
        na, W = self._dims()
        mu = vn.obs_rms.mean.astype(np.float32)
        isd = (1.0 / np.sqrt(vn.obs_rms.var + vn.epsilon)).astype(np.float32)
        std = np.exp(self.policy.log_std.detach().numpy())
        obs, debut, stats, fins, episodes = ve.jouer(n, W, std, mu[:na], isd[:na], np.float32(vn.clip_obs), np.float32(self.bruit_tenu))
        th.set_num_threads(self.threads_maj)
        brut = ve.buf
        normer = lambda o: np.clip((o - mu) * isd, -vn.clip_obs, vn.clip_obs).astype(np.float32)
        B.reset()
        B.observations[:] = normer(brut["obs"])
        B.actions[:] = brut["act"]
        B.episode_starts[:] = brut["debut"][:, :, 0]
        rec, suite = brut["rec"][:, :, 0].astype(np.float64), np.concatenate([brut["debut"][1:, :, 0], debut[None]])
        # récompense normalisée comme VecNormalize : écart-type des retours actualisés
        g, ret, tous = vn.gamma, vn.returns, np.empty_like(rec)
        for t in range(n):
            ret = ret * g + rec[t]
            tous[t] = ret
            ret = ret * (1.0 - suite[t])
        vn.returns = ret
        if vn.training:
            vn.ret_rms.update(tous.ravel())
        rec = np.clip(rec / np.sqrt(vn.ret_rms.var + vn.epsilon), -vn.clip_reward, vn.clip_reward).astype(np.float32)
        pol = self.policy
        with th.no_grad():
            valeur = lambda o: pol.value_net(pol.mlp_extractor.value_net(th.from_numpy(o))).numpy()[:, 0]
            plat = B.observations.reshape(n * self.n_envs, -1)
            B.values[:] = valeur(plat).reshape(n, -1)
            moy = pol.action_net(pol.mlp_extractor.policy_net(th.from_numpy(plat[:, :na]))).numpy()
            z = (B.actions.reshape(n * self.n_envs, -1) - moy) / std
            B.log_probs[:] = (-0.5 * z ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum(1).reshape(n, -1)
            if fins:
                v = valeur(normer(np.stack([o for _, _, o in fins])))
                for (t, i, _), x in zip(fins, v):
                    rec[t, i] += self.gamma * x
            B.rewards[:] = rec
            derniers = th.from_numpy(valeur(normer(obs)))
        B.pos, B.full = n, True
        B.compute_returns_and_advantage(last_values=derniers, dones=debut)
        if vn.training:
            vn.obs_rms.update(brut["obs"].reshape(n * self.n_envs, -1))
        self.num_timesteps += n * self.n_envs
        self._last_obs, self._last_episode_starts = obs, debut.astype(bool)
        self.ep_info_buffer.extend(e["episode"] for e in episodes)
        self.logger.record("temps/collecte_s", time.time() - t0)
        callback.update_locals(dict(infos=episodes, stats=stats))
        if not callback.on_step():
            return False
        callback.on_rollout_end()
        return True

    # ------------------------------------------------------------------ mise à jour
    def train(self):
        t0, pol, opt, B = time.time(), self.policy, self.policy.optimizer, self.rollout_buffer
        th.set_num_threads(self.threads_maj)
        # pas adapté à la KL (Schulman ; Rudin 2021) : assez petit pour exploiter TOUTES les époques de la collecte
        lr = self.lr_schedule(self._current_progress_remaining) * self.lr_mult
        for gr in opt.param_groups:
            gr["lr"] = lr
        clip = self.clip_range(self._current_progress_remaining)
        N, na = B.buffer_size * B.n_envs, pol.n_acteur
        aplatir = lambda x: th.from_numpy(np.ascontiguousarray(x.reshape(N, *x.shape[2:])))
        O, A, LP, ADV, R = (aplatir(x) for x in (B.observations, B.actions, B.log_probs, B.advantages, B.returns))
        po, so = PS.TABLES_O[O.shape[1]]
        po, so = th.as_tensor(po), th.as_tensor(so)
        pa, sa = th.as_tensor(PS.PERM_A), th.as_tensor(PS.SIGNE_A)
        ls, lv = pol.lambda_sym, pol.lambda_sym_v
        params = [p for p in pol.parameters() if p.requires_grad]
        pas_adam = type(opt).step                                     # sans l'ajout miroir de PolitiqueSym (fait ici)
        S = {k: [] for k in ("kl", "clip", "pg", "vf", "sa", "sv", "se")}
        stop, faits = False, 0
        for _ in range(self.n_epochs):
            for idx in th.randperm(N).split(self.batch_size):
                m, o = len(idx), O[idx]
                oo = th.cat([o, o[:, po] * so])                       # états et états miroir dans la même passe
                mu = pol.action_net(pol.mlp_extractor.policy_net(oo[:, :na]))
                v = pol.value_net(pol.mlp_extractor.value_net(oo))[:, 0]
                logstd = pol.log_std
                lp = (-0.5 * ((A[idx] - mu[:m]) * th.exp(-logstd)) ** 2 - logstd - 0.918938533204673).sum(1)
                adv = ADV[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                lr_ = lp - LP[idx]
                ratio = lr_.exp()
                pg = -th.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                vf = ((R[idx] - v[:m]) ** 2).mean()
                with th.no_grad():
                    kl = float((ratio - 1 - lr_).mean())
                    S["kl"].append(kl)
                    S["clip"].append(float(((ratio - 1).abs() > clip).float().mean()))
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
                ecart = mu[:m] - mu[m:][:, pa] * sa
                pa_ = (ecart ** 2).mean() + ((logstd - logstd[pa]) ** 2).mean()
                pv_ = ((v[:m] - v[m:]) ** 2).mean()
                perte = pg + self.vf_coef * vf + ls * pa_ + lv * pv_
                opt.zero_grad(set_to_none=True)
                perte.backward()
                th.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                pas_adam(opt)
                for k, x in (("pg", pg), ("vf", vf), ("sa", pa_), ("sv", pv_)):
                    S[k].append(x.item())
                S["se"].append(float(ecart.detach().abs().mean() / (mu.detach().abs().mean() + 1e-6)))
            faits += 1
            if stop:
                break
        if self.target_kl is not None:
            if stop:
                self.lr_mult = max(self.lr_mult / 1.3, 0.02)
            elif np.mean(S["kl"][-8:]) < 0.8 * self.target_kl:
                self.lr_mult = min(self.lr_mult * 1.1, 2.0)
        self.logger.record("train/lots", len(S["pg"]))
        self._n_updates += faits
        v, r = B.values.ravel(), B.returns.ravel()
        noms = dict(kl="train/approx_kl", clip="train/clip_fraction", pg="train/policy_gradient_loss", vf="train/value_loss",
                    sa="sym/perte_actions", sv="sym/perte_valeur", se="sym/ecart_relatif")
        for k, x in S.items():
            if x:
                self.logger.record(noms[k], float(np.mean(x)))
        self.logger.record("train/explained_variance", float(1 - np.var(r - v) / (np.var(r) + 1e-12)))
        self.logger.record("train/std", float(np.exp(pol.log_std.detach().numpy()).mean()))
        self.logger.record("train/learning_rate", lr)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("temps/maj_s", time.time() - t0)
