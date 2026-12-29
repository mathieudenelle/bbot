"""
getup_env_v6.py — RELEVAGE v6 : la v5 sur TERRAIN (pentes, marches, blocs...), pour l'enchaînement marche + relevage.

Constat (28/12) : la v5 tient 99 % sur sol plat (3° au plus), mais reste parfois bloquée en pente et sur les marches, toujours
dans la même posture. Mêmes 42 entrées, même action, mêmes récompenses ; ce qui change :
  - le relief de terrain_marche.py, décalé pour que le robot commence n'importe où (milieu de pente, à cheval sur une marche) ;
  - les hauteurs (torse, pieds, centre de masse) sont mesurées par rapport au sol LOCAL ;
  - un niveau de difficulté par environnement et par type : +0,04 s'il finit haut et droit, -0,02 sinon.
"""
import os
import sys

import terrain_marche as TM

if "getup_env" in sys.modules and not sys.modules["getup_env"].XML.endswith(TM.XML_TERRAIN):
    raise ImportError("importer getup_env_v6 avant tout autre environnement (il change le sol du modèle)")
os.environ["GETUP_XML"] = TM.ecrire_xml()

import mujoco                                                # noqa: E402
import numpy as np                                           # noqa: E402

import getup_env as G                                        # noqa: E402
import getup_env_v4 as V                                     # noqa: E402
import servo_sts3215 as S                                    # noqa: E402

P_TYPES = {"plat": 0.15, "rugueux": 0.10, "pente_m": 0.12, "pente_d": 0.13, "marches_m": 0.12, "marches_d": 0.13, "blocs": 0.10,
           "vagues": 0.05, "mixte": 0.10}
MONTE, BAISSE = 0.04, 0.02
_X, _Y = np.meshgrid(np.arange(-12, 13), np.arange(-12, 13))
_D = np.hypot(_X, _Y) * TM.RES


class RelevageEnvV6(V.RelevageEnvV4):
    def __init__(self, render_mode=None, dr=True, cfg=None, niveau=0.1):
        self.niveaux = {t: float(niveau) for t in TM.TYPES}
        self.typ, self.diff, self.compte, self.haut_moy = "plat", 0.0, False, 0.0
        self.h = np.zeros((TM.N, TM.N), np.float32)
        super().__init__(render_mode=render_mode, dr=dr, cfg=cfg)
        self.i_hf = int(self.m.hfield_adr[0])

    # ------------------------------------------------------------------ terrain
    def sol_sous(self, x, y):
        i = np.clip(((np.asarray(x) + TM.DEMI) / TM.RES + 0.5).astype(int), 0, TM.N - 1)
        j = np.clip(((np.asarray(y) + TM.DEMI) / TM.RES + 0.5).astype(int), 0, TM.N - 1)
        return self.h[j, i]

    def poser_terrain(self, typ, diff, r, rayon):
        """Relief dont un point au hasard est amené sous le robot ; hauteur 0 = point le plus haut à moins de `rayon`."""
        self.typ, self.diff = typ, float(diff)
        h = TM.generer(typ, self.diff, r)
        if typ != "plat" and diff > 0:
            c, k = TM.N // 2, int(2.0 / TM.RES)
            h = np.roll(h, tuple(r.integers(-k, k + 1, 2)), axis=(0, 1))
            h = h - h[c - 12:c + 13, c - 12:c + 13][_D <= rayon].max()
            h = np.clip(h, -TM.ZMAX / 2, TM.ZMAX / 2)
        self.h = h
        self.m.hfield_data[self.i_hf:self.i_hf + TM.N ** 2] = (h.ravel() + TM.ZMAX / 2) / TM.ZMAX

    def z_sol(self):
        """Sol local : moyenne sous le torse et sous les deux pieds."""
        d, (a, b) = self.d, self.pied_geoms
        p = np.array([d.qpos[:2], d.geom_xpos[a][:2], d.geom_xpos[b][:2]])
        return float(self.sol_sous(p[:, 0], p[:, 1]).mean())

    def _relatif(self, f, *a):
        """Appelle f en lui montrant la hauteur du torse au-dessus du sol local."""
        z = float(self.d.qpos[2])
        self.d.qpos[2] = z - self.zs
        try:
            return f(*a)
        finally:
            self.d.qpos[2] = z

    # ------------------------------------------------------------------ surcharges
    def reset(self, seed=None, options=None):
        if self.compte:
            n = self.niveaux[self.typ]
            self.niveaux[self.typ] = float(np.clip(n + (MONTE if self.haut_moy > 1.85 else -BAISSE), 0.05, 1.0))
        options = dict(options or {})
        super(G.GetupEnv, self).reset(seed=seed)
        r = self.np_random
        self.revision = "terrain" in options
        if self.revision:
            typ, diff = options["terrain"]
        else:
            p = np.array([P_TYPES[t] for t in TM.TYPES])
            typ = TM.TYPES[r.choice(len(TM.TYPES), p=p / p.sum())]
            n = self.niveaux[typ]
            self.revision = r.random() > 0.75                 # un quart d'épisodes plus faciles, qui ne comptent pas
            diff = r.uniform(0.0, n) if self.revision else n
        if options.get("depart") is None:
            noms, q = zip(*V.E3.DEPARTS.items())
            options["depart"] = str(noms[r.choice(len(noms), p=np.array(q) / sum(q))])
        self.poser_terrain(typ, diff, r, 0.10 if options["depart"] in ("debout", "chute") else 0.20)
        self.compte, self.haut_moy, self.zs = False, 0.0, 0.0
        return super().reset(seed=None, options=options)

    def physique_rapide(self):
        """= RelevageEnvV3.physique_rapide, avec le seuil « torse bas » mesuré depuis le sol local."""
        d, m = self.d, self.m
        nouvelle = d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, S.GIGUE_MAX + 1))
        k = min(k, S.DELAI_MAX)
        pas_max = self.vmax * m.opt.timestep
        lisse, rappel, bas = self.ctrl_lisse, getattr(self, "rappel_sous_pas", None), 0.17 + self.zs
        self.f_choc = 0.0
        for j in range(G.DECIM):
            np.clip((self.ctrl_prec if j < k else nouvelle) - lisse, -pas_max, pas_max, out=self._tmp)
            lisse += self._tmp
            d.ctrl[:] = lisse
            mujoco.mj_step(m, d)
            if d.ncon and d.qpos[2] <= bas:
                self.f_choc = max(self.f_choc, self.force_interdite_rapide())
            if rappel is not None:
                rappel()
        d.ctrl[:] = nouvelle
        self.ctrl_prec = nouvelle
        self._ct = None
        self.zs = self.z_sol()

    def _recompense(self, a):
        return self._relatif(super()._recompense, a)

    def obs_privilegiee(self, p=None):
        self.zs = self.z_sol()
        p = self._relatif(super().obs_privilegiee, p)
        p[46] -= self.zs / self.z_repos
        for k, g in zip((47, 48), self.pied_geoms):
            x = self.d.geom_xpos[g]
            p[k] -= float(self.sol_sous(x[0], x[1]))
        return p

    def step(self, action):
        s = super().step(action)
        self.haut_moy += 0.04 * (s[4]["termes"]["progres"] - self.haut_moy)
        self.compte = bool((s[2] or s[3]) and not self.revision)
        return s

    def etat_niveaux(self):
        return dict(self.niveaux)

    def regler_niveaux(self, n):
        self.niveaux.update(n)


_mesurer_v4 = V.mesurer                                     # l'examen remplace V.mesurer par celui d'ici
CAS = [(t, d) for d in (0.5, 0.9) for t in TM.TYPES[1:]]


def mesurer(model, mu, sd, clip, dr, graines, graine0, cfg=None, duree=500, departs=V.DEPARTS_TEST):
    """Comme getup_env_v4.mesurer. dr=False : robot nominal, SOL PLAT ; dr=True : robot randomisé, 16 terrains (0,5 et 0,9) à tour de rôle."""
    env = RelevageEnvV6(dr=dr, cfg=cfg)
    f = (lambda k: dict(terrain=CAS[(5 * k + graine0) % len(CAS)])) if dr else (lambda k: dict(terrain=("plat", 0.0)))
    return _mesurer_v4(model, mu, sd, clip, dr, graines, graine0, cfg, duree, departs, env=env, options=f)


def vecnorm(z):
    """best_model -> best_vecnormalize ; ppo_N_steps -> ppo_vecnormalize_N_steps ; sinon même nom en .pkl."""
    from eval_getup_v3 import vecnorm as ancien
    nom = os.path.basename(z)
    return ancien(z) if nom.startswith(("ppo_", "best_model")) else z.replace(".zip", ".pkl")
