"""
saut_env.py — SAUT SUR PLACE À DEUX PIEDS sur commande, appris à partir du relevage v4 (qui sait déjà tenir, encaisser, se relever).

Observation : les 42 entrées du relevage v4 + [commande, phase]. commande = 1 pendant T_SAUT pas après l'ordre, phase
0 -> 1 pendant ce temps. Même chaîne d'action que la v4 (filtre 0,5 + limiteur), sauf MAX_DELTA porté à la limite du
firmware (4,94 rad/s) : le saut est limité par la VITESSE des servos.

Récompense
  hors saut : exactement celle du relevage v4 (debout, calme, droit...).
  pendant le saut (0,9 s) : « debout » et « progrès » remplacés par un forfait (sauter ne coûte rien par rapport à rester
  immobile), pénalités d'effort allégées, et :
    elan      hausse du record de temps de vol (aucun contact au sol) ; un record ne se paie qu'une fois
    vol       hausse du record de garde au sol (point le plus bas des 2 semelles, aucun contact au sol)
    reception après le saut : bonus par pas DEBOUT, proportionnel à la garde atteinte -> il faut retomber sur ses pieds
              (vu en recherche de geste : sinon il « saute » en se laissant tomber jambes repliées)
Curriculum (cfg, réglé par train_saut.py) : « aide » = force vers le haut pendant le saut (fraction du poids), « force »
(couple BAM 6,4 -> réaliste 2,9 N·m), « dr », « propre » (chocs de réception, symétrie, effort).

v2 (25/12). La v1 (72 M, « 100 % réussis », garde 57 mm) trichait : lancer de la jambe gauche à 13 cm, appui sur ce seul
pied, bond de 12 cm en avant, lacet jusqu'à 57° avec randomisation. Rien ne l'interdisait et les tests ne le voyaient pas. ->
  - élan et vol ne sont payés que si l'impulsion se fait À DEUX PIEDS (plus de APPUI_SEUL_MAX pas avec un pied levé avant le vol :
    saut annulé) ; chaque pas avec un seul pied levé coûte ;
  - symétrie forte des 5 paires d'articulations pendant le saut ; écart à la position et au cap de départ pénalisé ;
  - bonus de réception réduit si le robot n'est pas retombé à sa place ; un saut n'est « réussi » qu'avec tout cela.

v3 (25/12 soir). La v2 sautait à deux pieds (~15 mm à 17,5 M, couple BAM), puis la garde a fondu avec le couple :
13,9 -> 10,2 -> 6,3 -> 1,8 mm à 2,9 N·m. Elle ne faisait plus que monter/descendre, car « élan » payait la hauteur du corps
PIEDS AU SOL et que « dérive » + « symétrie » coûtaient plus que ce qu'un petit saut rapportait. ->
  - départ : checkpoint 27,5 M de la v2, qui saute encore à 2,9 N·m (4,6 mm, 49 ms) : c'est la récompense qui a tué le saut ;
  - GESTE DE RÉFÉRENCE (saut_ref.csv, saut_reference.py), optimisé au couple réaliste avec cette politique dans la boucle et
    ajouté à l'action pendant le saut (action = politique + référence ; résiduel, Xie 2018). Li et al. 2023 (Cassie) partent
    aussi d'un unique saut de référence ; chez eux le résiduel est mauvais car la référence est infaisable : ici elle saute ;
  - élan payé SEULEMENT EN VOL, au temps de vol (équivalent balistique de la hauteur, h = g·t²/8 ; « Jumper », arXiv
    2510.24584, densifie aussi sa récompense par la balistique) : monter sans décoller rapporte 0 ;
  - pas de décollage = pénalité franche en fin de fenêtre ; dérive et symétrie ramenées sous le gain d'un petit saut ;
  - couple réaliste dès le début, plus d'aide : la référence remplace ces deux béquilles.

Tests rapides :  python saut_env.py
"""
import os

import mujoco
import numpy as np
from gymnasium import spaces

import getup_env_v3 as E3
import getup_env_v4 as V

MAX_DELTA_SAUT = 0.0988              # rad / 20 ms ; À REPRODUIRE SUR LE PI (0,09 pour le relevage)
E3.MAX_DELTA = MAX_DELTA_SAUT        # ne touche que les processus qui importent ce fichier
T_SAUT = 45                          # pas (0,9 s) : flexion, impulsion, vol, réception
T_BONUS = 60                         # pas (1,2 s) de bonus de réception après le saut
N_BASE, N_PLUS, N_PRIV_PLUS = 42, 2, 6
N_ACTEUR = N_BASE + N_PLUS
N_TOTAL = N_ACTEUR + E3.N_PRIV + N_PRIV_PLUS
K_ELAN, K_VOL = 1000.0, 9000.0       # par seconde de vol, par mètre de garde
RATE = 40.0                          # pas de vol au bout de la fenêtre
VV_MIN = 0.85                        # torse à moins de ~32° : au-delà ce n'est plus un saut mais une chute
SEUIL = 0.003                        # m : saut compté au-dessus de 3 mm de garde
APPUI_SEUL_MAX = 3                   # pas de 20 ms tolérés avant le vol avec un pied au sol et l'autre LEVÉ (v1 : ~13)
PIED_LEVE = (0.008, 0.005)           # m : « levé » (propre 0 -> 1). Pas le simple contact : il clignote avec le bruit
                                     # d'exploration et annulait 80-90 % des essais
DIST_MAX, LACET_MAX = 0.04, np.radians(20)   # « sur place »
FINAL = dict(V.FINAL, aide=0.0, propre=1.0)
DEPART = dict(V.FINAL, aide=0.0, propre=0.0, force=1.0, dr=0.2)
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saut_ref.csv")
REF = np.loadtxt(_f, delimiter=",") if os.path.exists(_f) else np.zeros((T_SAUT, 12))   # 45 x 12, en unités d'action
DEPARTS = {"debout": 0.80, "chute": 0.08, "dos": 0.04, "ventre": 0.04, "aleatoire": 0.04}
melange = V.melange


class SautEnv(V.RelevageEnvV4):
    def __init__(self, render_mode=None, dr=True, cfg=None, auto=True):
        self.auto = auto                                      # ordres de saut tirés au hasard (entraînement)
        self.t_saut = -1
        super().__init__(render_mode=render_mode, dr=dr, cfg=dict(FINAL, **(cfg or {})))
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_TOTAL,), np.float32)
        n = self.noms.index
        paires = ("hanche_lacet", "hanche_roulis", "hanche_tangage", "genou", "cheville")
        self.i_g = np.array([n(k + "_G") for k in paires])
        self.i_d = np.array([n(k + "_D") for k in paires])
        self.miroir = np.array([-1.0, -1.0, 1.0, 1.0, 1.0])
        self.rappel_sous_pas = None

    # ------------------------------------------------------------------ reset, ordre de saut
    def _vider(self):
        self.t_saut, self.t_apres = -1, 10 ** 6
        self.z0 = self.record_e = self.record_g = 0.0
        self.vol_pas = self.vol_max = 0.0
        self.f_sol = 0.0
        self.sauts, self.pret = [], 0
        self.p0, self.cap0, self.seul, self.valide, self.fini, self.record_v = np.zeros(2), 0.0, 0, True, False, 0.0

    def reset(self, seed=None, options=None):
        options = dict(options or {})
        self._vider()
        if "depart" not in options and self.depart_force is None:
            super(E3.G.GetupEnv, self).reset(seed=seed)       # graine d'abord, puis tirage du départ
            seed = None
            k = list(DEPARTS)
            options["depart"] = k[self.np_random.choice(len(k), p=list(DEPARTS.values()))]
        return super().reset(seed=seed, options=options)

    def declencher(self):
        self.t_saut, self.t_apres = 0, 10 ** 6
        self.z0 = float(self.d.subtree_com[self.torse][2])
        self.record_e = self.record_g = self.vol_pas = self.vol_max = 0.0
        self.f_reception = 0.0
        self.p0, self.cap0 = self.d.subtree_com[self.torse][:2].copy(), self.cap()
        self.seul, self.valide, self.fini, self.record_v = 0, True, False, 0.0

    def cap(self):
        R = self.d.xmat[self.torse]
        return float(np.arctan2(R[3], R[0]))

    def ecart(self):
        """(distance horizontale du CdM, lacet) depuis l'ordre de saut."""
        l = self.cap() - self.cap0
        p = self.d.subtree_com[self.torse][:2] - self.p0
        return float(np.hypot(p[0], p[1])), float(abs((l + np.pi) % (2 * np.pi) - np.pi))

    def droit(self):
        return bool(self.d.xmat[self.torse][8] > 0.9 and self.d.qpos[2] > 0.85 * self.z_repos)

    @property
    def en_saut(self):
        return 0 <= self.t_saut < T_SAUT

    # ------------------------------------------------------------------ physique : aide, sonde de vol à chaque sous-pas
    def poussees(self):
        if self.en_saut:
            x = self.d.xfrc_applied[self.torse]
            x[:3] = 0.0
            self.poussee_pas = 0
            if self.c["aide"] > 0 and self.d.xmat[self.torse][8] > 0.7:
                x[2] = self.c["aide"] * float(self.m.body_subtreemass[self.torse]) * 9.81
        else:
            self.d.xfrc_applied[self.torse, :3] = 0.0
            super().poussees()

    def gardes(self):
        """Hauteur du point le plus bas de chaque semelle au-dessus du sol (m)."""
        out = []
        for g in self.pied_geoms:
            r, t = self.d.geom_xmat[g], self.m.geom_size[g]
            out.append(float(self.d.geom_xpos[g][2] - abs(r[6]) * t[0] - abs(r[7]) * t[1] - abs(r[8]) * t[2]))
        return out

    def garde(self):
        return min(self.gardes())

    def _sonde(self):
        d = self.d
        n = d.ncon
        sol = np.flatnonzero((d.contact.geom[:n] == self.sol).any(axis=1)) if n else ()
        if len(sol) == 0:
            z = float(d.subtree_com[self.torse][2])
            if self.vol_pas == 0.0:
                self.z_vol = z
            self.record_e = max(self.record_e, z - self.z_vol)
            self.vol_pas += 0.002
            if d.xmat[self.torse][8] > VV_MIN:
                self.g_pas = max(self.g_pas, self.garde())
                self.vol_max = max(self.vol_max, self.vol_pas)
        else:
            self.vol_pas = 0.0
            c = d.contact.geom[sol]
            autre = np.where(c[:, 0] == self.sol, c[:, 1], c[:, 0])
            if not np.isin(autre, self.pied_geoms).all():     # genou, tibia, torse au sol : ce n'est pas un saut
                self.valide = False
            if self.record_g > 0:                             # réception : force totale du sol
                f = 0.0
                for i in sol:
                    mujoco.mj_contactForce(self.m, d, int(i), self.f6)
                    f += self.f6[0]
                self.f_sol = max(self.f_sol, f)

    def physique_rapide(self):
        self.g_pas, self.f_sol = 0.0, 0.0
        vue = self.rappel_sous_pas
        if self.en_saut:
            self.rappel_sous_pas = self._sonde if vue is None else (lambda: (self._sonde(), vue()))
        try:
            super().physique_rapide()
        finally:
            self.rappel_sous_pas = vue

    # ------------------------------------------------------------------ observation
    def _obs(self):
        n42 = self._buf.shape[0]
        if n42 != self.n_total:
            self._buf = np.zeros(self.n_total, np.float32)
        b = super()._obs()
        o = np.empty(N_TOTAL, np.float32)
        o[:N_BASE] = b[:N_BASE]
        s = self.en_saut
        o[42], o[43] = float(s), (self.t_saut / T_SAUT if s else 0.0)
        o[N_ACTEUR:N_ACTEUR + E3.N_PRIV] = b[N_BASE:]
        z = self.d.subtree_com[self.torse][2]
        o[-6:] = (self.c["aide"], self.c["force"], 20.0 * (z - self.z0) if s else 0.0, 20.0 * self.record_e,
                  50.0 * self.record_g, max(0.0, 1.0 - self.t_apres / T_BONUS))
        return o

    # ------------------------------------------------------------------ récompense
    def _recompense(self, a):
        _, T, debout = super()._recompense(a)
        d, p = self.d, self.c["propre"]
        T.update(elan=0.0, vol=0.0, reception=0.0, derive=0.0, sym=0.0, impact=0.0, seul=0.0, rate=0.0)
        if self.en_saut:
            vv = max(float(d.xmat[self.torse][8]), 0.0)
            mujoco.mj_subtreeVel(self.m, d)
            v = d.subtree_linvel[self.torse]
            T["progres"] = 2.3 * vv * vv
            T["debout"] = 2.0 * (vv > 0.8 and not self.appui_interdit())
            T["plat"] = T["pose"] = T["calme"] = T["droit"] = T["limites"] = 0.0
            for k in ("smooth", "consigne", "inversion", "couple", "courant"):
                T[k] *= 0.1 + 0.2 * p
            pieds = self.pieds_au_sol()
            if pieds == 1 and max(self.gardes()) > melange(*PIED_LEVE, p):
                T["seul"] = -1.0 - p
                if self.record_g <= SEUIL:       # pas « > 0 » : un micro-rebond de 2 ms désactivait le contrôle
                    self.seul += 1
                    self.valide = self.valide and self.seul <= APPUI_SEUL_MAX
            if vv > VV_MIN and self.valide and not self.fini:
                g = min(self.g_pas, 0.06)
                if g > self.record_g:
                    T["vol"], self.record_g = K_VOL * (g - self.record_g), g
                if self.vol_max > self.record_v:              # temps de vol : continu dès 2 ms, nul pieds au sol
                    dv = min(self.vol_max, 0.25) - min(self.record_v, 0.25)
                    T["elan"], self.record_v = K_ELAN * dv, self.vol_max
            if self.t_saut == T_SAUT - 1 and self.record_g <= SEUIL:
                T["rate"] = -RATE
            if pieds and self.record_g > SEUIL and self.vol_pas == 0:
                self.fini = True                 # retombé : un seul vol payé par saut (pas de petit bond puis grand bond)
            dist, lacet = self.ecart()
            T["derive"] = -0.5 * min((dist / 0.05) ** 2 + (lacet / 0.35) ** 2, 4.0)
            q = d.qpos[self.qadr]
            T["sym"] = -(0.2 + 0.6 * p) * min(float(np.square(q[self.i_g] - self.miroir * q[self.i_d]).sum()), 2.0)
            T["impact"] = -(0.02 + 0.06 * p) * min(max(0.0, self.f_sol - 60.0), 100.0)
            self.f_reception = max(self.f_reception, self.f_sol)
        elif self.t_apres < T_BONUS and self.valide and self.droit() and self.pieds_au_sol() == 2:
            dist, lacet = self.ecart()                        # 1 par pas et par cm, si retombé à sa place
            T["reception"] = min(self.record_g / 0.01, 3.0) * float(np.exp(-(dist / 0.05) ** 2 - (lacet / 0.35) ** 2))
        return float(sum(T.values())), T, debout

    # ------------------------------------------------------------------ step
    def step(self, action):
        if self.en_saut:                                      # politique + geste de référence (à refaire sur le Pi)
            action = np.asarray(action, dtype=np.float64) + REF[self.t_saut]
        o, r, term, tronque, info = super().step(action)
        if self.en_saut:
            self.t_saut += 1
            if self.t_saut >= T_SAUT:
                dist, lacet = self.ecart()
                self.sauts.append((1000 * self.record_g, 1000 * self.vol_max, 1000 * self.record_e, self.f_reception,
                                   1000 * dist, np.degrees(lacet), float(self.valide)))
                self.t_saut, self.t_apres = -1, 0
                info["saut"] = self.sauts[-1]
        else:
            self.t_apres += 1
            # prêt = droit et haut depuis 0,3 s. PAS « debout » 0,5 s : avec le bruit d'exploration (std 0,12-0,22) cette
            # série n'arrive jamais, aucun ordre n'est donné et rien ne s'apprend (essai du 25/12)
            self.pret = self.pret + 1 if self.droit() else 0
            if (self.auto and self.pret >= 15 and self.t_apres > T_BONUS and self.t < E3.EP_LEN - T_SAUT - 30
                    and self.np_random.random() < 0.04):
                self.declencher()
        s = self.en_saut                                      # la politique voit l'ordre dès cette observation
        o[42], o[43] = float(s), (self.t_saut / T_SAUT if s else 0.0)
        return o, r, term, tronque, info


# ====================================================================== mesures (tests du run et examen)
def mesurer(agir, dr, essais, graine0, cfg=None):
    """agir(obs) -> action. Deux sauts par essai. « réussi » = impulsion à deux pieds, garde > 3 mm,
    à moins de 4 cm et 20° de sa place, ET debout ~1 s après, sans tête/torse au sol."""
    env = SautEnv(dr=dr, cfg=cfg, auto=False)
    R = {k: [] for k in ("reussi", "debout", "garde", "vol", "apogee", "impact", "dist", "lacet", "deux_pieds")}
    for i in range(essais):
        obs, _ = env.reset(seed=graine0 + i, options={"depart": "debout"})
        env.fort_ok = False
        for _ in range(2):
            deb, sale = [], False
            for t in range(50 + T_SAUT + 75):
                if t == 50:
                    env.declencher()
                    obs[42], obs[43] = 1.0, 0.0
                obs, _, _, _, info = env.step(agir(obs))
                if t >= 50:
                    sale |= bool(env.appui_interdit())
                if t >= 50 + T_SAUT + 45:
                    deb.append(info["termes"]["debout"] > 0)
            g, v, e, f, dist, lacet, val = env.sauts[-1]
            ok = np.mean(deb) > 0.8 and not sale
            for k, x in zip(R, (ok and val and g > 1000 * SEUIL and dist < 1000 * DIST_MAX and lacet < np.degrees(LACET_MAX),
                             ok, g, v, e, f, dist, lacet, val)):
                R[k].append(float(x))
    s = {k: float(np.mean(v)) for k, v in R.items()}
    s["garde_p10"] = float(np.percentile(R["garde"], 10))
    return s


def phrase(s):
    return (f"réussis {s['reussi']:.0%}, retombe debout {s['debout']:.0%} | garde {s['garde']:.1f} mm (p10 {s['garde_p10']:.1f}), "
            f"vol {s['vol']:.0f} ms, apogée CdM +{s['apogee']:.0f} mm, réception {s['impact']:.0f} N | "
            f"deux pieds {s['deux_pieds']:.0%}, déplacé {s['dist']:.0f} mm, lacet {s['lacet']:.0f}°")


def note(n, d):
    """Fiabilité d'abord, puis hauteur."""
    return 100 * d["reussi"] + 30 * d["debout"] + 30 * n["reussi"] + 2 * d["garde"] + n["garde"] - 0.05 * max(0, d["impact"] - 60)


if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env
    for c in (DEPART, FINAL):
        check_env(SautEnv(cfg=c), skip_render_check=True)
    print("check_env OK", N_TOTAL)
    for nom, c in (("départ", DEPART), ("final", FINAL)):
        e = SautEnv(cfg=c)
        e.reset(seed=0)
        rng, tot, n, t0 = np.random.default_rng(0), {}, 0, time.time()
        for _ in range(3000):
            if e.t_saut < 0 and e.t % 100 == 50:
                e.declencher()
            _, r, _, tr, i = e.step(np.clip(e.angle_vers_action(e.q_repos) + rng.normal(0, 0.2, 12), -3, 3))
            assert np.isfinite(r)
            for k, v in i["termes"].items():
                tot[k] = tot.get(k, 0) + v / 3000
            if tr:
                e.reset()
        print(f"{nom} : {3000 / (time.time() - t0):.0f} pas/s", {k: round(v, 3) for k, v in tot.items()})
