"""
getup_env_v4.py — RELEVAGE v4 : même robot, mêmes 42 entrées et même action que la v3 (compatible eval/voir_getup_v3),
mais récompense et physique RÉGLABLES en cours de run : train_getup_v4.py enchaîne tout seul, de zéro, les étapes qui
ont marché en v3 (20-22/12) : se relever sans filtre -> filtre -> couple réel -> calme -> robustesse.

Randomisation revue (paramètre « dr » 0 -> 1) d'après le banc et ce qui manquait :
  - bruit BLANC des servos : 0,5° par pas en v3, mais 0 au banc (1000 lectures immobiles identiques) -> 0,15° ;
    remplacé par des BIAIS constants par épisode : calibration ±2°, IMU mal montée ±2,5°, gyro ±0,02 rad/s ;
  - CdG du torse ±1 cm, masse du torse x0,8-1,3 (batterie, câbles : masses réelles inconnues), sol en pente jusqu'à 3° ;
  - couple de blocage 1,8 à 4,1 N·m (fiche 2,9 ; modèle BAM 6,4 ; vraie valeur jamais mesurée) ;
  - latence 4 à 18 ms + gigue ; articulations de départ jusqu'à 85 % des plages ;
  - poussées 1-3,5 N, et parfois 8-15 N : il retombe SOUS la politique et doit se relever encore.
"""
import mujoco
import numpy as np

import getup_env as G
import getup_env_v3 as E3
import servo_sts3215 as S
from getup_env_v3 import DT, EP_LEN, MAX_DELTA, N_ACTEUR_42, N_PRIV, RelevageEnvV3, Z_COUCHE

N_ACTEUR = N_ACTEUR_42
#            découverte     réglage final (défaut : eval, voir, tests)
FINAL = dict(alpha=0.5, force=1.0, smooth=0.1, calme=0.01, pose=2.0, pose_max=1.5, consigne=0.1, inversion=1.0,
             courant=0.02, couple=0.2, droit=20.0, limites=0.3, borne=1.0, choc=0.3, bruit=1.0, dr=1.0)
DEPART = dict(alpha=1.0, force=0.0, smooth=0.05, calme=0.0, pose=0.3, pose_max=1.5, consigne=0.0, inversion=0.0,
              courant=0.0, couple=0.0, droit=0.0, limites=0.0, borne=0.1, choc=0.0, bruit=0.0, dr=0.0)
BRUIT_REEL = dict(gravite=0.01, gyro=0.03, q=np.radians(0.15), dq=0.1)


def melange(a, b, x):
    return a + (b - a) * x


class RelevageEnvV4(RelevageEnvV3):
    def __init__(self, render_mode=None, dr=True, cfg=None):
        self.c = dict(FINAL, **(cfg or {}))
        self.vert = np.array([0.0, 0.0, -1.0])
        self.fort_ok = True
        super().__init__(render_mode=render_mode, dr=dr, consigne=False, alpha=self.c["alpha"])
        self.ipos_nominal = self.m.body_ipos.copy()
        self.regler(self.c)

    def regler(self, cfg):
        """Réglages du curriculum (récompense et filtre : tout de suite ; robot : au prochain reset)."""
        self.c.update(cfg)
        self.alpha, self.rampe_force = float(self.c["alpha"]), float(self.c["force"])

    # ------------------------------------------------------------------ robot tiré au hasard
    def tirer_dr(self, rng):
        super().tirer_dr(rng)
        m, x = self.m, self.c["dr"]
        m.body_ipos[:] = self.ipos_nominal
        self.vert = np.array([0.0, 0.0, -1.0])
        self.biais_g, self.biais_w = np.zeros(3), np.zeros(3)
        if self.dr and x > 0:
            t = self.torse
            k = rng.uniform(1 - 0.1 * x, 1 + 0.2 * x)              # s'ajoute aux ±10 % de chaque corps
            m.body_mass[t] *= k
            m.body_inertia[t] *= k
            m.body_ipos[t] = self.ipos_nominal[t] + rng.uniform(-0.01, 0.01, 3) * x
            pente, cap = np.radians(3.0) * x * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            self.vert = np.array([np.sin(pente) * np.cos(cap), np.sin(pente) * np.sin(cap), -np.cos(pente)])
            self.biais_g = np.radians(rng.uniform(-2.5, 2.5, 3)) * x
            self.biais_w = rng.uniform(-0.02, 0.02, 3) * x
            self.q_offset = self.q_offset * (1 + x)                 # calibration ±1° -> ±2°
            r = rng.uniform(1.0, melange(1.0, 1.5 / 0.8, x)) if rng.random() < 0.5 else 1.0
            r = min(r, 1.5 * E3.FORCE / self.facteur_force) if self.rampe_force >= 1.0 else 1.0
            if r > 1.0:                                             # blocage jusqu'à ~4,1 N·m
                self.tau_max = self.tau_max * r
                i = self.dofs_act
                m.dof_damping[i] = S.VISQUEUX + (m.dof_damping[i] - S.VISQUEUX) * r
                self.fcem_act = m.dof_damping[i] - S.VISQUEUX
        m.opt.gravity[:] = 9.81 * self.vert

    def tirer_delai(self, actif):
        super().tirer_delai(actif)
        if actif and self.np_random.random() < self.c["dr"]:
            self.k_delai = int(self.np_random.integers(S.DELAI_FW, 10))      # 4 à 18 ms

    def frac_plage(self, rng):
        x = self.c["dr"]
        return rng.uniform(0.5 - 0.1 * x, 0.5 + 0.35 * x) if x > 0 else E3.FRAC_PLAGE

    def poussees(self):
        x = self.c["dr"]
        if self.dr:
            r = self.np_random
            if self.poussee_pas == 0 and self.serie_debout_p >= E3.POUSSEE["apres"] and r.random() < E3.POUSSEE["proba"]:
                fort = r.random() < 0.15 * x and self.fort_ok                         # il tombe : à lui de se relever encore
                f = r.uniform(8.0, 15.0) if fort else r.uniform(1.0, 2.5 + x)
                ang = r.uniform(0, 2 * np.pi)
                self.poussee = np.array([f * np.cos(ang), f * np.sin(ang), 0.0])
                self.poussee_pas = E3.POUSSEE["duree"]
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

    # ------------------------------------------------------------------ capteurs
    def gravite_projetee(self):
        return self.d.xmat[self.torse].reshape(3, 3).T @ self.vert

    def _obs(self):
        o, d = self._buf, self.d
        g, w = self.gravite_projetee(), self.gyro()
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        if self.dr:
            r, x = self.np_random, self.c["bruit"]
            s = {k: melange(E3.BRUIT[k], BRUIT_REEL[k], x) for k in BRUIT_REEL}
            g = g + np.cross(self.biais_g, g) + r.normal(0, s["gravite"], 3)
            w = w + self.biais_w + r.normal(0, s["gyro"], 3)
            q = q + self.q_off + r.normal(0, s["q"], self.nu)
            dq = dq + r.normal(0, s["dq"], self.nu)
        o[0:3], o[3:6], o[6:18], o[18:30], o[30:42] = g, 0.25 * w, q, 0.05 * dq, self.a_prec
        self.obs_privilegiee(o[N_ACTEUR:])
        return o.copy()

    # ------------------------------------------------------------------ récompense
    def step(self, action):
        self.brut = np.clip(np.asarray(action, dtype=np.float64), -E3.ACTION_MAX, E3.ACTION_MAX)
        return super().step(action)

    def inclinaison2(self):
        gx, gy, gz = self.gravite_projetee()
        return float(np.arctan2(gx, -gz) ** 2 + np.arctan2(gy, -gz) ** 2)

    def _recompense(self, a):
        d, c = self.d, self.c
        h = min(max((float(d.qpos[2]) - Z_COUCHE) / (self.z_repos - Z_COUCHE), 0.0), 1.0)
        vv = min(max(float(d.xmat[self.torse][8]), 0.0), 1.0)
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        e = q - self.q_repos
        zp = [float(d.xmat[b][8]) for b in self.corps_pieds]
        debout = bool(h > 0.9 and vv > 0.9 and zp[0] > 0.9 and zp[1] > 0.9 and self.pieds_au_sol() == 2
                      and abs(d.qvel[2]) < 0.15 and self.ecart_pieds() < E3.ECART_PIEDS_MAX)
        plat = 0.5 * (min(max(zp[0], 0.0), 1.0) + min(max(zp[1], 0.0), 1.0))
        tau = d.actuator_force
        dc = self.dq_des / MAX_DELTA
        dcp = self.dq_des_prec / MAX_DELTA
        # commande à moins de 6,5 % d'une butée (~3° pour les roulis) : pente LINÉAIRE, contrairement à « borne »,
        # presque plate juste au-dessus de 1 (hanche D restée à +1,06 en ft5)
        bord = float(np.minimum(np.maximum(np.abs(self.brut) - 0.87, 0.0) / 0.13, 3.0).sum())
        termes = {
            "progres": 2.0 * h * vv * vv + 0.3 * h,
            "contact": -0.3 * self.appui_interdit(),
            "debout": 2.0 * debout,
            "plat": 2.0 * h * h * (plat - 1.0),
            "pose": -min(c["pose"] * float(e @ e), c["pose_max"]) * debout,
            "calme": -c["calme"] * min(float(dq @ dq), 100.0) * debout,
            "droit": -min(c["droit"] * self.inclinaison2(), 1.0) * debout,
            "limites": -min(c["limites"] * bord, 1.5) * debout,
            "smooth": -c["smooth"] * float((a - self.a_prec) @ (a - self.a_prec)),
            "borne": -c["borne"] * self.exces,
            "torque": -E3.K_TORQUE * float(tau @ tau),
            "couple": -c["couple"] * float(np.square(np.clip(np.abs(tau) - E3.COUPLE_OK_R, 0.0, 0.9)).sum()),
            "courant": -min(c["courant"] * max(0.0, self.courant_total() - E3.COURANT_MAX) ** 2, 4.0),
            "consigne": -c["consigne"] * float(dc @ dc),
            "inversion": -min(c["inversion"] * float(np.maximum(-dc * dcp, 0.0).sum()), E3.INVERSION_MAX),
            "choc": -c["choc"] * min(max(0.0, self.f_choc - E3.F_CHOC), 30.0),
        }
        return float(sum(termes.values())), termes, debout


# ====================================================================== mesures communes (tests du run et examen final)
DEPARTS_TEST = ("dos", "ventre", "aleatoire", "chute")


def mesurer(model, mu, sd, clip, dr, graines, graine0, cfg=None, duree=500, departs=DEPARTS_TEST, env=None, options=None):
    """Rejeu déterministe. « tient » = relevé, ET debout pendant toute la dernière seconde (sauf 10 % des pas)."""
    env = env or RelevageEnvV4(dr=dr, cfg=cfg)
    r = {k: [] for k in ("haut", "releve", "tient", "temps", "choc", "I", "I_max", "inv", "dc", "incl", "bord")}
    par = {}
    for i, dep in enumerate(departs):
        n_ok = 0
        for k in range(graines):
            obs, _ = env.reset(seed=graine0 + 10_000 * i + k, options={"depart": dep, **(options(k) if options else {})})
            prog, deb, cour, inv, dcs, imax = [], [], [], [], [], 0.0
            for t in range(duree):
                env.fort_ok = t < duree - 200        # le temps de se relever avant la mesure finale
                a = model.predict(np.clip((obs - mu) / sd, -clip, clip).astype(np.float32), deterministic=True)[0]
                obs, _, _, _, info = env.step(a)
                it = env.courant_total()
                imax = max(imax, it)
                if t >= duree - 50:
                    prog.append(info["termes"]["progres"])
                    deb.append(info["termes"]["debout"] > 0)
                    cour.append(it)
                    inv.append(np.mean(env.dq_des * env.dq_des_prec < 0))
                    dcs.append(np.degrees(np.abs(env.dq_des)).mean())
            haut, tient = np.mean(prog) > 1.9, bool(env.releve and np.mean(deb) >= 0.9)
            n_ok += tient
            r["haut"].append(haut)
            r["releve"].append(env.releve)
            r["tient"].append(tient)
            r["choc"].append(env.choc_max)
            r["I_max"].append(imax)
            if env.releve:
                r["temps"].append(env.t_releve)
            if tient:
                r["I"].append(np.mean(cour))
                r["inv"].append(np.mean(inv))
                r["dc"].append(np.mean(dcs))
                r["incl"].append(np.degrees(np.sqrt(env.inclinaison2())))
                r["bord"].append(np.max(np.abs(a)))
        par[dep] = n_ok / graines
    moy = lambda x: float(np.mean(x)) if len(x) else float("nan")
    s = {k: moy(v) for k, v in r.items()}
    s["choc30"] = float(np.mean(np.array(r["choc"]) > 30))
    s["n"] = len(r["tient"])
    s["par"] = par
    return s


def phrase(s):
    return (f"tient {s['tient']:.3f} relevé {s['releve']:.3f} haut {s['haut']:.2f} en {s['temps']:.2f} s | choc {s['choc']:.0f} N "
            f"(>30 N {s['choc30']:.0%}) | debout {s['I']:.1f} A, consigne {s['dc']:.2f}°/pas, incl. {s['incl']:.1f}°, "
            f"action max {s['bord']:.2f} | " + " ".join(f"{k} {v:.2f}" for k, v in s["par"].items()))


def note(nom, dr):
    """Classement des modèles : fiabilité d'abord, puis propreté. 1 % de réussite DR = 1 point."""
    z = lambda x, d: d if np.isnan(x) else x
    return (100 * dr["tient"] + 30 * nom["tient"] - 5 * dr["choc30"] - 0.4 * z(dr["I"], 20) - 0.5 * z(dr["incl"], 20)
            - 2 * z(dr["temps"], 10) - 5 * max(0.0, z(nom["bord"], 3) - 0.95))


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    import time
    for cfg in (DEPART, FINAL):
        check_env(RelevageEnvV4(dr=True, cfg=cfg), skip_render_check=True)
    print("check_env OK")
    # l'étape « découverte » doit redonner EXACTEMENT la récompense du run sans filtre du 20/12 (celui qui a marché)
    e = RelevageEnvV4(dr=False)
    o, _ = e.reset(seed=1, options={"depart": "debout"})
    a, tot = e.angle_vers_action(e.q_des), {}
    for _ in range(EP_LEN):
        o, r, _, _, info = e.step(a)
        for k, v in info["termes"].items():
            tot[k] = tot.get(k, 0) + v
    print("tenir debout, relevé", e.releve, {k: round(v) for k, v in tot.items() if abs(v) > 0.5})
    for nom, cfg in (("découverte", DEPART), ("final", FINAL)):
        e = RelevageEnvV4(dr=True, cfg=cfg)
        e.reset(seed=0)
        rng, tot, t0 = np.random.default_rng(0), {}, time.time()
        for n in range(3500):
            _, r, _, tr, info = e.step(rng.normal(0, 0.6, 12))
            assert np.isfinite(r)
            for k, v in info["termes"].items():
                tot[k] = tot.get(k, 0) + v / 3500
            if tr:
                e.reset()
        print(f"{nom}, action aléatoire ({3500 / (time.time() - t0):.0f} pas/s) :", {k: round(v, 3) for k, v in tot.items() if v})
    bl = []
    for k in range(300):
        e.tirer_dr(np.random.default_rng(k)); bl.append(e.tau_max.mean())
    print(f"blocage tiré : {min(bl):.2f} à {max(bl):.2f} N·m, médiane {np.median(bl):.2f}")
