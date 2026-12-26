"""
marche_rapide.py — marche_env_v17 accélérée, À RÉSULTAT IDENTIQUE (mêmes nombres aléatoires, même physique) : calculs
scalaires au lieu de petits tableaux numpy, consignes des 10 sous-pas préparées d'avance, valeurs partagées dans un pas.
  python marche_rapide.py      # compare à l'original, pas à pas, sur tous les terrains, et mesure la vitesse
"""
import math

import marche_env_v17 as V
import mujoco
import numpy as np

import getup_env as G
import servo_sts3215 as S

V13, V14, V15, TM = V.V13, V.V14, V.V15, V.TM
RAD = math.pi / 180
_IX = np.zeros((2, 3))


class MarcheEnvRapide(V.MarcheEnv):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._adr_gyro = int(self.m.sensor_adr[self.m.sensor("gyro").id])
        self._j6 = self.qadr[self.i_jambes]
        self._hp = (-1, None)
        self._ref = [[self.i_ref[c][k] for c in ("hanche_tangage", "genou", "cheville", "hanche_lacet", "hanche_roulis")]
                     for k in (0, 1)]
        self._priv = np.zeros(V.N_PRIV)
        self._kp_nom = float(np.mean(self.nominal["kp"]))

    # ------------------------------------------------------------------ capteurs et outils
    def gravite_projetee(self):
        R = self.d.xmat[self.torse]
        return np.array([-R[6], -R[7], -R[8]])

    def gyro(self):
        a = self._adr_gyro
        return self.d.sensordata[a:a + 3].copy()

    def immobile(self):
        c = self.cmd
        return abs(c[0]) < V13.SEUIL_CMD and abs(c[1]) < V13.SEUIL_CMD and abs(c[2]) < 2 * V13.SEUIL_CMD

    def hauteur_pieds(self):
        if self._hp[0] != self.t_ct:
            d, h, out = self.d, self.h, np.empty(2)
            for k, g in enumerate(self.geoms_pieds):
                p, R = d.geom_xpos[g].tolist(), d.geom_xmat[g]
                dx, dy, s = 0.03 * float(R[0]), 0.03 * float(R[3]), -9.0
                for f in (-1.0, 0.0, 1.0):
                    i = min(max(int((p[0] + f * dx + TM.DEMI) * V.INV_RES + 0.5), 0), TM.N - 1)
                    j = min(max(int((p[1] + f * dy + TM.DEMI) * V.INV_RES + 0.5), 0), TM.N - 1)
                    s = max(s, float(h[j, i]))
                out[k] = p[2] - self.demi_semelle - s
            self._hp = (self.t_ct, out)
        return self._hp[1]

    def ref_marche(self):
        if self.rattrapage > 0 and self.immobile():
            vx, vy, wz = self.cmd_virt.tolist()
        else:
            vx, vy, wz = (float(x) for x in self.cmd)
        d = np.zeros(self.nu)
        for k in (0, 1):
            lp = (self.ph - 0.5 * k) % 1.0
            leve = math.sin(math.pi * lp / 0.5) if lp < 0.5 else 0.0
            c = math.cos(2 * math.pi * lp)
            pas = V14.REF_PAS_V14 * (self.periode / 0.3) * vx * c
            h, g, ch, l, r = self._ref[k]
            d[h] = -V14.REF_LEVE_V14 * leve + pas
            d[g] = 2 * V14.REF_LEVE_V14 * leve
            d[ch] = -V14.REF_LEVE_V14 * leve - pas
            d[l] = -V14.REF_LACET_V14 * wz * c
            d[r] = V14.REF_ROULIS_V14 * vy * c
        return np.radians(d)

    # ------------------------------------------------------------------ physique
    def physique(self):
        d, m, step = self.d, self.m, mujoco.mj_step
        nouvelle = d.ctrl.copy()
        k = self.k_delai
        if self.p_gigue and self.np_random.random() < self.p_gigue:
            k += int(self.np_random.integers(0, S.GIGUE_MAX + 1))
        k = min(k, S.DELAI_MAX)
        pas_max = self.vmax * m.opt.timestep
        lisse, ctrl = self.ctrl_lisse, d.ctrl
        for j in range(G.DECIM):
            e = (self.ctrl_prec if j < k else nouvelle) - lisse
            lisse = lisse + np.minimum(np.maximum(e, -pas_max), pas_max)
            ctrl[:] = lisse
            step(m, d)
        ctrl[:] = nouvelle
        self.ctrl_lisse, self.ctrl_prec, self.f_choc = lisse, nouvelle, 0.0
        self.t_ct += 1

    # ------------------------------------------------------------------ observation
    def _obs(self):
        d, r = self.d, self.np_random
        g, w = self.gravite_projetee(), self.gyro()
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        if self.dr:
            B = G.BRUIT
            g = g + r.normal(0, B["gravite"], 3)
            w = w + r.normal(0, B["gyro"], 3)
            q = q + self.q_offset + r.normal(0, B["q"], self.nu)
            dq = dq + r.normal(0, B["dq"], self.nu)
        ij = self.i_jambes
        o = np.empty(V.N_TOTAL, np.float32)
        # comme l'original : passage en float32 AVANT la rotation de l'IMU
        o[0:3] = self.R_imu @ g.astype(np.float32)
        o[3:6] = self.R_imu @ (w * 0.25).astype(np.float32)
        o[6:16], o[16:26], o[26:36] = q[ij], (dq * 0.05)[ij], self.last_action[ij]
        ph = 2 * np.pi * self.ph
        c0 = self.cmd
        o[36:42] = (c0[0] * 5.0, c0[1] * 5.0, c0[2], math.sin(ph), math.cos(ph), self.w_moy * V13.ECHELLE_GYRO_MOY)
        o[42:52] = self.target[ij] - o[6:16]
        trame = np.empty(V.N_TRAME, np.float32)
        trame[:36], trame[36:] = o[:36], o[42:52]
        if self.hist is None:
            self.hist = [trame] * (max(V.PAS_HIST) + 1)
        else:
            self.hist.insert(0, trame)
            self.hist.pop()
        a = 52
        for k in V.PAS_HIST:
            o[a:a + 46] = self.hist[k]
            a += 46

        R = d.xmat[self.torse]
        cap = math.atan2(R[3], R[0])
        c, s = math.cos(cap), math.sin(cap)
        x, y, z = d.qpos[:3].tolist()
        vx, vy, vz = d.qvel[:3].tolist()
        ct, f, _ = self._contacts()
        p, m, n = self._priv, self.m, self.nominal
        p[0], p[1], p[2] = 5 * (c * vx + s * vy), 5 * (-s * vx + c * vy), 5 * vz
        p[3] = 10 * (self.z_rel() - self.z_repos)
        p[4:6], p[6:8], p[8:10] = 20 * self.hauteur_pieds(), ct, 0.05 * f
        p[10:45] = 20 * (self.sol_sous(x + c * self._gx - s * self._gy, y + s * self._gx + c * self._gy) - (z - self.z_repos))
        if self._zrob != self._nb_reset:
            self._zrob = self._nb_reset
            self._rob = (np.mean(m.actuator_gainprm[:, 0]) / self._kp_nom - 1, np.mean(self.tau_max) / 2.9 - 1,
                         m.geom_friction[self.sol, 0] - 1, m.body_subtreemass[self.torse] - self.masse_ref)
        p[45:49] = self._rob
        p[49], p[50] = self.k_delai / 10.0, self.diff
        px, py = self.poussee[:2] if self.poussee_pas > 0 else (0.0, 0.0)
        p[51], p[52], p[53] = 0.2 * (c * px + s * py), 0.2 * (-s * px + c * py), 0.0
        o[V.N_ACTEUR:] = p
        return o

    _zrob, _nb_reset = -1, 0

    def reset(self, seed=None, options=None):
        self._nb_reset += 1
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------------ récompense (v14 + v15 + v17 en un passage)
    def _reward(self, action, tombe):
        d = self.d
        R = d.xmat[self.torse]
        cap = math.atan2(R[3], R[0])
        c, s = math.cos(cap), math.sin(cap)
        qv = d.qvel[:6].tolist()
        v0, v1, wz = c * qv[0] + s * qv[1], -s * qv[0] + c * qv[1], qv[5]
        vm, K = self.v_moy, V13.K_MOY
        self.v_moy = vm = vm + K * (np.array([v0, v1, wz]) - vm)
        mx, my, mw = vm.tolist()
        cx, cy, cw = (float(u) for u in self.cmd)
        ct, forces, bute = self._contacts()
        c0, c1 = bool(ct[0]), bool(ct[1])
        F, dq = d.actuator_force, d.qvel[self.dadr]
        ph = self.ph
        k = self.diff if self.typ != "plat" else 0.0
        if self.immobile():
            arrete = self.rattrapage == 0
            if arrete:
                pas = 0.3 * float(c0 and c1)
                e = d.qpos[self._j6] - self.q_repos[self.i_jambes]
                arret = -(V13.K_CALME_ARRET * min(float(dq @ dq), 100.0) + V13.K_REPOS * min(float(e @ e), 5.0))
            else:                                             # rattrapage : règles de la v15
                pas = -V13.K_RATTRAPAGE
                e = (d.qpos[self.qadr] - self.base_courante)[self.i_jambes]
                arret = -V13.K_REPOS * min(float(e @ e), 5.0)
        else:
            hp, C = self.hauteur_pieds(), V14.CLEARANCE
            l0 = ph < 0.5
            bons = ((c0 != l0) + (c1 == l0)) / 2
            pas = 0.6 * (bons - 0.5) + 0.5 * min(max(float(hp[0 if l0 else 1]), 0.0), C) / C
            arret = 0.0
        glisse = plat = 0.0
        for on, b, g in ((c0, self.corps_pieds[0], self.geoms_pieds[0]), (c1, self.corps_pieds[1], self.geoms_pieds[1])):
            if on:
                u = d.cvel[b].tolist()
                glisse += math.sqrt(u[3] ** 2 + u[4] ** 2)
                plat += 1.0 - float(d.geom_xmat[g][8])
        zr = self.z_repos
        T = {
            "suivi_vx_vy": 1.5 * math.exp(-((cx - mx) ** 2 + (cy - my) ** 2) / (0.004 + 0.006 * k)),
            "suivi_wz": 0.8 * math.exp(-(cw - mw) ** 2 / 0.05),
            "vivant": 0.3,
            "pas": pas,
            "torse": -(2.0 * (R[6] ** 2 + R[7] ** 2) + 0.02 * (qv[3] ** 2 + qv[4] ** 2))
            - 50.0 * (1.0 - 0.6 * k) * min((self.z_rel() - zr) ** 2, 0.01),
            "pieds": -(V13.K_GLISSE * glisse + V13.K_IMPACT * float(np.maximum(forces - V13.F_IMPACT, 0.0).sum())
                       + V14.K_PLAT * plat),
            "arret": arret,
            "energie": -V13.K_ENERGIE * float(np.abs(F * dq).sum()),
            "torque": -0.002 * float(F @ F),
            "smooth": -G.K_SMOOTH * 0.5 * float(((action - self.last_action) ** 2).sum()),
            "chute": -5.0 * float(tombe),
            "bute": -V.K_BUTE * min(max(0.0, bute - 3.0), 40.0),
        }
        n = math.hypot(cx, cy)
        if n > V13.SEUIL_CMD:
            T["avance"] = V.K_AVANCE * min(max((mx * cx + my * cy) / n ** 2, -1.0), 1.0)
            self.demande += n * V13.CTRL_DT
            self.fait += (v0 * cx + v1 * cy) / n * V13.CTRL_DT
        return float(sum(T.values())), T


if __name__ == "__main__":
    import time
    pire, n = 0.0, 0
    for i, typ in enumerate(TM.TYPES * 2):
        a, b = V.MarcheEnv(dr=True), MarcheEnvRapide(dr=True)
        opt = dict(terrain=(typ, 0.6)) if i < len(TM.TYPES) else None
        oa, _ = a.reset(seed=i, options=opt)
        ob, _ = b.reset(seed=i, options=opt)
        r = np.random.default_rng(i)
        for t in range(700):
            pire = max(pire, float(np.abs(oa - ob).max()))
            u = r.normal(0, 0.15, 10)
            oa, ra, fa, ta, ia = a.step(u)
            ob, rb, fb, tb, ib = b.step(u)
            assert (fa, ta) == (fb, tb), (typ, t)
            dr = max(abs(ia["termes"][k] - ib["termes"][k]) for k in ia["termes"])
            assert dr < 1e-6, (typ, t, {k: (ia["termes"][k], ib["termes"][k]) for k in ia["termes"]})
            pire, n = max(pire, dr), n + 1
            if fa or ta:
                assert a.niveaux == b.niveaux
                oa, ob = a.reset()[0], b.reset()[0]
    print(f"identique à l'original : écart max {pire:.1e} sur {n} pas")
    for nom, C in (("original", V.MarcheEnv), ("rapide", MarcheEnvRapide)):
        e = C(dr=True)
        e.reset(seed=0)
        t0 = time.perf_counter()
        for _ in range(4000):
            _, _, f, t, _ = e.step(np.zeros(10))
            if f or t:
                e.reset()
        print(f"{nom} : {4000 / (time.perf_counter() - t0):.0f} pas/s par coeur")
