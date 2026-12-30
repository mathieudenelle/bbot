"""
marche_gpu.py — marche_env_v17 en parallèle (n robots) : mêmes 290 observations, 10 actions, récompenses et randomisation que la
version CPU (marche_rapide.py), calculées par lots avec torch. verif_gpu.py compare les deux.

Seules différences voulues :
  - chaque robot garde UN type de terrain et son niveau (Rudin 2021) : avec des milliers de robots, un niveau par type et par robot
    ne monterait jamais ;
  - départ d'épisode tiré dans une banque de robots déjà posés (au lieu de 0,3 s de simulation à chaque reset) ;
  - reliefs tirés dans une banque (renouvelée pendant l'entraînement), tournée/retournée par la commande et la difficulté.
"""
import math

import marche_env_v17 as V                                   # en premier : constantes et modèle
import mujoco
import numpy as np
import torch

import getup_env as G
import gpu_noyau as K
import servo_sts3215 as S

V13, V14, V15, TM = V.V13, V.V14, V.V15, V.TM
TYPES, DT = TM.TYPES, V13.CTRL_DT
TERMES = ("suivi_vx_vy", "suivi_wz", "vivant", "pas", "torse", "pieds", "arret", "energie", "torque", "smooth", "chute", "bute", "avance")


class MarcheGPU:
    def __init__(self, n, device="cuda", variantes=64, graine=0, dr=True, poussees=True):
        self.n, self.dev, self.dr, self.poussees = n, torch.device(device), dr, poussees
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(graine)
        self.rng = np.random.default_rng(graine)
        e = V.MarcheEnv(dr=False)                            # référence CPU : poses, indices, échelles
        m = K.modele_marche(V.TM.XML_SOURCE)
        self.variantes = variantes
        T = self.T = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t, device=self.dev)
        self.N = K.Noyau(m, n, device, cartes=1 + variantes * (len(TYPES) - 1))
        self.torse, self.pieds = e.torse, e.geoms_pieds
        self.corps_pieds = e.corps_pieds
        self.q_repos, self.lo, self.hi, self.ech = T(e.q_repos), T(e.lo), T(e.hi), T(e.echelle)
        self.z_repos, self.demi_semelle = float(e.z_repos), float(e.demi_semelle)
        self.ij = T(e.i_jambes, torch.long)
        self.nominal = {k: v[0].clone() for k, v in self.N.P.items()}
        self.a_dof = T(e.dofs_act, torch.long)
        self.i_ref = {c: T(e.i_ref[c], torch.long) for c in e.i_ref}
        self.gx, self.gy = T(e._gx), T(e._gy)
        self.adr_gyro = int(m.sensor_adr[m.sensor("gyro").id])
        self.masse_const = float(m.body_subtreemass[self.torse]) - e.masse_ref
        self.interdits = [(m.geom(x).id, T(self._sommets(m, x))) for x in ("torse", "tete")]
        z = lambda *s, t=torch.float32: torch.zeros((n, *s), dtype=t, device=self.dev)
        L = torch.long
        self.cmd, self.cmd_virt, self.v_moy = z(3), z(3), z(3)
        self.t, self.prochain, self.t_poussee, self.poussee_pas = z(t=L), z(t=L), z(t=L), z(t=L)
        self.t_entree, self.rattrapage, self.nb_poussees = z(t=L), z(t=L), z(t=L)
        self.ph, self.periode, self.amp, self.w_moy, self.biais = z(), z(), z(), z(), z()
        self.w_filt, self.g_moy, self.poussee = z(2), z(2), z(3)
        self.g_neuf = z(t=torch.bool)
        self.target, self.a_filt, self.last, self.base, self.q_off = z(12), z(12), z(12), z(12), z(12)
        self.R_imu = z(3, 3)
        self.hist = z(max(V.PAS_HIST) + 1, V.N_TRAME)
        self.demande, self.fait, self.suivi, self.n_suivi = z(), z(), z(), z()
        self.diff, self.compte = z(), z(t=torch.bool)
        self.rob = z(3)                                      # kp, couple, frottement (vus par le critique)
        self.gigue = 0.0
        self.fixe = None
        # curriculum
        p = np.array([V.P_TYPES[t] for t in TYPES])
        typ = np.repeat(np.arange(len(TYPES)), np.maximum(1, np.round(p / p.sum() * n).astype(int)))
        typ = np.concatenate([typ, self.rng.choice(len(TYPES), n, p=p / p.sum())])[:n]
        self.typ = T(self.rng.permutation(typ), L)
        self.niveau_t = self.u() * 0.8 + 0.05
        self.niveau = z() + 1.0
        self.niveau_p = z() + 0.5
        # état lu par la commande (copié : réécrit pour les robots remis au départ)
        self.E = {}
        self.nouvelles_cartes()
        self._banque_poses()
        self.reset(torch.arange(n, device=self.dev))

    @staticmethod
    def _sommets(m, nom):
        i = m.geom_dataid[m.geom(nom).id]
        a = m.mesh_vertadr[i]
        return m.mesh_vert[a:a + m.mesh_vertnum[i]].copy()

    # ------------------------------------------------------------------ tirages
    def u(self, a=0.0, b=1.0, s=None):
        return a + (b - a) * torch.rand(s or (self.n,), generator=self.g, device=self.dev)

    def norm(self, *s):
        return torch.randn(s, generator=self.g, device=self.dev)

    # ------------------------------------------------------------------ reliefs
    def nouvelles_cartes(self):
        """Banque de reliefs neufs, difficulté 1 (carte 0 = plat)."""
        for i, t in enumerate(TYPES[1:]):
            for k in range(self.variantes):
                self.N.hauteurs[1 + i * self.variantes + k] = torch.from_numpy(TM.generer(t, 1.0, self.rng))

    def sol(self, x, y):
        """Hauteur du sol au plus proche point de grille ; x, y (n, k)."""
        i = ((x + TM.DEMI) * V.INV_RES + 0.5).long().clamp(0, TM.N - 1)
        j = ((y + TM.DEMI) * V.INV_RES + 0.5).long().clamp(0, TM.N - 1)
        return self.N.hauteurs[self.N.carte.long()[:, None], j, i] * self.N.echelle[:, None]

    # ------------------------------------------------------------------ robot tiré au hasard (mêmes plages que le CPU)
    def tirer_robots(self, i):
        N, P, nom, k = self.N, self.N.P, self.nominal, len(i)
        u = lambda a, b, *s: self.u(a, b, (k, *s))
        if not self.dr:
            return
        D, R = S.DR, G.DR_PLAGES
        mu = u(*R["friction"])
        N.mu[i] = mu
        P["geom_friction"][i, :, 0] = nom["geom_friction"][:, 0] * mu[:, None]
        s = u(*R["masse"], self.N.m.nbody)
        s[:, self.torse] *= u(0.9, 1.2)
        P["body_mass"][i] = nom["body_mass"] * s
        P["body_inertia"][i] = nom["body_inertia"] * s[..., None]
        ipos = nom["body_ipos"].expand(k, -1, -1).clone()
        ipos[:, self.torse] += u(-0.01, 0.01, 3)
        P["body_ipos"][i] = ipos
        v, r = u(*D["tension"])[:, None], S.R_MOT * u(*D["r_chaud"], 12)
        kp = v * S.KP_FW * S.GAIN_ERREUR * S.KT / r * u(*D["kp_disp"], 12)
        P["actuator_gainprm"][i, :, 0], P["actuator_biasprm"][i, :, 1] = kp, -kp
        f = K.FORCE * u(0.75, 1.2)[:, None]
        tau = S.DUTY_MAX * v * S.KT / r * f
        P["actuator_forcerange"][i, :, 0], P["actuator_forcerange"][i, :, 1] = -tau, tau
        ii = i[:, None]
        P["dof_damping"][ii, self.a_dof] = S.VISQUEUX + S.KT ** 2 / r * f
        P["dof_armature"][ii, self.a_dof] = S.ARMATURE * u(*D["armature"], 12)
        P["dof_frictionloss"][ii, self.a_dof] = S.FROTTEMENT * u(*D["frottement"], 12)
        N.vmax[i] = S.VMAX_FW * u(*D["vmax"], 12)
        self.q_off[i] = 2 * u(-G.BRUIT["q_offset"], G.BRUIT["q_offset"], 12)
        souple = u(0.0, 1.0) < 0.5
        N.solref[i] = torch.where(souple, 0.5 * (0.02 + u(0.02, 0.06)), torch.full((k,), 0.02, device=self.dev))   # mélange MuJoCo
        self.k_base[i] = (u(0, 1) * (S.DELAI_BASE_MAX + 1 - S.DELAI_FW)).long() + S.DELAI_FW
        a = 2 * math.pi * u(0, 1)
        self.R_imu[i] = self._rot(torch.cos(a), torch.sin(a), u(0, V13.INCL_IMU_MAX))
        self.biais[i] = u(-V13.BIAIS_GYRO, V13.BIAIS_GYRO)
        self.rob[i] = torch.stack([kp.mean(1) / S.kp_mujoco() - 1, tau.mean(1) / 2.9 - 1, mu - 1], 1)

    @staticmethod
    def _rot(ax, ay, th):
        """Rotation d'angle th autour de l'axe horizontal (ax, ay)."""
        q = torch.stack([torch.cos(th / 2), ax * torch.sin(th / 2), ay * torch.sin(th / 2), torch.zeros_like(th)], -1)
        return K.matrice(q)

    # ------------------------------------------------------------------ poses de départ
    def _banque_poses(self):
        n, N = self.n, self.N
        self.k_base = torch.full((n,), S.DELAI_FW, dtype=torch.long, device=self.dev)
        self.R_imu[:] = torch.eye(3, device=self.dev)
        self.tirer_robots(torch.arange(n, device=self.dev))
        N.k_delai[:] = S.DELAI_FW
        q0 = (self.q_repos + self.u(-0.03, 0.03, (n, 12))).clamp(self.lo, self.hi)
        N.qpos.zero_()
        N.qpos[:, 2], N.qpos[:, 3], N.qpos[:, 7:] = self.z_repos + 0.003, 1.0, q0
        N.qvel.zero_()
        N.warm.zero_()
        N.carte.zero_()
        N.echelle.zero_()
        N.prec[:] = N.lisse[:] = q0
        for _ in range(15):
            N.avancer(q0)
        self._lire()
        ok = (N.qpos[:, 2] - self.z_repos).abs() < 0.02
        assert float(ok.float().mean()) > 0.95, "robots mal posés au départ : physique GPU incorrecte"
        self.B = {k: v[ok].clone() for k, v in dict(qpos=N.qpos, qvel=N.qvel, warm=N.warm, q0=q0, **self.E).items()}

    def _lire(self):
        """Grandeurs de la simulation après un pas (mêmes instants que mj_step)."""
        N, E = self.N, self.E
        p = self.pieds
        E["R"], E["gyro"] = K.matrice(N.xquat[:, self.torse]), N.capteurs[:, self.adr_gyro:self.adr_gyro + 3].clone()
        E["pp"], E["Rp"], E["vp"] = N.gpos[:, p].clone(), K.matrice(N.gquat[:, p]), N.cvel[:, self.corps_pieds, 3:5].clone()
        E["F"], E["app"] = N.couple.clone(), N.appuis.clone()

    # ------------------------------------------------------------------ départ d'épisode
    def reset(self, i, terrain=None):
        k = len(i)
        if k == 0:
            return
        N = self.N
        self.tirer_robots(i)
        b = torch.randint(len(self.B["q0"]), (k,), generator=self.g, device=self.dev)
        N.qpos[i], N.qvel[i], N.warm[i] = self.B["qpos"][b], self.B["qvel"][b], self.B["warm"][b]
        for c in self.E:
            self.E[c][i] = self.B[c][b]
        N.xfrc[i] = 0.0
        q0 = self.B["q0"][b]
        N.prec[i] = N.lisse[i] = self.target[i] = self.base[i] = q0
        for a in (self.t, self.poussee_pas, self.nb_poussees, self.rattrapage, self.amp, self.ph, self.w_moy, self.w_filt, self.cmd_virt, self.v_moy,
                  self.a_filt, self.last, self.demande, self.fait, self.suivi, self.n_suivi):
            a[i] = 0
        self.t_poussee[i] = self.t_entree[i] = -10 ** 6
        self.g_neuf[i] = True
        self.periode[i] = V13.PERIODE_LENTE
        # terrain : au niveau du robot (compte pour le niveau) ou révision plus facile
        if terrain is None:
            c = self.u(s=(k,)) < 0.75
            self.compte[i] = c
            n = self.niveau_t[i]
            self.diff[i] = torch.where(c, n, n * self.u(s=(k,)))
        plat = self.typ[i] == 0
        carte = 1 + (self.typ[i] - 1) * self.variantes + torch.randint(self.variantes, (k,), generator=self.g, device=self.dev)
        N.carte[i] = torch.where(plat, 0, carte).int()
        self.diff[i] = torch.where(plat, 0.0, self.diff[i])
        N.echelle[i] = self.diff[i]
        self.tirer_commandes(i)
        self._gigue()
        o = self._obs(i, neuf=True)
        return o

    def tirer_commandes(self, i):
        k = len(i)
        if k == 0:
            return
        u = lambda a=0.0, b=1.0: self.u(a, b, (k,))
        a, b = V13.CHANGE_CMD
        self.prochain[i] = self.t[i] + (a + u() * (b - a)).long()
        if self.fixe is not None:
            self.cmd[i] = self.fixe
            return
        kv, VX, VY, WZ = self.niveau[i], V13.VX, V13.VY, V13.WZ
        o, m = torch.zeros(k, device=self.dev), u()
        ymax = VY[1] * kv
        ymin = torch.clamp(0.5 * ymax, max=0.02)
        lat = torch.stack([o, torch.where(u() < 0.5, -1.0, 1.0) * (ymin + u() * (ymax - ymin)), torch.where(u() < 0.3, u(-0.2, 0.2) * kv, o)], 1)
        haut = torch.clamp(0.5 * VX[0] * kv, max=-0.01)
        rec = torch.stack([VX[0] * kv + u() * (haut - VX[0] * kv), o, torch.where(u() < 0.3, u(*WZ) * kv * 0.5, o)], 1)
        lib = torch.stack([u(*VX) * kv, torch.where(u() < 0.5, u(*VY) * kv, o), torch.where(u() < 0.5, u(*WZ) * kv, o)], 1)
        c = torch.where((m < V13.P_LATERAL)[:, None], lat, torch.where((m < V13.P_LATERAL + V13.P_RECUL)[:, None], rec, lib))
        self.cmd[i] = torch.where((u() < V13.P_IMMOBILE)[:, None], 0.0, c)

    # ------------------------------------------------------------------ outils
    def immobile(self):
        c = self.cmd.abs()
        return (c[:, 0] < V13.SEUIL_CMD) & (c[:, 1] < V13.SEUIL_CMD) & (c[:, 2] < 2 * V13.SEUIL_CMD)

    def z_rel(self):
        p = self.E["pp"]
        return self.N.qpos[:, 2] - self.sol(p[..., 0], p[..., 1]).mean(1)

    def hauteur_pieds(self):
        p, R = self.E["pp"], self.E["Rp"]
        f = torch.tensor([-0.03, 0.0, 0.03], device=self.dev)
        x = (p[..., 0:1] + f * R[..., 0, 0:1]).reshape(self.n, 6)
        y = (p[..., 1:2] + f * R[..., 1, 0:1]).reshape(self.n, 6)
        return p[..., 2] - self.demi_semelle - self.sol(x, y).reshape(self.n, 2, 3).amax(2)

    def ref_marche(self):
        c = torch.where(((self.rattrapage > 0) & self.immobile())[:, None], self.cmd_virt, self.cmd)
        d = torch.zeros((self.n, 12), device=self.dev)
        for k in (0, 1):
            lp = (self.ph - 0.5 * k) % 1.0
            leve = torch.where(lp < 0.5, torch.sin(2 * math.pi * lp), 0.0)
            co = torch.cos(2 * math.pi * lp)
            pas = V14.REF_PAS_V14 * (self.periode / 0.3) * c[:, 0] * co
            r = self.i_ref
            d[:, r["hanche_tangage"][k]] = -V14.REF_LEVE_V14 * leve + pas
            d[:, r["genou"][k]] = 2 * V14.REF_LEVE_V14 * leve
            d[:, r["cheville"][k]] = -V14.REF_LEVE_V14 * leve - pas
            d[:, r["hanche_lacet"][k]] = -V14.REF_LACET_V14 * c[:, 2] * co
            d[:, r["hanche_roulis"][k]] = V14.REF_ROULIS_V14 * c[:, 1] * co
        return torch.deg2rad(d)

    def _gigue(self):
        """Latence du prochain pas : celle du robot, plus 0 à 6 ms de temps en temps."""
        k = self.k_base.clone()
        if self.dr:
            plus = (self.u() * (S.GIGUE_MAX + 1)).long()
            k = torch.where(self.u() < S.P_GIGUE, k + plus, k).clamp(max=S.DELAI_MAX)
        self.N.k_delai[:] = k.int()

    def imu(self):
        E = self.E
        g, w = -E["R"][:, 2], E["gyro"]
        g, w = (self.R_imu @ g[..., None])[..., 0], (self.R_imu @ w[..., None])[..., 0]
        if self.dr:
            g = g + G.BRUIT["gravite"] * self.norm(self.n, 3)
            w = w + G.BRUIT["gyro"] * self.norm(self.n, 3)
            w[:, 2] += self.biais
        return g, w

    # ------------------------------------------------------------------ un pas de 20 ms
    def step(self, action):
        n, N, dev = self.n, self.N, self.dev
        a = torch.zeros((n, 12), device=dev)
        a[:, self.ij] = action.clamp(-1, 1)
        imm = self.immobile()
        en_r = imm & (self.rattrapage > 0)
        cible = (~imm | en_r).float()
        self.amp = (self.amp + torch.sign(cible - self.amp) * torch.where(en_r, V15.REF_TAUX_RATT, V13.REF_TAUX)).clamp(0, 1)
        self.base = self.q_repos + self.amp[:, None] * self.ref_marche()
        self.a_filt = G.ALPHA * a + (1 - G.ALPHA) * self.a_filt
        voulu = torch.minimum(torch.maximum(self.base + self.ech * self.a_filt, self.lo), self.hi)
        self.target = self.target + (voulu - self.target).clamp(-G.MAX_DELTA, G.MAX_DELTA)
        self._pousser(imm)
        N.avancer(self.target)
        self.t += 1
        # garde-fou numérique : robot instable -> remis au départ, compté comme une chute
        casse = ~(torch.isfinite(N.qpos).all(1) & torch.isfinite(N.qvel).all(1)) | (N.qvel.abs().amax(1) > 200)
        self._lire()
        if bool(casse.any()):
            i = casse.nonzero()[:, 0]
            for x, c in ((N.qpos, "qpos"), (N.qvel, "qvel"), (N.warm, "warm")):
                x[i] = self.B[c][0]
            for c in self.E:
                self.E[c][i] = self.B[c][0]
        g, w = self.imu()
        self.w_moy += V13.K_MOY_GYRO * (w[:, 2] - self.w_moy)
        self.w_filt += V15.ALPHA_GYRO * (w[:, :2] - self.w_filt)
        self.g_moy = torch.where(self.g_neuf[:, None], g[:, :2], self.g_moy)
        self.g_neuf[:] = False
        self.g_moy = self.g_moy + V15.ALPHA_INCL * (g[:, :2] - self.g_moy)
        self._rattrapages(imm, g, w)
        self.ph = torch.where(imm & (self.rattrapage == 0), self.ph, (self.ph + DT / self.periode) % 1.0)

        E = self.E
        zr = self.z_rel()
        tombe = (zr < V13.Z_CHUTE) | (-E["R"][:, 2, 2] > V13.INCLINAISON_CHUTE) | self._appui_interdit()
        r, T = self._recompense(a, tombe, imm, zr)
        r = torch.where(casse, -5.0, r)
        tombe = tombe | casse
        self.last = a
        i = (self.t >= self.prochain).nonzero()[:, 0]
        self.suivi += torch.where(imm, 0.0, T["suivi_vx_vy"] / 1.5)
        self.n_suivi += (~imm).float()
        if self.fixe is None:
            self.tirer_commandes(i)
        bout = (self.t >= V13.EP_LEN) | (N.qpos[:, :2].abs().amax(1) > V.BORD)
        fin = tombe | bout
        self._gigue()
        obs = self._obs()
        self.infos = {}
        obs_fin = None
        if bool(fin.any()):
            i = fin.nonzero()[:, 0]
            part = torch.where(self.demande[i] > 0.3, self.fait[i] / self.demande[i].clamp(min=1e-6), torch.nan)
            self.infos = dict(typ=self.typ[i].clone(), diff=self.diff[i].clone(), tombe=tombe[i], part=part, duree=self.t[i].clone())
            obs_fin = obs[i].clone()
            self._curriculum(i, tombe[i], part)
            obs[i] = self.reset(i)
            self.infos["i"] = i
        return obs, r, tombe, fin, obs_fin, T

    def _pousser(self, imm):
        if not (self.dr and self.poussees):
            return
        p = torch.where(imm, V13.PROBA_POUSSEE_ARRET, G.POUSSEE["proba"])
        go = (self.t > 50) & (self.poussee_pas == 0) & (self.u() < p)
        ang = 2 * math.pi * self.u()
        f = self.u(0.3, 1.0) * (V15.F_MIN_CUR + self.niveau_p * (V13.POUSSEE_MAX - V15.F_MIN_CUR))
        nv = torch.stack([f * torch.cos(ang), f * torch.sin(ang), torch.zeros_like(f)], 1)
        self.poussee = torch.where(go[:, None], nv, self.poussee)
        self.poussee_pas = torch.where(go, G.POUSSEE["duree"], self.poussee_pas)
        self.t_poussee = torch.where(go, self.t, self.t_poussee)
        self.nb_poussees += go
        self.N.xfrc[:, self.torse, :3] = torch.where((self.poussee_pas > 0)[:, None], self.poussee, 0.0)
        self.poussee_pas = (self.poussee_pas - 1).clamp(min=0)

    def _rattrapages(self, imm, g, w):
        incl = torch.asin(g[:, :2].norm(dim=1).clamp(max=1.0))
        rel = torch.asin((g[:, :2] - self.g_moy).norm(dim=1).clamp(max=1.0))
        gy = w[:, :2].norm(dim=1)
        dedans = self.rattrapage > 0
        prolonge = ((rel > V15.SEUIL_INCL_REL_PROLONGE) | (incl > V15.SEUIL_INCL_ABS) | (gy > V15.SEUIL_GYRO_PROLONGE)) \
            & (self.t - self.t_entree < V15.RATT_MAX)
        entre = (rel > V15.SEUIL_INCL_REL) | (incl > V15.SEUIL_INCL_ABS) | (gy > V13.SEUIL_GYRO_RATTRAPAGE)
        self.t_entree = torch.where(imm & ~dedans & entre, self.t, self.t_entree)
        des = torch.where(dedans, prolonge, entre)
        self.rattrapage = torch.where(imm, torch.where(des, V13.DUREE_RATTRAPAGE, (self.rattrapage - 1).clamp(min=0)), 0)
        actif = (self.rattrapage > 0)
        est = V15.K_CAP * V15.H_CAP * torch.stack([self.w_filt[:, 1], -self.w_filt[:, 0]], 1)
        est = torch.stack([est[:, 0].clamp(*V15.VX_CAP), est[:, 1].clamp(-V15.VY_CAP, V15.VY_CAP), torch.zeros_like(incl)], 1)
        self.cmd_virt = torch.where(actif[:, None], self.cmd_virt + V15.ALPHA_CAP * (est - self.cmd_virt), 0.0)
        c = self.cmd
        s = torch.maximum(torch.where(c[:, 0] > 0, c[:, 0] / V13.VX[1], c[:, 0] / V13.VX[0]),
                          torch.maximum(c[:, 1].abs() / V13.VY[1], c[:, 2].abs() / V13.WZ[1])).clamp(0, 1)
        p = V13.PERIODE_LENTE - (V13.PERIODE_LENTE - V13.PERIODE_RAPIDE) * s
        self.periode = torch.where(actif, V13.PERIODE_RAPIDE, p)

    def _appui_interdit(self):
        N, out = self.N, torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        z = N.qpos[:, 2] - self.sol(N.qpos[:, 0:1], N.qpos[:, 1:2])[:, 0]
        i = (z <= 0.14).nonzero()[:, 0]                      # au-dessus, tête et torse ne peuvent pas toucher sans être déjà tombé
        if len(i):
            h, ca, ec = N.hauteurs, N.carte.long()[i, None], N.echelle[i, None]
            for g, s in self.interdits:
                p = N.gpos[i, g][:, None] + s @ K.matrice(N.gquat[i, g]).transpose(1, 2)
                a = ((p[..., 0] + TM.DEMI) * V.INV_RES + 0.5).long().clamp(0, TM.N - 1)
                b = ((p[..., 1] + TM.DEMI) * V.INV_RES + 0.5).long().clamp(0, TM.N - 1)
                out[i] |= (p[..., 2] < h[ca, b, a] * ec).any(1)
        return out

    # ------------------------------------------------------------------ récompense (= marche_rapide._reward)
    def _recompense(self, a, tombe, imm, z_rel):
        N, E = self.N, self.E
        R, qv = E["R"], N.qvel
        cap = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        c, s = torch.cos(cap), torch.sin(cap)
        v0, v1, wz = c * qv[:, 0] + s * qv[:, 1], -s * qv[:, 0] + c * qv[:, 1], qv[:, 5]
        self.v_moy += V13.K_MOY * (torch.stack([v0, v1, wz], 1) - self.v_moy)
        vm, cmd = self.v_moy, self.cmd
        ct, forces, bute = E["app"][:, :2] > 0, E["app"][:, 2:4], E["app"][:, 4]
        F, dq, q = E["F"], qv[:, 6:], N.qpos[:, 7:]
        k = self.diff
        arrete = imm & (self.rattrapage == 0)
        e1 = ((q - self.q_repos)[:, self.ij] ** 2).sum(1).clamp(max=5.0)
        e2 = ((q - self.base)[:, self.ij] ** 2).sum(1).clamp(max=5.0)
        l0 = self.ph < 0.5
        hp = self.hauteur_pieds()
        h = torch.where(l0, hp[:, 0], hp[:, 1]).clamp(0, V14.CLEARANCE) / V14.CLEARANCE
        bons = ((ct[:, 0] != l0).float() + (ct[:, 1] == l0).float()) / 2
        pas = torch.where(arrete, 0.3 * ct.all(1).float(), torch.where(imm, -V13.K_RATTRAPAGE, 0.6 * (bons - 0.5) + 0.5 * h))
        arret = torch.where(arrete, -(V13.K_CALME_ARRET * (dq ** 2).sum(1).clamp(max=100.0) + V13.K_REPOS * e1),
                            torch.where(imm, -V13.K_REPOS * e2, 0.0))
        glisse = (ct * E["vp"].norm(dim=2)).sum(1)
        plat = (ct * (1.0 - E["Rp"][:, :, 2, 2])).sum(1)
        n = cmd[:, :2].norm(dim=1)
        va = n > V13.SEUIL_CMD
        nn = n.clamp(min=1e-6)
        T = {
            "suivi_vx_vy": 1.5 * torch.exp(-((cmd[:, :2] - vm[:, :2]) ** 2).sum(1) / (0.004 + 0.006 * k)),
            "suivi_wz": 0.8 * torch.exp(-(cmd[:, 2] - vm[:, 2]) ** 2 / 0.05),
            "vivant": torch.full_like(k, 0.3),
            "pas": pas,
            "torse": -(2.0 * (R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2) + 0.02 * (qv[:, 3] ** 2 + qv[:, 4] ** 2))
            - 50.0 * (1.0 - 0.6 * k) * ((z_rel - self.z_repos) ** 2).clamp(max=0.01),
            "pieds": -(V13.K_GLISSE * glisse + V13.K_IMPACT * (forces - V13.F_IMPACT).clamp(min=0).sum(1) + V14.K_PLAT * plat),
            "arret": arret,
            "energie": -V13.K_ENERGIE * (F * dq).abs().sum(1),
            "torque": -0.002 * (F ** 2).sum(1),
            "smooth": -G.K_SMOOTH * 0.5 * ((a - self.last) ** 2).sum(1),
            "chute": -5.0 * tombe.float(),
            "bute": -V.K_BUTE * (bute - 3.0).clamp(0, 40.0),
            "avance": torch.where(va, V.K_AVANCE * ((vm[:, :2] * cmd[:, :2]).sum(1) / nn ** 2).clamp(-1, 1), 0.0),
        }
        self.demande += torch.where(va, n * DT, 0.0)
        self.fait += torch.where(va, (v0 * cmd[:, 0] + v1 * cmd[:, 1]) / nn * DT, 0.0)
        return sum(T.values()), T

    # ------------------------------------------------------------------ observation (= marche_rapide._obs)
    def _obs(self, i=None, neuf=False):
        N, E, dev = self.N, self.E, self.dev
        if i is None:
            i = slice(None)
        S_ = lambda x: x[i]
        R = S_(E["R"])
        k = len(R)
        g, w, q, dq = -R[:, 2], S_(E["gyro"]), S_(N.qpos)[:, 7:], S_(N.qvel)[:, 6:]
        if self.dr:
            B = G.BRUIT
            g, w = g + B["gravite"] * self.norm(k, 3), w + B["gyro"] * self.norm(k, 3)
            q, dq = q + S_(self.q_off) + B["q"] * self.norm(k, 12), dq + B["dq"] * self.norm(k, 12)
        ij, Ri = self.ij, S_(self.R_imu)
        ph, cmd = 2 * math.pi * S_(self.ph), S_(self.cmd)
        b = torch.cat([(Ri @ g[..., None])[..., 0], (Ri @ (0.25 * w)[..., None])[..., 0], q[:, ij], 0.05 * dq[:, ij], S_(self.last)[:, ij],
                       cmd * torch.tensor([5.0, 5.0, 1.0], device=dev), torch.sin(ph)[:, None], torch.cos(ph)[:, None],
                       V13.ECHELLE_GYRO_MOY * S_(self.w_moy)[:, None]], 1)
        err = S_(self.target)[:, ij] - q[:, ij]
        trame = torch.cat([b[:, :36], err], 1)[:, None]
        if neuf:
            h = trame.expand(-1, self.hist.shape[1], -1)
        else:
            h = torch.cat([trame, S_(self.hist)[:, :-1]], 1)
        self.hist[i] = h
        cap = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        c, s = torch.cos(cap)[:, None], torch.sin(cap)[:, None]
        p, v = S_(N.qpos), S_(N.qvel)
        # reliefs, garde : calculés sur tous les robots (indices simples), puis découpés
        co, si = torch.cos(self._cap()), torch.sin(self._cap())
        rel = self.sol(N.qpos[:, 0:1] + co * self.gx - si * self.gy, N.qpos[:, 1:2] + si * self.gx + co * self.gy)[i]
        px = torch.where((S_(self.poussee_pas) > 0)[:, None], S_(self.poussee), 0.0)
        app = S_(E["app"])
        un = torch.ones((k, 1), device=dev)
        priv = torch.cat([
            5 * (c * v[:, 0:1] + s * v[:, 1:2]), 5 * (-s * v[:, 0:1] + c * v[:, 1:2]), 5 * v[:, 2:3],
            10 * (S_(self.z_rel()) - self.z_repos)[:, None], 20 * S_(self.hauteur_pieds()), (app[:, :2] > 0).float(), 0.05 * app[:, 2:4],
            20 * (rel - (p[:, 2:3] - self.z_repos)), S_(self.rob), self.masse_const * un, 0.1 * S_(self.k_base)[:, None].float(),
            S_(self.diff)[:, None], 0.2 * (c * px[:, 0:1] + s * px[:, 1:2]), 0.2 * (-s * px[:, 0:1] + c * px[:, 1:2]), 0 * un], 1)
        return torch.cat([b, err, *[h[:, x] for x in V.PAS_HIST], priv], 1)

    def _cap(self):
        R = self.E["R"]
        return torch.atan2(R[:, 1, 0], R[:, 0, 0])[:, None]

    # ------------------------------------------------------------------ niveaux
    def _curriculum(self, i, tombe, part):
        due = tombe & (self.t[i] - self.t_poussee[i] <= V15.DUREE_LIEN_POUSSEE)
        p = self.niveau_p[i]
        self.niveau_p[i] = torch.where(due, p - 0.05, torch.where(~tombe & (self.nb_poussees[i] > 0), p + 0.05, p)).clamp(0, 1)
        score, v = self.suivi[i] / self.n_suivi[i].clamp(min=1), self.niveau[i]
        v = torch.where(tombe & ~due & (self.t[i] < V13.EP_LEN // 2), v - 0.05, torch.where(~tombe & (score > 0.6), v + 0.05, v))
        self.niveau[i] = v.clamp(0.7, 1.0)
        n, c = self.niveau_t[i], self.compte[i] & (self.typ[i] > 0)
        moins, plus = (tombe & ~due) | (part < 0.4), ~tombe & (part > 0.7)
        self.niveau_t[i] = torch.where(c & moins, n - 0.03, torch.where(c & plus, n + 0.05, n)).clamp(0.05, 1.0)

    def etat(self):
        return {k: getattr(self, k).cpu() for k in ("typ", "niveau_t", "niveau", "niveau_p")}

    def charger(self, e):
        if len(e["typ"]) == self.n:
            for k, v in e.items():
                getattr(self, k)[:] = v.to(self.dev)
        else:                                                # autre nombre de robots : on tire dans les niveaux connus
            for t in range(len(TYPES)):
                a, b = (e["typ"] == t).nonzero()[:, 0], (self.typ == t).nonzero()[:, 0]
                if len(a) and len(b):
                    j = a[torch.randint(len(a), (len(b),))]
                    for k in ("niveau_t", "niveau", "niveau_p"):
                        getattr(self, k)[b] = e[k][j].to(self.dev)
