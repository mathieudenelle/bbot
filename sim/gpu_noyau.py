"""
gpu_noyau.py — physique de Bbot en parallèle sur GPU (MuJoCo Warp), même robot et même servo que les environnements CPU.

Appuis sur le relief calculés ici, PAS par MuJoCo Warp : sur un heightfield, il traite chaque petit triangle séparément et
invente des normales inclinées (jusqu'à 24° sur sol PLAT, mesuré le 30/12) -> frottements faux et calcul très lent. Ici :
  semelle = 16 points, un appui possible par quart de semelle (le point le plus enfoncé, coins d'abord), normale du relief.
Le relief est une banque de cartes à difficulté 1, multipliée par la difficulté de chaque robot (tout est proportionnel).

Fonctionne aussi sans GPU (lent) : sert à vérifier le code contre la version CPU (verif_gpu.py).
"""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.math import rot_vec_quat

import servo_sts3215 as S
import terrain_marche as TM

wp.config.quiet = True
CHAMPS_DR = ("body_mass", "body_inertia", "body_ipos", "geom_friction", "actuator_gainprm", "actuator_biasprm",
             "actuator_forcerange", "dof_damping", "dof_armature", "dof_frictionloss")
COUPLE = 2.9                                                 # N·m, blocage au nominal (marche_env_v17.FORCE)
FORCE = COUPLE / S.tau_max()
Vec5 = wp.types.vector(length=5, dtype=wp.float32)


@wp.func
def relief(h: wp.array3d(dtype=wp.float32), k: int, e: float, x: float, y: float, demi: float, inv: float, n: int):
    """(hauteur, dh/dx, dh/dy) sur le triangle de la grille qui contient (x, y)."""
    u = wp.clamp((x + demi) * inv, 0.0, float(n - 1) - 0.001)
    v = wp.clamp((y + demi) * inv, 0.0, float(n - 1) - 0.001)
    i, j = int(u), int(v)
    fu, fv = u - float(i), v - float(j)
    a, b, c, d = h[k, j, i], h[k, j, i + 1], h[k, j + 1, i], h[k, j + 1, i + 1]
    if fu + fv < 1.0:
        gx, gy, z = b - a, c - a, a + fu * (b - a) + fv * (c - a)
    else:
        gx, gy, z = d - c, d - b, d + (1.0 - fu) * (c - d) + (1.0 - fv) * (b - d)
    return wp.vec3(z * e, gx * inv * e, gy * inv * e)


@wp.kernel
def poser_appuis(h: wp.array3d(dtype=wp.float32), carte: wp.array(dtype=int), echelle: wp.array(dtype=wp.float32), demi: float,
                 inv: float, n: int, geoms: wp.array(dtype=int), sol: int, points: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3),
                 xquat: wp.array2d(dtype=wp.quat), mu: wp.array(dtype=wp.float32), solref: wp.array(dtype=wp.float32), solimp: Vec5, nmax: int,
                 dist: wp.array(dtype=wp.float32), pos: wp.array(dtype=wp.vec3), frame: wp.array(dtype=wp.mat33), marge: wp.array(dtype=wp.float32),
                 frot: wp.array(dtype=Vec5), c_solref: wp.array(dtype=wp.vec2), c_solreff: wp.array(dtype=wp.vec2), c_solimp: wp.array(dtype=Vec5),
                 dim: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), adr: wp.array2d(dtype=int), monde: wp.array(dtype=int),
                 typ: wp.array(dtype=int), num: wp.array(dtype=int), adhesion: wp.array(dtype=wp.float32), nacon: wp.array(dtype=int)):
    w, q = wp.tid()
    g = geoms[q]
    pire = float(0.0)
    pn = wp.vec3(0.0, 0.0, 1.0)
    pp = wp.vec3(0.0, 0.0, 0.0)
    for i in range(points.shape[1]):
        p = xpos[w, g] + rot_vec_quat(points[q, i], xquat[w, g])
        r = relief(h, carte[w], echelle[w], p[0], p[1], demi, inv, n)
        nn = wp.normalize(wp.vec3(-r[1], -r[2], 1.0))
        d = (p[2] - r[0]) * nn[2]
        if d < pire - 1.0e-6:
            pire = d
            pn = nn
            pp = p
    if pire < 0.0:
        c = wp.atomic_add(nacon, 0, 1)
        if c < nmax:
            dist[c] = pire
            pos[c] = pp - pn * (0.5 * pire)
            marge[c] = 0.0
            dim[c] = 3
            t = wp.normalize(wp.vec3(0.0, 1.0, 0.0) - pn * pn[1])
            b = wp.cross(pn, t)
            frame[c] = wp.mat33(pn[0], pn[1], pn[2], t[0], t[1], t[2], b[0], b[1], b[2])
            frot[c] = Vec5(mu[w], mu[w], 0.005, 0.0001, 0.0001)
            c_solref[c] = wp.vec2(solref[w], 1.0)
            c_solreff[c] = wp.vec2(0.0, 0.0)
            c_solimp[c] = solimp
            geom[c] = wp.vec2i(sol, g)
            monde[c] = w
            typ[c] = 1
            num[c] = q
            adhesion[c] = 0.0
            for i in range(adr.shape[1]):
                adr[c, i] = -1


@wp.kernel
def servo(j: int, dt: float, k: wp.array(dtype=int), vmax: wp.array2d(dtype=wp.float32), prec: wp.array2d(dtype=wp.float32),
          nouv: wp.array2d(dtype=wp.float32), lisse: wp.array2d(dtype=wp.float32), ctrl: wp.array2d(dtype=wp.float32)):
    """Latence puis limiteur de vitesse du firmware, à chaque pas de 2 ms (= servo_sts3215.physique_servo)."""
    w, a = wp.tid()
    cible = nouv[w, a]
    if j < k[w]:
        cible = prec[w, a]
    pas = vmax[w, a] * dt
    lisse[w, a] = lisse[w, a] + wp.clamp(cible - lisse[w, a], -pas, pas)
    ctrl[w, a] = lisse[w, a]


@wp.kernel
def forces_appuis(sol: int, gG: int, gD: int, geom: wp.array(dtype=wp.vec2i), monde: wp.array(dtype=int), frame: wp.array(dtype=wp.mat33),
                  adr: wp.array2d(dtype=int), force: wp.array2d(dtype=wp.float32), nacon: wp.array(dtype=int), nmax: int,
                  out: wp.array2d(dtype=wp.float32)):
    """out[w] = [appui G, appui D, force verticale G, D, choc horizontal]"""
    c = wp.tid()
    if c >= wp.min(nacon[0], nmax) or geom[c][0] != sol:
        return
    w = monde[c]
    k = int(0)
    if geom[c][1] == gD:
        k = 1
    f = float(0.0)
    if adr[c, 0] >= 0:
        for i in range(4):                                   # cône pyramidal, 3 dimensions
            f += force[w, adr[c, i]]
    nz = frame[c][0, 2]
    wp.atomic_add(out, w, k, 1.0)
    wp.atomic_add(out, w, 2 + k, f * nz)
    if nz < 0.8:
        wp.atomic_add(out, w, 4, f * wp.sqrt(wp.max(0.0, 1.0 - nz * nz)))


def matrice(q):
    """Quaternions (…, 4) w x y z -> matrices (…, 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def modele_marche(xml):
    """Modèle MuJoCo pour le GPU : sol et torse/tête sans collision (appuis calculés ici ; torse au sol = chute, testée à part)."""
    m = mujoco.MjModel.from_xml_path(xml)
    for g in ("sol", "torse", "tete"):
        m.geom_contype[m.geom(g).id] = m.geom_conaffinity[m.geom(g).id] = 0
    a = m.jnt_dofadr[m.actuator_trnid[:, 0]]                 # servo réel, valeurs nominales (cf. ServoReel.installer_servo)
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = S.kp_mujoco(), -S.kp_mujoco()
    m.dof_damping[a], m.dof_armature[a], m.dof_frictionloss[a] = S.VISQUEUX + (S.fcem() - S.VISQUEUX) * FORCE, S.ARMATURE, S.FROTTEMENT
    m.actuator_forcerange[:] = [-COUPLE, COUPLE]
    m.opt.iterations, m.opt.ls_iterations = 10, 50           # Newton : 2 à 4 itérations suffisent
    return m


class Noyau:
    """n robots en parallèle. Tenseurs torch partagés avec Warp (aucune copie)."""

    def __init__(self, m, n, device="cuda", cartes=1, decim=10, nconmax=16, njmax=96):
        self.m, self.n, self.decim, self.device = m, n, decim, device
        self.wd = wp.get_device("cuda:0" if device.startswith("cuda") else "cpu")
        with wp.ScopedDevice(self.wd):
            self.mw = mjw.put_model(m, batch_sizes={c: n for c in CHAMPS_DR})
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            self.dw = mjw.put_data(m, d, nworld=n, nconmax=nconmax, njmax=njmax)
            z = lambda s, t=torch.float32: torch.zeros(s, dtype=t, device=device)
            self.hauteurs = z((cartes, TM.N, TM.N))
            self.carte, self.echelle = z(n, torch.int32), z(n)
            self.mu, self.solref = z(n) + 1.0, z(n) + 0.02
            self.k_delai = z(n, torch.int32) + S.DELAI_FW
            self.vmax = z((n, m.nu)) + S.VMAX_FW
            self.prec, self.nouv, self.lisse = z((n, m.nu)), z((n, m.nu)), z((n, m.nu))
            self.appuis = z((n, 5))
            self.P = {c: wp.to_torch(getattr(self.mw, c)) for c in CHAMPS_DR}
            t = lambda a: wp.to_torch(a)
            D = self.dw
            self.qpos, self.qvel, self.ctrl, self.xfrc = t(D.qpos), t(D.qvel), t(D.ctrl), t(D.xfrc_applied)
            self.xpos, self.xquat = t(D.xpos), t(D.xquat)
            self.gpos, self.gquat = t(D.geom_xpos), t(D.geom_xquat)
            self.cvel, self.couple, self.capteurs = t(D.cvel), t(D.actuator_force), t(D.sensordata)
            self.warm = t(D.qacc_warmstart)
            self.nefc, self.nacon = t(D.nefc), t(D.nacon)
            self._w = {k: wp.from_torch(getattr(self, k)) for k in ("hauteurs", "carte", "echelle", "mu", "solref", "k_delai", "vmax", "prec",
                                                                    "nouv", "lisse", "appuis")}
            pieds = [m.geom("pied_G").id, m.geom("pied_D").id]
            P, G = [], []
            for g in pieds:
                a, b, c = m.geom_size[g]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        P.append([[sx * a * u, sy * b * v, -c] for u, v in ((1, 1), (1, 1 / 3), (1 / 3, 1), (1 / 3, 1 / 3))])
                        G.append(g)
            self._pts, self._geoms, self._pieds = wp.array(P, dtype=wp.vec3), wp.array(G, dtype=int), pieds
            self._sol, self._simp = m.geom("sol").id, Vec5(*m.geom_solimp[pieds[0]])
            self.mw.callback.contactfilter = self._contacts
            self.graphe = None
            if self.wd.is_cuda:
                self._pas_physiques()                        # compile les noyaux (1 à 3 min la première fois)
                with wp.ScopedCapture() as c:
                    self._pas_physiques()
                self.graphe = c.graph

    def _contacts(self, mw, d):
        c, w = d.contact, self._w
        wp.launch(poser_appuis, dim=(self.n, len(self._geoms)), inputs=[
            w["hauteurs"], w["carte"], w["echelle"], TM.DEMI, 1.0 / TM.RES, TM.N, self._geoms, self._sol, self._pts, d.geom_xpos, d.geom_xquat,
            w["mu"], w["solref"], self._simp, d.naconmax], outputs=[
            c.dist, c.pos, c.frame, c.includemargin, c.friction, c.solref, c.solreffriction, c.solimp, c.dim, c.geom, c.efc_address,
            c.worldid, c.type, c.geomcollisionid, c.adhesion, d.nacon])

    def _pas_physiques(self):
        d, w = self.dw, self._w
        for j in range(self.decim):
            wp.launch(servo, dim=(self.n, self.m.nu), inputs=[j, float(self.m.opt.timestep), w["k_delai"], w["vmax"], w["prec"], w["nouv"]],
                      outputs=[w["lisse"], d.ctrl])
            mjw.step(self.mw, d)
        w["appuis"].zero_()
        wp.launch(forces_appuis, dim=d.naconmax, inputs=[self._sol, *self._pieds, d.contact.geom, d.contact.worldid, d.contact.frame,
                                                         d.contact.efc_address, d.efc.force, d.nacon, d.naconmax], outputs=[w["appuis"]])

    def avancer(self, consigne):
        """Un pas de contrôle (10 pas de 2 ms) vers la nouvelle consigne."""
        self.nouv.copy_(consigne)
        if self.graphe is not None:                          # torch et Warp ont chacun leur file GPU : attendre l'un puis l'autre
            torch.cuda.synchronize()
            wp.capture_launch(self.graphe)
            wp.synchronize_device(self.wd)
        else:
            with wp.ScopedDevice(self.wd):
                self._pas_physiques()
        self.prec.copy_(consigne)
