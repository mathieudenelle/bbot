"""Éléments finis linéaires par voxels, avec contact unilatéral, pour les pièces imprimées du Bbot (mm, N, MPa).

Méthode : grille fine (pas/4) par lancer de rayons -> hexaèdres à 8 noeuds et modes incompatibles, raideur intégrée sur la seule
partie pleine de chaque voxel ; gradient conjugué + multigrille algébrique. Noyaux numériques repris du solveur maison `fem.py`.
Changements par rapport à `fem.py` :
  - chaque corps a ses propres noeuds : 2 pièces voisines ne sont plus soudées par la grille. Elles se touchent par des ressorts de
    contact placés sur les vraies surfaces, sans frottement, avec leur jeu réel, actifs seulement en compression ;
  - vis, inserts et efforts sont posés sur des points de surface, pas sur les noeuds de la grille ;
  - peau pleine et remplissage : au-delà de l'épaisseur des parois, la raideur est multipliée par taux**1,5 (supposé) ;
  - la moyenne de contrainte ne prend que la matière de la même pièce (`fem.py` y mêlait l'acier peu sollicité du servo : optimiste) ;
  - la matière sous l'effort n'est plus écartée ; celle collée à une vis l'est sur 1,2 mm seulement (2,5 mm avant).
Limites : élastique linéaire, statique, petits déplacements, couches parfaites ; un coin rentrant vif est une singularité.
"""
import os
import time
_ICI = os.path.dirname(os.path.abspath(__file__))
for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_ICI, ".cache", "numba"))
import numpy as np                                      # noqa: E402
import pyamg                                            # noqa: E402
import scipy.sparse as sp                               # noqa: E402
import trimesh                                          # noqa: E402
from numba import njit, prange                          # noqa: E402
from scipy import ndimage as ndi                        # noqa: E402
from scipy.spatial import cKDTree                       # noqa: E402

SUB = 4
COINS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

@njit(cache=True)
def _rayons(tri, o, h, d):
    nx, ny, nz = d.shape
    for t in range(len(tri)):
        a, b, c = tri[t]
        det = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        if abs(det) < 1e-12:
            continue
        s = 1 if det > 0 else -1
        i0 = max(0, int(np.ceil((min(a[0], b[0], c[0])-o[0])/h-.5)))
        i1 = min(nx-1, int(np.floor((max(a[0], b[0], c[0])-o[0])/h-.5)))
        j0 = max(0, int(np.ceil((min(a[1], b[1], c[1])-o[1])/h-.5)))
        j1 = min(ny-1, int(np.floor((max(a[1], b[1], c[1])-o[1])/h-.5)))
        for i in range(i0, i1+1):
            x = o[0]+(i+.5)*h
            for j in range(j0, j1+1):
                y = o[1]+(j+.5)*h
                u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/det
                v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/det
                if u < 0 or v < 0 or u+v > 1:
                    continue
                z = a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
                k = max(0, min(nz-1, int(np.ceil((z-o[2])/h-.5))))
                d[i, j, k] -= s      # face du bas (normale -z) = entree


def occupation(m, o, h, n):
    d = np.zeros(n, np.int8)
    # decalage infime : evite les rayons exactement sur une arete
    _rayons(m.triangles.astype(float), np.asarray(o, float)+[1.37e-5, 2.11e-5, 0], h, d)
    w = np.cumsum(d, axis=2, dtype=np.int8)
    mauvais = w[:, :, -1] != 0
    w = w > 0
    if mauvais.any():                # rayon rate : on recopie la colonne voisine
        idx = ndi.distance_transform_edt(mauvais, return_distances=False, return_indices=True)
        w = w[idx[0], idx[1]]
    return w


# ---------------------------------------------------------------- element
def _B(x, h):
    """x dans [-1,1]^3 -> B (6x24) et Ba (6x9), deformations xx yy zz xy yz zx."""
    s = 2*COINS-1.
    f = 1+s*x
    dN = np.stack([s[:, 0]*f[:, 1]*f[:, 2], s[:, 1]*f[:, 0]*f[:, 2], s[:, 2]*f[:, 0]*f[:, 1]], 1)/8*2/h
    dA = np.diag(-2*np.asarray(x, float))*2/h
    def bb(g):
        B = np.zeros((6, 3*len(g)))
        for a, (p, q, r) in enumerate(g):
            B[:, 3*a:3*a+3] = [[p, 0, 0], [0, q, 0], [0, 0, r], [q, p, 0], [0, r, q], [r, 0, p]]
        return B
    return bb(dN), bb(dA)


def loi(nu):
    l, m = nu/((1+nu)*(1-2*nu)), .5/(1+nu)
    D = np.zeros((6, 6)); D[:3, :3] = l
    D[[0, 1, 2], [0, 1, 2]] += 2*m; D[[3, 4, 5], [3, 4, 5]] = m
    return D


def tables(h, nus):
    D = np.array([loi(n) for n in nus]); n3 = SUB**3
    Kuu = np.zeros((len(nus), n3, 24, 24)); Kua = np.zeros((len(nus), n3, 24, 9)); Kaa = np.zeros((len(nus), n3, 9, 9))
    Iu = np.zeros((n3, 6, 24)); Ia = np.zeros((n3, 6, 9)); g = 1/3**.5; w = (h/SUB)**3/8
    for c, (i, j, k) in enumerate(np.ndindex(SUB, SUB, SUB)):
        for q in 2*COINS-1:
            x = -1+(2*np.array([i, j, k])+1+g*q)/SUB
            Bu, Ba = _B(x, h); Iu[c] += w*Bu; Ia[c] += w*Ba
            for m in range(len(nus)):
                Kuu[m, c] += w*Bu.T@D[m]@Bu; Kua[m, c] += w*Bu.T@D[m]@Ba; Kaa[m, c] += w*Ba.T@D[m]@Ba
    P = np.array(list(np.ndindex(SUB+1, SUB+1, SUB+1)))   # points de contrainte : coins des sous-voxels
    PB = [_B(-1+2*p/SUB, h) for p in P]
    touche = np.zeros((n3, len(P)), np.bool_)
    for c, ijk in enumerate(np.ndindex(SUB, SUB, SUB)):
        for q in COINS:
            touche[c, np.ravel_multi_index(np.array(ijk)+q, (SUB+1,)*3)] = True
    return (D, Kuu, Kua, Kaa, Iu, Ia, (h/SUB)**3, np.array([b[0] for b in PB]), np.array([b[1] for b in PB]), touche)


@njit(cache=True)
def _elem(mask, D, Kuu, Kua, Kaa, Iu, Ia, v):
    K = np.zeros((24, 24)); C = np.zeros((24, 9)); A = np.zeros((9, 9))
    iu = np.zeros((6, 24)); ia = np.zeros((6, 9)); V = 0.
    for c in range(len(mask)):
        if mask[c]:
            K += Kuu[c]; C += Kua[c]; A += Kaa[c]; iu += Iu[c]; ia += Ia[c]; V += v
    m = ia/V                          # correction de moyenne : test de la parcelle respecte
    Dm = np.zeros((6, 9))
    for a in range(6):
        for b in range(6):
            if D[a, b] != 0:
                for c in range(9):
                    Dm[a, c] += D[a, b]*m[b, c]
    for a in range(24):
        for c in range(9):
            s = 0.
            for b in range(6):
                s += iu[b, a]*Dm[b, c]
            C[a, c] -= s
    tr = 0.
    for a in range(9):
        for c in range(9):
            s = 0.
            for b in range(6):
                s += m[b, a]*Dm[b, c]
            A[a, c] -= V*s
        tr += A[a, a]
    # Cholesky de A, R = A^-1 C^T
    for a in range(9):
        A[a, a] += 1e-3*tr/9
    for j in range(9):
        for k in range(j):
            A[j, j] -= A[j, k]**2
        A[j, j] = np.sqrt(max(A[j, j], 1e-9*tr))
        for i in range(j+1, 9):
            for k in range(j):
                A[i, j] -= A[i, k]*A[j, k]
            A[i, j] /= A[j, j]
    R = np.empty((9, 24))
    for a in range(24):
        for i in range(9):
            s = C[a, i]
            for k in range(i):
                s -= A[i, k]*R[k, a]
            R[i, a] = s/A[i, i]
        for i in range(8, -1, -1):
            s = R[i, a]
            for k in range(i+1, 9):
                s -= A[k, i]*R[k, a]
            R[i, a] = s/A[i, i]
    for a in range(24):
        for b in range(24):
            s = 0.
            for i in range(9):
                s += C[a, i]*R[i, b]
            K[a, b] -= s
    return K, R, m


@njit(parallel=True, cache=True)
def _raideurs(masks, mat, E, D, Kuu, Kua, Kaa, Iu, Ia, v):
    n = len(masks); out = np.empty((n, 24, 24))   # double precision indispensable (parois minces)
    for e in prange(n):
        q = mat[e]
        K, R, m = _elem(masks[e], D[q], Kuu[q], Kua[q], Kaa[q], Iu, Ia, v)
        out[e] = E[e]*K
    return out


@njit(cache=True)
def _assemble(Ke, forme, ech, conn, n):
    """Blocs 3x3 dans un gabarit de 27 voisins."""
    d = np.zeros((n, 27, 3, 3)); col = np.full((n, 27), -1, np.int32)
    for e in range(len(conn)):
        for a in range(8):
            A = conn[e, a]
            if A < 0: continue
            for b in range(8):
                B = conn[e, b]
                if B < 0: continue
                s = 9*(((b >> 2) & 1)-((a >> 2) & 1)+1)+3*(((b >> 1) & 1)-((a >> 1) & 1)+1)+(b & 1)-(a & 1)+1
                col[A, s] = B
                for i in range(3):
                    for j in range(3):
                        d[A, s, i, j] += ech[e]*Ke[forme[e], 3*a+i, 3*b+j]
    return d, col


@njit(parallel=True, cache=True, fastmath=True)
def _bsr(ptr, ind, dat, x, y):      # x, y : (ddl, cas) ; tous les cas en une passe memoire
    nc = x.shape[1]
    for i in prange(len(ptr)-1):
        for a in range(3):
            for c in range(nc): y[3*i+a, c] = 0.
        for k in range(ptr[i], ptr[i+1]):
            j = 3*ind[k]
            for a in range(3):
                m0 = dat[k, a, 0]; m1 = dat[k, a, 1]; m2 = dat[k, a, 2]
                for c in range(nc): y[3*i+a, c] += m0*x[j, c]+m1*x[j+1, c]+m2*x[j+2, c]


@njit(parallel=True, cache=True)
def _contraintes(masks, mat, E, axe, conn, U, D, Kuu, Kua, Kaa, Iu, Ia, v, PBu, PBa, touche):
    """Par element et par cas : von Mises max, equivalent inter-couches max (traction normale + cisaillement)."""
    n, nc = len(masks), U.shape[0]
    vm = np.zeros((nc, n)); il = np.zeros((nc, n))
    for e in prange(n):
        q = mat[e]
        K, R, m = _elem(masks[e], D[q], Kuu[q], Kua[q], Kaa[q], Iu, Ia, v)
        pts = np.zeros(touche.shape[1], np.bool_)
        for c in range(len(touche)):
            if masks[e, c]: pts |= touche[c]
        ue = np.empty(24); al = np.zeros(9); nn = axe[e]
        for c in range(nc):
            for a in range(8):
                for i in range(3): ue[3*a+i] = U[c, conn[e, a], i]
            for i in range(9):
                al[i] = 0.
                for a in range(24): al[i] -= R[i, a]*ue[a]
            for p in range(len(pts)):
                if not pts[p]: continue
                ep = np.zeros(6); s = np.zeros(6)
                for i in range(6):
                    for a in range(24): ep[i] += PBu[p, i, a]*ue[a]
                    for a in range(9): ep[i] += (PBa[p, i, a]-m[i, a])*al[a]
                for i in range(6):
                    for j in range(6): s[i] += E[e]*D[q, i, j]*ep[j]
                w = np.sqrt(.5*((s[0]-s[1])**2+(s[1]-s[2])**2+(s[2]-s[0])**2)+3*(s[3]**2+s[4]**2+s[5]**2))
                t0 = s[0]*nn[0]+s[3]*nn[1]+s[5]*nn[2]
                t1 = s[3]*nn[0]+s[1]*nn[1]+s[4]*nn[2]
                t2 = s[5]*nn[0]+s[4]*nn[1]+s[2]*nn[2]
                sn = t0*nn[0]+t1*nn[1]+t2*nn[2]
                tau2 = max(0., t0*t0+t1*t1+t2*t2-sn*sn)
                z = np.sqrt(max(sn, 0.)**2+3*tau2)
                if w > vm[c, e]: vm[c, e] = w
                if z > il[c, e]: il[c, e] = z
    return vm, il


# ---------------------------------------------------------------- multigrille (cycle V parallele, simple precision)
@njit(parallel=True, cache=True)
def _csr(ptr, ind, dat, x, y):
    nc = x.shape[1]
    for i in prange(len(ptr)-1):
        for c in range(nc): y[i, c] = 0.
        for k in range(ptr[i], ptr[i+1]):
            for c in range(nc): y[i, c] += dat[k]*x[ind[k], c]


@njit(parallel=True, cache=True)
def _diag(Di, r, y):
    b = Di.shape[1]; nc = r.shape[1]
    for i in prange(len(Di)):
        for a in range(b):
            for c in range(nc): y[b*i+a, c] = 0.
            for k in range(b):
                for c in range(nc): y[b*i+a, c] += Di[i, a, k]*r[b*i+k, c]


class CycleV:
    """Lisseur : Tchebychev de degre 3 sur Jacobi par blocs (symetrique, donc valable pour le gradient conjugue)."""

    def __init__(self, ml, deg=3):
        self.deg = deg; self.niv = []
        for l in ml.levels[:-1]:
            A = l.A.tobsr(); b = A.blocksize[0]; n = A.shape[0]//b; A.sort_indices()
            lig = np.repeat(np.arange(n), np.diff(A.indptr)); dg = np.zeros((n, b, b)); q = lig == A.indices; dg[lig[q]] = A.data[q]
            Di = np.linalg.pinv(dg, hermitian=True); C = A.tocsr(); x = np.random.default_rng(0).random((n*b, 1)); y = np.empty_like(x)
            for _ in range(15):
                _diag(Di, C@x, y); lam = np.linalg.norm(y); x = y/lam
            f = lambda M: (M.indptr, M.indices, M.data.astype(np.float32))
            Pm, Rm = l.P.tocsr(), l.R.tocsr()
            a3 = f(A) if b == 3 else f(C)
            self.niv.append((b, a3, Di.astype(np.float32), 1.1*lam, f(Pm), f(Rm), Rm.shape[0], n*b))
        G = ml.levels[-1].A.toarray(); self.inv = np.linalg.pinv((G+G.T)/2, hermitian=True)

    def mul(self, i, x):
        b, A, *_ = self.niv[i]; y = np.empty_like(x); (_bsr if b == 3 else _csr)(*A, x, y); return y

    def lisse(self, i, x, r):
        _, _, Di, lmax, *_ = self.niv[i]; lmin = lmax/8; th, de = (lmax+lmin)/2, (lmax-lmin)/2
        sg = th/de; ro = 1/sg; d = np.empty_like(r); _diag(Di, r, d); d /= th; z = np.empty_like(r)
        for k in range(self.deg):
            x = d.copy() if x is None else x+d
            r = r-self.mul(i, d)
            if k == self.deg-1: break
            rn = 1/(2*sg-ro); _diag(Di, r, z); d = rn*ro*d+2*rn/de*z; ro = rn
        return x, r

    def __matmul__(self, r, i=0):
        if i == len(self.niv): return self.inv@r
        *_, P, R, nc, n = self.niv[i]
        x, q = self.lisse(i, None, r)
        c = np.empty((nc, r.shape[1])); _csr(*R, q, c); c = self.__matmul__(c, i+1)
        e = np.empty((n, r.shape[1])); _csr(*P, c, e)
        return self.lisse(i, x+e, q-self.mul(i, e))[0]


# ---------------------------------------------------------------- modèle
KC, KV = 2000.0, 5000.0          # N/mm3 : raideur surfacique du contact et des liaisons vissées
DENS = 4.0                       # points de surface par mm2
R_ZONE = 1.5                     # mm, rayon de la moyenne de contrainte (calé sur la poutre analytique, voir calibrage())


def maillage(s, tol=0.05):
    """Forme CadQuery (ou maillage) -> trimesh fermé."""
    if isinstance(s, trimesh.Trimesh):
        return s
    if hasattr(s, "vals"):
        import cadquery as cq
        s = s.val() if len(s.vals()) == 1 else cq.Compound.makeCompound(s.vals())
    v, t = s.tessellate(tol, 0.2)
    return trimesh.Trimesh([p.toTuple() for p in v], t, process=True)


class Corps:
    """mat : dict(E, nu, couche, inter) ; axe : normale aux couches ; parois, dessus : épaisseurs pleines ; taux : remplissage.
    mat=None : corps indéformable (servo, vis, insert), 6 inconnues seulement."""

    def __init__(self, nom, forme, mat, axe=(0, 0, 1), parois=None, dessus=1.0, taux=1.0):
        self.nom, self.mat, self.parois, self.dessus, self.taux = nom, mat, parois, dessus, taux
        self.axe = np.asarray(axe, float) / np.linalg.norm(axe); self.m = maillage(forme); self._s = None; self.centre = self.m.bounds.mean(0)

    def surface(self):
        if self._s is None:
            p, f = trimesh.sample.sample_surface(self.m, int(self.m.area * DENS) + 1, seed=1)
            self._s = (np.asarray(p), np.asarray(self.m.face_normals[f]))
        return self._s


def _face_a_face(p, n, B, gmax):
    """Points p (normales n) en face d'une surface du corps B à moins de gmax : (indices, jeu)."""
    q, nq = B.surface(); d, i = cKDTree(q).query(p, distance_upper_bound=gmax + 1.0); ok = np.flatnonzero(np.isfinite(d))
    v = q[i[ok]] - p[ok]; g = (v * n[ok]).sum(1); lat = np.linalg.norm(v - g[:, None] * n[ok], axis=1)
    k = ((nq[i[ok]] * n[ok]).sum(1) < -0.8) & (g > -0.35) & (g < gmax) & (lat < 0.8)
    return ok[k], np.maximum(g[k], 0.0)


def _moitie(e, util, vol, vm, il):
    """Moyenne volumique sur la moitié la plus chargée de la matière voisine : amortit une singularité, mais pas le gradient
    d'une paroi en flexion (la moyenne simple sur 2 mm de `fem.py` y surestime la marge de 1 à 55 %, voir calibrage())."""
    o = e[np.argsort(-util[e])]; w = vol[o]; w = np.clip(w.sum() / 2 - (np.cumsum(w) - w), 0, w); w = w / w.sum()
    return (util[o] * w).sum(), (vm[o] * w).sum(), (il[o] * w).sum()


class Modele:
    def __init__(self, corps, pas=1.2, frac_min=0.08, verbeux=False, decalage=(0, 0, 0), faible=0.01):      # faible : N/mm en tout, rappel vers la place d'origine
        self.pas, self.v, self.faible, self.corps = pas, verbeux, faible, {c.nom: c for c in corps}; L = [c for c in corps if c.mat]; self.noms = [c.nom for c in L]; self.rig = [c.nom for c in corps if not c.mat]
        hf = pas / SUB; lo = np.min([c.m.bounds[0] for c in L], 0) - pas * (1 + np.asarray(decalage)); hi = np.max([c.m.bounds[1] for c in L], 0) + pas
        n = np.ceil((hi - lo) / pas - 1e-9).astype(int); self.o, self.n = lo, n; N = n + 1
        nus = sorted({c.mat["nu"] for c in L}); self.T = tables(pas, nus); A = {k: [] for k in "ijk masks pc ech conn".split()}; X = []; self.elem = {}; self.volume = {}; dec = 0; ne = 0
        for q, c in enumerate(L):
            a = np.maximum(np.floor((c.m.bounds[0] - lo) / pas).astype(int) - 1, 0); b = np.minimum(np.ceil((c.m.bounds[1] - lo) / pas).astype(int) + 1, n)
            w = occupation(c.m, lo + a * pas, hf, tuple((b - a) * SUB)); self.volume[c.nom] = (w.sum() * hf ** 3, c.m.volume)
            f = np.ones(w.shape, np.float32)
            if c.parois and c.taux < 1:                 # distance à la surface : parois dans le plan des couches, dessus/dessous selon l'axe
                e = [c.parois if x < 0.7 else c.dessus for x in abs(c.axe)]
                f[ndi.distance_transform_edt(w, sampling=[hf / x for x in e]) > 1] = c.taux ** 1.5
            s = tuple(b - a); g = lambda t: t.reshape(s[0], SUB, s[1], SUB, s[2], SUB).transpose(0, 2, 4, 1, 3, 5).reshape(*s, SUB ** 3)
            w, f = g(w), g(f); ijk = np.argwhere(w.mean(3) >= frac_min); w = w[tuple(ijk.T)]; f = f[tuple(ijk.T)]; ijk = ijk + a
            ids = np.stack([np.ravel_multi_index((ijk + k).T, N) for k in COINS], 1); u, inv = np.unique(ids, return_inverse=True)
            t = np.full(n, -1, np.int32); t[tuple(ijk.T)] = ne + np.arange(len(ijk)); self.elem[c.nom] = (t, cKDTree(lo + (ijk + .5) * pas), ne)
            for k, v in zip(A, (ijk, w, np.full(len(ijk), q), (f * w).sum(1) / w.sum(1), inv.reshape(ids.shape) + dec)):
                A[k].append(v)
            X.append(lo + np.stack(np.unravel_index(u, N), 1) * pas); dec += len(u); ne += len(ijk)
        self.ijk, self.masks, self.pc, ech, self.conn = (np.concatenate(A[k]) for k in A); self.conn = self.conn.astype(np.int32); self.X = np.concatenate(X)
        self.frac = self.masks.mean(1); self.cent = lo + (self.ijk + .5) * pas; self.mat = np.array([nus.index(c.mat["nu"]) for c in L])[self.pc]
        self.E = np.array([float(c.mat["E"]) for c in L])[self.pc]; self.axe = np.array([c.axe for c in L])[self.pc]
        self.lc, self.li = (np.array([float(c.mat[k]) for c in L])[self.pc] for k in ("couche", "inter"))
        cle = np.packbits(self.masks, axis=1).copy().view(np.uint64).ravel()
        _, un, forme = np.unique(np.stack([cle, self.mat.astype(np.uint64)], 1), axis=0, return_index=True, return_inverse=True)
        Ke = _raideurs(self.masks[un], self.mat[un], np.ones(len(un)), *self.T[:7])
        d, col = _assemble(Ke, forme.ravel(), self.E * ech, self.conn, len(self.X)); m = col >= 0
        self.K = sp.bsr_matrix((d[m], col[m], np.r_[0, np.cumsum(m.sum(1))].astype(np.int32)), shape=(3 * len(self.X),) * 2)
        self.lies, self.contacts, self.ex = [], [], np.zeros(len(self.cent), bool); self.M = None; self.depart = 0.02      # jeu au-dessous duquel un contact est supposé fermé au départ
        self.dire(f"{ne} hexaèdres, {3 * dec} ddl ; volumes voxels/CAO", {k: round(a / b, 3) for k, (a, b) in self.volume.items()})

    def dire(self, *a):
        if self.v: print(*a, flush=True)

    # ------------------------------------------------ interpolation aux points de surface
    def interp(self, nom, p, sens):
        """Matrice (points, 3 x noeuds) : déplacement du corps `nom` aux points p, projeté sur `sens` (un vecteur par point)."""
        nd = 3 * len(self.X) + 6 * len(self.rig); sens = np.asarray(sens, float)
        if nom in self.rig:
            r = (p - self.corps[nom].centre) / 20.0; v = np.c_[sens, np.cross(r, sens)]
            return sp.csr_matrix((v.ravel(), (np.repeat(np.arange(len(p)), 6), np.tile(3 * len(self.X) + 6 * self.rig.index(nom) + np.arange(6), len(p)))), shape=(len(p), nd))
        t, arbre, deb = self.elem[nom]; c = np.clip(np.floor((p - self.o) / self.pas).astype(int), 0, self.n - 1); e = t[tuple(c.T)]; q = e < 0
        if q.any(): e[q] = deb + arbre.query(p[q])[1]
        x = np.clip((p - self.o) / self.pas - self.ijk[e], -.5, 1.5); w = np.prod(np.where(COINS[None] == 1, x[:, None], 1 - x[:, None]), 2)
        i = np.repeat(np.arange(len(p)), 24); j = (3 * self.conn[e][:, :, None] + np.arange(3)).reshape(-1); v = (w[:, :, None] * np.asarray(sens)[:, None]).reshape(-1)
        return sp.csr_matrix((v, (i, j)), shape=(len(p), nd))

    def _ecarte(self, nom, p, r):
        k = np.flatnonzero(self.pc == self.noms.index(nom))
        self.ex[k[np.isfinite(cKDTree(p).query(self.cent[k], distance_upper_bound=r + self.pas * .5)[0])]] = True

    # ------------------------------------------------ liaisons
    def lie(self, a, b=None, sel=None, mode="colle", nom="", gmax=0.3, k=KV, ecarte=1.2):
        """Liaison bilatérale de la surface de `a` choisie par sel(points, normales) : à `b`, ou au sol. mode "normal" : glisse librement."""
        p, n = self.corps[a].surface(); s = np.ones(len(p), bool) if sel is None else sel(p, n); p, n = p[s], n[s]
        if b: i, _ = _face_a_face(p, n, self.corps[b], gmax); p, n = p[i], n[i]
        if not len(p): raise ValueError(f"liaison {nom or a} : aucune surface trouvée")
        for d in ([n] if mode == "normal" else [np.tile(e, (len(p), 1)) for e in np.eye(3)]):
            G = self.interp(a, p, d); G = G - self.interp(b, p, d) if b else G
            self.lies.append((nom or a, G, k / DENS, d, p))
        for q in (a, b):
            if q and ecarte and self.corps[q].mat: self._ecarte(q, p, ecarte)
        return len(p)

    def contact(self, a, b, gmax=0.6, sel=None, nom="", jeu=None):
        """Contact unilatéral sans frottement entre `a` et `b` (nom d'un corps du modèle, ou Corps rigide extérieur), jeu réel compris (jeu=0 : serré par une vis)."""
        p, n = self.corps[a].surface()
        if sel is not None: s = sel(p, n); p, n = p[s], n[s]
        B = b if isinstance(b, Corps) else self.corps[b]; i, g = _face_a_face(p, n, B, gmax); p, n = p[i], n[i]; g = g if jeu is None else np.full(len(g), float(jeu))
        if not len(p): self.dire(f"  contact {a} / {B.nom} : rien en regard"); return 0
        G = -self.interp(a, p, n)
        if not isinstance(b, Corps): G = G + self.interp(b, p + g[:, None] * n, n)
        self.contacts.append((nom or f"{a}/{B.nom}", G, g, n, p)); return len(p)

    def appui(self, a, sel, jeu=0.0, nom=""):
        """Arête fixe contre la surface choisie de `a` : pousse selon la normale de cette surface (contact() ne voit que 2 faces en regard)."""
        p, n = self.corps[a].surface(); s = sel(p, n); p, n = p[s], n[s]
        if not len(p): raise ValueError(f"appui {nom or a} : aucune surface trouvée")
        self.contacts.append((nom or f"{a}/arête", -self.interp(a, p, n), np.full(len(p), float(jeu)), n, p)); return len(p)

    def charge(self, c):
        """{F, sens, centre, rayon, profondeur, corps} : pression uniforme sur la première surface rencontrée ; {couple, corps} ; {F, sens, corps, sel}."""
        nom = c["corps"]; p, n = self.corps[nom].surface()
        if "couple" in c:
            r = p - p.mean(0); J = (r ** 2).sum() * np.eye(3) - r.T @ r; f = np.cross(np.linalg.solve(J, np.asarray(c["couple"], float)), r)
            return sum(self.interp(nom, p, np.tile(e, (len(p), 1))).T @ f[:, i] for i, e in enumerate(np.eye(3))), p
        d = np.asarray(c["sens"], float); d /= np.linalg.norm(d)
        if "sel" in c: s = c["sel"](p, n)
        else:
            q = p - np.asarray(c["centre"], float); h = q @ d; s = (np.linalg.norm(q - h[:, None] * d, axis=1) < c.get("rayon", 12)) & (n @ d < -.3) & (abs(h) < c.get("portee", 30))
            if s.any(): s &= h < h[s].min() + c.get("profondeur", 4)
        if s.sum() < 4: raise ValueError(f"aucune surface sous l'effort {c}")
        return self.interp(nom, p[s], np.tile(d, (s.sum(), 1))).T @ np.full(s.sum(), c["F"] / s.sum()), p[s]

    # ------------------------------------------------ résolution
    def _precond(self, K):
        x = self.X - self.X.mean(0); B = np.zeros((3 * len(x), 6))
        for i in range(3): B[i::3, i] = 1
        B[0::3, 3] = -x[:, 1]; B[1::3, 3] = x[:, 0]; B[1::3, 4] = -x[:, 2]; B[2::3, 4] = x[:, 1]; B[2::3, 5] = -x[:, 0]; B[0::3, 5] = x[:, 2]
        return CycleV(pyamg.smoothed_aggregation_solver(K, B=B, strength=("symmetric", {"theta": 0.0}), max_coarse=300, improve_candidates=None,
                                                         smooth=("jacobi", {"omega": 4 / 3}), presmoother=None, postsmoother=None))

    def _prepare(self):
        """Matrice sans contact (K0), couplage aux corps indéformables (B0, R0) et tous les points de contact (G, jeux g)."""
        nu, nd = 3 * len(self.X), 3 * len(self.X) + 6 * len(self.rig); K = self.K + sp.identity(nu, format="csr").multiply(self.faible / len(self.X)).tobsr((3, 3)); B, R = np.zeros((nu, nd - nu)), np.eye(nd - nu) * self.faible
        if self.lies:
            G = sp.vstack([a[1] * np.sqrt(a[2]) for a in self.lies]).tocsr(); Gu, Gr = G[:, :nu], G[:, nu:]; K = K + (Gu.T @ Gu).tobsr((3, 3)); B += (Gu.T @ Gr).toarray(); R += (Gr.T @ Gr).toarray()
        self.K0 = K.tobsr((3, 3)); self.K0.sort_indices(); self.B0, self.R0 = B, R
        self.G = sp.vstack([a[1] for a in self.contacts]).tocsr() if self.contacts else sp.csr_matrix((0, nd)); self.GT = self.G.T.tocsr(); self.g = np.concatenate([a[2] for a in self.contacts]) if self.contacts else np.zeros(0)

    def _mul0(self, p):
        """K0 p, plusieurs colonnes ; les 6 inconnues de chaque corps indéformable sont en fin de vecteur."""
        nu = len(self.B0); q = np.empty_like(p); K = self.K0; u = np.ascontiguousarray(p[:nu]); y = np.empty_like(u); _bsr(K.indptr, K.indices, K.data, u, y)
        q[:nu] = y + self.B0 @ p[nu:]; q[nu:] = self.B0.T @ u + self.R0 @ p[nu:]; return q

    def _regle(self, act, force=1.0):
        """Préconditionneur commun à tous les cas : multigrille avec les contacts `act`, et espace grossier Z des mouvements des corps indéformables."""
        nu = len(self.B0); K, B = self.K0, self.B0; k = force * KC / DENS
        if act.any(): G = self.G[act]; Gu = G[:, :nu]; K = (K + k * (Gu.T @ Gu).tobsr((3, 3))).tobsr((3, 3)); K.sort_indices(); B = B + k * (Gu.T @ G[:, nu:]).toarray()
        self.M = self._precond(K); self.Z = None
        if self.rig:                                       # Z = [-K⁻¹B ; I], par gradient conjugué peu précis
            X = np.zeros_like(B); r = np.ascontiguousarray(B); nb = np.linalg.norm(B, axis=0) + 1e-30; z = self.M @ r; p = z.copy(); ps = lambda a, b: np.einsum("ij,ij->j", a, b); rz = ps(r, z)
            for _ in range(15):
                q = np.empty_like(p); _bsr(K.indptr, K.indices, K.data, p, q); al = rz / (ps(p, q) + 1e-30); X += al * p; r = r - al * q; z = self.M @ r; n = ps(r, z); p = z + n / (rz + 1e-30) * p; rz = n
                if (np.linalg.norm(r, axis=0) < 1e-3 * nb).all(): break
            self.Z = np.vstack([-X, np.eye(B.shape[1])]); self.ZK = self.Z.T @ self._mul0(self.Z); self.GZ = np.asarray(self.G @ self.Z)

    def _gc(self, D, f, x, tol, maxit):
        """Gradients conjugués menés de front, un par cas ; D : contacts actifs x raideur, une colonne par cas."""
        nu = len(self.B0); ps = lambda a, b: np.einsum("ij,ij->j", a, b); A = lambda p: self._mul0(p) + (self.GT @ (D * (self.G @ p)) if len(self.g) else 0)
        if self.Z is not None:
            Ei = np.linalg.inv(np.stack([self.ZK + self.GZ.T @ (d[:, None] * self.GZ) for d in D.T])); Q = lambda r: self.Z @ np.einsum("cij,jc->ic", Ei, self.Z.T @ r)
        def P(r):
            w = np.zeros_like(r); w[:nu] = self.M @ np.ascontiguousarray(r[:nu])
            return w if self.Z is None else w + Q(r - A(w))
        r = f - A(x)
        if self.Z is not None: x = x + Q(r); r = f - A(x)
        z = P(r); p = z.copy(); rz = ps(r, z)
        for it in range(1, maxit + 1):
            if (np.linalg.norm(r, axis=0) < tol).all(): break
            q = A(p); a = rz / (ps(p, q) + 1e-300); x = x + a * p; r = r - a * q; z = P(r); n = ps(r, z); p = z + n / (rz + 1e-300) * p; rz = n
        return x, it, np.linalg.norm(r, axis=0)

    def resoudre_tous(self, cas, tol=2e-3, iterations=40):
        """cas : [(nom, charges)], résolus ensemble. Contacts : on active ceux qui s'enfoncent, on libère les autres, jusqu'à stabilité."""
        t = time.time(); self._prepare(); nc, nd = len(cas), 3 * len(self.X) + 6 * len(self.rig); nu = len(self.B0); f = np.zeros((nd, nc)); appui = []
        for i, (_, q) in enumerate(cas):
            v = [self.charge(a)[0] for a in q]; appui.append(v); f[:, i] = sum(v)
        k = KC / DENS; ng = len(self.g); act = np.repeat((self.g < self.depart)[:, None], nc, 1); x = np.zeros((nd, nc)); dep = np.zeros(nc); fin = np.full(nc, not ng); fait = np.zeros(nc, bool); reste = np.full(nc, np.inf)
        self._regle(act[:, 0]); ref = np.array([sum(a["F"] if "F" in a else np.linalg.norm(a["couple"]) / 20 for a in q) for _, q in cas])      # échelle du résidu, N : à la fin, déséquilibre < 0,2 % de l'effort
        for tour in range(iterations):
            c = np.flatnonzero(~fait); lim = np.where(fin[c], tol, 10 * tol) * ref[c]; serre = fin[c].any()
            y, it, res = self._gc(act[:, c] * k, f[:, c] - self.GT @ (k * self.g[:, None] * act[:, c]) if ng else f[:, c], x[:, c], lim, 400 if serre else 40); x[:, c] = y; reste[c] = res / ref[c]
            if self.v > 1: print(f"    tour {tour} : {len(c)} cas, {it} it, {time.time() - t:.0f} s, contacts {act[:, c].sum(0)}, résidu {np.round(reste[c], 4)}", flush=True)
            if not ng: fait[:] = reste < 2 * tol; break
            new = (self.g[:, None] + self.G @ y) < 0; ch = (new != act[:, c]).sum(0); act[:, c] = new; d = np.einsum("ij,ij->j", f[:, c], y); calme = (ch <= np.maximum(8, .02 * new.sum(0))) & (abs(d - dep[c]) < .005 * abs(d)); dep[c] = d
            fait[c] = fin[c] & calme & (res < 2 * lim); fin[c] |= calme
            if fait.all(): break
            if it >= 30 and tour in (1, 3, 6, 10, 15, 22, 30): self._regle(act[:, ~fait].mean(1) >= .3, .5)
        self.dire(f"  {nc} cas, {tour + 1} tours de contact, {time.time() - t:.0f} s"); R = []
        for i, (n, q) in enumerate(cas): self.x = x[:, i]; R.append(self._bilan(n, x[:, i], q, appui[i], fait[i]))
        return R

    def resoudre(self, nom, charges, **k):
        return self.resoudre_tous([(nom, charges)], **k)[0]

    def _bilan(self, nom, x, charges, appui, stable):
        U = x[:3 * len(self.X)].reshape(-1, 3); T = self.T; vm, il = _contraintes(self.masks, self.mat, self.E, self.axe, self.conn, U[None], *T); vm, il = vm[0], il[0]
        self.vm, self.il = vm, il; util = np.maximum(vm / self.lc, il / self.li); vol = self.frac; self.util = util; pires = {}; self.simple = {}
        for q, n in enumerate(self.noms):
            tous = np.flatnonzero((self.pc == q) & (self.frac >= .3)); e = tous[~self.ex[tous]]
            if not len(e): continue
            arbre = cKDTree(self.cent[tous]); cand = e[np.argsort(-util[e])[:4000]]; Z = []
            voi = arbre.query_ball_point(self.cent[cand], R_ZONE + 1e-6); moy = np.array([_moitie(tous[v], util, vol, vm, il) for v in voi])
            for j in np.argsort(-moy[:, 0]):
                p = self.cent[cand[j]]; m = tous[voi[j]]; m = m[np.argmax(util[m])]      # endroit et pic : le voxel le plus chargé de la zone
                if all(np.linalg.norm(p - np.array(z["xyz"])) > 12 for z in Z):
                    Z.append(dict(xyz=[round(float(a), 1) for a in self.cent[m]], marge=round(float(1 / max(moy[j, 0], 1e-9)), 3), vm=round(float(moy[j, 1]), 1), inter=round(float(moy[j, 2]), 1), pic=round(float(1 / max(util[m], 1e-9)), 3)))
                if len(Z) == 4: break
            v2 = arbre.query_ball_point(self.cent[cand], 2.0); self.simple[n] = round(float(1 / max(np.average(util[tous[v]], weights=vol[tous[v]]) for v in v2)), 2)
            pires[n] = Z
        R = {}
        for n, G, k, d, p in self.lies:                    # effort transmis par chaque liaison à la pièce
            q = R.setdefault(n, np.zeros(3)); q -= ((k * (G @ x))[:, None] * d).sum(0)
        s = self.g + self.G @ x; i = 0; C = {}
        for n, G, g, m, p in self.contacts:
            h = np.minimum(s[i:i + len(g)], 0); i += len(g); C[n] = [round(float(v), 1) for v in ((KC / DENS * h)[:, None] * m).sum(0)]
        z = min(((z[0]["marge"], n) for n, z in pires.items()), default=(np.inf, "")); F = [c.get("F") for c in charges]
        return dict(nom=nom, marge=z[0], piece=z[1], zones=pires, simple=self.simple, fleche=[float(v @ x / f_) if f_ else None for v, f_ in zip(appui, F)], reactions={n: [round(float(a), 1) for a in v] for n, v in R.items()}, contacts=C, stable=bool(stable), pas=self.pas)


# ---------------------------------------------------------------- vérification contre la théorie
def console(t=2.4, b=20.0, L=60.0, F=5.0, pas=1.2, angle=0.0, E=1700.0, lim=40.0, decalage=0.0):
    """Poutre console encastrée à x <= 0, effort en bout : flèche, contrainte et marge calculées / théoriques (Timoshenko, nu = 0)."""
    m = trimesh.creation.box((L + 10, b, t)); m.apply_translation((L / 2 - 5, 0, 0)); R = trimesh.transformations.rotation_matrix(np.radians(angle), (0, 1, 0)); m.apply_transform(R)
    r = R[:3, :3]; M = Modele([Corps("poutre", m, dict(E=E, nu=0.0, couche=lim, inter=1e9), axe=r @ [0, 0, 1])], pas, decalage=(0, 0, decalage))
    M.lie("poutre", sel=lambda p, n: (p @ r)[:, 0] < 0, k=2e5, ecarte=0); M.ex |= ((M.cent @ r)[:, 0] < 10) | ((M.cent @ r)[:, 0] > 50)
    q = M.resoudre("console", [dict(corps="poutre", F=F, sens=r @ [0, 0, -1.0], sel=lambda p, n: (p @ r)[:, 0] > L - 1e-3)])
    I = b * t ** 3 / 12; th = F * L ** 3 / (3 * E * I) + F * L / (5 / 6 * E / 2 * b * t); z = q["zones"]["poutre"][0]; xm = (np.array(z["xyz"]) @ r)[0]
    return dict(fleche=q["fleche"][0], fleche_th=th, marge=z["marge"], pic=z["pic"], marge_th=lim / (F * (L - xm) * t / 2 / I), x=xm)


def calibrage():
    """Flèche et marge de poutres d'épaisseurs courantes, faces alignées, décalées et inclinées par rapport à la grille."""
    global R_ZONE
    r0 = R_ZONE
    for r in (1.2, 1.5, 2.0):
        R_ZONE = r; print(f"rayon de moyenne {r} mm")
        for pas, t, a, d in ((1.2, 2.4, 0, 0), (1.2, 2.4, 0, .5), (1.2, 2.4, 30, 0), (1.2, 3, 0, 0), (1.2, 3, 20, 0), (1.2, 6, 0, 0), (1.2, 6, 30, 0), (.9, 2.4, 30, 0), (.9, 3, 0, 0), (.9, 6, 0, 0), (.8, 2.4, 30, 0)):
            q = console(t, pas=pas, angle=a, decalage=d, F=5 * (t / 2.4) ** 2)
            print(f"  pas {pas} e {t} angle {a:2} décalage {d} : flèche {q['fleche'] / q['fleche_th'] - 1:+.1%}  marge/théorie {q['marge'] / q['marge_th'] - 1:+.1%}  (pic {q['pic'] / q['marge_th'] - 1:+.1%})")
    R_ZONE = r0


if __name__ == "__main__":
    print(console()); calibrage()
