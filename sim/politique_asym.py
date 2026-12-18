"""
politique_asym.py — ACTEUR-CRITIQUE ASYMÉTRIQUE (+ préférence de symétrie de politique_sym.py), équilibre v7.

Idée (Disney BDX 2024, Poddar et al. 2026, Ukemi-SafeFall, Atalante...) : seul l'ACTEUR ira sur le robot ; il ne
voit que ce que le Pi mesure (bruité). Le CRITIQUE ne sert qu'à l'entraînement : il peut voir l'état VRAI de la
simulation (sans bruit, vitesse et position du centre de masse, point de capture, pieds, poussée en cours,
paramètres du robot tiré au hasard). Il estime donc bien « cette situation est-elle rattrapable ? », même quand
les capteurs de l'acteur sont bruités -> avantages PPO beaucoup moins bruités. Chez Poddar et al., retirer ces
entrées du critique empêche complètement l'apprentissage du rattrapage.

Observation de l'environnement = [ acteur (N_ACTEUR) | privilégié ]. L'acteur ne lit que la première tranche.
Sur le Pi : construire uniquement la partie acteur (et la normaliser avec les N_ACTEUR premières stats).
"""
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor

import politique_sym as PS
from politique_sym import PolitiqueSym, PERM_A, SIGNE_A

# ------------------------------------------------------------------ disposition v7
N_TRAME = 36                 # une trame = obs v3 (gravité 3, gyro 3, q 10, dq 10, action préc. 10), bruitée
N_HIST = 3                   # trames empilées : t, t-1, t-2 (60 ms)
N_ACTEUR = N_TRAME * N_HIST  # 108
# privilégié (vrai état, repère de cap du robot : x devant, y gauche)
PRIV = [("gravite", 3), ("gyro", 3), ("q", 10), ("dq", 10), ("com", 3), ("vcom", 3), ("cp", 2),
        ("pieds", 4), ("contacts", 2), ("h_pieds", 2), ("poussee", 3), ("robot", 5), ("aide", 2)]
N_PRIV = sum(n for _, n in PRIV)
N_TOTAL = N_ACTEUR + N_PRIV


def _tables_v7():
    perm = np.arange(N_TOTAL)
    signe = np.ones(N_TOTAL, dtype=np.float32)
    p3, s3 = PS.TABLES_O[36]
    for k in range(N_HIST):
        a = k * N_TRAME
        perm[a:a + N_TRAME] = a + p3
        signe[a:a + N_TRAME] = s3
    i = N_ACTEUR
    for nom, n in PRIV:
        if nom == "gravite" or nom in ("com", "vcom", "poussee"):
            signe[i:i + 3] = [1, -1, 1]
        elif nom == "gyro":
            signe[i:i + 3] = [-1, 1, -1]
        elif nom in ("q", "dq"):
            perm[i:i + 10] = i + PERM_A
            signe[i:i + 10] = SIGNE_A
        elif nom == "cp":
            signe[i:i + 2] = [1, -1]
        elif nom == "pieds":                       # [xG, yG, xD, yD] -> [xD, -yD, xG, -yG]
            perm[i:i + 4] = i + np.array([2, 3, 0, 1])
            signe[i:i + 4] = [1, -1, 1, -1]
        elif nom in ("contacts", "h_pieds"):
            perm[i:i + 2] = i + np.array([1, 0])
        i += n
    assert i == N_TOTAL
    return perm, signe


PS.TABLES_O[N_TOTAL] = _tables_v7()          # miroir de l'obs complète (perte miroir + normalisation symétrique)


# ------------------------------------------------------------------ réseau
class Tranche(BaseFeaturesExtractor):
    """L'acteur ne voit que les n premières entrées."""
    def __init__(self, observation_space, n):
        super().__init__(observation_space, n)
        self.n = n

    def forward(self, obs):
        return obs[:, :self.n]


def _mlp(n_in, couches, act):
    mods, n = [], n_in
    for c in couches:
        mods += [nn.Linear(n, c), act()]
        n = c
    return nn.Sequential(*mods), n


class MlpAsym(nn.Module):
    def __init__(self, n_pi, n_vf, net_arch, activation_fn, device):
        super().__init__()
        self.policy_net, self.latent_dim_pi = _mlp(n_pi, net_arch["pi"], activation_fn)
        self.value_net, self.latent_dim_vf = _mlp(n_vf, net_arch["vf"], activation_fn)
        self.to(device)

    def forward(self, features):
        f_pi, f_vf = features if isinstance(features, tuple) else (features, features)
        return self.forward_actor(f_pi), self.forward_critic(f_vf)

    def forward_actor(self, f):
        return self.policy_net(f)

    def forward_critic(self, f):
        return self.value_net(f)


class PolitiqueAsym(PolitiqueSym):
    def __init__(self, *args, n_acteur=N_ACTEUR, **kwargs):
        self.n_acteur = int(n_acteur)
        self._n_extracteurs = 0
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        d = super()._get_constructor_parameters()
        d.update(n_acteur=self.n_acteur)
        return d

    def make_features_extractor(self):
        self._n_extracteurs += 1
        if self._n_extracteurs == 1:                          # 1er appel : acteur
            return Tranche(self.observation_space, self.n_acteur)
        return FlattenExtractor(self.observation_space)       # 2e appel : critique (tout)

    def _build_mlp_extractor(self):
        self.mlp_extractor = MlpAsym(self.n_acteur, int(np.prod(self.observation_space.shape)),
                                     self.net_arch, self.activation_fn, self.device)
