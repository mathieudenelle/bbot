"""
politique_sym.py — PRÉFÉRENCE de symétrie gauche/droite pour PPO (stable-baselines3), marche v14.

Principe : « dans la situation miroir, faire le geste miroir ». Rien n'oblige les deux jambes à faire la même
chose : un virage, un pas chassé, une poussée de côté ou la phase de marche (une jambe en l'air, l'autre en
appui) sont des situations asymétriques et reçoivent des réponses asymétriques. Ce qui est découragé, c'est
d'avoir un « côté préféré » sans raison (v12c : 38 % d'écart au miroir, pas chassé à droite raté).

  PERTE MIROIR, ajoutée à la perte PPO à chaque mise à jour, sur les états du lot :
      lambda_sym   * moyenne( (mu(o) - M_a mu(M_o o))^2 )      actions moyennes
    + lambda_sym   * moyenne( (log_std - M log_std)^2 )        exploration identique G/D
    + lambda_sym_v * moyenne( (V(o) - V(M_o o))^2 )            valeur invariante par miroir
  C'est une préférence réglable : lambda grand -> quasi symétrique, 0 -> PPO normal. Une asymétrie qui rapporte
  de la récompense (simulation rendue asymétrique plus tard : défauts mesurés du vrai robot) reste possible.

  NORMALISATION SYMÉTRIQUE (RunningMeanStdSym) : les statistiques de VecNormalize sont mises à jour avec chaque
  observation ET son miroir. Neutre pour l'apprentissage, mais nécessaire pour que le miroir des observations
  normalisées soit le même que celui des observations brutes.

Suivi dans TensorBoard : sym/ecart_relatif = |mu(o) - M mu(M o)| / |mu(o)| (v12c : 0,38 ; viser < 0,10),
sym/perte_actions, sym/perte_valeur.

Disposition des observations (marche_env_v14, 42) : gravité 0:3, gyro 3:6, q 6:16, dq 16:26,
action précédente 26:36, commande 36:39, horloge 39:41, gyro z moyen 41.
Jambes (10) : lacet, roulis, tangage, genou, cheville x (G, D).
"""
import numpy as np
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.running_mean_std import RunningMeanStd

# ------------------------------------------------------------------ transformations miroir
PERM_A = np.r_[5:10, 0:5]                                     # G <-> D
SIGNE_A = np.array([-1, -1, 1, 1, 1] * 2, dtype=np.float32)   # lacet et roulis changent de signe


def _obs_miroir_tables(n_obs=42):
    """42 : marche v14/v15 et équilibre v1/v2. 36 : équilibre v3 (sans commande, horloge ni gyro z moyen)."""
    perm = np.arange(n_obs)
    signe = np.ones(n_obs, dtype=np.float32)
    signe[0:3] = [1, -1, 1]                  # gravité projetée (vecteur)
    signe[3:6] = [-1, 1, -1]                 # gyro (pseudo-vecteur)
    for a in (6, 16, 26):                    # q, dq, action précédente
        perm[a:a + 10] = a + PERM_A
        signe[a:a + 10] = SIGNE_A
    if n_obs == 42:
        signe[36:39] = [1, -1, -1]           # commande vx, vy, wz
        signe[39:41] = -1                    # horloge : décalage d'une demi-foulée
        signe[41] = -1                       # gyro z moyen
    elif n_obs != 36:
        raise ValueError(f"disposition d'observations inconnue ({n_obs})")
    return perm, signe


TABLES_O = {n: _obs_miroir_tables(n) for n in (42, 36)}
PERM_O, SIGNE_O = TABLES_O[42]


def miroir_obs(o):
    o = np.asarray(o)
    perm, signe = TABLES_O[o.shape[-1]]
    return signe * o[..., perm]


def miroir_action(a):
    return SIGNE_A * np.asarray(a)[..., PERM_A]


# ------------------------------------------------------------------ normalisation symétrique
class RunningMeanStdSym(RunningMeanStd):
    def update(self, arr):
        arr = np.asarray(arr)
        super().update(np.concatenate([arr, miroir_obs(arr)], axis=0))


def symetriser_normalisation(venv):
    """À appeler juste après VecNormalize(...) (nouvel entraînement). Une reprise recharge déjà la bonne classe."""
    if not isinstance(venv.obs_rms, RunningMeanStdSym):
        ancien = venv.obs_rms
        rms = RunningMeanStdSym(shape=ancien.mean.shape)
        rms.mean, rms.var, rms.count = ancien.mean.copy(), ancien.var.copy(), ancien.count
        venv.obs_rms = rms
    return venv


# ------------------------------------------------------------------ politique
class PolitiqueSym(ActorCriticPolicy):
    def __init__(self, *args, lambda_sym=1.0, lambda_sym_v=0.5, max_grad_norm_sym=1.0, **kwargs):
        self.lambda_sym = float(lambda_sym)
        self.lambda_sym_v = float(lambda_sym_v)
        self.max_grad_norm_sym = float(max_grad_norm_sym)
        self._obs_lot = None
        self.stats_sym = {}
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        d = super()._get_constructor_parameters()
        d.update(lambda_sym=self.lambda_sym, lambda_sym_v=self.lambda_sym_v,
                 max_grad_norm_sym=self.max_grad_norm_sym)
        return d

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        pas_ppo = self.optimizer.step

        def pas(*a, **k):                       # PPO : zero_grad -> backward -> clip -> step
            self._perte_miroir()                # ajoute le gradient de la perte miroir juste avant step
            return pas_ppo(*a, **k)
        self.optimizer.step = pas

    def evaluate_actions(self, obs, actions):
        self._obs_lot = obs                     # lot courant de la mise à jour PPO
        return super().evaluate_actions(obs, actions)

    def _tables(self):
        if not hasattr(self, "_t_po") or self._t_po.device != self.device:
            perm, signe = TABLES_O[self.observation_space.shape[0]]
            self._t_po = th.as_tensor(perm, device=self.device)
            self._t_so = th.as_tensor(signe, device=self.device)
            self._t_pa = th.as_tensor(PERM_A, device=self.device)
            self._t_sa = th.as_tensor(SIGNE_A, device=self.device)
        return self._t_po, self._t_so, self._t_pa, self._t_sa

    def _perte_miroir(self):
        o = self._obs_lot
        self._obs_lot = None
        if o is None or (self.lambda_sym <= 0 and self.lambda_sym_v <= 0):
            return
        po, so, pa, sa = self._tables()
        with th.enable_grad():
            om = o[:, po] * so
            mu = self.get_distribution(o).distribution.mean
            mu_m = self.get_distribution(om).distribution.mean[:, pa] * sa
            ecart = mu - mu_m
            perte_a = (ecart ** 2).mean() + ((self.log_std - self.log_std[pa]) ** 2).mean()
            perte_v = ((self.predict_values(o) - self.predict_values(om)) ** 2).mean()
            perte = self.lambda_sym * perte_a + self.lambda_sym_v * perte_v
            perte.backward()
        th.nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm_sym)
        with th.no_grad():
            for k, v in (("perte_actions", perte_a.item()), ("perte_valeur", perte_v.item()),
                         ("ecart_relatif", (ecart.abs().mean() / (mu.abs().mean() + 1e-6)).item())):
                s, n = self.stats_sym.get(k, (0.0, 0))
                self.stats_sym[k] = (s + v, n + 1)

    def lire_stats_sym(self):
        """Moyennes depuis le dernier appel (pour TensorBoard)."""
        out = {k: s / max(n, 1) for k, (s, n) in self.stats_sym.items()}
        self.stats_sym = {}
        return out
