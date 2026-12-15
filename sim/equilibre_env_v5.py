"""
equilibre_env_v5.py — v4 + « PETITES ROUES » : après une poussée forte, l'environnement AJOUTE aux actions de la
politique la correction d'une démonstration de pas (demos_pas.py), multipliée par un facteur d'aide qui décroît
pendant l'entraînement (1 -> 0). Le robot vit donc des pas réussis dès le début ; à mesure que l'aide baisse, la
politique doit fournir elle-même le geste pour ne pas tomber.

Pourquoi : PPO seul ne découvre jamais le pas (v3, v4), et l'imitation seule ne suffit pas (le réseau copie bien
les démonstrations sur leurs états exacts, mais en boucle fermée ses petites erreurs s'accumulent et il tombe).
Ici, PPO apprend en boucle fermée, avec toute la randomisation, à partir de situations où le pas a lieu.

  - bibliothèque : runs/demos_pas/*.npz (9 directions de 0 à 180° x 4,5 / 6 / 7 N ; 180-360° par miroir)
  - poussée automatique >= F_AIDE_MIN : on prend la démonstration la plus proche (direction dans le repère du
    torse, force), sa correction est ajoutée pendant 0,5 s, x facteur d'aide
  - facteur d'aide : 1 pendant AIDE_PLEINE pas (total, depuis le début de cet entraînement), puis décroît
    linéairement jusqu'à 0 en AIDE_BAISSE pas ; ensuite plus aucune aide
  - le TEST de train_equilibre.py n'utilise pas les poussées automatiques : il mesure toujours le robot SEUL.
  - sur le vrai robot : aucune aide (le facteur est déjà à 0 en fin d'entraînement)

Usage (depuis sim/) :
  python equilibre_env_v5.py      # tests rapides
"""
import glob
import os
import re

import numpy as np

import equilibre_env_v4 as V4
from equilibre_env_v4 import *          # noqa: F401,F403  (constantes pour piloter/eval)
from politique_sym import miroir_action

DOSSIER_DEMOS = "runs/demos_pas"
F_AIDE_MIN = 4.0
AIDE_PLEINE = 4_000_000
AIDE_BAISSE = 16_000_000
NK, PAS_K = 6, 5
FENETRE = (NK - 1) * PAS_K

_BIBLIO = None


def bibliotheque(dossier=DOSSIER_DEMOS):
    """{(force, direction°): corrections (NK, 10)} pour les démonstrations réussies."""
    global _BIBLIO
    if _BIBLIO is None:
        _BIBLIO = {}
        for f in glob.glob(os.path.join(dossier, "*.npz")):
            z = np.load(f)
            if bool(z["ok"]):
                F, d = (float(v) for v in re.search(r"F([\d.]+)_d([\d.]+)\.npz", f).groups())
                _BIBLIO[(F, d)] = 0.8 * np.tanh(np.asarray(z["x"]).reshape(NK, 10))
    return _BIBLIO


class MarcheEnv(V4.MarcheEnv):
    def __init__(self, *args, pas_debut_aide=0, aide=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pas_debut_aide = pas_debut_aide        # pas totaux (tous environnements) au début de l'entraînement
        self.aide_fixe = aide                       # None : calendrier ; nombre : facteur imposé (tests)
        self.biblio = bibliotheque()
        self.corr = None
        self.t_corr = 0
        self.n_envs_ = kwargs.get("n_envs", 8)

    def facteur_aide(self):
        if self.aide_fixe is not None:
            return float(self.aide_fixe)
        fait = self.pas_total * self.n_envs_ - self.pas_debut_aide
        return float(np.clip(1.0 - (fait - AIDE_PLEINE) / AIDE_BAISSE, 0.0, 1.0))

    def reset(self, seed=None, options=None):
        self.corr = None
        return super().reset(seed=seed, options=options)

    def choisir_demo(self, force_monde):
        if not self.biblio or np.linalg.norm(force_monde[:2]) < F_AIDE_MIN:
            return None
        R = self.d.xmat[self.torse].reshape(3, 3)
        fb = R.T @ force_monde                      # direction dans le repère du torse
        ang = np.degrees(np.arctan2(fb[1], fb[0])) % 360.0
        miroir = ang > 180.0
        if miroir:
            ang = 360.0 - ang
        F = float(np.linalg.norm(force_monde[:2]))
        cle = min(self.biblio, key=lambda c: abs(c[0] - F) / 1.5 + abs(c[1] - ang) / 22.5)
        corr = self.biblio[cle]
        return miroir_action(corr) if miroir else corr

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if self.poussee_pas == 0 and self.poussees_auto and self.t + 1 >= self.prochaine_poussee:
            self._a_venir = True                    # la poussée part pendant ce pas (voir plus bas)
        if self.corr is not None and self.t_corr < FENETRE:
            k = self.t_corr / PAS_K
            i = int(k)
            u = k - i
            a = np.clip(a + self.facteur_aide() * ((1 - u) * self.corr[i] + u * self.corr[min(i + 1, NK - 1)]),
                        -1.0, 1.0)
            self.t_corr += 1
        n_avant = self.nb_poussees
        obs, r, term, trunc, info = super().step(a)
        if self.nb_poussees > n_avant and self.facteur_aide() > 0:      # nouvelle poussée : choisir l'aide
            self.corr = self.choisir_demo(self.poussee)
            self.t_corr = 1                         # la poussée a déjà duré un pas
        info["aide"] = self.facteur_aide()
        return obs, r, term, trunc, info


if __name__ == "__main__":
    import pickle
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3 import PPO
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK ;", len(bibliotheque()), "démonstrations")
    base = "runs/equilibre_v3/ppo_30000000_steps.zip"
    m = PPO.load(base, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    vn = pickle.load(open(base.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"), "rb"))
    mu, sd = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon)
    pol = lambda o: m.predict(np.clip((o - mu) / sd, -10, 10).astype(np.float32), deterministic=True)[0]
    import equilibre_env_v4 as E4
    for dr in (False, True):
        for aide in (0.0, 1.0):
            chutes, dures = 0, 0
            for s in range(12):
                e = MarcheEnv(dr=dr, pas_total=10 ** 9, aide=aide, niveau_poussee=0.0)
                e.reset(seed=s)
                E4.P_DURE = 1.0                     # que des poussées dures pour ce test
                obs = e._obs()
                for t in range(1000):
                    obs, _, term, trunc, _ = e.step(pol(obs))
                    if term or trunc:
                        break
                chutes += term
                dures += e.nb_poussees
            print(f"v3 30 M, poussées dures 4-8 N, {'robot randomisé' if dr else 'nominal'}, aide {aide:.0f} : "
                  f"{chutes}/12 épisodes de 20 s finis par une chute ({dures} poussées)")
