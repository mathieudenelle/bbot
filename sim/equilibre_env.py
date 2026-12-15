"""
equilibre_env.py — EXPÉRIENCE : le seul but est de NE PAS TOMBER, à l'arrêt, sous des poussées.

Même robot, mêmes 42 observations et 10 actions que marche_env_v15 (reprise possible depuis un modèle de marche,
et inversement), même randomisation (robot, latence, IMU, bruit), même mécanique de rattrapage (pas vers le
point de capture), mais :
  - commande toujours nulle (le robot ne doit jamais marcher volontairement) ;
  - poussées régulières dès le début : une toutes les 1 à 3 s, direction au hasard, 0,1 s, force entre 50 et 100 %
    d'un maximum qui suit un curriculum par environnement (F_MIN -> F_MAX : 3 -> 10 N ; +0,05 après un épisode
    sans chute, -0,05 après une chute) ;
  - RÉCOMPENSE = +1 par pas debout, -10 à la chute. Rien d'autre : pas de posture imposée, pas de pénalité de
    mouvement, pas de bonus de pieds au sol. Le robot est libre de trouver n'importe quelle stratégie (se
    baisser, écarter, piétiner, faire des pas...).
    Option REGUL (train_equilibre.py --regul) : ajoute de petites pénalités de douceur et d'effort (smooth,
    torque, energie de v14) pour éviter un tremblement qui abîmerait les vrais servos.
  - randomisation : montée de 2 à 6 M de pas au total (au lieu de 16 -> 32 M pour la marche) ;
  - rattrapage : délai de 0,5 s après un rattrapage avant qu'un pic de gyro puisse en relancer un.

Usage (depuis sim/) :
  python equilibre_env.py        # tests rapides
"""
import numpy as np

import getup_env as G
import marche_env_v15 as V15
from marche_env_v15 import *            # noqa: F401,F403  (constantes pour piloter/eval)

F_MIN_EQ = 3.0          # N, force max au niveau 0
F_MAX_EQ = 10.0         # N, force max au niveau 1
INTERVALLE = (50, 150)  # pas entre deux poussées (1 à 3 s)
K_VIVANT = 1.0
K_CHUTE = 10.0
REGUL = False           # True : + smooth, torque, energie (mêmes poids que v14)
NIV_INIT_EQ = 0.0


class MarcheEnv(V15.MarcheEnv):
    COOLDOWN_GYRO = 25

    def __init__(self, render_mode=None, dr=None, niveau=1.0, pas_total=0, n_envs=8,
                 niveau_poussee=NIV_INIT_EQ, poussees_auto=True, regul=None):
        super().__init__(render_mode=render_mode, dr=dr, niveau=niveau, pas_total=pas_total, n_envs=n_envs,
                         niveau_poussee=niveau_poussee)
        self.dr_debut = 250_000 * 8 // n_envs      # 2 M pas au total
        self.dr_plein = 750_000 * 8 // n_envs      # 6 M pas au total
        self.poussees_auto = poussees_auto         # False : pas de poussées automatiques (tests manuels)
        self.regul = REGUL if regul is None else bool(regul)
        self.prochaine_poussee = 10 ** 9

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.tirer_commande()                       # commande toujours nulle, même si une commande est imposée
        self.prochaine_poussee = 50 + int(self.np_random.integers(*INTERVALLE))
        return obs, info

    def tirer_commande(self):
        self.cmd = np.zeros(3)
        self.prochain_cmd = 10 ** 9

    def force_poussee_max(self):
        return F_MIN_EQ + self.niveau_poussee * (F_MAX_EQ - F_MIN_EQ)

    def appliquer_poussees(self):
        r = self.np_random
        if self.poussees_auto and self.poussee_pas == 0 and self.t >= self.prochaine_poussee:
            f = r.uniform(0.5, 1.0) * self.force_poussee_max()
            self.lancer_poussee(f, r.uniform(0, 2 * np.pi))
            self.prochaine_poussee = self.t + G.POUSSEE["duree"] + int(r.integers(*INTERVALLE))
        if self.poussees_auto:
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

    def maj_curriculum(self, tombe):
        if self.fixe is not None:                   # test / viewer
            return
        if tombe:
            self.niveau_poussee = max(0.0, self.niveau_poussee - 0.05)
        else:
            self.niveau_poussee = min(1.0, self.niveau_poussee + 0.05)

    def _reward(self, action, tombe):
        termes = {"vivant": K_VIVANT, "chute": -K_CHUTE * float(tombe)}
        if self.regul:
            F = self.d.actuator_force
            termes["smooth"] = -G.K_SMOOTH * 0.5 * float(np.sum((action - self.last_action) ** 2))
            termes["torque"] = -0.002 * float(np.sum(F ** 2))
            termes["energie"] = -K_ENERGIE * float(np.sum(np.abs(F * self.dq())))
        return float(sum(termes.values())), termes


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
    for niv in (0.0, 0.5, 1.0):
        survie = []
        for s in range(6):
            e = MarcheEnv(dr=False, niveau_poussee=niv)
            e.reset(seed=s)
            t = 0
            for t in range(1000):
                _, _, term, trunc, _ = e.step(np.zeros(10))
                if term or trunc:
                    break
            survie.append((t + 1) * 0.02)
        print(f"action nulle, poussées niveau {niv} (max {F_MIN_EQ + niv * (F_MAX_EQ - F_MIN_EQ):.1f} N) : "
              f"survie moyenne {np.mean(survie):.1f} s sur 20")
