"""
marche_env_v14.py — marche commandée v14 : même robot et même randomisation que v13, mais apprentissage moins
contraint (mesures du 13/12/2026 sur v12c à 100 M).

Changements par rapport à v13 (marche_env_v13.py, dont cette version hérite) :
  1. COU FIGÉ, retiré de la politique : 10 actions (jambes), 42 observations. v12c gardait le tangage du cou
     en butée 98 % du temps et le lacet du cou de travers (+0,21) : bruit d'exploration et source possible
     d'asymétrie. Sur le Pi : servos du cou tenus à leur position de repos pendant la marche.
  2. DÉMARCHE DE BASE RECALIBRÉE (action nulle, robot nominal, mesuré le 13/12) : v12c annulait 65 à 110 %
     de la démarche de base (corrélation résiduel/base -0,5 à -0,85) en y consommant sa marge d'action (genou
     saturé 30-44 % du temps). Causes trouvées :
       - lever de pied trop haut : 24-36 mm pour une cible de 15 mm (CLEARANCE) ; x0,5 était trop peu
         (4 mm à basse vitesse, et en rotation les pieds frottent : le robot tournait à l'envers)
         -> REF_LEVE x0,65 : 15-20 mm à toutes les vitesses
       - SIGNE DU ROULIS INVERSÉ : le pas chassé de base partait du mauvais côté (+0,05 demandé -> -0,15
         obtenu), la politique devait le combattre (v12c : pas chassé à droite raté) -> signe corrigé, x0,35
       - lacet trop fort (0,8 rad/s -> 1,45) -> x0,6
       - pas avant/arrière inchangé (0,08 / 0,15 / 0,20 -> 0,06 / 0,15 / 0,19 avec la base seule)
  3. GENOU : action résiduelle ±50° (au lieu de ±40°).
  4. RÉCOMPENSE SIMPLIFIÉE : 11 termes au lieu de 21.
       supprimés : symetrie, symetrie_dyn (-> perte miroir dans politique_sym.py : préférence de symétrie
                   portée par le réseau, pas par la récompense), pose (cou retiré, lacet/roulis libres),
                   couple (couvert par torque + energie), vz (négligeable)
       regroupés : torse  = inclinaison + hauteur du torse + vitesse de roulis/tangage
                   pieds  = glissement + impacts + semelle à plat
                   arret  = calme + posture de repos (commande nulle)
                   pas    = appuis au bon moment + hauteur du pied en l'air
                   chute  = chute + choc tête/torse
     Le regroupement ne change pas l'optimisation (même somme) : il rend les courbes lisibles.
     Les vraies modifications sont les termes supprimés.
  5. (v14b) RATTRAPAGE : la posture de repos y est pénalisée à 100 % (seul le mouvement à 30 %), voir _reward.

À REPRODUIRE SUR LE PI : ordre des 42 observations (voir _obs), ref_marche() et constantes REF_*_V14,
ECHELLE_V14.

Usage (depuis sim/) :
  python marche_env_v14.py        # tests : check_env, miroir, démarche de base, vitesse
"""
import numpy as np
from gymnasium import spaces

import getup_env as G
import marche_env_v13 as V13
from marche_env_v13 import *            # noqa: F401,F403  (constantes : VX, VY, WZ, CTRL_DT, ... pour piloter/eval)
from marche_env_v13 import _par_joint

REF_LEVE_V14 = 15.0 * 0.65            # deg (genou x2)
REF_PAS_V14 = 60.0                    # deg par m/s de vx pour un cycle de 0,3 s (x période/0,3)
REF_LACET_V14 = 12.0 * 0.6            # deg par rad/s de wz
REF_ROULIS_V14 = -120.0 * 0.35        # deg par m/s de vy (signe corrigé)
ECHELLE_V14 = {"cou": 0.0, "hanche_lacet": 22.0, "hanche_roulis": 15.0,
               "hanche_tangage": 35.0, "genou": 50.0, "cheville": 30.0}
ECHELLE = ECHELLE_V14
N_OBS = 42                              # 3 gravité + 3 gyro + 10 q + 10 dq + 10 action préc. + 3 cmd + 2 horloge + 1 gyro z moyen


class MarcheEnv(V13.MarcheEnv):
    def __init__(self, render_mode=None, dr=None, niveau=0.5, pas_total=0, n_envs=8):
        super().__init__(render_mode=render_mode, dr=dr, niveau=niveau, pas_total=pas_total, n_envs=n_envs)
        self.echelle = np.radians([_par_joint(n, ECHELLE_V14, 10.0) for n in self.noms])
        self.i_cou = np.array([i for i, n in enumerate(self.noms) if n.startswith("cou")])
        # obs v13 (48) sans les entrées du cou dans q, dq et l'action précédente
        retire = np.concatenate([6 + self.i_cou, 18 + self.i_cou, 30 + self.i_cou])
        self.i_obs = np.array([i for i in range(48) if i not in set(retire)])
        assert len(self.i_obs) == N_OBS
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_OBS,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (len(self.i_jambes),), np.float32)
        self.noms_action = [self.noms[i] for i in self.i_jambes]

    def ref_marche(self):
        """Décalage articulaire de la démarche de base (rad), pour amp = 1."""
        ph = self.phase()
        vx, vy, wz = self.cmd
        d = np.zeros(self.nu)
        for k in range(2):                                   # 0 = gauche (en l'air sur ph < 0,5), 1 = droite
            lp = (ph - 0.5 * k) % 1.0
            leve = np.sin(np.pi * lp / 0.5) if lp < 0.5 else 0.0
            c = np.cos(2 * np.pi * lp)                       # +1 début d'oscillation, -1 milieu d'appui
            pas = REF_PAS_V14 * (self.periode / 0.3) * vx * c
            d[self.i_ref["hanche_tangage"][k]] = -REF_LEVE_V14 * leve + pas
            d[self.i_ref["genou"][k]] = 2 * REF_LEVE_V14 * leve
            d[self.i_ref["cheville"][k]] = -REF_LEVE_V14 * leve - pas
            d[self.i_ref["hanche_lacet"][k]] = -REF_LACET_V14 * wz * c
            d[self.i_ref["hanche_roulis"][k]] = REF_ROULIS_V14 * vy * c
        return np.radians(d)

    def _obs(self):
        return super()._obs()[self.i_obs]

    def step(self, action):
        a = np.zeros(self.nu)                   # cou : action nulle = position de repos
        a[self.i_jambes] = np.asarray(action, dtype=np.float64).reshape(-1)
        return super().step(a)

    # ------------------------------------------------------------------ reward
    def _reward(self, action, tombe):
        v, wz = self.vitesse_locale()
        self.v_moy += K_MOY * (np.array([v[0], v[1], wz]) - self.v_moy)
        v, wz = self.v_moy[:2], self.v_moy[2]
        g = self.gravite_projetee()
        contact = self.contacts_pieds()
        immobile = self.arret()
        F = self.d.actuator_force
        dq = self.dq()

        ph = self.phase()
        en_l_air = np.array([ph < 0.5, ph >= 0.5])
        if self.immobile():
            # arrêt ET rattrapage. En rattrapage, seul le MOUVEMENT compte à 30 % (faire un pas pour ne pas tomber
            # reste rentable) ; la POSTURE compte à 100 % et le mode coûte K_RATTRAPAGE. Ainsi, à état égal, le
            # rattrapage ne rapporte jamais plus que l'arrêt immobile.
            # (v14 à 10 M : posture aussi à 30 % -> la politique se tenait penchée à 8,5°, juste au-dessus du seuil
            #  de 8°, pour rester en rattrapage et payer 3x moins sa posture presque tendue : -0,057 contre -0,076)
            k = 1.0 if immobile else K_PEN_RATTRAPAGE
            pas = 0.3 * float(contact.all()) - (0.0 if immobile else K_RATTRAPAGE)
            ecart = self.d.qpos[self.qadr][self.i_jambes] - self.q_repos[self.i_jambes]
            arret = -(k * K_CALME_ARRET * min(float(np.sum(dq ** 2)), 100.0)
                      + K_REPOS * min(float(np.sum(ecart ** 2)), 5.0))
        else:
            hp = self.hauteur_pieds()
            pas = (0.6 * (float(np.mean(contact == ~en_l_air)) - 0.5)
                   + 0.5 * float(np.sum(en_l_air * np.clip(hp, 0, CLEARANCE)) / CLEARANCE))
            arret = 0.0
        zz = np.array([self.d.geom_xmat[gp][8] for gp in self.geoms_pieds])
        pieds = -(K_GLISSE * float(np.sum(contact * self.vitesse_pieds()))
                  + K_IMPACT * float(np.sum(np.maximum(self.forces_pieds() - F_IMPACT, 0.0)))
                  + K_PLAT * float(np.sum(contact * (1.0 - zz))))
        torse = -(2.0 * (g[0] ** 2 + g[1] ** 2)
                  + 50.0 * (self.d.qpos[2] - self.z_repos) ** 2
                  + 0.02 * (self.d.qvel[3] ** 2 + self.d.qvel[4] ** 2))

        termes = {
            "suivi_vx_vy": 1.5 * np.exp(-np.sum((self.cmd[:2] - v) ** 2) / 0.004),
            "suivi_wz": 0.8 * np.exp(-(self.cmd[2] - wz) ** 2 / 0.05),
            "vivant": 0.3,
            "pas": pas,
            "torse": torse,
            "pieds": pieds,
            "arret": arret,
            "energie": -K_ENERGIE * float(np.sum(np.abs(F * dq))),
            "torque": -0.002 * float(np.sum(F ** 2)),
            "smooth": -G.K_SMOOTH * 0.5 * float(np.sum((action - self.last_action) ** 2)),
            "chute": -5.0 * float(tombe) - min(G.K_CHOC * max(0.0, self.f_choc - G.F_CHOC), G.CHOC_MAX),
        }
        return float(sum(termes.values())), termes


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env

    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK, obs", env.observation_space.shape, "action", env.action_space.shape)

    for cmd in ((0, 0, 0), (0.15, 0, 0)):
        tot, tomb = 0.0, 0
        for s in range(5):
            env.reset(seed=s, options={"cmd": cmd})
            for t in range(500):
                _, r, term, trunc, info = env.step(np.zeros(env.action_space.shape))
                tot += r
                if term:
                    tomb += 1
                    break
        print(f"action nulle, commande {cmd} : récompense moyenne/épisode {tot / 5:.0f}, chutes {tomb}/5")

    env2 = MarcheEnv(dr=True)
    env2.reset(seed=1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for _ in range(2000):
        _, _, term, trunc, _ = env2.step(rng.uniform(-0.3, 0.3, env2.action_space.shape))
        if term or trunc:
            env2.reset()
    print("vitesse (DR) : %.0f pas/s" % (2000 / (time.time() - t0)))
