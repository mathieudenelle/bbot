"""
marche_env_v15.py — marche v15 : apprendre à se RATTRAPER PAR UN PAS après une poussée.

Constat sur v14b à 80 M (14/12/2026) : marche bien suivie, symétrique, aucune chute sans poussée même sur robot
randomisé, mais aucune résistance aux poussées avant/arrière : environ 3 N encaissés, soit le maximum physique
SANS faire de pas (centre de masse à 130 mm, constante de chute de 115 ms, ~32 mm de pied devant la cheville
-> ~3,2 N pendant 0,1 s). À l'entraînement, les poussées vont jusqu'à 5 N (point de capture à 50 mm) : il faut
un pas, que la politique n'a jamais trouvé (exploration éteinte, rattrapage sans démarche de base, événement rare).

Changements par rapport à v14 (même robot, mêmes 42 observations et 10 actions -> reprise depuis v14b possible) :
  1. PAS DE RATTRAPAGE DANS LA DÉMARCHE DE BASE : pendant un rattrapage, la démarche de base est active (pieds
     levés en alternance, cycle rapide) avec une COMMANDE VIRTUELLE vers le point de capture, estimée par la
     seule IMU (reproductible sur le Pi) :
         v_estimée = H_CAP * (gyro_y, -gyro_x)          (pendule inversé pivotant sur les pieds)
         cmd_virtuelle -> lissée (ALPHA_CAP), x K_CAP, bornée à ±VX_CAP / ±VY_CAP
     Le robot démarre donc un pas dans la direction de la chute ; la politique n'a plus qu'à l'ajuster.
     La commande observée par la politique reste la commande réelle (nulle).
  2. POUSSÉES PROGRESSIVES : force max = F_MIN_CUR + niveau_poussee * (POUSSEE_MAX - F_MIN_CUR), soit 2 -> 5 N ;
     chaque poussée tire une force entre 30 et 100 % de ce max. Le niveau de poussée (par environnement) monte
     après un épisode avec poussées sans chute, baisse après une chute dans les 1,5 s suivant une poussée.
  3. UNE CHUTE CAUSÉE PAR UNE POUSSÉE NE BAISSE PAS LE NIVEAU DES COMMANDES (en v14b, la randomisation complète a
     fait chuter le niveau à 0,4 pendant 15 M de pas, donc plus aucune grande vitesse entraînée).
  4. RÉCOMPENSE DU RATTRAPAGE : posture mesurée par rapport à la démarche de base, plus de pénalité de mouvement
     ni de bonus « deux pieds au sol » (faire le pas n'est plus puni). Le rattrapage reste toujours moins
     rentable que l'arrêt immobile (-0,2 contre +0,3).
  5. DÉCLENCHEMENT DU RATTRAPAGE : écart à l'inclinaison moyenne de la dernière seconde (une posture penchée
     tenue ne déclenche plus rien : v14b à 80 M restait en rattrapage permanent à l'arrêt, penché à 8,9°),
     seuils plus hauts pour prolonger un rattrapage déjà en cours (marcher sur place fait ~2 rad/s), 2 s max.

À REPRODUIRE SUR LE PI (en plus de v14) : estimation de la commande virtuelle pendant le rattrapage (H_CAP,
ALPHA_CAP, K_CAP, VX_CAP, VY_CAP), amp de la démarche de base -> 1 en rattrapage, cycle PERIODE_RAPIDE.

Usage (depuis sim/) :
  python marche_env_v15.py        # tests rapides
"""
import numpy as np
import mujoco

import getup_env as G
import marche_env_v14 as V14
from marche_env_v14 import *            # noqa: F401,F403  (constantes pour piloter/eval)

# --- pas de rattrapage
H_CAP = 0.13            # m, hauteur du centre de masse au repos
ALPHA_CAP = 0.3         # lissage de la commande virtuelle (par pas de 20 ms)
K_CAP = 1.5             # gain sur la vitesse estimée (voir calibration dans __main__)
VX_CAP = (-0.12, 0.25)  # m/s, bornes de la commande virtuelle (arrière : la démarche de base n'est calibrée que
VY_CAP = 0.10           #   jusqu'à -0,10 ; à -0,25 le pas arrière faisait tomber)
RATT_MAX = 100          # pas (2 s) : au-delà, un rattrapage ne se prolonge plus (il doit repasser par l'arrêt)
REF_TAUX_RATT = 0.35    # montée de la démarche de base en rattrapage (3 pas au lieu de 10 : chute en ~115 ms)
ALPHA_GYRO = 0.3        # gyro x/y lissé pour la commande virtuelle (filtre les chocs de pas)
# Déclenchement : depuis l'arrêt, mêmes seuils que v13 (8°, 1,5 rad/s). PENDANT un rattrapage, il ne se prolonge
# qu'au-delà de seuils plus hauts : marcher sur place fait déjà jusqu'à ~2 rad/s et 8,6° (mesuré), sinon le
# rattrapage s'entretient lui-même sans fin (bug déjà vu en v12).
SEUIL_GYRO_PROLONGE = 2.3
# Inclinaison : on mesure l'écart à l'inclinaison moyenne de la dernière seconde (ALPHA_INCL), pas l'inclinaison
# absolue. v14b à 80 M se tenait penché à 8,9° à l'arrêt, juste au-dessus du seuil absolu de 8° : rattrapage
# permanent. Une posture tenue ne déclenche plus rien ; un basculement brusque (poussée) oui. Au-delà de
# SEUIL_INCL_ABS, déclenchement quoi qu'il arrive.
ALPHA_INCL = 0.02
SEUIL_INCL_REL = np.radians(6.0)
SEUIL_INCL_REL_PROLONGE = np.radians(9.0)
SEUIL_INCL_ABS = np.radians(15.0)
# --- poussées progressives
F_MIN_CUR = 2.0         # N, force max au niveau 0
NIV_POUSSEE_INIT = 0.5  # 3,5 N au départ
DUREE_LIEN_POUSSEE = 75  # pas (1,5 s) : une chute dans ce délai est attribuée à la poussée


class MarcheEnv(V14.MarcheEnv):
    COOLDOWN_GYRO = 0       # v15 tel qu'entraîné : 0. (equilibre_env : 25 pas = 0,5 s)
    def __init__(self, render_mode=None, dr=None, niveau=0.5, pas_total=0, n_envs=8,
                 niveau_poussee=NIV_POUSSEE_INIT):
        super().__init__(render_mode=render_mode, dr=dr, niveau=niveau, pas_total=pas_total, n_envs=n_envs)
        self.niveau_poussee = float(niveau_poussee)
        self.cmd_virt = np.zeros(3)
        self.w_filt = np.zeros(2)
        self.t_entree_ratt = -10 ** 6
        self.t_fin_ratt = -10 ** 6
        self.g_moy = None
        self.base_courante = self.q_repos.copy()
        self.t_poussee = -10 ** 6
        self.nb_poussees = 0

    def reset(self, seed=None, options=None):
        self.cmd_virt = np.zeros(3)
        self.w_filt = np.zeros(2)
        self.t_entree_ratt = -10 ** 6
        self.t_fin_ratt = -10 ** 6
        self.g_moy = None
        self.t_poussee = -10 ** 6
        self.nb_poussees = 0
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------------ démarche de base
    def ref_marche(self):
        if self.rattrapage > 0 and self.immobile():
            vrai = self.cmd
            self.cmd = self.cmd_virt                        # pas vers le point de capture
            try:
                return super().ref_marche()
            finally:
                self.cmd = vrai
        return super().ref_marche()

    def maj_cmd_virtuelle(self):
        if self.rattrapage > 0 and self.immobile():
            est = K_CAP * H_CAP * np.array([self.w_filt[1], -self.w_filt[0], 0.0])
            est = np.clip(est, [VX_CAP[0], -VY_CAP, 0.0], [VX_CAP[1], VY_CAP, 0.0])
            self.cmd_virt = self.cmd_virt + ALPHA_CAP * (est - self.cmd_virt)
        else:
            self.cmd_virt = np.zeros(3)

    def force_poussee_max(self):
        return F_MIN_CUR + self.niveau_poussee * (POUSSEE_MAX - F_MIN_CUR)

    def appliquer_poussees(self):
        if self.dr and self.t > 50:                          # poussées après 1 s
            r = self.np_random
            proba = PROBA_POUSSEE_ARRET if self.immobile() else G.POUSSEE["proba"]
            if self.poussee_pas == 0 and r.random() < proba:
                ang = r.uniform(0, 2 * np.pi)
                f = r.uniform(0.3, 1.0) * self.force_poussee_max() * self.intensite
                self.lancer_poussee(f, ang)
            self.d.xfrc_applied[self.torse, :3] = self.poussee if self.poussee_pas > 0 else 0.0
            self.poussee_pas = max(0, self.poussee_pas - 1)

    def lancer_poussee(self, f, ang):
        self.poussee = np.array([f * np.cos(ang), f * np.sin(ang), 0.0])
        self.poussee_pas = G.POUSSEE["duree"]
        self.t_poussee = self.t
        self.nb_poussees += 1

    # ------------------------------------------------------------------ step (12 articulations)
    def step(self, action):
        a = np.zeros(self.nu)
        a[self.i_jambes] = np.asarray(action, dtype=np.float64).reshape(-1)
        return self._step12(a)

    def physique(self):
        """Les G.DECIM pas physiques d'un pas de contrôle (surchargé par v16 : servo réel)."""
        self.f_choc = 0.0
        for _ in range(G.DECIM):
            mujoco.mj_step(self.m, self.d)
            self.f_choc = max(self.f_choc, self.force_interdite())

    def _step12(self, action):
        """Même pas que marche_env_v13.MarcheEnv.step, sauf : amp en rattrapage, commande virtuelle, poussées."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        en_rattrapage = self.immobile() and self.rattrapage > 0
        cible_amp = 1.0 if (not self.immobile() or en_rattrapage) else 0.0
        taux = REF_TAUX_RATT if en_rattrapage else REF_TAUX
        self.amp = float(np.clip(self.amp + np.sign(cible_amp - self.amp) * taux, 0.0, 1.0))
        base = self.q_repos + self.amp * self.ref_marche()
        self.base_courante = base
        if G.FILTRE:
            self.a_filtree = G.ALPHA * action + (1.0 - G.ALPHA) * self.a_filtree
            voulu = base + self.echelle * self.a_filtree
        else:
            voulu = base + self.echelle * action
        voulu = np.clip(voulu, self.lo, self.hi)
        self.target = self.target + np.clip(voulu - self.target, -G.MAX_DELTA, G.MAX_DELTA)

        if self.retard:
            self.file_consignes.append(self.target.copy())
            self.d.ctrl[:] = self.file_consignes.pop(0)
        else:
            self.d.ctrl[:] = self.target
        self.consigne_prec = self.target.copy()

        self.appliquer_poussees()

        self.physique()
        self.t += 1
        g_imu, w_imu = self.imu()
        self.w_moy += K_MOY_GYRO * (w_imu[2] - self.w_moy)
        self.w_filt += ALPHA_GYRO * (w_imu[:2] - self.w_filt)
        if self.g_moy is None:
            self.g_moy = g_imu[:2].copy()
        self.g_moy += ALPHA_INCL * (g_imu[:2] - self.g_moy)
        if self.immobile():
            incl = np.arcsin(min(1.0, float(np.hypot(g_imu[0], g_imu[1]))))
            incl_rel = np.arcsin(min(1.0, float(np.hypot(*(g_imu[:2] - self.g_moy)))))
            gyro = float(np.hypot(w_imu[0], w_imu[1]))
            if self.rattrapage > 0:
                desequilibre = ((incl_rel > SEUIL_INCL_REL_PROLONGE or incl > SEUIL_INCL_ABS
                                 or gyro > SEUIL_GYRO_PROLONGE)
                                and self.t - self.t_entree_ratt < RATT_MAX)
            else:
                # juste après un rattrapage, la reprise d'appui donne un pic de gyro : il ne doit pas en relancer
                # un autre (v15 à 110 M : marche sur place sans fin). Pendant COOLDOWN_GYRO pas, seul un vrai
                # basculement (inclinaison) ou un gyro au-delà du seuil de prolongation déclenche.
                s_gyro = SEUIL_GYRO_PROLONGE if self.t - self.t_fin_ratt < self.COOLDOWN_GYRO else SEUIL_GYRO_RATTRAPAGE
                desequilibre = (incl_rel > SEUIL_INCL_REL or incl > SEUIL_INCL_ABS or gyro > s_gyro)
                if desequilibre:
                    self.t_entree_ratt = self.t
            avant = self.rattrapage
            self.rattrapage = DUREE_RATTRAPAGE if desequilibre else max(0, self.rattrapage - 1)
            if avant > 0 and self.rattrapage == 0:
                self.t_fin_ratt = self.t
        else:
            self.rattrapage = 0
        self.maj_cmd_virtuelle()
        self.periode = self.periode_cible()
        if not self.arret():
            self.ph = (self.ph + CTRL_DT / self.periode) % 1.0
        self.pas_total += 1

        if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(self.d.qvel))) \
                or np.abs(self.d.qvel).max() > 200:
            mujoco.mj_resetData(self.m, self.d)
            mujoco.mj_forward(self.m, self.d)
            obs = np.nan_to_num(self._obs())
            return obs, -5.0, True, False, {"termes": {"instable": -5.0}}

        tombe = self.tombe()
        reward, termes = self._reward(action, tombe)
        self.last_action = action.copy()

        if self.fixe is None and self.t >= getattr(self, "prochain_cmd", 10 ** 9):
            self.tirer_commande()
        if not self.immobile():
            self.suivi += termes["suivi_vx_vy"] / 1.5
            self.n_suivi += 1

        terminated = bool(tombe)
        truncated = self.t >= EP_LEN
        if terminated or truncated:
            self.maj_curriculum(tombe)
        info = {"termes": termes, "niveau": self.niveau, "intensite_dr": self.intensite,
                "niveau_poussee": self.niveau_poussee}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ curriculum
    def maj_curriculum(self, tombe):
        if self.fixe is not None:
            return
        due_poussee = tombe and (self.t - self.t_poussee) <= DUREE_LIEN_POUSSEE
        if due_poussee:
            self.niveau_poussee = max(0.0, self.niveau_poussee - 0.05)
        elif not tombe and self.nb_poussees > 0:
            self.niveau_poussee = min(1.0, self.niveau_poussee + 0.05)
        score = self.suivi / max(self.n_suivi, 1)
        if tombe and not due_poussee and self.t < EP_LEN // 2:
            self.niveau = max(0.3, self.niveau - 0.05)
        elif not tombe and score > 0.6:
            self.niveau = min(1.0, self.niveau + 0.05)

    # ------------------------------------------------------------------ reward
    def _reward(self, action, tombe):
        total, termes = super()._reward(action, tombe)
        if self.immobile() and not self.arret():
            # RATTRAPAGE. Les pas de la démarche de base ne doivent pas être punis, sinon la politique apprend à
            # les annuler... et l'annule aussi en marchant (test du 14/12 : 0,15 m/s -> 0,09 en 200 000 pas) :
            #  - posture mesurée par rapport à la démarche de base (pas par rapport au repos), sans terme de
            #    mouvement (energie, torque et smooth s'en chargent)
            #  - pas de bonus « deux pieds au sol » ; coût fixe K_RATTRAPAGE conservé
            # Le rattrapage reste moins rentable que l'arrêt immobile : -0,2 contre +0,3, posture comptée pareil.
            bonus = 0.3 * float(self.contacts_pieds().all())
            ecart = (self.d.qpos[self.qadr] - self.base_courante)[self.i_jambes]
            arret = -K_REPOS * min(float(np.sum(ecart ** 2)), 5.0)
            total += (arret - termes["arret"]) - bonus
            termes["arret"] = arret
            termes["pas"] -= bonus
        return total, termes


# ---------------------------------------------------------------------- tests
if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = MarcheEnv()
    check_env(env, skip_render_check=True)
    print("check_env OK", env.observation_space.shape, env.action_space.shape)
