"""
getup_env_v5.py — RELEVAGE v5 : la v4 sur le corps de la CAO (proto_v6, 1,49 kg au lieu de 1,15, cou limité à -40/+55°).

La politique v4 ne se relève plus que dans 0 à 12 % des cas sur ce corps (27/12). Essais séparés : c'est surtout le poids
(et sa hauteur) et la plage du cou qui la bloquent, pas la forme. On passe donc de l'ancien au nouveau corps PROGRESSIVEMENT :
  corps = 0 : masses et inerties de proto_v5, cou ±70° ; corps = 1 : proto_v6 exact (= RelevageEnvV4 sur proto_v6).
Le niveau est propre à chaque environnement et à chaque départ : +0,03 s'il finit l'épisode haut et droit, -0,015 sinon
(« relevé » demande 0,5 s d'immobilité : presque jamais vrai avec le bruit d'exploration).
Tests et examen : toujours sur le vrai proto_v6 (corps = 1), avec getup_env_v4.mesurer.
"""
import os

os.environ["GETUP_XML"] = "proto_v6.xml"                       # avant tout import de getup_env

import mujoco
import numpy as np

import getup_env as G
import getup_env_v4 as V

assert os.path.basename(G.XML) == "proto_v6.xml", "importer getup_env_v5 en premier"
MONTE, BAISSE = 0.03, 0.015
DEPARTS_NIVEAU = ("dos", "ventre", "aleatoire", "chute")


class RelevageEnvV5(V.RelevageEnvV4):
    def __init__(self, render_mode=None, dr=True, cfg=None, niveau=0.0):
        self.niveaux = {k: float(niveau) for k in DEPARTS_NIVEAU}
        self.corps, self.compte, self.haut_moy = 1.0, False, 0.0
        super().__init__(render_mode=render_mode, dr=dr, cfg=cfg)
        m = self.m
        r = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(G.XML), "proto_v5.xml"))
        ib = [r.body(m.body(i).name).id for i in range(m.nbody)]
        self.v6 = dict(masse=self.nominal["masse"].copy(), inertie=self.nominal["inertie"].copy(), ipos=self.ipos_nominal.copy())
        self.v5 = dict(masse=r.body_mass[ib].copy(), inertie=r.body_inertia[ib].copy(), ipos=r.body_ipos[ib].copy())
        self.i_cou = self.noms.index("cou_tangage")
        self.cou_v6 = np.array([self.lo[self.i_cou], self.hi[self.i_cou]])
        self.cou_v5 = np.array(r.actuator("cou_tangage").ctrlrange)

    def appliquer_corps(self, x):
        self.corps, m, c = x, self.m, self.i_cou
        self.nominal["masse"] = V.melange(self.v5["masse"], self.v6["masse"], x)
        self.nominal["inertie"] = V.melange(self.v5["inertie"], self.v6["inertie"], x)
        self.ipos_nominal = V.melange(self.v5["ipos"], self.v6["ipos"], x)
        a, b = V.melange(self.cou_v5, self.cou_v6, x)
        self.lo[c], self.hi[c] = a, b
        m.actuator_ctrlrange[c] = m.jnt_range[m.actuator_trnid[c, 0]] = a, b

    def reset(self, seed=None, options=None):
        if self.compte and self.depart in self.niveaux:         # épisode terminé : son départ devient plus dur ou plus facile
            n = self.niveaux[self.depart]
            ok = self.haut_moy > 1.85                           # haut et droit pendant la dernière seconde (max 2,3)
            self.niveaux[self.depart] = float(np.clip(n + (MONTE if ok else -BAISSE), 0.0, 1.0))
        self.compte, self.haut_moy = False, 0.0
        options = dict(options or {})
        if options.get("depart") is None:                       # tiré ici : le corps en dépend
            rng = np.random.default_rng(seed) if seed is not None else self.np_random
            noms, p = zip(*V.E3.DEPARTS.items())
            options["depart"] = str(noms[rng.choice(len(noms), p=np.array(p) / sum(p))])
        n = self.niveaux.get(options["depart"], float(np.mean(list(self.niveaux.values()))))
        x = options.get("corps")
        self.appliquer_corps(float(np.clip(n + self.np_random.uniform(-0.15, 0.05), 0.0, 1.0)) if x is None else float(x))
        return super().reset(seed=seed, options=options)

    def step(self, action):
        s = super().step(action)
        self.haut_moy += 0.04 * (s[4]["termes"]["progres"] - self.haut_moy)
        self.compte = s[2] or s[3]                              # seulement les épisodes complets
        return s

    def etat_corps(self):
        return dict(self.niveaux)

    def regler_corps(self, tous):
        """tous : liste des niveaux de chaque environnement (reprise)."""
        self.niveaux.update(tous)
