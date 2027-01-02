"""Cotes réelles dont dépendent les pièces : une seule table, avec leur statut.
Tant qu'une cote est "supposé", les pièces citées sont marquées NE PAS IMPRIMER par verif.py."""
SUPPOSE, MESURE = "supposé", "mesuré"
COTES = [   # (nom, valeur actuelle, statut, où elle est utilisée, pièces concernées)
    ("IMU, circuit", "26 x 16 x 3 en tout, mesuré", MESURE, "corps.IMU_L, IMU_l, IMU_EP", ("platine",)),
    ("STS3215, écart des 2 palonniers", "36,4 (essai e5)", MESURE, "tete.Y_PAL, tete.Y_FOU", ("cou",)),
    ("STS3215, boîtier et perçages", "jeu 0,15 par côté : 0,10 entre juste, 0,25 trop lâche (contre-essai)", MESURE, "corps.SX0, SX1, SL, SZ_HAUT, JEU", ("bassin", "chaise_cou", "tete_socle")),
    ("FE-URT-2, circuit et trous", "55,8 x 37,6 ; 48,5 x 28,7 ; 13 au plus haut, mesuré", MESURE, "corps.URT", ("support_cartes",)),
    ("FE-URT-2, prises et bornier", "photo de dessus, carte à plat, échelle des trous mesurés (± 0,3)", MESURE, "composants.adaptateur, fiches_adaptateur", ("platine", "support_cartes", "cale_2x850", "cale_titan")),
    ("Fiche 5264 et coude", "10 x 5, à ras ; 6 mm au-dessus de la prise", MESURE, "composants.fiche", ("bassin", "platine", "chaise_cou", "tete_capot")),
    ("Régulateur 5 V Mini560 PRO", "32,5 x 18,2 (photo avec règle, ± 0,5) ; épaisseur 6 au plus, à vérifier : elle ne change aucune pièce", MESURE, "composants.REG, REG_DIM", ("platine",)),
    ("Condensateur", "13 x 20", MESURE, "composants.COND", ("platine",)),
    ("Batteries 850", "58 x 30 x 22", SUPPOSE, "corps.BATTERIES", ("cale_2x850",)),
    ("Batterie Titan", "70 x 55 x 19", SUPPOSE, "corps.BATTERIES", ("cale_titan",)),
    ("Clips : dent des pattes et verrous", "patte 8 et cale 7 validées (contre-essai)", MESURE, "corps.PATTE_X, PATTE_H, EP_VERROU, CONTRE", ("trappe_batterie", "platine", "cale_2x850", "cale_titan")),
    ("Inserts M3", "trou 4,2 (essai e1) ; longueurs 5,7 et 4", MESURE, "corps.INS_M3, INS_M3_P, INS_LAT", ("bassin", "platine", "support_cartes", "tete_capot")),
    ("Tête de vis M3", "5,5 x 3 (essai e3)", MESURE, "corps.TETE_M3, H_TETE", ("platine", "chaise_cou", "coque_avant", "coque_arriere")),
]


def bloquees():
    r = {}
    for n, _, st, _, p in COTES:
        if st != MESURE:
            for q in p:
                r.setdefault(q, []).append(n)
    return r
