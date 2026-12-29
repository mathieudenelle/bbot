# Cou et tête du Bbot

Tête en hexagone aplati, 101 mm de large (corps : 112), visière inclinée de 6°, œil rond centré. Le servo de lacet est caché dans la tête. Tangage −40/+55°, lacet ±90°.
Source : `tete.py` (utilise les cotes de `../corps/corps.py`). `python tete.py` régénère `step/` et `stl/`.

## Impression (plateau 115 × 115, STL déjà orientés)

**Désactiver les supports : aucune pièce n'en demande.** Les 3 premières couches du capot et du socle dépassent un peu à chaque couche (arête arrondie sur le plateau) : les imprimer lentement.

| Pièce | Encombrement (mm) | Matière | Réglages |
|---|---|---|---|
| cou | 56 × 56 × 24 | PETG | 5 parois, 40 % ; couché, face avant sur le plateau |
| tete_socle | 84 × 101 × 28 | PETG | 4 parois |
| tete_capot | 86 × 101 × 25 | PETG | 4 parois ; retourné, toit sur le plateau |
| tete_visage | 46 × 96 × 3 | PETG noir | à plat |
| oeil_bague | 29 × 29 × 5 | blanc cassé | — |
| oeil_pupille | 19 × 19 × 7 | noir brillant | — |
| oeil_reflet | 4 × 4 × 3 | blanc | collé dans la pupille |

## Visserie

4 inserts M3 × 5,7 (capot), 4 × M3 (socle → capot, par le dessous), 4 × M2 (servo de lacet → socle), 4 × M3 par palonnier (tangage 2 faces, lacet). Mesurer la longueur des vis au montage.

## Montage

1. Fixer le servo de lacet dans le socle ; mettre les 2 vis M2 avant **avant** le cou.
2. Coller la pupille dans le trou du visage, puis la bague par-dessus (elle se centre sur la pupille) ; glisser le visage dans la rainure du socle, puis poser le capot.
3. Visser le cou sur le palonnier de lacet, tête à 0° pour atteindre les vis arrière.
4. Passer le câble de la tête : collier sur le bras droit, collier sous l'arrière du plateau, puis derrière le servo jusqu'à sa prise du dessus (voir `../corps/CABLAGE.md`).
5. Visser l'étrier sur les 2 palonniers du servo de tangage.

À mesurer sur un vrai servo : l'écart entre les 2 faces de palonnier (36,4 mm sur le modèle 3D, 37,25 mm sur la fiche technique).
Rien n'a été imprimé ni tranché.
