# Cou et tête du Bbot

Tête en hexagone aplati, 101 mm de large (corps : 112), visière inclinée de 6°, œil rond centré. Le servo de lacet est caché dans la tête. Tangage −36/+55° (−40° sans le câble), lacet ±90°.
Source : `tete.py` (utilise les cotes de `../corps/corps.py`). `python tete.py` régénère `step/` et `stl/`.

## Impression (plateau 115 × 115, STL déjà orientés)

**Désactiver les supports : aucune pièce n'en demande.** Les 3 premières couches du capot et du socle dépassent un peu à chaque couche (arête arrondie sur le plateau) : les imprimer lentement.

| Pièce | Encombrement (mm) | Matière | Réglages |
|---|---|---|---|
| cou | 56 × 55 × 24 | PETG | 5 parois, 40 % ; couché, face avant sur le plateau |
| tete_socle | 84 × 101 × 28 | PETG | 4 parois |
| tete_capot | 86 × 101 × 25 | PETG | 4 parois ; retourné, toit sur le plateau |
| tete_visage | 46 × 96 × 3 | PETG noir | à plat |
| oeil_bague | 29 × 29 × 5 | blanc cassé | — |
| oeil_pupille | 19 × 19 × 7 | noir brillant | — |
| oeil_reflet | 4 × 4 × 3 | blanc | collé dans la pupille |

## Visserie

4 inserts M3 × 5,7 (capot), 4 × M3×10 (socle → capot, par le dessous), 4 × M2×6 (servo de lacet → socle), 12 × M3×6 (cou sur les palonniers : 8 au tangage, 4 au lacet).

## Montage

1. Fixer le servo de lacet dans le socle ; mettre les 2 vis M2 avant **avant** le cou.
2. Coller la pupille dans le trou du visage, puis la bague par-dessus (elle se centre sur la pupille) ; glisser le visage dans la rainure du socle. **Ne pas poser le capot.**
3. Visser le cou sur le palonnier de lacet, tête à 0°, **avant** de le poser sur le servo de tangage.
4. Passer le câble de la tête par le trou du socle et **le brancher avant de poser le capot**, puis visser le capot : collier sur le bras droit, collier sous l'arrière du plateau, puis derrière le servo jusqu'à sa prise du dessus (voir `../corps/CABLAGE.md`).
5. Enlever la vis centrale du palonnier gauche du servo de tangage. Écarter les bras de 0,25 mm en tout, glisser l'étrier par le dessus, poser les 8 vis M3×6, puis remettre la vis centrale par le trou Ø6 du bras.

Cou : étrier en octogone vu de face : chanfrein en haut, face plate de 17 mm, chanfrein en bas jusqu'au bout du bras ; bras de 7,5 mm. À l'intérieur du U, chanfreins de 8 mm. Résistance : voir `../RAPPORT.md`. Jeu mini de −40 à +55° : 0,6 mm avec la chaise, 0,56 mm avec la coque avant (tête à fond en avant), 0,4 mm avec le socle.

À mesurer sur un vrai servo : l'écart entre les 2 faces de palonnier (36,4 mm sur le modèle 3D, 37,25 mm sur la fiche technique).
Tranché, jamais imprimé : voir `../IMPRESSION.md`.
