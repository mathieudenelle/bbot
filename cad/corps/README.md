# Corps du Bbot (version courte)

Corps anguleux à grands congés : 88 × 112 × 81 mm. La batterie est à plat sous le cou, juste au-dessus des servos de hanche ; les fiches de la carte servos montent dans un canal entre les 2 batteries ; **une seule petite cale change d'une batterie à l'autre**, rien d'autre n'est à réimprimer. Trappe arrière sans outil.
Source : `corps.py` (CadQuery). `python corps.py` régénère `step/` et `stl/`. Les STEP sont dans le repère de `assemblage Bbot.step`.

![aperçu](apercu.png)

**Câbles et cartes : voir [CABLAGE.md](CABLAGE.md).**

Le bassin n'a que 1,5 mm de marge de chaque côté du plateau de 115 mm : l'imprimer sans bordure.

## Batteries

Logement : 76 × 69 × 26 mm, ouvert à l'arrière. **3S uniquement, jamais 4S.** Autonomies estimées à 40 W de moyenne (hypothèse, jamais mesurée).

| Batterie | Cale | Autonomie estimée |
|---|---|---|
| 1 × Tattu R-Line 3S 850 mAh (58 × 30 × 22) | `cale_2x850`, à gauche ou à droite, vide comblé par de la mousse | ≈ 11 min |
| 2 × la même, en parallèle | `cale_2x850` | ≈ 23 min |
| Brique Li-ion Titan Power 3S 3000 mAh (70 × 55 × 19) | `cale_titan` | ≈ 42 min |

- Pour une autre batterie : ajouter une ligne dans `BATTERIES` et `CALES`, imprimer la nouvelle cale.
- 2 batteries en parallèle : même modèle, chargées toutes les deux à fond avant de les relier (écart < 0,1 V).
- Mesurer la batterie reçue avant d'imprimer sa cale ; une batterie LiPo gonfle un peu, garder 0,5 mm.
- Mettre un fusible 15 A juste après la prise.

## Impression (plateau 115 × 115, STL déjà orientés)

| Pièce | Encombrement (mm) | Matière | Réglages |
|---|---|---|---|
| bassin | 88 × 112 × 41 | PETG | 4 parois, 30 % ; retourné ; supports sous la tablette avant et dans les logements de servos si besoin |
| platine | 82 × 106 × 31 | PETG | 4 parois, 30 % |
| chaise_cou | 68 × 83 × 30 | PETG | **6 parois, 60 %** : c'est la pièce la plus chargée |
| coque_avant | 43 × 112 × 40 | PETG | 4 parois ; retournée, toit sur le plateau |
| coque_arriere | 49 × 112 × 40 | PETG | 4 parois ; retournée, toit sur le plateau |
| trappe_batterie | 19 × 74 × 37 | PETG | 4 parois ; pattes souples : pas de PLA |
| support_cartes | 60 × 67 × 42 | PETG | 4 parois ; supports sous les plots |
| cale_2x850 / cale_titan | 72 × 69 × 18 | PETG ou PLA | 2 parois, 15 % ; une seule à la fois dans le robot |
| plots avant G / D, arrière G / D | 19 × 18 × 9 | **TPU 95A** | **2 parois, 10-15 % gyroïde**, bordure de 3 mm |

## Visserie

- 15 inserts laiton M3 × 5,7 (trous Ø4,0) : bassin 8, platine 4 (cou), support des cartes 3
- 4 inserts **courts** M3 × 4 : platine (coques)
- 4 × M3×8 tête cylindrique : platine, milieu et avant extérieur
- 7 × M3×8 tête fraisée : platine 4 (arrière et avant intérieur), support des cartes 3
- 4 × M3×10 tête fraisée : chaise du cou
- 4 × M3×6 tête fraisée : coques, cachées sous les plots
- 4 × M3×8 autotaraudées (avant-trous Ø2,5) : FE-URT-2 ; 2 × M2×6 : IMU ; 4 × M2,5×6 autotaraudées : Pi Zero 2 W
- 12 × M2 : 4 par servo de lacet, 4 pour le servo du cou (mêmes vis que dans les jambes)

## Montage

1. Poser les inserts.
2. Glisser chaque jambe par le dessous : le servo de lacet bute dans le bassin, 4 M2 par le dessus.
3. Sur l'établi : souder les 3 fils UART sur la FE-URT-2, visser le Pi et la carte sur le support, **brancher tous leurs câbles**, visser le support sous la platine, poser l'IMU dans son creux par le dessus.
4. Coller le régulateur 5 V debout contre la paroi droite du logement et le condensateur sur la platine, à gauche (dans les épaules, accessibles en retirant les coques). Faire sortir les 2 câbles de jambe par la fente arrière du bassin.
5. Descendre la platine équipée, brancher les servos de lacet par ses ouvertures latérales, 8 vis.
6. Visser le servo du cou dans la chaise (monter d'abord le cou sur le servo, voir `../tete/README.md`), passer le câble du cou dans l'encoche arrière droite de la chaise, puis visser la chaise sur les 4 poteaux.
7. Emboîter les 2 coques sans pincer le câble du cou, 4 vis fraisées, puis pousser les 4 plots TPU dessus.
8. Poser la cale, glisser la batterie, fermer la trappe.

## Changer la batterie

1. Tirer le haut de la trappe avec un ongle dans la prise du dos ; elle bascule et sort.
2. Changer la batterie (et la cale si le modèle change).
3. Présenter la languette en bas, pousser jusqu'au clic des 2 côtés.

## À mesurer avant d'imprimer

- **IMU** : cotes du GY-BNO085 non publiées. Ajuster `IMU_L`, `IMU_l`, `IMU_EP` (26 × 16 × 1,6 mm par défaut).
- **Fiches et cartes** : voir la liste dans `CABLAGE.md`.
- **Trappe** : l'imprimer avec la platine en premier et essayer le clip.

## Report dans la simulation (fait le 26/12/2026, sans entraînement)

`sim/proto_v6.xml` et `sim/proto_v6_terrain.xml`, écrits par `sim/corps_vers_sim.py` (à relancer après toute modification de la CAO). La v5 est intacte et reste le modèle par défaut ; pour essayer la v6 : variable `GETUP_XML=proto_v6.xml`.

- Torse 628 g, cou 30 g, tête 167 g (servo compris) ; total 1,488 kg avec 2 × 850 (v5 : 1,146 kg). Pièces comptées pleines ; cartes, câbles (20 g) et visserie (25 g) estimés, à peser.
- Tangage du cou à z = 90 mm, limité à −40 / +55° ; lacet de tête 44 mm plus haut ; IMU à x 1,5, y −21,4, z ≈ 45 mm. Centre de masse : 4,8 mm plus bas que la version précédente (posture de départ, z = 9,9 au lieu de 14,7 mm).
- **Un entraînement lancé avant le 26/12 à 9 h 40 utilise l'ancien corps** (plus haut, cou à z = 102).
- Contacts : enveloppes convexes du torse et de la tête. Les câbles ne sont pas simulés.

Anciennes politiques rejouées sur la v6 : la marche v16 tient (0,97), l'équilibre v3 aussi (0,91, contre 0,86 avec le corps précédent), **le relevage échoue toujours** (7 % de réussite) à cause du poids du haut du corps. Il devra être réentraîné.

Avant d'entraîner sur la v6 :
- La marche v17 (`terrain_marche.py`) lit maintenant `proto_v6.xml`.
- `getup_env.py`, `getup_env_v2.py` et `getup_env_v3.py` ignorent les contacts de la tête et du torse quand le torse est au-dessus de 0,16 m. La tête est maintenant plus loin du torse : ce seuil est à remonter.
- Une politique à 12 actions apprise sur la v5 envoie des angles de cou faux sur la v6, car les butées servent d'échelle.

## Contrôles faits (calcul ; rien n'a été imprimé ni tranché)

- Chaque pièce est un solide unique, STL étanches, toutes tiennent sur le plateau. Aucune interférence entre pièces ni avec les composants ; servos, batteries, trappe et coque arrière entrent et sortent.
- Jambes : 0 contact en marche et en saut. Relevage, images sur 2010 où une jambe touche le corps : chute 17, dos 9, ventre 133 (8, 8 et 94 avant l'élargissement).
- Cou : libre de −40 à +55°, lacet ±90°.
- Chutes, 300 N en un point, marges : arête du toit avant 1,4, chanfrein avant du bassin 1,7, bord du cou 1,5 sur le côté et ≥ 2,3 ailleurs, cadre de la trappe 1,6, toit arrière ≥ 2,6, flancs ≥ 3,1, dos 3,4. Trappe non recalculée (3 mm plus large ; avant : ≥ 1,85, et 3 pour la batterie poussée à 80 N).
- Clip de la trappe : environ 16 N par patte à la main.
- **Point faible : la chaise du cou.** Au couple où le servo patine (2,94 N·m) : marge 1,45. Si la tête prend 150 N servo bloqué (choc très bref), marge 0,4 vers l'arrière : c'est elle qui casserait, pas la platine. En prévoir une de rechange, et éviter les chutes sur le visage pendant les essais.
- Masses en plein : corps ≈ 235 g (avec une cale), cou et tête 144 g.
