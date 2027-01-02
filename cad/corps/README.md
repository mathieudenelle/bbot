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

**Supports : seulement pour `support_cartes`**, depuis le plateau uniquement (une bande de 2 mm de haut sous la traverse, 2 cm²). Les désactiver pour toutes les autres pièces. Garder l'orientation des STL. Le trancheur signalera quand même des surplombs : ce sont des ponts courts ou les bords arrondis posés sur le plateau. Activer la détection des ponts, couches de 0,2 mm.

| Pièce | Encombrement (mm) | Matière | Réglages |
|---|---|---|---|
| bassin | 88 × 112 × 41 | PETG | 4 parois, 30 % ; retourné ; sans bordure ; plancher en ponts de 21 mm au plus, à la fin |
| platine | 82 × 106 × 29 | PETG | 4 parois, 30 % ; dessous plat |
| chaise_cou | 68 × 86 × 30 | PETG | **6 parois, 60 %** : c'est la pièce la plus chargée |
| coque_avant | 43 × 112 × 40 | PETG | 4 parois ; toit sur le plateau |
| coque_arriere | 49 × 112 × 40 | PETG | 4 parois ; toit sur le plateau |
| trappe_batterie | 21 × 74 × 37 | PETG | 4 parois ; bordure de 4 mm ; pattes souples : éviter le PLA |
| support_cartes | 60 × 66 × 38 | PETG | 4 parois ; retourné ; petit support sous la traverse |
| cale_2x850 / cale_titan | 47 × 72 × 25 / 17 | PETG ou PLA | 3 parois, 15 % ; une seule à la fois dans le robot |

Ce qui remplace les supports (à garder si une pièce est modifiée) : 2 cloisons de 1,5 mm entre les servos et les cartes portent le plancher du bassin ; la centrale inertielle est dans l'épaisseur de la platine ; épaississements à 45° ; arrondi du toit qui part à 25° ; fonds de lamage en 2 couches croisées (`lamage`).

## Visserie

- 14 inserts laiton M3 × 5,7 (trous Ø4,0) : bassin 8, platine 4 (cou), support des cartes 2
- 4 inserts **courts** M3 × 4 : platine (coques)
- **Aucune vis fraisée** : têtes cylindriques Ø5,5 × 3 mm, logées dans des tubes de Ø6,2
- 15 × M3×8 : platine 8, support des cartes 3 (celle de l'arrière se visse directement dans le plastique, avant-trou Ø2,6), chaise du cou 4
- 4 × M3×6 : coques, aux 4 coins, tête noyée dans la coque
- Sous la batterie, la platine ne fait que 3 mm : 7 têtes y dépassent de 1,6 mm et la cale passe par-dessus. Ne jamais mettre la batterie sans sa cale.
- FE-URT-2, autotaraudées (avant-trous Ø2,7) : 4 × M3×8 ; 2 × **M2×4** : IMU ; 2 × M2×8 dans le plastique : Pi Zero 2 W (trous du bas ; le haut est calé dans une fente de la platine)
- 12 × M2×6 : 4 par servo de lacet, 4 pour le servo du cou. Trous du servo : 5 mm de profondeur (mesuré), une M2×8 toucherait le fond
- IMU : le plastique ne fait que 2,9 mm sous ses 2 vis ; ajouter un point de colle sous la carte

## Montage

1. Poser les inserts.
2. Glisser chaque jambe par le dessous : le servo de lacet bute dans le bassin, 4 M2 par le dessus.
3. Sur l'établi : souder les 3 fils UART sur la FE-URT-2, visser la carte servos (4 vis) et le Pi (2 vis du bas) sur `support_cartes`, **brancher tous leurs câbles**, engager le haut du Pi dans la fente de la platine et visser le support dessous (3 vis), poser l'IMU dans son creux par le dessus.
4. Le régulateur 5 V se colle couché dans la longueur à droite du logement, sur de la mousse, après les 8 vis de la platine ; le condensateur se colle à gauche, fils vers l'avant, après les 8 vis de la platine, car chacun en cache une. Faire sortir les 2 câbles de jambe par la fente arrière du bassin.
5. Descendre la platine équipée, brancher les servos de lacet par ses ouvertures latérales, 8 vis. Brancher aussi tout de suite, dans chaque servo de lacet, le câble qui part vers le servo de roulis.
6. Visser le servo du cou **seul** dans la chaise (le cou et la tête se montent après les coques, voir `../tete/README.md`), le câble du cou, passé dans la fente du flanc droit **avant de descendre la platine**, passe par-dessus le coin arrière droit du logement (jamais derrière la batterie) ; visser la chaise sur les 4 poteaux.
7. Emboîter les 2 coques sans pincer le câble du cou, 4 vis M3×6.
8. Coller 2 à 3 mm de mousse contre la paroi avant du logement. Poser la batterie sur sa cale, dehors, glisser les deux ensemble **jusqu'au clic des 2 verrous**, tirer dessus pour vérifier, fermer la trappe. Pour sortir : pincer les 2 pattes arrière et tirer.

## Changer la batterie

1. Accrocher la lèvre de la poignée du dos avec le bout des doigts et tirer ; la trappe bascule et sort.
2. Changer la batterie (et la cale si le modèle change).
3. Présenter la languette en bas, pousser jusqu'au clic des 2 côtés.

## À mesurer avant d'imprimer

- **IMU** : cotes du GY-BNO085 non publiées. Ajuster `IMU_L`, `IMU_l`, `IMU_EP` (26 × 16 × 1,6 mm par défaut).
- **Fiches et cartes** : voir la liste dans `CABLAGE.md`.
- **Trappe** : l'imprimer avec la platine en premier et essayer le clip.

## Report dans la simulation (fait le 26/12/2026, sans entraînement)

`sim/proto_v6.xml` et `sim/proto_v6_terrain.xml`, écrits par `sim/corps_vers_sim.py` (à relancer après toute modification de la CAO). La v5 est intacte et reste le modèle par défaut ; pour essayer la v6 : variable `GETUP_XML=proto_v6.xml`.

- **À refaire : la CAO a changé depuis** (environ +45 g, surtout la tête).
- Torse 636 g, cou 31 g, tête 167 g (servo compris) ; total 1,497 kg avec 2 × 850 (v5 : 1,146 kg). Pièces comptées pleines ; cartes, câbles (20 g) et visserie (25 g) estimés, à peser.
- Tangage du cou à z = 90 mm, limité à −40 / +55° ; lacet de tête 44 mm plus haut ; IMU à x 1,5, y −21,4, z ≈ 46 mm. Centre de masse : 4,6 mm plus bas que la version précédente (posture de départ, z = 10,1 au lieu de 14,7 mm).
- **Un entraînement lancé avant le 26/12 à 9 h 40 utilise l'ancien corps** (plus haut, cou à z = 102).
- Contacts : enveloppes convexes du torse et de la tête. Les câbles ne sont pas simulés.

Anciennes politiques rejouées sur la v6 : la marche v16 tient (0,97), l'équilibre v3 aussi (0,88 à 0,95), **le relevage échouait** (7 % de réussite, essai fait avant la version sans supports) à cause du poids du haut du corps. Il devra être réentraîné.

Avant d'entraîner sur la v6 :
- La marche v17 (`terrain_marche.py`) lit maintenant `proto_v6.xml`.
- `getup_env.py`, `getup_env_v2.py` et `getup_env_v3.py` ignorent les contacts de la tête et du torse quand le torse est au-dessus de 0,16 m. La tête est maintenant plus loin du torse : ce seuil est à remonter.
- Une politique à 12 actions apprise sur la v5 envoie des angles de cou faux sur la v6, car les butées servent d'échelle.

## Contrôles, résistance, limites

Voir [RAPPORT.md](../RAPPORT.md) (résultats) et [IMPRESSION.md](../IMPRESSION.md) (ordre d'impression, réglages, montage). `python ../verif.py` relance tous les contrôles.

**La chaise du cou est la pièce fusible** : en cas de choc sur la tête, elle est dessinée pour casser avant la platine et le cou. En garder une de rechange.
