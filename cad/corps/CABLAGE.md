# Câblage du Bbot

Tracés des câbles : `cables.json`, une couleur par fonction (légende sous l'image) ; modèle 3D complet : `step/electronique_et_cables.step` (`python cablage.py` le régénère). Cotes des cartes et des fiches : `composants.py`.

![câbles](cablage.png)

## Cartes

- **Carte servos : Feetech FE-URT-2** (55,8 × 37,6 mm), debout entre les 2 servos de lacet, vissée par ses 4 trous. Prises des jambes en haut, bornier à l'arrière, broches UART vers le Pi, USB-C en bas : elle reste accessible par le dessous du bassin pour régler les servos depuis un PC. Ses prises du haut montent dans le canal laissé libre entre les 2 batteries : ne rien ranger dedans.
- **Raspberry Pi Zero 2 W** : debout en travers à l'avant, broches en haut, tout se branche sur les broches. Le haut de la carte et les fiches passent dans une ouverture de la platine.
- **IMU** : à plat dans un creux de la platine, **côté droit**, composants vers le bas.
- **Régulateur 5 V Mini560 PRO** (32,5 × 18,2 × 6 au plus, couché dans la longueur) et **condensateur** (Ø13 × 20) : dans les épaules, à côté de la batterie ; régulateur à droite, condensateur à gauche. Il reste de la place des 2 côtés pour un petit module (environ 40 × 12 × 15 mm).

## Schéma

```
batterie ─ fusible 15 A ─ FE-URT-2 (bornier) ─┬─ prise 1 ─ jambe gauche : lacet > roulis > tangage > genou > cheville
                               │                └─ prise 2 ─ jambe droite : idem, avec un Y vers le cou
                               │                              Y ─┬─ servo de tangage du cou (prise du BAS seulement)
                               │                                 └─ servo de lacet de la tête
                               └─ régulateur 5 V ─ Pi, broches 4 (5 V) et 6 (masse)
Pi broches 8 (TX), 10 (RX), 14 (masse) ─ UART de la FE-URT-2
Pi broches 17 à 25 ─ IMU (SPI, voir pi/imu_bno085.py)
```

PS0 et PS1 de l'IMU : les relier au VCC sur la carte IMU elle-même (3,3 V de la broche 17). Les broches 1 et 2 du Pi restent libres.

Le condensateur se met sur le 12 V, au bornier de la carte ; attention à sa polarité. Le lien Pi-carte se fait en série : 3 fils **soudés** sur les broches UART, car il n'y a pas la hauteur d'une fiche devant le Pi. Il faut `enable_uart=1` et `dtoverlay=miniuart-bt` dans la configuration du Pi, et que `pi/bus_lecture.py` accepte `/dev/serial0` (**pas encore fait**).

**Avant de relier la carte au Pi : interrupteur de la FE-URT-2 sur 3V3.** Le Pi n'accepte que 3,3 V ; en 5 V, ses broches peuvent griller. L'interrupteur est marqué « 3V3 – VCC – 5V ». Vérifier ensuite au multimètre la tension des broches TXD et RXD. Suivre les repères imprimés sur la carte.

**Régulateur Mini560 PRO :** batterie sur IN+ / IN−, Pi sur OUT+ / OUT− ; la flèche au dos va de l'entrée vers la sortie, et le trou EN est du côté entrée. Sa tension de sortie n'est pas marquée : l'alimenter seul et mesurer **5 V (4,9 à 5,2)** en sortie avant de brancher le Pi. Si c'est autre chose, ne pas le brancher.

## Longueurs à préparer

Entre fiches, sertissage non compris.

| Câble | Chemin | Longueur | Quantité |
|---|---|---|---|
| Carte → servo de lacet gauche | par l'avant de la carte, sous la platine | **50 mm** | 1 |
| Carte → servo de lacet droit | par l'arrière de la carte | **45 mm** | 1 |
| Lacet → roulis | redescend au centre, sort par la fente arrière du bassin | **145 mm** (dont 80 dehors) | 2 |
| Roulis → tangage | derrière la cuisse, en bas | **165 mm** | 2 |
| Tangage → genou | par l'arrière de la cuisse | **130 mm, à ± 5 mm** | 2 |
| Genou → cheville | côté intérieur | **95 mm** | 2 |
| Carte (prise 2) → Y du cou | **un seul câble**, le Y est derrière la chaise, vers le haut : 2 câbles ne passent pas. Sous la platine, fente du flanc droit, puis par-dessus le coin arrière droit du logement, sous la coque. **Jamais derrière la batterie** | ≈ 105 mm | 1 |
| Y → servo de tangage du cou | derrière la chaise | ≈ 20 mm | 1 |
| Batterie → bornier | + / − ; hors prise XT30 et fusible | 40 / 50 mm | 1 |
| Bornier → régulateur ; régulateur → Pi | canal central, puis par l'avant à droite | 120 ; 140 mm | 1 |
| Bornier → condensateur | canal central, puis par l’avant à gauche | 150 mm | 1 |
| Carte → Pi (série) ; Pi → IMU | sous la platine | 40 ; 20 mm | 1 |
| Y → servo de tête | bras droit du cou, entrée par l'arrière de la tête | ≈ 220 mm | 1 |
| Titan : prise XT30 et fusible | à gauche de la batterie, en longueur : rien ne tient derrière elle | à mesurer | 1 |

Les câbles de 150 mm fournis avec les servos ne conviennent que pour genou → cheville ; un câble trop long se coince autant qu'un trop court, surtout tangage → genou.

## Fixation

- **Cou** : un collier de 2,5 mm sur le bras droit, un autre sous l'arrière du plateau (2 trous Ø3). Laisser 60 mm libres entre la coque et le bras. **Au collier du bras, faire partir le câble vers l'arrière, à ± 30° près** : s'il descend le long du bras, il est coincé contre la chaise quand la tête penche à fond vers l'arrière (3,8 mm de passage pour un câble de 3,8 mm ; 3 mm de plus en partant vers l'arrière), et 60 mm entre le plateau et la tête : ce sont ces 2 boucles qui encaissent le mouvement.
- **Jambes** : rien à percer. Coller ou lier le câble juste après chaque fiche pour que l'effort ne tire pas dessus.
- Choisir du fil souple à gaine silicone : le PVC se fatigue et casse aux articulations.

## Contrôles et limites

- Simulation d'un câble souple de 4 mm sur tout le débattement de chaque articulation : pas de tension, frottement au plus de 0,1 mm dans les pièces aux longueurs ci-dessus.
- Chaque tronçon a été simulé seul : le frottement des câbles entre eux et avec l'autre jambe n'est pas calculé.
- Dans le corps, les tracés contournent les pièces et le passage de la batterie ; endroits serrés : câble gauche lacet → roulis au coin arrière du bassin (1 mm à comprimer), câble du cou et 12 V du régulateur ensemble dans la fente du flanc droit.
- **Ne pas dépasser −36° de tangage du cou** : au-delà, le câble touche la chaise.
- Dans le corps, le modèle montre des frottements de câble de moins de 1 mm : le fil souple s'y écrase, mais aucun n'a été essayé.
- Rien n'a été monté. **Faire un essai à la main, servos éteints, avant de sertir la longueur définitive.**
- Logement de la batterie serré à l'arrière : le fusible, la prise XT30 et le Y pour 2 batteries n'y sont pas modélisés.

À vérifier sur les vraies pièces : épaisseur du régulateur (6 mm au plus) et dépassement du bornier. Les prises de la FE-URT-2 sont placées d'après une photo (± 0,3 mm).
