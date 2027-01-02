# Imprimer et monter le corps, le cou et la tête

Durées et masses : OrcaSlicer 2.5.2, Voron 0.1, buse 0,4, couches de 0,2 mm, profil « Generic PETG ». Aucun profil PETG personnel n'a été trouvé : **régler d'abord température, débit et retrait sur ta bobine.** Rien n'a encore été imprimé.

## Ordre

1. **Éprouvettes** : `plateau.stl` et `plateau_retouche.stl`, faits et validés le 1er janvier 2027 (`eprouvettes/README.md`).
2. **Bassin, chaise du cou, trappe, cou** : 5 h 55, 155 g. La platine et le support des cartes peuvent suivre tout de suite. Essayer chaque servo dans le bassin et la chaise. Une 2e chaise de rechange : 1 h 12 et 29 g de plus.
3. **Emboîtements** : `eprouvettes/stl/plateau_joints.stl`, 33 min, 11 g. Les 2 coques, le visage et le capot doivent s'emboîter à la main ; sinon poncer ou augmenter le jeu de 0,1 mm.
4. **Mesures** qui restent (tableau plus bas), puis `verif/cotes.py`. Régénérer les pièces si une cote change.
5. **Platine, support des cartes, cale** : 2 h 36, 55 g. Essayer le clip de la trappe et la pose de la centrale.
6. **Socle, coques** : 3 h 54, 113 g.
7. **Capot, visage, œil** : 2 h 15, 66 g.

Total : 14 h 40, 389 g avec une seule cale, éprouvettes non comprises.

## Éprouvettes : quoi regarder

Chaque repère gravé est le diamètre du modèle. Prendre celui qui va le mieux et changer la cote indiquée si ce n'est pas celui du milieu.

| Pièce | Essai | Bon si | Cote à changer |
|---|---|---|---|
| e1 | insert M3 posé au fer | affleure, tient à la vis, plastique non fendu | `corps.INS_M3` |
| e2 M3 / M2 | visser et dévisser 3 fois | serre sans tourner dans le vide ni fendre | diamètre de l'avant-trou |
| e3 | tête de vis M3 dans son tube | entre librement, ne dépasse pas | `corps.TETE_M3` |
| e4 | servo posé dans sa tranche de logement, 4 vis M2 | entre à la main, sans jeu visible, trous en face | `corps.JEU`, `SX0`, `SX1` |
| e5 | servo du cou entre les 2 plaques | glisse en écartant à peine, 8 vis en face | `tete.Y_PAL`, `tete.Y_FOU` |
| e6 | patte de trappe dans son cran | clic net, sort à la main, sans jeu | `corps.CRAN_*` |
| e7 | verrou de cale dans son cran | clic net, ne se casse pas en 10 essais | `corps.CRAN_CALE` |

## À mesurer

| Composant | Valeur du modèle (mm) | Pièces bloquées |
|---|---|---|
| FE-URT-2 : enfoncer une vis M3 à fond dans les 2 trous côté bornier : la tête passe-t-elle à côté des prises ? | oui, de justesse (photo, ± 0,3) | aucune ; sinon limer un bord de la tête |
| Régulateur Mini560 PRO : épaisseur totale | 6 au plus (32,5 × 18,2 lus sur la photo) | aucune ; au-delà de 6, me le dire avant d'imprimer la platine |
| Batterie reçue | 850 : 58 × 30 × 22 ; Titan : 70 × 55 × 19 | cale correspondante |

## Réglages par pièce

STL déjà orientés : ne pas les tourner. **Supports désactivés partout, sauf `support_cartes`** (depuis le plateau uniquement, 1,4 g). Orca affiche des avertissements de surplomb : ce sont des ponts et des bords arrondis posés sur le plateau. 

Réglages communs (conseils, sauf la compensation et Arachne, déjà dans le tranchage) :

- **Pied d'éléphant : compensation 0,15 mm**, à ajuster sur ta première couche. Sans elle, les trous d'insert du bassin se referment.
- **Parois « Arachne »** : les pattes de la trappe font 1,2 mm, vérifier dans l'aperçu qu'elles sont pleines.
- **Jupe désactivée** pour le bassin, les coques et la platine ; vérifier que la ligne de purge ne touche pas la pièce.
- Bobine de PETG sèche ; plaque texturée, ou film de colle sur PEI lisse (le PETG peut l'arracher).
- 3 premières couches lentes, surtout pour le capot et le socle. Ventilation 30 à 50 %, 100 % sur les ponts.

| Pièce | Parois | Remplissage | Durée | Masse | Remarque |
|---|---|---|---|---|---|
| plateau (éprouvettes) | 4 | 30 % | 50 min | 16,8 g | **mêmes parois que les vraies pièces**, sinon l'essai des inserts ne vaut rien |
| plateau_joints | 4 | 30 % | 33 min | 10,9 g | |
| bassin | 4 | 30 % | 3 h 17 | 93,0 g | 112 mm sur un plateau de 115 : **sans bordure** |
| platine | 4 | 30 % | 1 h 34 | 37,5 g | |
| trappe_batterie | 4 | 30 % | 28 min | 9,3 g | **bordure 5 mm obligatoire** : base de 3 mm pour 37 mm de haut, elle bascule sinon |
| support_cartes | 4 | 30 % | 38 min | 10,5 g | **support activé**, seuil 40° ; bordure 3 mm |
| chaise_cou | **6** | **60 %** | 1 h 12 | 29,3 g | pièce fusible : en imprimer 2 |
| coque_avant | 4 | 30 % | 45 min | 25,8 g | |
| coque_arriere | 4 | 30 % | 54 min | 23,4 g | |
| cale_2x850 / cale_titan | 3 | 15 % | 24 / 25 min | 6,3 / 8,4 g | une seule, selon la batterie |
| cou | **5** | **40 %** | 57 min | 23,6 g | face avant sur le plateau |
| tete_socle | 4 | 30 % | 2 h 14 | 63,9 g | |
| tete_capot | 4 | 30 % | 1 h 49 | 52,3 g | toit sur le plateau |
| tete_visage | 4 | 30 % | 17 min | 10,6 g | PETG noir |
| oeil_bague / pupille / reflet | 4 | 30 % | 5 / 5 / 1 min | 3,4 g | blanc / noir / blanc ; imprimer le reflet avec la bague, en 3 exemplaires : il est minuscule |

## Visserie : têtes cylindriques uniquement

| Vis | Nombre | Où |
|---|---|---|
| insert M3 × 5,7 | 18 | bassin 8, platine 4, support 2, capot 4 |
| insert M3 × 4 | 4 | platine (coques) |
| M3 × 8 | 19 | platine 8, support 3, chaise 4, FE-URT-2 4 |
| M3 × 6 | 16 | coques 4, cou 12 |
| M3 × 10 | 4 | capot |
| M2 × 8 | 2 | Pi (dans le plastique) |
| M2 × 4 | 2 | centrale (dans le plastique) |
| M2 × 6 | 16 | servos : **les vis fournies avec les servos** (6 mm sous la tête, mesuré). Trous de 5 mm : une M2 × 8 toucherait le fond sans serrer |

À prévoir aussi : fusible 15 A, prises XT30, colliers de 2,5 mm, mousse de 2 à 3 mm, colle.

## Montage

1. Poser les 22 inserts. Servos à 0° avant de les monter. **Préparer la carte SD et tester le Wi-Fi et SSH du Pi maintenant** : la carte ne sort plus sans démonter 24 vis.
2. **Jambes** : par le dessous du bassin, 4 M2 par le dessus de chacune. Brancher tout de suite dans chaque servo de lacet le câble qui part vers le roulis.
3. **Cartes, sur l'établi** : mettre l'interrupteur de la FE-URT-2 sur **3V3** et le vérifier au multimètre ; souder les 3 fils UART et l'alimentation sur la FE-URT-2 ; visser la carte (si la vis arrière du haut touche la prise servo 2, limer un bord de sa tête ; idem en bas à l'arrière. Garder au moins 3 vis), puis le Pi. Bornier à 4 plots (V2, G, V1, G) : batterie, régulateur et condensateur sur **V1 et le G voisin**, comme repérés « TTL-Bus » sur la carte. Ne pas coincer ces fils entre le bornier et la cloison du bassin : il n'y a que 2,3 mm, les faire passer au-dessus ou au-dessous. Brancher tous leurs câbles.
4. Engager le haut du Pi dans la fente de la platine, visser le support dessous (3 vis). Dessouder les 10 broches de la centrale et souder les fils directement : avec ses broches, elle ne rentre pas. La poser par le dessus, 2 vis M2, **un point de colle** dessous : le plastique n'offre que 2,9 mm de prise. Vérifier que sa vis arrière ne pique pas un câble.
5. Souder les 4 fils du régulateur : 12 V sur **IN+ / IN−**, 5 V sur **OUT+ / OUT−** (repères au dos) ; passer ces fils dans la platine **avant** de les relier au bornier et au Pi. **Passer la fiche du câble du cou dans la fente droite de la platine avant de la descendre.** Descendre la platine dans le bassin, brancher les servos de lacet, 8 vis. **Ensuite seulement** : coller le régulateur à droite, couché dans la longueur, l'entrée 12 V vers l'avant, composants vers la batterie, à 6 mm de la paroi sur de la mousse double face ; coller le condensateur à gauche, fils vers l'avant, sur 3 mm de mousse : ils cachent chacun une des 8 vis. Coller le câble de la jambe droite au fond du canal central, puis **glisser la cale vide** pour vérifier qu'elle n'accroche aucun câble.
6. **Cou** : visser le servo dans la chaise en l'inclinant de 4 à 8°, brancher sa prise du bas, visser la chaise. Un seul câble monte jusqu'ici ; le Y vers le servo du cou et la tête se place juste au-dessus, derrière la chaise.
7. **Coques** : arrière puis avant, sans pincer le câble, 4 vis.
8. **Tête, sur l'établi** : servo dans le socle (4 M2). Brancher son câble sur la **prise de droite** : la gauche n'a que 4 mm de place sous le capot, il en faut 6. Coller pupille, bague et reflet ; glisser le visage. Pas encore le capot.
9. Glisser d'abord les **2 vis arrière du capot** (M3 × 10) dans le socle : le cou les bloque ensuite. Visser le cou sur le palonnier de lacet, **avant** le servo de tangage : ces vis sont inaccessibles ensuite.
10. Brancher la fiche de la tête, **puis** poser le capot (4 vis).
11. Enlever la vis centrale du palonnier gauche du servo du cou. Écarter légèrement l'étrier, le glisser par le dessus. Poser les 8 vis M3 × 6 : tête penchée de 20 à 55° en avant pour 6 d'entre elles, de 20 à 36° en arrière pour les 2 dernières (bouger le servo par le logiciel, ne pas le forcer). Puis remettre la vis centrale par le trou Ø6 du bras.
12. **Avant la première mise sous tension**, servos éteints : bouger chaque articulation à la main sur toute sa course et regarder les câbles. Mesurer la tension des broches UART (3,3 V au plus) et la polarité du condensateur.
13. Coller la mousse contre la paroi avant du logement. Batterie sur sa cale, fils tirés vers l'arrière, glisser jusqu'aux 2 clics, tirer pour vérifier, fermer la trappe.

## Remplacer la chaise du cou

Batterie sortie. Enlever les 8 vis du cou (mêmes inclinaisons qu'à l'étape 11), les 4 vis des coques, les 4 vis de la chaise, puis les 4 M2 du servo. Pour ouvrir le capot sur le robot monté, tourner la tête d'au moins 75° de chaque côté : une vis arrière se libère à la fois.

Après chaque séance : contrôler le serrage des 12 vis du cou, elles ne tiennent que sur 2 mm.

**Limites à régler dans le logiciel :** cou à −36° au plus vers l'arrière ; hanches, voir `RAPPORT.md`.
