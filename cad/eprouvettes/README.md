# Éprouvettes : régler les jeux avant d'imprimer les vraies pièces

![aperçu](apercu.png)

`stl/plateau.stl` contient tout, déjà placé (108 × 99 mm). Chaque éprouvette existe aussi séparément dans `stl/`. Les morceaux à essayer sont découpés dans les vraies pièces de `corps.py` et `tete.py` ; sont ajoutés les semelles, les guides, les numéros et les variantes de diamètre. Le gabarit 5 est dessiné aux cotes de `tete.py`.

## Impression

- **Mêmes réglages que les vraies pièces**, sinon l'essai ne vaut rien : PETG, buse 0,4, couche 0,2, sans support, parois et remplissage de la pièce concernée, même bobine, même compensation de pied d'éléphant, même refroidissement.
- Ne rien tourner : l'orientation est celle des vraies pièces. Bordure de 3 mm sur `e6_patte_trappe` et `e7_verrou_cale` (la retirer avant l'essai).
- Matière : 13,5 cm³ pleins (calculé), soit au plus 17 g de PETG.
- Durée : **50 min, 17 g** au trancheur (4 parois, 30 %) ; deuxième plateau : 33 min, 11 g.

## Essais

Changer **un seul paramètre à la fois**, puis relancer (commandes en bas). « Ligne » = la valeur est écrite dans la fonction citée, elle n'a pas de nom.

| N° | À essayer | C'est bon si | Sinon |
|---|---|---|---|
| **1** `e1_insert_M3` : 4,1 / 4,2 / 4,4 | Poser un insert M3 × 5,7 à chaud dans chaque trou, laisser refroidir. Couple : visser une M3 à fond de filet, serrer fermement à la clé Allen courte. Arrachement : poser un écrou M6 en entretoise (il appuie sur le plastique, pas sur l'insert) sur le poteau, une rondelle, une vis M3 × 12, et serrer : la vis tire l'insert vers le haut. | L'insert entre droit, sans bourrelet qui dépasse ni poteau fendu ; il ne tourne pas ; il ne remonte pas (passer l'ongle sur le dessus). Prendre le **plus grand** trou qui passe les 2 essais. | `INS_M3` (`corps/corps.py`) = le diamètre gravé retenu. Poteau gonflé ou fendu : augmenter. Insert qui tourne ou remonte : diminuer. Insert plus long que 5,7 : augmenter `INS_M3_P`. |
| **2** `e2_taraud_M3` : 2,4 / 2,5 / 2,6 | Visser une M3 × 8 à la main, la sortir, la remettre, 3 fois. | Elle entre à la clé sans blanchir ni fendre le plot, et tient encore serrée la 3ᵉ fois. | `2.5` dans `support_cartes()`, ligne `cyl_dir((x, yb + 1, z), (0, -1, 0), 2.5, 12)` (`corps/corps.py`). Trop dur ou fendu : augmenter. Foire : diminuer. Reporter le même écart sur le `2.6` de la dernière ligne de la fonction (vis arrière, trou vertical, non essayé ici). |
| **2** `e2_taraud_Pi` : 1,7 / 1,8 / 1,9 | Pareil avec une M2 × 8. | Pareil. | `TROU_M2` (`corps/corps.py`). |
| **2** `e2_taraud_M2` : 1,6 / 1,7 / 1,8 | Pareil avec une M2 × 4. | Pareil ; la paroi côté creux ne s'ouvre pas ; la tête tourne librement dans son creux. | `1.7` dans `platine()`, là où les trous de la centrale (`IMU_X`, `IMU_Y`) sont percés (`corps/corps.py`). Trop dur ou paroi ouverte : augmenter. |
| **3** `e3_tete_M3` | Laisser tomber une M3 à tête cylindrique dans le trou. | La tête descend au fond par son poids et ne dépasse pas du tube. | Tête coincée : augmenter `TETE_M3`. Tige coincée : augmenter `PAS_M3` (`corps/corps.py`). Tête qui dépasse : `H_TETE`. Pour le cou, la tête M3 est réglée à part : `TETE_M3` dans `tete/tete.py`. |
| **4** `e4_servo` | 1) Entrer le **dos** d'un STS3215 (côté prises) dans le cadre. 2) Mettre les M2 par l'autre face. 3) Mesurer la profondeur `p` des trous du boîtier avec un fil rigide ou un foret Ø1,5 tenu à la main. | 1) Le servo descend à la main, touche le fond partout, et ne bouge pas de plus de 0,5 mm. 2) Les têtes M2 entrent dans leurs logements, les 4 trous tombent en face. 3) Longueur de vis ≤ 2,3 + `p` − 0,5 mm. Le modèle 3D donne `p` = 3 mm de ce côté : M2 × 5 passerait, M2 × 6 toucherait le fond. | Servo trop serré ou lâche : `JEU` (`corps/corps.py`) à augmenter ou diminuer par pas de 0,05 (agit aussi en partie sur la chaise du cou). Tige M2 coincée : augmenter `PAS_M2`. Tête coincée : augmenter `TETE_M2`. Trous décalés : `(-32.8, -8.3)` et `10.2` dans `poche_servo()`. |
| **5** `e5_palonniers` : U à 36,4 mm | Mesurer d'abord au pied à coulisse l'écart entre les 2 faces de palonnier d'un vrai servo. Puis enfiler le U et présenter les vis M3. | Le U entre sans écarter ses branches et sans jour de plus de 0,2 mm ; les 4 vis entrent des 2 côtés. | `Y_PAL` et `Y_FOU` (`tete/tete.py`) : leur différence doit être la cote mesurée + 0,1. Le U force : augmenter `Y_PAL`. Il flotte : diminuer. Le modèle 3D et la fiche technique ne sont pas d'accord (36,4 et 37,25). Vis décalées : `4.95` dans `cou()`. |
| **6** `e6_patte_trappe` dans `e6_7_platine` | Poser la patte sur le plancher, sa langue contre le rail, pousser jusqu'au clic. Tirer. Recommencer 20 fois. | Clic net, la patte ne blanchit pas, recul de moins de 0,3 mm une fois fermée, s'ouvre en tirant à la main. | Trop dur ou cassant : diminuer la hauteur du cran, les 2 `BAT_Y + 2.6` de la ligne `b = prisme(...)` dans `trappe()` (`corps/corps.py`). Ne tient pas : l'augmenter. N'entre pas dans la fenêtre : élargir `boite(-34.25, -30, ...)` dans `platine()`. Par pas de 0,2. |
| **7** `e7_verrou_cale` dans `e6_7_platine` | Glisser la cale entre rail et paroi, dent vers la paroi, jusqu'au clic. Tirer sur le numéro. Pincer la patte arrière et ressortir. 20 fois. | Clic net ; ne ressort pas sans pincer ; ressort librement en pinçant ; la languette revient droite. | Dent qui ne ressort pas en face du cran : élargir `CRAN_CALE` (`corps/corps.py`). Trop dur ou blanchi : diminuer les 2 `35.8` de la ligne du verrou dans `cale()`. Lâche : les augmenter. Pas plus de 36,3 : le cran s'arrête à 36,5. |

Limites : le cran 6 est essayé avec une seule patte, coupée juste au-dessus du cran, donc un peu plus souple que la vraie : il règle les jeux, pas la force. La trappe en a 2. L'insert horizontal des coques (`INS_LAT`) et ceux du bassin, imprimés trou vers le plateau, ne sont pas essayés.

## Résultats du 1er janvier 2027

| Essai | Résultat | Suite |
|---|---|---|
| Insert M3 | 4,2 | `INS_M3` = 4,21 |
| M3 dans le plastique | 2,7 annoncé (le plateau allait jusqu'à 2,6) | `TROU_M3` = 2,7, à confirmer |
| M2 dans le plastique | 1,8 | `TROU_M2` = 1,8 ; le Pi passe de M2,5 à M2 |
| Tête de vis, U du cou | bons | rien |
| Servo | lâche de 1,5 mm | l'éprouvette ne tenait le boîtier que sur 1,5 mm de haut : à refaire sur 10 mm |
| Trappe | très lâche | dent plus haute de 0,4 mm et rampe avancée de 0,3 mm |
| Cale | sort en tirant | languettes 2,8 mm au lieu de 1,7, cran en contre-dépouille |

### Contre-essai : `python eprouvettes.py --retouche` -> `stl/plateau_retouche.stl` (45 min, 17 g, bordure 3 mm)

- **Cadres 1 et 2** : y entrer un servo. 1 : jeu de 0,10 mm par côté ; 2 : 0,25 mm (valeur actuelle). Garder le plus serré qui entre à la main.
- **Pattes 6 et 8** dans le socle 6-7 : 8 serre 0,3 mm de plus. Garder celle qui ne bouge plus une fois fermée et s'ouvre encore à la main.
- **Cale 7** : tirer fort sans pincer, elle doit tenir ; pousser un peu, pincer, tirer, elle doit sortir.
- **2,6 / 2,7 / 2,8** : vis M3. **1,7 / 1,8 / 1,9** : vis M2, pour le Pi.

**Résultats (1er janvier 2027)**

| Essai | Résultat | Suite |
|---|---|---|
| Servo | cadre 1 (0,10) entre, sans aucun jeu ; cadre 2 (0,25) trop lâche | `JEU` = 0,15 (bassin, socle de tête) |
| Patte | 8 : ne bouge pas, s'ouvre à la main, intacte après 10 fois ; 6 : bouge | `PATTE_X` = 0,6 |
| Cale 7 | tient quand on tire, sort quand on pince | rien |
| M3 | 2,6 fend ; 2,7 et 2,8 bons | 2,7 gardé |
| M2 | 1,7 et 1,8 bons ; 1,9 tourne dans le vide | 1,8 gardé |

## Deuxième plateau : les emboîtements

`python joints.py` écrit `stl/plateau_joints.stl` : un morceau de l'épaule des 2 coques, et un coin du socle, du capot et du visage. À imprimer **avant les coques et la tête**. Bon si les 2 coques s'emboîtent à la main sans jour, si le visage glisse dans la rainure du socle et si le capot se pose dessus sans forcer. Trop dur : poncer, ou augmenter le jeu de 0,1 mm dans le code.

## Après une correction

```
cd cad/eprouvettes
python eprouvettes.py            # nouvelles éprouvettes, contrôlées ; s'arrête si une découpe a perdu sa matière
python ../corps/corps.py         # si corps.py a changé : exporte les pièces du corps
python ../tete/tete.py           # si tete.py ou corps.py a changé : exporte le cou et la tête
```

## Si le script affiche « À VOIR »

Les éprouvettes sont découpées dans les vraies pièces : une paroi sous 0,84 mm ou une zone en l'air signalée ici existe aussi sur la vraie pièce. La corriger dans `corps.py` ou `tete.py`, pas dans l'éprouvette. `HERITE` permet d'accepter un écart en le nommant. Une ligne « ATTENTION : portées du vrai cou » veut dire que `cou()` ne respecte pas `Y_PAL` et `Y_FOU`.
