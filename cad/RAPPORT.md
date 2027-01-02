# Rapport : la CAO est-elle prête à imprimer ?

**Tout peut s'imprimer sauf les 2 cales (batterie pas encore choisie) ; passe `plateau_joints` avant les coques et la tête.** Les deux premiers plateaux d'éprouvettes sont imprimés et validés (1er janvier 2027) ; résultats dans `eprouvettes/README.md`. Le jeu final du servo (0,15 mm par côté) est entre les deux valeurs essayées, pas essayé lui-même.

Nature des résultats : **calculé** (géométrie ou éléments finis), **simulé** (trajets d'outil, de pièce, de câble), **estimé** (extrapolé d'un calcul précédent par les rapports de section), **supposé**, **à mesurer**.

## Verdict par pièce

| Pièce | Verdict | Raison |
|---|---|---|
| eprouvettes/plateau_joints | **IMPRIMER** | 33 min, 11 g |
| cou | **IMPRIMER** | écart des palonniers (36,4) et étrier confirmés par l'essai |
| tete_visage (après plateau_joints), oeil_bague, oeil_pupille, oeil_reflet | **IMPRIMER** | aucune cote supposée ; à plat, sans support |
| coque_avant, coque_arriere | **ÉPROUVETTE D'ABORD** | têtes de vis et inserts confirmés ; reste l'emboîtement (plateau_joints) |
| trappe_batterie | **IMPRIMER** | patte 8 retenue au contre-essai |
| tete_socle | **ÉPROUVETTE D'ABORD** | logement du servo réglé ; reste l'emboîtement (plateau_joints) |
| bassin | **IMPRIMER** | inserts, servo, vis et fiche mesurés ou essayés |
| chaise_cou | **IMPRIMER** | servo, vis et fiche mesurés ; elle garde 0,25 mm d'avant en arrière pour que le servo entre incliné, ses 4 vis suppriment ce jeu ; pièce fusible, en prévoir 2 |
| platine | **IMPRIMER** | prises de la FE-URT-2 et régulateur placés d'après la photo ; vérifier avant que le régulateur fait 6 mm d'épaisseur au plus |
| support_cartes | **IMPRIMER** | entraxe mesuré ; les têtes de vis passent à côté des prises (photo, ± 0,3), au pire limer un bord de tête |
| tete_capot | **ÉPROUVETTE D'ABORD** | place de la fiche confirmée côté droit (9 mm pour 6) ; reste l'emboîtement (plateau_joints) |
| cale_2x850, cale_titan | **NE PAS IMPRIMER** | verrou validé ; attendre la batterie reçue |

« Ne pas imprimer » veut dire « mesure d'abord », pas « à redessiner ». Liste des mesures : `IMPRESSION.md`.

## Contrôles

Dernière exécution le 02/01/2027, sur les fichiers finaux. Seuils : `verif/commun.py`, aucun n'a été assoupli.

| Contrôle | Commande | OK | ÉCHEC | Non exécuté | Nature |
|---|---|---|---|---|---|
| Géométrie et imprimabilité | `python cad/verif/verif_geometrie.py` | 411 | 11 | 0 | calculé |
| Visserie et montage | `python cad/verif/verif_montage.py` | 211 | 12 | 0 | calculé, simulé |
| Interférences et mouvements | `python cad/verif/verif_interferences.py` | 704 | 38 | 2 | calculé |
| Tranchage des 16 pièces et 3 plateaux d'essai | `python cad/verif/trancher.py` | 19 tranchés | 0 | 0 | simulé par OrcaSlicer |
| Résistance | `python cad/verif/verif_resistance.py` | — | — | **pas relancée sur la version finale** | estimé, voir plus bas |

**Aucune pièce imprimée n'en traverse une autre.** `verif_resistance.py` contient encore les résultats d'avant ; `verif.py` le signalera comme non exécuté.

### Échecs restants

| Échec | Nombre | Ce qu'il veut dire | Décision |
|---|---|---|---|
| Platine : 0,45 mm de plastique à côté des 2 vis de la centrale, prise de 2,9 mm au lieu de 4 | 7 | la tête de vis doit mordre sur la carte, la vis ne peut pas s'éloigner | accepté : point de colle obligatoire |
| `support_cartes` : 1,5 mm de plastique autour de 2 inserts au lieu de 1,6 | 2 | les trous d'insert sont passés de 4,0 à 4,2 après ton essai | accepté |
| Trappe : serrage des pattes plus fort que le seuil (6,2 mm³ pour 0,35) | 1 | voulu : c'est la patte 8, qui tient et s'ouvre à la main sans marquer après 10 fois | validé par l'essai |
| Vis M2×6 des servos : prise de 3,7 mm (3,4 au socle de tête) au lieu de 4 | 4 | trous de 5 mm mesurés ; une M2×8 toucherait le fond | accepté : 4 vis par servo, boîtier tenu par son logement |
| Servos : jeu de 0,15 mm par côté au lieu de 0,2 | 3 | voulu : 0,10 entre à la main, 0,25 est trop lâche | validé par l'essai |
| Bassin et socle de tête : facettes minuscules en surplomb ou trop fines (4 mm² au plus) | 3 | effet du nouveau jeu, invisible à l'impression | accepté |
| Chaise : trou M2 ouvert sur 0,3 mm | 1 | bord du passage de vis, sans effet sur la tenue | accepté |
| `support_cartes` : pont de 51 mm | 2 | c'est la zone du support | support activé |
| FE-URT-2 : trous Ø3,0 du modèle, sans jeu pour une vis M3 | 1 | sur la photo, une vis M3 passe dans le trou | accepté |
| Une vis du servo de lacet gauche touche le tracé d'un câble | 1 | le câble souple s'écarte | l'écarter au montage |
| Étrier du cou : 0,65 mm de contact en le glissant sur le servo | 2 | il doit s'ouvrir de 0,25 mm en tout, environ 20 N par bras | accepté, à essayer avec e5 |
| Câbles qui frottent une pièce, une carte ou leur propre prise | 25 | moins de 1,3 mm sur des fils souples  | essai à la main |
| Câble du bras contre la chaise | 1 | au-delà de −36° de tangage | limite logicielle |
| Jambes contre le bassin, angles combinés | 8 | géométrie des jambes, inchangée | limites logicielles |

Régulateur et son propre fil : le noyau CAO annonce 1 015 mm³, le maillage 2,38 mm³. C'est une erreur du noyau, le tube est contrôlé étanche ; l'échec reste compté.

Non exécutés, à essayer : les 2 boucles de câble du cou.

### Relectures indépendantes

Deux relecteurs, sans accès à ce rapport. Corrigé grâce à eux : paroi avant du logement de batterie (1,6 → 3,4 mm, fenêtre supprimée), réglages des éprouvettes, bordure de la trappe, deuxième plateau d'éprouvettes, ordre de montage du câble du cou, des vis du cou et du capot, carte SD, longueur des vis M2, place de la prise XT30.

**Désaccord non tranché :** pour l'un d'eux, dans une chute avant ou arrière, les pignons du servo lâchent d'abord, puis le bras gauche du cou (environ 20 N·m) avant la chaise (environ 32 N·m, sans tenir compte des angles vifs). Mes calculs par éléments finis, angles compris, donnent la chaise plus faible que le cou. Un essai seul le dira : **ne pas compter sur la chaise pour protéger le servo**, limiter son couple.

## Résistance

Seuil : 1,5. **Il n'est pas tenu partout : une chute franche peut casser la tête, une coque ou la chaise.** Les valeurs « avant » sont calculées par éléments finis ; les valeurs « après » sont **estimées**, le calcul complet n'a pas été relancé sur la version finale.

| Cas | Avant | Après (estimé) | Verdict |
|---|---|---|---|
| Chaise, tête bloquée 150 N : arrière / avant | 0,35 / 0,52 | 0,33 / 0,45 | fusible voulu |
| Chaise, tête bloquée 150 N : droite / gauche | 0,48 / 0,30 | 0,56 / 0,40 | fusible voulu |
| Platine par rapport à la chaise : arrière / avant / droite / gauche | 1,60 / 1,17 / 1,35 / 2,03 | 2,6 / **1,47** / 1,54 / 1,68 | ÉCHEC de peu vers l'avant |
| Cou, tête bloquée 150 N : arrière / avant | 0,71 / 0,60 | ≈ 1,0 / 1,3 | ÉCHEC, mais environ 3 fois la chaise |
| Chaise au couple où le servo patine | 0,85 à 1,22 | ≈ 1,0 à 1,15 | **ÉCHEC** |
| Bassin, chocs 300 N | 0,61 à 2,36 | 1,5 à 1,75 | OK, au seuil |
| Bassin, couple de lacet au patinage | 1,18 | **0,87 à 0,96** | **ÉCHEC, moins bon qu'avant** |
| Bassin, couples de roulis et de tangage | 1,21 / 1,59 | ≈ 1,5 | incertain |
| Coques, 300 N | 0,46 à 5,3 | 0,5 à 1,9 | **ÉCHEC** : flanc et coin bas arrière |
| Socle de tête, 300 N | 0,23 à 0,79 | ≈ 1,0 à 1,4 (0,63 si le capot n'appuie pas) | ÉCHEC, amélioré |
| Capot / visage, 300 N | 0,43 à 1,21 / 0,59 | 1,05 à 1,7 / ≈ 1,0 | ÉCHEC, amélioré |
| Trappe : batterie poussée / choc au dos / poignée | 0,74 / 0,41 / 0,95 | 0,9 à 1,4 | ÉCHEC, amélioré |
| Cale, batteries lancées vers l'arrière | 0,55 | ≈ 1,5 | OK, au seuil |

300 N est une convention : une chute libre de 35 cm sur une arête rigide donnerait 1 700 à 2 200 N en pointe (calcul simple, sans déformation du sol). **Pour les premiers essais : tapis en mousse, robot tenu par une ficelle, couple du servo de lacet et du cou limité à environ 60 % dans le logiciel.** À 60 %, les marges de patinage passent au-dessus de 1,4 (lacet) et 1,6 (chaise).

## Avant / après

| | Avant | Après |
|---|---|---|
| Temps d'impression, 2 cales comprises | 13,7 h | 15,1 h |
| Filament | 362 g | 397 g |
| Supports qu'Orca ajouterait en automatique | 23,7 g | 13,3 g |
| Pièces qui demandent un support | support_cartes | support_cartes (1,4 g) |
| Volume plein du corps, cou, tête (cale Titan exclue) | 388 g | 433 g |

Plus lourds : socle +18 g, capot +14 g, bassin +3 g, platine +4 g. L'ensemble du robot prend **au plus +45 g** (matière pleine), et son centre de masse monte d'environ **3,7 mm** et avance de 0,6 mm (estimé, robot de 1,497 kg).

**`sim/corps_vers_sim.py` doit être relancé** avant tout nouvel entraînement : masses, inerties et enveloppes ont changé. Je ne l'ai pas fait, `sim/` n'a pas été touché.

## Limites de mouvement

- **Cou : −36° au plus vers l'arrière** (−40° prévu) : au-delà, le câble touche la chaise.
- Hanches : lacet −25° avec roulis +25° (jambe gauche, l'inverse à droite) touche le bassin ; idem lacet +50° avec roulis +25°.
- Genou plié à 140° avec lacet +8°, roulis +10° et cuisse à +10° : le pied touche le corps. C'est la géométrie des jambes, inchangée.

## Risques restants

1. Cotes lues sur photo : prises de la FE-URT-2 (± 0,3), longueur et largeur du régulateur (± 0,5). Épaisseur du régulateur supposée (6 mm au plus) ; batterie pas choisie.
2. Résistance aux chutes sous le seuil, voir plus haut.
3. Câbles souples non simulés en mouvement dans les deux boucles du cou : essai à la main obligatoire.
4. L'interrupteur 3V3/5V de la FE-URT-2 semble sur 5V sur la photo : le mettre sur 3V3 et mesurer avant de brancher le Pi.
5. Retrait et tolérances de ta bobine : ce sont les éprouvettes qui le diront.

## Refaire les contrôles

`python cad/verif.py` (tout), `python cad/verif/trancher.py` (tranchage), `python cad/eprouvettes/eprouvettes.py` (éprouvettes).
