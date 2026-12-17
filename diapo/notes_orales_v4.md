# Notes orales (10 min)

Générées depuis les notes de `presentation.tex`. Anciennes versions : `notes_orales_v1.md`, `notes_orales_v2.md`.
Durée totale : 9 min 45, transitions comprises.

## Titre

10 s. Vraie image de test. Plan : la méthode, puis nos créatures.

**Transition :** « Commençons par l'idée du papier. »

## 1. Une méthode générale, un modèle par tâche

45 s.
- Figure 1 d'Isola et al., 2017
- Avant : souvent un algorithme et une perte par tâche
- Idée : la perte est apprise par un réseau
- Même architecture, même perte ; on ré-entraîne pour chaque tâche
- 400 images pour les façades
- Notre travail : données, comparaisons, analyse de G et D ; code des auteurs

**Transition :** « Avant de répondre, voyons comment marche la méthode. »

## 2. Deux réseaux qui s'affrontent

55 s.
- D voit une paire à la fois : (x,y) ou (x,G(x))
- D conditionnel : crédible pour ce contour
- U-Net : les skips transmettent les détails
- PatchGAN : zones de 70×70, pas l'image entière

**Transition :** « Les deux réseaux s'entraînent l'un contre l'autre. Mais qu'est-ce qu'on leur demande exactement ? »

## 3. L1 donne la structure, le GAN les détails

55 s.
- L1 seule : plusieurs sorties possibles, valeur médiane, donc flou
- cGAN : sanctionne ce qui n'est pas crédible
- Pas de séparation explicite : le modèle y pousse
- Hasard : seulement le dropout (annexe diversité)

**Transition :** « Voilà pour la méthode. Maintenant, on l'applique à nos données. »

## 4. Du contour à la créature

45 s.
- Tuxemon : jeu libre inspiré de Pokémon
- Contours extraits par HED, alignés avec la cible : plus facile qu'un vrai dessin
- Environ 37 000 itérations par modèle
- LPIPS : distance perçue ; ΔE : erreur de couleur ; saturation : vif ou terne
- Split au hasard, par sprite. 30 des 41 ont une forme de la même famille dans le train

**Transition :** « On a peu d'images. Faut-il partir d'un modèle déjà entraîné, ou de zéro ? »

## 5. Repartir de zéro marche mieux

55 s.
- Tel quel : le modèle de chaussures peint des chaussures (LPIPS 0,41)
- Affiné : G pré-entraîné, D neuf
- De zéro : mieux aux quatre tailles testées
- Hypothèse, non testée : chaussures trop loin de nos créatures
- Images : modèles à 371 images. Courbe : moyenne et IC à 95 % entre 41 images, un entraînement par point
- Courbe de couleur en annexe

**Transition :** « On garde donc les modèles entraînés de zéro. Reste à comparer les pertes. »

## 6. cGAN : des couleurs vives, mais pas les bonnes

50 s.
- cGAN seul : saturation 0,48, proche de la cible (0,47), mais LPIPS le moins bon
- L1 + cGAN : proche de L1 seule, et aussi terne (0,39 et 0,40)
- Écart L1 / L1 + cGAN petit, un seul entraînement par perte : ne pas classer
- Exemples : médian et difficile. Moyennes sur 41 images. Orange : loin de la saturation cible

**Transition :** « Voilà les résultats finaux. Regardons comment les pertes évoluent pendant l'entraînement. »

## 7. Des dynamiques adverses différentes selon la perte

35 s.
- cGAN seul : perte adverse de G de 1,3 à 3,1, perte de D de 0,63 à 0,15. D sépare de mieux en mieux le vrai du faux, sur le train
- Pourtant G progresse sur le test (ΔE de 38,5 à 25,6 entre les epochs 10 et 100) : la perte adverse se mesure contre un D qui change, ce n'est pas une note de qualité
- L1 + cGAN : perte adverse de G entre 1,6 et 2,2, erreur L1 en baisse
- Papier : avec L1, G doit aussi rester proche de la cible ; ce signal ne passe pas par D
- Limites : un seul entraînement, et le pas d'apprentissage baisse après l'epoch 50. On ne conclut pas que L1 stabilise

**Transition :** « Ces courbes décrivent l'entraînement, pas ce que le réseau fait. Pour le voir, on a ouvert G. »

## 8. Les traits passent par les skips, la couleur par le fond

55 s.
- On remplace un niveau du U-Net par son activation moyenne
- Sans le skip à 32 px : les traits se brouillent, les couleurs restent
- Sans le fond (16 px et moins) : les traits restent, les couleurs partent
- Mesures sur 41 images en annexe. Occlusion : G colorie localement (annexe)

**Transition :** « Voilà pour G. Mais D devrait corriger les mauvaises couleurs : est-ce qu'il les voit ? »

## 9. D punit le terne, pas la mauvaise couleur

45 s.
- Score moyen de D sur 41 images ; positif : jugé vrai. Images : un exemple
- Teinte changée : score presque égal (moyenne de 5 rotations)
- Couleurs ternies : score négatif
- Donc D pousse vers le vif, pas vers la bonne couleur
- Un seul modèle testé

**Transition :** « On a vu nos résultats et l'intérieur du modèle. Est-ce que ça confirme le papier ? »

## 10. Comme le papier, ou pas ?

45 s.
- Données : 400 façades ; nous 371 sprites, forme réussie
- Pertes : papier, FCN 0,66 (L1 + cGAN) contre 0,42 (L1) ; nous, LPIPS 0,107 contre 0,104
- Couleurs : papier, le cGAN rapproche des vraies couleurs ; nous, 0,48 (cGAN), 0,39 (L1 + cGAN), cible 0,47
- Diversité : ΔE≤  2,7 entre tirages
- Prudence : mesures différentes ; les nôtres comparent à une seule cible, ce qui avantage L1

**Transition :** « Deux points restent ouverts : l'écart entre les pertes, et la couleur. D'où nos pistes. »

## 11. Pistes d'amélioration

40 s.
- Rien de tout cela n'est un résultat : ce sont des pistes
- Graines : un seul entraînement par modèle aujourd'hui
- Zones : 1, 16, 70, 286 px. Papier (Cityscapes) : 16 et 70 devant 1 et 286. Nous : 70 seulement
- Couleur : le contour ne la donne pas ; ajouter quelques indices en entrée

**Transition :** « Ces tests restent à faire. Voici ce qu'on peut déjà retenir. »

## 12. À retenir

50 s.
- Réponse : oui pour la forme, avec 371 images, si on ré-entraîne
- Poire : le contour ne dit pas si elle est verte ou orange
- Autres limites : contours HED, pas de vrais dessins ; nos mesures pénalisent une autre couleur plausible
- Split : formes d'une même famille dans train et test

**Transition :** « Merci. Nous sommes prêts pour vos questions. »
