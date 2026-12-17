# Notes orales (10 min)

Générées depuis les notes de `presentation.tex`. Version précédente : `notes_orales_v6.md`.

Durée totale : 9 min 35, transitions comprises.

| Slide | Durée | Fin |
|---|---|---|
| Titre | 5 s | 0:05 |
| Notre démarche | 15 s | 0:20 |
| **Partie 1 : Pix2Pix : une méthode générale de traduction d'images** | | |
| 1. Une méthode générale, un modèle par tâche | 30 s | 0:50 |
| 2. Deux réseaux qui s'affrontent | 45 s | 1:35 |
| 3. L1 donne la structure, le cGAN les détails | 35 s | 2:10 |
| **Partie 2 : Adaptation au pixel art** | | |
| 4. Du contour à la créature | 30 s | 2:40 |
| 5. Trois mesures, une seule cible | 30 s | 3:10 |
| 6. De zéro dépasse l'affinage dans nos configurations | 45 s | 3:55 |
| 7. cGAN : plus vif, mais plus loin de la cible | 45 s | 4:40 |
| 8. Des dynamiques adversariales différentes selon la perte | 35 s | 5:15 |
| **Partie 3 : Comprendre le modèle entraîné** | | |
| 9. Forme et couleur : des niveaux du U-Net différents | 45 s | 6:00 |
| 10. L'effet d'un trait effacé diminue avec la distance | 45 s | 6:45 |
| 11. D : plus sensible à la désaturation qu'aux teintes testées | 40 s | 7:25 |
| **Partie 4 : Limites et enseignements** | | |
| 12. Malgré le dropout, des sorties très proches | 45 s | 8:10 |
| 13. Par rapport au papier | 40 s | 8:50 |
| 14. Questions ouvertes | 45 s | 9:35 |

## Titre

5 s. Bonjour. Nous présentons Pix2Pix, et ce qu'il donne sur des sprites de jeu vidéo.

## Notre démarche

15 s.
- Quatre étapes : comprendre la méthode, l'adapter à notre domaine, regarder comment le modèle travaille, puis voir ses limites

**Transition :** « Le bandeau en haut montre où nous en sommes. Première étape : la méthode des auteurs. »

# Partie 1 : Pix2Pix : une méthode générale de traduction d'images

## 1. Une méthode générale, un modèle par tâche

30 s.
- Figure 1 d'Isola et al. : étiquettes, cartes, noir et blanc, contours
- Une même architecture et une même perte, mais un entraînement par tâche
- **Question :** peut-elle s'adapter à notre domaine, du pixel art, avec peu d'images ?
- On utilise le code des auteurs. Données, protocole et analyses : les nôtres

**Transition :** « Voyons d'abord ce que contient la méthode. »

## 2. Deux réseaux qui s'affrontent

45 s.
- G : un U-Net. Les skip connections transmettent les détails du contour
- D : un PatchGAN. Il voit une paire, le contour avec la cible ou avec la sortie, et juge zone par zone (70×70 pixels)
- Hasard : les auteurs ont d'abord essayé un bruit gaussien en entrée. G a appris à l'ignorer. Leur modèle final n'a que le dropout, actif aussi au test. Ils observent malgré tout peu de variété. On y reviendra

**Transition :** « Il reste à dire à G ce qu'est une bonne sortie. »

## 3. L1 donne la structure, le cGAN les détails

35 s.
- Quand plusieurs sorties sont plausibles, une perte pixel à pixel donne un compromis : la médiane pour L1. D'où le flou
- Le cGAN pénalise ce qui ne ressemble pas à une vraie image pour cette entrée
- Les auteurs additionnent les deux, avec λ=100
- Légende : Isola et al., Fig. 4

**Transition :** « Deuxième étape : l'adaptation. La méthode est testée surtout sur des photographies. Fonctionne-t-elle sur du pixel art ? »

# Partie 2 : Adaptation au pixel art

## 4. Du contour à la créature

30 s.
- Tuxemon : un jeu libre. Sprites de 64 pixels, agrandis en 256
- Le réseau HED extrait le contour, puis Pix2Pix recolorie. Contour et cible sont donc bien alignés : c'est plus facile qu'un vrai dessin
- Même nombre d'itérations pour chaque modèle
- Légende : Contours extraits automatiquement, pas des dessins à main levée

**Transition :** « Avant de comparer des modèles, il faut dire ce qu'on mesure. »

## 5. Trois mesures, une seule cible

30 s.
- LPIPS et ΔE mesurent la fidélité à la cible. Plus bas, c'est mieux
- La saturation se compare à la moyenne de nos vrais sprites, 0,47. Ce n'est pas un idéal
- **Limite :** une seule cible par contour. Une créature bleue au lieu de verte est pénalisée, même si elle est crédible

**Transition :** « Première question : vaut-il mieux réutiliser un modèle déjà entraîné, ou apprendre directement notre domaine ? »

## 6. De zéro dépasse l'affinage dans nos configurations

45 s.
- **Observation :** sans adaptation, le modèle de chaussures échoue (LPIPS 0,41). À 371 images : 0,144 affiné, 0,107 de zéro. De zéro est devant aux quatre tailles
- **Interprétation :** les chaussures sont peut-être trop loin de nos créatures. On ne l'a pas testé
- **Limite :** un seul entraînement par point, et un affinage non optimisé. Les petits jeux sont emboîtés : les premiers sprites par ordre alphabétique. On ne conclut donc pas que l'affinage est moins bon en général
- Légende : Images : modèles à 371 images. Courbe : IC à 95 % entre 41 images, un entraînement par point

**Transition :** « Le modèle s'adapte à notre domaine. Mais a-t-on vraiment besoin des deux termes de la perte ? »

## 7. cGAN : plus vif, mais plus loin de la cible

45 s.
- **Observation :** L1 et L1 + cGAN sont proches de la cible : LPIPS 0,104 et 0,107. Le cGAN seul s'en éloigne : 0,131. Mais il est plus vif : 0,48, contre 0,40 et 0,39
- **Interprétation :** trois choses différentes : la fidélité, la vivacité, la plausibilité. On a mesuré les deux premières
- **Limite :** nos mesures favorisent L1. Cela ne prouve pas que le cGAN est inutile. Et une saturation moyenne ne dit rien de la distribution des couleurs
- Légende : Moyennes sur 41 images, un entraînement par perte. Plausibilité : non mesurée

**Transition :** « Cet écart entre les pertes se voit-il aussi pendant l'apprentissage ? »

## 8. Des dynamiques adversariales différentes selon la perte

35 s.
- **Observation :** avec le cGAN seul, la perte adversariale de G passe de 1,3 à 3,1. Pourtant, l'erreur de couleur sur le test baisse de 38,5 à 25,6
- **Interprétation :** cette perte se mesure contre un D qui progresse aussi. Ce n'est pas une note de qualité
- **Limite :** un seul entraînement par perte. On n'a pas montré que L1 stabilise les GAN
- Légende : Un entraînement par perte. ΔE : epochs 10 et 100. Pointillés : le pas d'apprentissage baisse

**Transition :** « Troisième étape. On sait ce que donne le modèle, pas comment il travaille. On regarde à l'intérieur, en commençant par G. »

# Partie 3 : Comprendre le modèle entraîné

## 9. Forme et couleur : des niveaux du U-Net différents

45 s.
- On remplace les activations d'un niveau par leur moyenne sur le test. Même modèle, rien n'est réentraîné
- **Observation :** sans la skip connection de résolution 32, les traits se brouillent. Sans les niveaux de résolution 16 et moins, les traits restent lisibles et les couleurs changent
- **Limite :** la séparation n'est pas stricte : chaque coupure change la forme et la couleur. Et le réseau n'a jamais vu ces activations
- Légende : Cartes d'activation de 32×32, ou de 16×16 et moins, remplacées par leur moyenne

**Transition :** « On sait quels niveaux comptent. Mais quelles zones du contour influencent la sortie ? »

## 10. L'effet d'un trait effacé diminue avec la distance

45 s.
- On efface une zone du contour avec une gomme à bords doux. Un carré blanc net serait une entrée jamais vue, et G y invente des couleurs fluo
- **Observation :** la couleur change de 14,8 dans la zone, de 5,5 juste à côté, et de moins de 1 au-delà de 64 pixels
- **Interprétation :** l'influence est surtout locale
- **Limite :** l'effet lointain est faible, pas nul. On n'exclut pas une dépendance globale
- Légende : Gomme à bords doux. Exemples : carré de 64 px. Mesure : carrés de 48 px, 39 sprites, IC à 95 %

**Transition :** « On a vu ce que G utilise. Et D, à quoi est-il sensible quand il juge une image ? »

## 11. D : plus sensible à la désaturation qu'aux teintes testées

40 s.
- **Observation :** on modifie un vrai sprite. Changer la teinte baisse peu le score : +0,8 à +0,6, écart non significatif. Diviser la vivacité par deux le rend négatif : -1,7
- **Interprétation :** ce D accepte d'autres teintes. C'est cohérent, car une autre teinte peut être plausible
- **Limite :** ces scores sont ceux du D de L1 + cGAN. Dans nos deux autres modèles testés, la teinte compte aussi, mais toujours moins que la désaturation
- Légende : Logit moyen de D sur ses zones et sur 41 images. Positif : jugé vrai. Ni probabilité, ni note de qualité

**Transition :** « Si plusieurs teintes sont acceptables, le modèle devrait pouvoir en proposer plusieurs. Dernière étape : les limites. »

# Partie 4 : Limites et enseignements

## 12. Malgré le dropout, des sorties très proches

45 s.
- Rappel : le dropout est le seul hasard. On fait dix tirages par contour
- **Observation :** deux tirages diffèrent de 2,3 à 2,7 en ΔE. L'écart à la cible est de 19 à 26. Sans dropout, les sorties sont identiques (contrôle fait sur un contour par modèle)
- **Interprétation :** le modèle n'est pas déterministe, mais il varie très peu. C'est vrai aussi pour le cGAN seul : L1 ne suffit donc pas à expliquer ce manque de variété
- **Limite :** un seul modèle entraîné par perte
- Légende : 10 tirages, 41 contours. Image : le sprite qui varie le plus. Sans dropout : sorties identiques

**Transition :** « Les auteurs avaient déjà noté cette faible variété. Que retrouve-t-on d'autre du papier ? »

## 13. Par rapport au papier

40 s.
- Données : 400 façades leur suffisent. Nous avons 371 sprites, et un F1 de 0,96 sur les contours
- Pertes : leur L1 + cGAN gagne des étiquettes vers la photo, mais L1 seule gagne dans l'autre sens. Notre résultat ne les contredit donc pas
- Couleurs : ils comparent des distributions, nous une saturation moyenne
- Diversité : même constat, que nous avons chiffré

**Transition :** « Il reste des questions ouvertes, comme le rôle de la zone vue par D. »

## 14. Questions ouvertes

45 s.
- Ce sont des pistes, pas des résultats
- Tester quatre tailles de zone pour D, comme dans le papier
- Et donner à G quelques indices de couleur
- Légende : La taille de D change aussi : 0,01 à 11 M de paramètres. 286 px : théorique (image de 256 px)
- Conclusion : Pix2Pix s'adapte au pixel art si on le réentraîne. Fidèle à la cible ne veut pas dire plausible. Peu de variété, malgré le dropout
- **Limite :** un seul entraînement par modèle, pas de jeu de validation, des contours HED, et 30 des 41 créatures de test ont une forme de la même famille dans le train

**Transition :** « Merci. Nous sommes prêts pour vos questions. »
