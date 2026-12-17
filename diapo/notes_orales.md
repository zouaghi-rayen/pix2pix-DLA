# Notes orales (10 min)

Points à expliquer, pas un texte à réciter. Total prévu : 9 min 35, donc 25 s de marge.
**[À COMPLÉTER]** = dépend des 15 entraînements à 3 graines.

| Slide | Durée | Fin à |
|---|---|---|
| 1. Titre et question | 0:15 | 0:15 |
| 2. Une même recette | 0:50 | 1:05 |
| 3. Architecture | 1:00 | 2:05 |
| 4. Notre cas pratique | 0:40 | 2:45 |
| 5. Réutiliser un modèle | 1:00 | 3:45 |
| 6. Les pertes | 1:05 | 4:50 |
| 7. G : traits et couleurs | 0:45 | 5:35 |
| 8. Occlusion | 0:50 | 6:25 |
| 9. D : ce qui paraît vrai | 0:35 | 7:00 |
| 10. Zone regardée par D | 0:50 | 7:50 |
| 11. Diversité | 0:55 | 8:45 |
| 12. Conclusion | 0:50 | 9:35 |

## 1. Titre et question (15 s)
- L'exemple est une vraie image de test, jamais vue à l'entraînement.
- Annoncer le plan : d'abord la méthode en général, puis notre cas.

## 2. Une même recette pour de nombreuses tâches (50 s)
- Avant Pix2Pix, chaque tâche avait souvent son algorithme et sa perte, choisis à la main.
- L'idée du papier : la fonction de perte est *apprise* par le discriminateur. La même recette sert pour les cartes, les façades, la colorisation.
- **Nuance importante** : « général » ne veut pas dire qu'un modèle sait tout faire. On ré-entraîne un modèle par tâche.
- Peu de données peuvent suffire : 400 images pour les façades. C'est ce qui nous a fait tenter 371 sprites.
- **Limite donnée par le papier** : en segmentation (photo → étiquettes), la L1 seule fait mieux. La recette n'est pas toujours la meilleure.

## 3. L'architecture (1 min)
- **Pourquoi pas une simple régression ?** Plusieurs couleurs sont plausibles pour un même contour. La L1 tire vers une valeur médiane : image floue ou terne.
- **D conditionnel** : il voit l'entrée *et* l'image. Il juge si l'image est crédible *pour cette entrée*.
- **Connexions directes du U-Net** : entrée et sortie ont la même structure. Les détails passent sans traverser le goulot.
- **PatchGAN** : un score par zone de 70 × 70, pas un score global. La L1 gère l'ensemble, D les détails.

## 4. Notre cas pratique (40 s)
- Tuxemon est un jeu libre inspiré de Pokémon, donc des sprites utilisables librement.
- C'est loin du papier : gros pixels, aplats, contours noirs, formes très variées.
- **À dire clairement** : nos « croquis » sont des contours extraits par HED, parfaitement alignés avec la cible. C'est plus facile qu'un vrai dessin.
- Le modèle est l'implémentation d'origine. Notre travail : données, évaluation, interprétabilité, diversité.

## 5. Peut-on réutiliser un modèle déjà entraîné ? (1 min)
- **edges2shoes tel quel** : il reçoit bien des contours, mais peint des matières de chaussures. Le modèle ne généralise pas hors de son domaine (LPIPS 0,41).
- Affiné sur nos données, il s'améliore beaucoup. Mais repartir de zéro reste meilleur, aux 4 tailles.
- **Hypothèse, non testée** : le domaine de départ est trop éloigné.
- **À ne pas dire** : « le pré-entraînement est inutile ». On a testé une seule source, avec un entraînement par point.
- Les exemples sont deux créatures parmi 41. Les courbes portent sur les 41.

## 6. À quoi sert chaque perte ? (1 min 05)
- Regarder l'ours : cGAN seul donne des couleurs vives mais fausses ; L1 et L1 + cGAN sont proches et plus ternes.
- Saturation : cible 0,47 ; cGAN seul 0,48 ; L1 + cGAN 0,39 ; L1 0,40. Ajouter le cGAN à la L1 ne redonne pas les couleurs vives.
- **Interprétation possible** : avec λ = 100, la L1 domine. Non vérifié, il faudrait faire varier λ.
- **À ne pas dire** : « L1 est significativement meilleure que L1 + cGAN ».
- **[À COMPLÉTER]** 3 graines : l'écart entre L1 et L1 + cGAN dépasse-t-il l'écart-type entre entraînements ?

## 7. Dans G : où passent les traits et les couleurs ? (45 s)
- On remplace un niveau du U-Net par son activation moyenne. On regarde ce qui disparaît.
- Sans la connexion 32 px : les traits se brouillent, les grandes zones de couleur restent.
- Sans les niveaux profonds : les traits restent, les couleurs disparaissent.
- Le goulot seul (1 px) ne change presque rien (annexe A4).

## 8. Occlusion (50 s)
- Principe : on gomme le haut du croquis, on ne touche pas au reste, et on compare les sorties.
- Dans la zone gommée : plus de traits, et une couleur diffuse. Ailleurs : presque rien ne bouge.
- **Chiffre à retenir** : la couleur change de 14,8 dans la zone, 5,5 juste à côté, 1,4 entre 33 et 64 px. Dix fois moins. Mesuré sur 39 créatures (2 trop petites pour la zone de 48 px).
- Conséquence : G colorie localement. Une patte ne « sait » pas de quelle couleur est la tête, ce qui peut expliquer les créatures tachetées. C'est une **interprétation**, pas une preuve.
- Gomme à bords doux : avec un carré blanc net, G invente des couleurs fluo, car il n'a jamais vu ça (annexe A5).

## 9. Dans D : qu'est-ce qui paraît « vrai » ? (35 s)
- On montre à D de vrais sprites modifiés. Teinte changée : le score bouge à peine. Couleurs ternies : il chute.
- D pousse donc vers des couleurs vives, pas vers la *bonne* couleur. C'est cohérent avec cGAN seul (slide 6).
- **Prudence** : c'est la sensibilité d'*un* modèle entraîné.

## 10. Quelle zone D doit-il regarder ? (50 s)
- 1 × 1 : une couleur. 16 × 16 : 4 × 4 vrais pixels du sprite. 70 × 70 : un morceau de créature. 286 × 286 : toute l'image.
- Dans le papier (Cityscapes), 16 et 70 sont proches et devancent 1 et 286.
- **Limite** : le nombre de paramètres change aussi. On ne sépare pas taille du champ et capacité du réseau.
- **[À COMPLÉTER]** Si les écarts sont du même ordre que l'écart-type entre graines, dire qu'on ne peut pas conclure.
- Si les résultats n'arrivent pas : présenter le protocole en 30 s et dire que c'est en cours.

## 11. Diversité (55 s)
- Au test, le seul hasard vient du dropout. On fait 10 tirages par croquis.
- **Lire la grille** : d'une ligne à l'autre (autre perte), tout change. D'une colonne à l'autre (autre tirage), presque rien. C'est pourtant la créature qui varie le plus.
- Deux tirages diffèrent de 2,3 à 2,7 en ΔE, contre 19 à 26 par rapport à la cible.
- Cela rejoint le papier, qui signale une faible stochasticité. Nous la quantifions.
- **Contrôle** : sans dropout, les sorties sont identiques. La BatchNorm n'ajoute aucun hasard.
- La variation est faite de petites taches, pas d'une autre colorisation.
- Un seul entraînement par perte : ne pas classer les trois pertes en diversité.

## 12. Conclusion (50 s)
- **Réponse à la question** : oui pour la forme. La recette s'adapte à un domaine très différent avec 371 images, à condition de ré-entraîner. La couleur reste ambiguë, car le croquis ne la détermine pas.
- Rappeler les limites sans s'excuser : peu d'entraînements, un seul jeu, contours HED.
- **[À COMPLÉTER]** Une phrase sur le champ réceptif, seulement si les 3 graines vont dans le même sens.

---

## Questions probables
- **Pourquoi 100 epochs à 371 images et 740 à 50 ?** Pour garder un nombre d'itérations comparable (36 000 à 37 100).
- **Avez-vous choisi le meilleur checkpoint ?** Non, toujours le dernier enregistré.
- **IC à 95 % ou écart-type ?** IC : entre images, pour un modèle. Écart-type : entre graines, donc entre entraînements (annexe A9).
- **L'occlusion mesure-t-elle un effet de la BatchNorm ?** Non : ses statistiques sont figées sur l'image complète.
- **Pourquoi pas de FID ?** 41 images, c'est trop peu pour une estimation fiable.
- **Pourquoi Grad-CAM échoue sur G ?** Il moyenne les gradients sur l'espace, donc perd la position (annexe A7).
- **Une zone précise trahit-elle l'image générée pour D ?** Non. Remplacer la meilleure zone par la vraie ne gagne que 1,2 point, pour un score de −8,6 (annexe A6).
- **Comment avoir plus de diversité ?** Un code latent explicite (BicycleGAN) ou un modèle de diffusion. Non testé ici.
