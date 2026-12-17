# Notes orales (10 min)

Points à expliquer, pas un texte à réciter. Total prévu : 9 min 40.
Les numéros sont ceux affichés en bas à droite des slides (titre = 0). Les pages de plan défilent en une ou deux secondes : annoncer juste le titre de la partie.
Les encadrés « Leçon » apparaissent au clic suivant : commenter d'abord la figure.
**[À COMPLÉTER]** = dépend des 15 entraînements à 3 graines.

| Slide | Durée | Fin à |
|---|---|---|
| 0. Titre | 0:10 | 0:10 |
| 1. Motivation | 0:40 | 0:50 |
| 2. Notre projet | 0:20 | 1:10 |
| 3. Deux réseaux qui s'affrontent | 0:45 | 1:55 |
| 4. La fonction de perte | 0:35 | 2:30 |
| 5. Du croquis à la créature | 0:35 | 3:05 |
| 6. Réutiliser un modèle déjà entraîné ? | 0:30 | 3:35 |
| 7. Affiner ou repartir de zéro ? | 0:40 | 4:15 |
| 8. À quoi sert chaque perte ? | 0:40 | 4:55 |
| 9. Le hasard de l'entraînement | 0:20 | 5:15 |
| 10. Un croquis, plusieurs créatures possibles ? | 0:40 | 5:55 |
| 11. Quelle zone D doit-il regarder ? | 0:35 | 6:30 |
| 12. Dans G : traits et couleurs | 0:40 | 7:10 |
| 13. Occlusion | 0:40 | 7:50 |
| 14. Dans D : qu'est-ce qui paraît vrai ? | 0:35 | 8:25 |
| 15. Retour sur le papier | 0:35 | 9:00 |
| 16. Conclusion | 0:40 | 9:40 |
| 17. Références | 0:00 | 9:40 |

## 0. Titre (10 s)
- L'exemple est une vraie image de test, jamais vue à l'entraînement.

## 1. Motivation (40 s)
- Avant Pix2Pix, chaque tâche avait souvent son algorithme et sa perte, choisis à la main.
- L'idée du papier : la fonction de perte est *apprise* par le discriminateur. La même recette sert pour les cartes, les façades, la colorisation.
- **Nuance importante** : « général » ne veut pas dire qu'un modèle sait tout faire. On ré-entraîne un modèle par tâche.
- Peu de données peuvent suffire : 400 images pour les façades. C'est ce qui nous a fait tenter 371 sprites.
- **Limite donnée par le papier** : en segmentation (photo → étiquettes), la L1 seule fait mieux. La recette n'est pas toujours la meilleure.

## 2. Notre projet (20 s)
- Annoncer le plan : la méthode en général, puis notre cas.
- Dire clairement que le code du modèle est celui des auteurs. Notre travail : données, évaluation, interprétabilité, diversité.

## 3. Deux réseaux qui s'affrontent (45 s)
- **D conditionnel** : il voit l'entrée *et* l'image. Il juge si l'image est crédible *pour cette entrée*.
- **Connexions directes du U-Net** : entrée et sortie ont la même structure. Les détails passent sans traverser le goulot.
- **PatchGAN** : un score par zone de 70 × 70, pas un score global. La L1 gère l'ensemble, D les détails.

## 4. La fonction de perte (35 s)
- **Pourquoi pas une simple régression ?** Plusieurs couleurs sont plausibles pour un même contour. La L1 tire vers une valeur médiane : image floue ou terne.
- La L1 gère surtout la structure, le PatchGAN surtout les détails. Ce n'est pas une séparation explicite : c'est le modèle qui y pousse.
- Le hasard vient seulement du dropout. Garder ce point pour la slide 10.

## 5. Du croquis à la créature (35 s)
- Tuxemon est un jeu libre inspiré de Pokémon, donc des sprites utilisables librement.
- C'est loin du papier : gros pixels, aplats, contours noirs, formes très variées.
- **À dire clairement** : nos « croquis » sont des contours extraits par HED, parfaitement alignés avec la cible. C'est plus facile qu'un vrai dessin.
- Le modèle est l'implémentation d'origine. Notre travail : données, évaluation, interprétabilité, diversité.

## 6. Réutiliser un modèle déjà entraîné ? (30 s)
- **edges2shoes tel quel** : il reçoit bien des contours, mais peint des matières de chaussures (LPIPS 0,41).
- Les exemples sont deux créatures parmi 41.

## 7. Affiner ou repartir de zéro ? (40 s)
- Affiné, le modèle s'améliore beaucoup. Mais repartir de zéro reste meilleur, aux 4 tailles.
- **Hypothèse, non testée** : le domaine de départ est trop éloigné.
- **À ne pas dire** : « le pré-entraînement est inutile ». On a testé une seule source, avec un entraînement par point.

## 8. À quoi sert chaque perte ? (40 s)
- Regarder l'ours : cGAN seul donne des couleurs vives mais fausses ; L1 et L1 + cGAN sont proches et plus ternes.
- Saturation : cible 0,47 ; cGAN seul 0,48 ; L1 + cGAN 0,39 ; L1 0,40. Ajouter le cGAN à la L1 ne redonne pas les couleurs vives.
- **Interprétation possible** : avec λ = 100, la L1 domine. Non vérifié, il faudrait faire varier λ.
- **À ne pas dire** : « L1 est significativement meilleure que L1 + cGAN ».

## 9. Le hasard de l'entraînement (20 s)
- Un seul entraînement ne permet pas de classer deux pertes si proches. D'où l'étude à trois graines.
- **[À COMPLÉTER]** L'écart entre L1 et L1 + cGAN dépasse-t-il l'écart-type entre graines ?
- Sans résultats : dire que les entraînements sont lancés et ne rien conclure.

## 10. Un croquis, plusieurs créatures possibles ? (40 s)
- Au test, le seul hasard vient du dropout. On fait 10 tirages par croquis.
- **Lire la grille** : d'une ligne à l'autre (autre perte), tout change. D'une colonne à l'autre (autre tirage), presque rien. C'est pourtant la créature qui varie le plus.
- Deux tirages diffèrent de 2,3 à 2,7 en ΔE, contre 19 à 26 par rapport à la cible.
- Cela rejoint le papier, qui signale une faible stochasticité. Nous la quantifions.
- **Contrôle** : sans dropout, les sorties sont identiques. La BatchNorm n'ajoute aucun hasard.
- La variation est faite de petites taches, pas d'une autre colorisation.
- Un seul entraînement par perte : ne pas classer les trois pertes en diversité.

## 11. Quelle zone D doit-il regarder ? (35 s)
- 1 × 1 : une couleur. 16 × 16 : 4 × 4 vrais pixels du sprite. 70 × 70 : un morceau de créature. 286 × 286 : toute l'image.
- Dans le papier (Cityscapes), 16 et 70 sont proches et devancent 1 et 286.
- **Limite** : le nombre de paramètres change aussi. On ne sépare pas taille du champ et capacité du réseau.
- **[À COMPLÉTER]** Si les écarts sont du même ordre que l'écart-type entre graines, dire qu'on ne peut pas conclure.
- Si les résultats n'arrivent pas : présenter le protocole en 30 s et dire que c'est en cours.

## 12. Dans G : traits et couleurs (40 s)
- On remplace un niveau du U-Net par son activation moyenne. On regarde ce qui disparaît.
- Sans la connexion 32 px : les traits se brouillent, les grandes zones de couleur restent.
- Sans les niveaux profonds : les traits restent, les couleurs disparaissent.
- Le goulot seul (1 px) ne change presque rien (annexe A4).

## 13. Occlusion (40 s)
- Principe : on gomme le haut du croquis, on ne touche pas au reste, et on compare les sorties.
- Dans la zone gommée : plus de traits, et une couleur diffuse. Ailleurs : presque rien ne bouge.
- **Chiffre à retenir** : la couleur change de 14,8 dans la zone, 5,5 juste à côté, 1,4 entre 33 et 64 px. Dix fois moins. Mesuré sur 39 créatures (2 trop petites pour la zone de 48 px).
- Conséquence : G colorie localement. Une patte ne « sait » pas de quelle couleur est la tête, ce qui peut expliquer les créatures tachetées. C'est une **interprétation**, pas une preuve.
- Gomme à bords doux : avec un carré blanc net, G invente des couleurs fluo, car il n'a jamais vu ça (annexe A5).

## 14. Dans D : qu'est-ce qui paraît vrai ? (35 s)
- On montre à D de vrais sprites modifiés. Teinte changée : le score bouge à peine. Couleurs ternies : il chute.
- D pousse donc vers des couleurs vives, pas vers la *bonne* couleur. C'est cohérent avec cGAN seul (slide 8).
- **Prudence** : c'est la sensibilité d'*un* modèle entraîné.

## 15. Retour sur le papier (35 s)
- **Retrouvé** : quelques centaines d'images suffisent pour la forme ; peu de diversité.
- **Différent** : chez nous, L1 seule n'est pas moins bonne que L1 + cGAN.
- **Prudence** : le papier utilise le FCN-score, nous LPIPS et ΔE. Nos mesures comparent à une seule cible, ce qui avantage L1. On ne dit pas que le papier a tort.

## 16. Conclusion (40 s)
- **Réponse à la question** : oui pour la forme. La recette s'adapte à un domaine très différent avec 371 images, à condition de ré-entraîner. La couleur reste ambiguë, car le croquis ne la détermine pas.
- Rappeler les limites sans s'excuser : peu d'entraînements, un seul jeu, contours HED.
- **[À COMPLÉTER]** Une phrase sur le champ réceptif, seulement si les 3 graines vont dans le même sens.

## 17. Références (0 s)
- Ne pas la lire. La laisser affichée pendant les questions, ou revenir à la conclusion.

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
