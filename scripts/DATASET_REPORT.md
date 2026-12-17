# Rapport de préparation — dataset Tuxemon (pix2pix contours → sprite)

Date : 2026-12-13 · préparation locale, CPU (WSL2).

## Environnement
- uv, venv `.venv-prep/` (ignoré par git)
- Python 3.12.16 · torch 2.15.0+cpu · torchvision 0.29.2+cpu · controlnet_aux 0.0.10
- opencv-python 5.1.0.95 · pillow 13.0.0 · numpy 2.5.4
- Poids HED : `lllyasviel/Annotators` (Hugging Face, téléchargés au premier lancement)

## Source
- Repo : https://github.com/Tuxemon/Tuxemon (clone `--depth 1 --sparse`, dans `~/DLA/tuxemon_src`, hors du repo pix2pix)
- Commit : `30b0514c9d451343e23980ba5baef4fd4d7545e9`
- Chemin : `mods/tuxemon/gfx/sprites/battle` (inchangé par rapport au plan)

## Licences
- Code du jeu : GPL v3 (`LICENSE` à la racine).
- Graphismes : `ATTRIBUTIONS.md` à la racine, section `### Tuxemon` (lignes 473-793 au commit ci-dessus).
  Elle crédite 76 monstres : 66 en CC BY-SA 4.0, 2 en CC BY-SA 3.0, 1 en CC BY 4.0, 1 en CC BY 3.0 et 1 dans le domaine public (le décompte laisse de côté les quelques entrées dont la licence est formulée autrement).
  Aucune licence NC ou ND parmi les monstres.
- ⚠️ 412 planches, mais seulement 76 monstres crédités nominativement : les autres n'ont pas de ligne dédiée dans `ATTRIBUTIONS.md`.
  Leur licence n'a pas été vérifiée individuellement. Pour une diffusion, citer le projet Tuxemon et sa licence CC BY-SA 4.0 dominante (avec partage à l'identique).

## Fichiers trouvés
| Type | Nombre | Taille |
|---|---|---|
| `*-sheet.png` (une planche par monstre) | 412 | 128×88 |
| `missing.png` (placeholder) | 1 | 64×64, exclu |
| `*-front.png` / `*-back.png` / `*-menu*.png` | 0 | — |

Disposition d'une planche (identique sur les 412, vérifiée par la présence de pixels opaques dans chaque zone) :
face 64×64 en `(0,0)-(64,64)`, dos 64×64 en `(64,0)-(128,64)`, 2 icônes menu 24×24 en bas à gauche.

## Adaptation (validée par l'utilisateur)
Il n'existe plus de fichier `*-front.png`. Option `--crop x0,y0,x1,y1` ajoutée à `scripts/prepare_tuxemon.py` :
le découpage se fait avant le passage du fond en blanc. On garde une seule vue par monstre (la face).

## Commandes exactes
```bash
.venv-prep/bin/python scripts/prepare_tuxemon.py \
  --src ~/DLA/tuxemon_src/mods/tuxemon/gfx/sprites/battle --out datasets/tuxemon \
  --pattern "*-sheet.png" --crop 0,0,64,64 --edges hed --seed 42
.venv-prep/bin/python scripts/prepare_tuxemon.py \
  --src ~/DLA/tuxemon_src/mods/tuxemon/gfx/sprites/battle --out datasets/tuxemon_bin \
  --pattern "*-sheet.png" --crop 0,0,64,64 --edges hed --threshold 128 --seed 42
.venv-prep/bin/python scripts/check_dataset.py datasets/tuxemon
.venv-prep/bin/python scripts/check_dataset.py datasets/tuxemon_bin
```
Durée : environ 16 min par variante sur CPU.

## Split
412 retenus → **train 371 / test 41** (test_ratio 0,1, seed 42). Le split est le même dans les deux variantes.

## Contrôles (`scripts/check_dataset.py`) — identiques pour les deux variantes
- ✓ 371 + 41 images AB, toutes en 512×256 RGB
- ✓ `A/`, `B/` et les AB ont les mêmes noms, dans chaque split
- ✓ 0 monstre commun entre train et test
- ✓ 0 contour quasi vide (moyenne A > 253), 0 contour quasi noir (moyenne A < 100)
- Proportion de pixels de trait (A < 128) : moyenne 0,1316, écart-type 0,0493, min 0,0234, max 0,3407
  (identique entre les variantes, puisque la binarisation utilise le même seuil 128)
- `tuxemon_bin` : A ne contient que les valeurs {0, 255} (vérifié)
- Bords : pas d'artefact HED notable (ligne du haut moyenne 251,6/255 ; seules 2 images sur 412 sont sous 240, à cause du sprite qui touche le bord)

## Aperçus
- `datasets/tuxemon/preview.png` (HED en niveaux de gris)
- `datasets/tuxemon_bin/preview.png` (HED binarisé à 128)

## Points à vérifier à l'œil / remarques
1. Contours en escalier : HED tourne sur du pixel-art agrandi ×4 en NEAREST.
2. La variante grise contient un lavis d'ombrage à l'intérieur des monstres. La variante binarisée le supprime, mais laisse des petits fragments et des traits épais par endroits.
3. Les petits monstres occupent une petite partie de l'image, à cause du crop fixe 64×64 (aucun recadrage sur la boîte englobante).
4. Pour l'entraînement : `--preprocess resize_and_crop` (défaut, 286 → 256) redimensionne en BICUBIC (`data/base_dataset.py:82`), ce qui floute le pixel-art. Envisager `--preprocess crop` ou `none`. C'est hors du périmètre de la préparation.

## Fichiers produits / modifiés (rien de commité)
- `scripts/prepare_tuxemon.py` : option `--crop` (fichier non suivi par git)
- `scripts/check_dataset.py` (nouveau), `scripts/DATASET_REPORT.md` (ce fichier)
- `.gitignore` : `+ .venv-prep/` (`datasets/` et `*.png` y étaient déjà)
