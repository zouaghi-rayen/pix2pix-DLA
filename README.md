# Du contour au sprite : pix2pix sur Tuxemon

Projet DLA. On entraîne [pix2pix](https://arxiv.org/abs/1611.07004) à colorier des monstres en pixel art à partir de leur contour, pour répondre à deux questions :

1. Vaut-il mieux partir du modèle pré-entraîné `edges2shoes` (fine-tuning) ou de zéro (from scratch), avec 50, 100, 200 ou 371 images ?
2. Qu'apportent la perte L1 et la perte cGAN ?

![Contour, L1 seule, cGAN seul, L1 + cGAN, vrai sprite](imgs/tuxemon_ablation.jpg)

## Résultats

Moyennes sur 41 images de test, au dernier checkpoint. Tous les runs font environ 37 000 itérations.

| Modèle | Images | LPIPS ↓ | SSIM ↑ | ΔE couleur ↓ |
|---|---|---|---|---|
| edges2shoes sans entraînement | 0 | 0,408 | 0,180 | 37,0 |
| Fine-tuning | 50 | 0,178 | 0,379 | 30,3 |
| Fine-tuning | 100 | 0,169 | 0,419 | 29,9 |
| Fine-tuning | 200 | 0,155 | 0,464 | 27,7 |
| Fine-tuning | 371 | 0,144 | 0,506 | 26,0 |
| From scratch | 50 | 0,157 | 0,470 | 26,8 |
| From scratch | 100 | 0,134 | 0,552 | 25,9 |
| From scratch | 200 | 0,120 | 0,583 | 22,9 |
| From scratch | 371 | 0,107 | 0,635 | 20,6 |
| From scratch, L1 seule | 371 | **0,104** | **0,643** | **18,9** |
| From scratch, cGAN seul | 371 | 0,131 | 0,569 | 25,6 |

SSIM et ΔE sont calculés sur les pixels du monstre, sans le fond blanc.

![Fine-tuning et from scratch selon le nombre d'images](imgs/tuxemon_taille.jpg)

## Reproduire

```mermaid
flowchart LR
    S[Sprites Tuxemon] -->|1. contours HED| D[371 train / 41 test]
    D -->|2. GPU| F[Fine-tuning<br/>4 runs]
    D -->|2. GPU| R[From scratch<br/>4 tailles + 2 ablations]
    F --> M[3. Métriques et figures]
    R --> M
```

Il faut Linux et un GPU NVIDIA pour l'étape 2. Les scripts attendent le dépôt dans `~/pix2pix` :

```bash
git clone https://github.com/zouaghi-rayen/pix2pix-DLA ~/pix2pix
cd ~/pix2pix
```

### 1. Données (CPU, environ 16 min)

Les données sont déjà dans `datasets/tuxemon`. Créer l'environnement suffit ; le reste de cette étape sert à les régénérer.

```bash
# environnement pour les données et les métriques (Python 3.12)
python3.12 -m venv .venv-prep
.venv-prep/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv-prep/bin/pip install controlnet_aux==0.0.10 opencv-python==5.1.0.95 pillow==13.0.0 numpy==2.5.4 \
  scikit-image==0.26.0 scipy==1.18.1 matplotlib==3.11.2 lpips==0.1.4

# sprites, au commit utilisé
git init ~/tuxemon_src
git -C ~/tuxemon_src sparse-checkout set mods/tuxemon/gfx/sprites/battle
git -C ~/tuxemon_src fetch --depth 1 --filter=blob:none https://github.com/Tuxemon/Tuxemon 30b0514c9d451343e23980ba5baef4fd4d7545e9
git -C ~/tuxemon_src checkout FETCH_HEAD

# paires contour | sprite
.venv-prep/bin/python scripts/prepare_tuxemon.py \
  --src ~/tuxemon_src/mods/tuxemon/gfx/sprites/battle --out datasets/tuxemon \
  --pattern "*-sheet.png" --crop 0,0,64,64 --edges hed --seed 42
.venv-prep/bin/python scripts/check_dataset.py datasets/tuxemon
```

Le contrôle doit afficher 371 images train et 41 images test.

### 2. Entraînements (GPU)

```bash
bash scripts/download_pix2pix_model.sh edges2shoes
mkdir -p logs
```

**Sur le CRIANN** (remplacer le compte ; 7 h 30 et 7 h 45 réservées) :

```bash
sbatch --account=<compte> scripts/train_size_sweep.sl   # baseline + fine-tuning
sbatch --account=<compte> scripts/scratch_ablation.sl   # from scratch + ablation
```

**Sur une autre machine**, sans Slurm :

```bash
conda env create -f environment.yml && conda activate pytorch-img2img
module() { :; }; export -f module     # neutralise les commandes « module » du cluster
bash scripts/train_size_sweep.sl
bash scripts/scratch_ablation.sl
```

### 3. Métriques et figures

```bash
.venv-prep/bin/python scripts/compute_metrics.py
.venv-prep/bin/python scripts/memo_figures.py
```

Le tableau ci-dessus correspond à `metrics/memo/resume.csv` ; les figures sont dans `metrics/memo/`.

## À savoir

- **Les chiffres ne seront pas identiques au millième.** La seed 42 fixe le split et le discriminateur initial du fine-tuning, mais pas les entraînements.
- **Un seul entraînement par configuration.** Le petit écart entre L1 seule et L1 + cGAN est donc à prendre avec prudence.

## Notre code

| Fichier | Rôle |
|---|---|
| `scripts/prepare_tuxemon.py`, `check_dataset.py` | création et contrôle des données |
| `scripts/make_init_D.py` | discriminateur initial du fine-tuning |
| `scripts/train_size_sweep.sl`, `scratch_ablation.sl` | entraînements |
| `scripts/compute_metrics.py`, `memo_figures.py` | métriques et figures |
| `models/pix2pix_model.py` | ajout de `--lambda_GAN` (0 = L1 seule) |

Le reste vient du [code officiel de pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) (Zhu, Park et al., voir `LICENSE`). Sprites : projet [Tuxemon](https://github.com/Tuxemon/Tuxemon), majoritairement CC BY-SA 4.0 ; détails dans [`scripts/DATASET_REPORT.md`](scripts/DATASET_REPORT.md).
