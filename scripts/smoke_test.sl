#!/bin/bash
# Test rapide avant train_size_sweep.sl : mêmes étapes, en miniature.
# Avant : mkdir -p logs  +  modèle edges2shoes téléchargé (nœud de login).
# Soumission : sbatch --account=m25206 scripts/smoke_test.sl
#SBATCH -J p2p_smoke
#SBATCH -o logs/smoke.%J
#SBATCH -e logs/smoke_err.%J
#SBATCH -p ar_mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH -n 1
#SBATCH --cpus-per-gpu 4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -e
module purge
module load aidl/pytorch/2.6.0-py3.12-cuda12.6
cd ~/pix2pix

DATA=./datasets/tuxemon
NAME=tuxemon_smoke
COMMON="--dataroot $DATA --model pix2pix --direction AtoB --load_size 256 --crop_size 256"

echo "=== 1. Imports et GPU ==="
python -c "import torch, dominate, wandb; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
ls -lh ./checkpoints/edges2shoes_pretrained/latest_net_G.pth

echo "=== 2. Baseline (2 images) ==="
python test.py --dataroot $DATA/A/test --name edges2shoes_pretrained --model test \
  --netG unet_256 --norm batch --dataset_mode single --direction AtoB \
  --load_size 256 --crop_size 256 --num_test 2 --results_dir ./results/smoke_baseline

echo "=== 3. D initial ==="
python scripts/make_init_D.py --out ./checkpoints/smoke_init_D/latest_net_D.pth
# std des poids conv de D : ~0.02 si l'init normale du papier est appliquée, sinon autre chose
python -c "
import torch; sd = torch.load('./checkpoints/smoke_init_D/latest_net_D.pth')
w = [v for k, v in sd.items() if k.endswith('weight') and v.dim() == 4]
print('std poids conv D :', [round(x.std().item(), 4) for x in w])"

echo "=== 4. Fine-tuning mini (50 images, 1+1 epochs = 100 itérations) ==="
rm -rf ./checkpoints/$NAME && mkdir -p ./checkpoints/$NAME
cp ./checkpoints/edges2shoes_pretrained/latest_net_G.pth ./checkpoints/$NAME/latest_net_G.pth
cp ./checkpoints/smoke_init_D/latest_net_D.pth ./checkpoints/$NAME/latest_net_D.pth
T0=$(date +%s)
python train.py $COMMON --name $NAME --max_dataset_size 50 --continue_train --epoch_count 1 \
  --n_epochs 1 --n_epochs_decay 1 --save_epoch_freq 1 --print_freq 10
T1=$(date +%s)
echo "Durée train : $((T1 - T0)) s pour 100 itérations (init comprise)"
echo "Estimation du sweep : 4 runs x $((100 * $(ls $DATA/train | wc -l))) itérations"
ls ./checkpoints/$NAME

echo "=== 5. Test sur un checkpoint (2 images) ==="
python test.py $COMMON --name $NAME --epoch latest --num_test 2 --results_dir ./results/smoke_ft
ls ./results/smoke_ft/$NAME/*/images | head

echo "=== SMOKE TEST OK ==="
