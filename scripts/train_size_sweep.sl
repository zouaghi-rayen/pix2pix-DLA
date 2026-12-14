#!/bin/bash
# =============================================================================
# Baseline + fine-tuning pix2pix sur Tuxemon avec 50 / 100 / 200 / toutes les images.
# Même nombre d'ITÉRATIONS pour chaque run (on ne compare que la quantité de données).
# Soumission : sbatch --account=m25206 scripts/train_size_sweep.sl
# =============================================================================
#SBATCH -J p2p_sweep
#SBATCH -o logs/output.%J
#SBATCH -e logs/error.%J
#SBATCH -p ar_mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH -n 1
#SBATCH --cpus-per-gpu 4
#SBATCH --mem=16G
#SBATCH --time=07:30:00

set -e
module purge
module load aidl/pytorch/2.6.0-py3.12-cuda12.6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd ~/pix2pix

DATA=./datasets/tuxemon
PRETRAINED_G=./checkpoints/edges2shoes_pretrained/latest_net_G.pth
N_ALL=$(ls $DATA/train | wc -l)
TARGET_ITERS=$(( 100 * N_ALL ))          # = budget de "toutes les images, 50+50 epochs"
COMMON="--dataroot $DATA --model pix2pix --direction AtoB --load_size 256 --crop_size 256"

echo "Images train : $N_ALL | itérations cibles par run : $TARGET_ITERS"
nvidia-smi

# --- 0. Baseline : edges2shoes pré-entraîné, SANS fine-tuning --------------------
python test.py --dataroot $DATA/A/test --name edges2shoes_pretrained --model test \
  --netG unet_256 --norm batch --dataset_mode single --direction AtoB \
  --load_size 256 --crop_size 256 --num_test 1000 --results_dir ./results/baseline

# --- D initialisé aléatoirement (une seule fois, partagé par tous les runs) ------
python scripts/make_init_D.py --out ./checkpoints/init_D/latest_net_D.pth

# --- 1. Runs de fine-tuning -----------------------------------------------------
for N in 50 100 200 all; do
  if [ "$N" = "all" ]; then NN=$N_ALL; MAX=""; else NN=$N; MAX="--max_dataset_size $N"; fi
  EPOCHS=$(( (TARGET_ITERS / NN + 1) / 2 ))     # moitié constant, moitié decay
  SAVE_FREQ=$(( EPOCHS * 2 / 10 )); [ $SAVE_FREQ -lt 1 ] && SAVE_FREQ=1   # ~10 checkpoints
  NAME=tuxemon_ft_$N
  echo "=== $NAME : $NN images, ${EPOCHS}+${EPOCHS} epochs, checkpoint tous les $SAVE_FREQ ==="

  mkdir -p ./checkpoints/$NAME
  cp $PRETRAINED_G ./checkpoints/$NAME/latest_net_G.pth
  cp ./checkpoints/init_D/latest_net_D.pth ./checkpoints/$NAME/latest_net_D.pth

  python train.py $COMMON --name $NAME $MAX --continue_train --epoch_count 1 \
    --n_epochs $EPOCHS --n_epochs_decay $EPOCHS \
    --save_epoch_freq $SAVE_FREQ --print_freq 50

  # Test sur chaque checkpoint sauvegardé (pour les courbes métriques = f(epoch))
  for ckpt in ./checkpoints/$NAME/*_net_G.pth; do
    ep=$(basename $ckpt _net_G.pth)
    python test.py $COMMON --name $NAME --epoch $ep --num_test 1000 \
      --results_dir ./results/${NAME}_epochs
  done
done

echo "=== TERMINÉ ==="
