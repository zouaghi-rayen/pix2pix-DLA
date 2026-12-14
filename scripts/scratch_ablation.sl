#!/bin/bash
# =============================================================================
# pix2pix FROM SCRATCH sur Tuxemon : taille des données (all/200/100/50) + ablation des pertes
# (L1 seule, cGAN seul ; Table 1 du papier). Même budget d'itérations que le fine-tuning
# (scripts/train_size_sweep.sl) pour comparer scratch et ft à taille égale.
# Soumission : sbatch --account=m25206 scripts/scratch_ablation.sl
# Sous-ensemble : RUNS="scratch_50 scratch_all_cGAN" sbatch --account=m25206 --export=ALL scripts/scratch_ablation.sl
# Smoke test : scripts/scratch_ablation_smoke.sl (SMOKE=1 : 20 images, 1+1 epochs, préfixe smoke_)
# =============================================================================
#SBATCH -J p2p_scratch
#SBATCH -o logs/output.%J
#SBATCH -e logs/error.%J
#SBATCH -p ar_mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH -n 1
#SBATCH --cpus-per-gpu 4
#SBATCH --mem=16G
#SBATCH --time=07:45:00

set -e
module purge
module load aidl/pytorch/2.6.0-py3.12-cuda12.6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd ~/pix2pix

DATA=./datasets/tuxemon
N_ALL=$(ls $DATA/train | wc -l)
TARGET_ITERS=$(( 100 * N_ALL ))          # même budget que le fine-tuning
COMMON="--dataroot $DATA --model pix2pix --direction AtoB --load_size 256 --crop_size 256"
# ordre = priorité si le job est coupé : comparaison ft/scratch à all, puis ablation, puis tailles
RUNS=${RUNS:-"scratch_all scratch_all_L1 scratch_all_cGAN scratch_200 scratch_100 scratch_50"}
PREFIX=""; [ "${SMOKE:-0}" = 1 ] && PREFIX="smoke_"

echo "Images train : $N_ALL | itérations cibles par run : $TARGET_ITERS | runs : $RUNS | smoke : ${SMOKE:-0}"
grep -n "lambda_GAN" models/pix2pix_model.py   # l'option d'ablation doit être présente
nvidia-smi

# on refuse d'écraser un run existant (loss_log.txt est en append, les vieux checkpoints seraient testés)
for R in $RUNS; do
  if [ -e ./checkpoints/${PREFIX}tuxemon_$R ] || [ -e ./results/${PREFIX}tuxemon_${R}_epochs ]; then
    echo "ERREUR : ${PREFIX}tuxemon_$R existe déjà (checkpoints/ ou results/). Le déplacer ou le supprimer."; exit 1
  fi
done

for R in $RUNS; do
  case $R in
    scratch_all)      NN=$N_ALL; MAX="";                       LOSS="" ;;
    scratch_all_L1)   NN=$N_ALL; MAX="";                       LOSS="--lambda_GAN 0" ;;
    scratch_all_cGAN) NN=$N_ALL; MAX="";                       LOSS="--lambda_L1 0" ;;
    scratch_*)        NN=${R#scratch_}; MAX="--max_dataset_size $NN"; LOSS="" ;;
  esac
  EPOCHS=$(( (TARGET_ITERS / NN + 1) / 2 ))     # moitié constant, moitié decay
  SAVE_FREQ=$(( EPOCHS * 2 / 10 )); [ $SAVE_FREQ -lt 1 ] && SAVE_FREQ=1   # ~10 checkpoints
  PRINT=50
  if [ "${SMOKE:-0}" = 1 ]; then MAX="--max_dataset_size 20"; EPOCHS=1; SAVE_FREQ=1; PRINT=10; fi
  NAME=${PREFIX}tuxemon_$R
  echo "=== $NAME : début $(date '+%F %T') | ${MAX:-toutes les images} ${LOSS:-L1+cGAN} | ${EPOCHS}+${EPOCHS} epochs, checkpoint tous les $SAVE_FREQ ==="

  # pas de --continue_train : G et D initialisés aléatoirement par le repo (N(0, 0.02))
  python train.py $COMMON --name $NAME $MAX $LOSS --epoch_count 1 \
    --n_epochs $EPOCHS --n_epochs_decay $EPOCHS \
    --save_epoch_freq $SAVE_FREQ --print_freq $PRINT

  # test de chaque checkpoint, même structure que le fine-tuning (lue par compute_metrics.py)
  for ckpt in ./checkpoints/$NAME/*_net_G.pth; do
    ep=$(basename $ckpt _net_G.pth)
    python test.py $COMMON --name $NAME --epoch $ep --num_test 1000 \
      --results_dir ./results/${NAME}_epochs
  done
  echo "=== $NAME : fin $(date '+%F %T') ==="
done

echo "=== TERMINÉ $(date '+%F %T') ==="
