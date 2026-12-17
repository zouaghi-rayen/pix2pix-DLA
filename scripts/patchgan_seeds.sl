#!/bin/bash
# =============================================================================
# pix2pix FROM SCRATCH sur Tuxemon, 371 images : taille du PatchGAN (1, 16, 70, 286) et L1 seule,
# 3 graines chacune = 15 entraînements. Job array : 1 tâche = 1 entraînement.
# Même protocole que scripts/scratch_ablation.sl (run scratch_all) ; seuls changent --netD/--n_layers_D et la graine.
#
# Tout lancer         : mkdir -p logs && sbatch --account=m25206 scripts/patchgan_seeds.sl
# Relancer les échecs : la même commande. Les runs terminés (fichier TERMINE) sont sautés, jamais modifiés.
# Une seule tâche     : sbatch --account=m25206 --array=3 scripts/patchgan_seeds.sl
# Smoke test (5 configurations, 20 images, 1+1 epochs, préfixe smoke_), puis les 15 runs seulement s'il réussit :
#   SMOKE_ID=$(sbatch --parsable --account=m25206 --export=ALL,SMOKE=1 --array=0-4 --time=00:20:00 scripts/patchgan_seeds.sl)
#   sbatch --account=m25206 --dependency=afterok:${SMOKE_ID%%;*} --kill-on-invalid-dep=yes scripts/patchgan_seeds.sl
#
#   tâches   graine   ordre dans chaque groupe de 5
#    0-4       42     D70, L1, D1, D16, D286
#    5-9      123     idem
#   10-14     456     idem
#   Ordre = priorité : une graine complète avant la suivante si tout n'a pas le temps de passer.
# 4 tâches à la fois : un run occupe jusqu'à 2,9 Go avant nettoyage, pour un quota strict de 50 Go sur /home.
# =============================================================================
#SBATCH -J p2p_patch
#SBATCH -o logs/output.%A_%a
#SBATCH -e logs/error.%A_%a
#SBATCH -p ar_mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH -n 1
#SBATCH --cpus-per-gpu 4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-14%4

set -e
module purge
module load aidl/pytorch/2.6.0-py3.12-cuda12.6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd ~/pix2pix

# --- configuration de la tâche -------------------------------------------------
SEEDS=(42 123 456)
CONFIGS=(D70 L1 D1 D16 D286)
T=${SLURM_ARRAY_TASK_ID:?à lancer en job array}
SEED=${SEEDS[$(( T / 5 ))]}
CONF=${CONFIGS[$(( T % 5 ))]}
case $CONF in
  D70)  NETD="--netD basic";                  LOSS="" ;;                 # = run scratch_all
  L1)   NETD="--netD basic";                  LOSS="--lambda_GAN 0" ;;   # = run scratch_all_L1
  D1)   NETD="--netD pixel";                  LOSS="" ;;
  D16)  NETD="--netD n_layers --n_layers_D 1"; LOSS="" ;;
  D286) NETD="--netD n_layers --n_layers_D 5"; LOSS="" ;;
esac

# --- protocole de scratch_ablation.sl, 371 images --------------------------------
DATA=./datasets/tuxemon
N_ALL=$(ls $DATA/train | wc -l)
N_TEST=$(ls $DATA/test | wc -l)
[ "$N_ALL" = 371 ] && [ "$N_TEST" = 41 ] || { echo "ERREUR : $N_ALL train / $N_TEST test au lieu de 371 / 41"; exit 1; }
grep -q "lambda_GAN" models/pix2pix_model.py || { echo "ERREUR : option lambda_GAN absente du code"; exit 1; }
COMMON="--dataroot $DATA --model pix2pix --direction AtoB --load_size 256 --crop_size 256"
MAX=""; EPOCHS=50; SAVE_FREQ=10; PRINT=50; PREFIX=""
if [ "${SMOKE:-0}" = 1 ]; then MAX="--max_dataset_size 20"; EPOCHS=1; SAVE_FREQ=1; PRINT=10; PREFIX="smoke_"; fi
LAST=$(( 2 * EPOCHS ))
NAME=${PREFIX}tuxemon_scratch_all_${CONF}_s${SEED}     # nom reconnu par compute_metrics.py
CKPT=./checkpoints/$NAME
RES=./results/${NAME}_epochs
JOB=${SLURM_JOB_ID:-local}

# supprime les checkpoints intermédiaires (~2,3 Go par run ; quota strict de 50 Go sur /home), garde latest = epoch $LAST
purge() { [ "${KEEP_CKPT:-0}" = 1 ] || rm -f $1/[0-9]*_net_[GD].pth; }

# --- reprise : sauter un run terminé, mettre de côté un run incomplet -------------
OLD=$(sed -n 's/^job : //p' $CKPT/protocole.txt 2>/dev/null || true)
if [ -n "$OLD" ] && [ "$OLD" != "$JOB" ] && [ ! -e $CKPT/TERMINE ] && [ -n "$(squeue -h -j "$OLD" 2>/dev/null)" ]; then
  echo "ERREUR : $NAME est déjà en cours dans le job $OLD"; exit 1
fi
if [ -n "$PREFIX" ]; then rm -rf "$CKPT" "$RES"; fi     # smoke test : toujours refait (dossiers smoke_ uniquement)
if [ -e $CKPT/TERMINE ]; then echo "=== $NAME déjà terminé, rien à faire ==="; exit 0; fi
mkdir -p ./checkpoints ./results
if [ -e $CKPT ] || [ -e $RES ]; then
  # hors de checkpoints/ et results/ pour que compute_metrics.py ne le lise pas. Pas de reprise en cours de run :
  # train.py ne sauvegarde pas l'état des optimiseurs, on repart de zéro avec la même graine.
  ECHEC=./echecs/${NAME}_$(date +%Y%m%d_%H%M%S)
  echo "Tentative incomplète déplacée dans $ECHEC"
  mkdir -p $ECHEC
  if [ -e $CKPT ]; then purge $CKPT; mv $CKPT $ECHEC/checkpoints; fi
  if [ -e $RES ]; then mv $RES $ECHEC/results; fi
fi
mkdir $CKPT                                            # sans -p : échoue si une autre tâche vient de le créer

trap '[ $? = 0 ] || purge $CKPT' EXIT                    # un échec ne doit pas saturer le quota

{ echo "job : $JOB"
  echo "tâche : ${SLURM_ARRAY_JOB_ID:-}_$T"
  echo "graine : $SEED"
  echo "configuration : $CONF ($NETD ${LOSS:-L1+cGAN})"
  echo "début : $(date '+%F %T')"
  echo "noeud : $(hostname)"
  echo "gpu : $(nvidia-smi -L | tr '\n' ' ')"
  echo "commit : $(git rev-parse HEAD 2>/dev/null || echo inconnu)"
} > $CKPT/protocole.txt
echo "=== $NAME ==="; cat $CKPT/protocole.txt
nvidia-smi
cri_quota 2>/dev/null || true

# --- entraînement ----------------------------------------------------------------
python scripts/run_seeded.py $SEED train.py $COMMON --name $NAME $MAX $NETD $LOSS --epoch_count 1 \
  --n_epochs $EPOCHS --n_epochs_decay $EPOCHS \
  --save_epoch_freq $SAVE_FREQ --print_freq $PRINT

grep -q "epoch: $LAST," $CKPT/loss_log.txt || { echo "ERREUR : epoch $LAST absente de loss_log.txt"; exit 1; }
# latest doit être l'epoch finale, pour G et D : c'est lui qui est conservé après le nettoyage
python -c "
import torch
for n in 'GD':
    a, b = (torch.load(f'$CKPT/{e}_net_{n}.pth', map_location='cpu', weights_only=True) for e in ('$LAST', 'latest'))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), f'latest_net_{n} != epoch $LAST'
print('latest = epoch $LAST pour G et D')"
if grep -qiw "nan" $CKPT/loss_log.txt; then echo "ERREUR : perte NaN"; exit 1; fi

# --- test de chaque checkpoint (dropout et BatchNorm en mode train, comme avant) ----
for f in $CKPT/*_net_G.pth; do
  ep=$(basename $f _net_G.pth)
  python scripts/run_seeded.py $SEED test.py $COMMON --name $NAME --epoch $ep --num_test 1000 --results_dir $RES
  n=$(ls $RES/$NAME/test_$ep/images/*_fake_B.png | wc -l)
  [ -z "$(find $RES/$NAME/test_$ep/images -name '*.png' -size 0)" ] || { echo "ERREUR : image vide (epoch $ep)"; exit 1; }
  [ "$n" = "$N_TEST" ] || { echo "ERREUR : $n images générées sur $N_TEST (epoch $ep)"; exit 1; }
done

purge $CKPT
[ -s $CKPT/latest_net_G.pth ] && [ -s $CKPT/latest_net_D.pth ] || { echo "ERREUR : poids finaux absents"; exit 1; }
echo "fin : $(date '+%F %T')" >> $CKPT/protocole.txt
touch $CKPT/TERMINE
echo "=== $NAME TERMINÉ $(date '+%F %T') ==="
