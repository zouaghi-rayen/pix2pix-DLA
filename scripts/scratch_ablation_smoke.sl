#!/bin/bash
# Smoke test de scripts/scratch_ablation.sl : les 6 runs avec 20 images, 1+1 epochs, préfixe smoke_.
# Soumission : sbatch --account=m25206 scripts/scratch_ablation_smoke.sl
# Après : rm -rf checkpoints/smoke_tuxemon_* results/smoke_tuxemon_*
#SBATCH -J p2p_scratch_smoke
#SBATCH -o logs/smoke_scratch.%J
#SBATCH -e logs/smoke_scratch_err.%J
#SBATCH -p ar_mig
#SBATCH --gres=gpu:a100_1g.10gb:1
#SBATCH -n 1
#SBATCH --cpus-per-gpu 4
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -e
cd ~/pix2pix
export SMOKE=1
source scripts/scratch_ablation.sl   # source : même shell (fonction module) ; ses #SBATCH sont ignorés

echo "--- contrôles ---"
for d in results/smoke_tuxemon_scratch_*_epochs/*; do echo "$d : $(ls -d $d/test_* | xargs -n1 basename | tr '\n' ' ')"; done
for r in all all_L1 all_cGAN; do echo "loss_log $r :"; grep -m2 "G_GAN" checkpoints/smoke_tuxemon_scratch_$r/loss_log.txt; done
grep -h "lambda_GAN\|lambda_L1" checkpoints/smoke_tuxemon_scratch_all_{L1,cGAN}/train_opt.txt
echo "=== SMOKE SCRATCH OK ==="
