#!/bin/bash
#SBATCH --job-name=pait-diag-zeta
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out


set -euo pipefail
[ $# -ge 1 ] || { echo "give checkpoints (paths under results/)"; exit 1; }
COURSE=/scratch/user/$USER/clip-project
PAIT=/scratch/user/$USER/clip_project/pait
CKS=""
for c in "$@"; do [ -f $PAIT/results/$c ] || { echo "no checkpoint $c"; exit 1; }; CKS="$CKS $PAIT/results/$c"; done

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export PYTHONPATH="$COURSE/iSogCLR/bimodal_exps:$PAIT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

DATA=${TMPDIR:-/tmp}/clipdiag_$SLURM_JOB_ID
OUT=$PAIT/results/diag_zeta_$SLURM_JOB_ID
mkdir -p $DATA $OUT
trap 'rm -rf "$DATA"' EXIT
echo "node: $(hostname)  job: $SLURM_JOB_ID  checkpoints:$CKS"
SECONDS=0
tar xzf $COURSE/cc3m_subset_100k.tar.gz -C $DATA
echo "TIMING extraction ${SECONDS}s"

cd $OUT
SECONDS=0
python $PAIT/pait/diag_zeta.py \
  --data_path $DATA --ann_path $COURSE/clip_train \
  --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
  --output_dir $OUT --init_model --use_amp --no-distributed --ita_type gcl --batch_size_train 128 --seed 42 \
  --diag_checkpoints $CKS --diag_taus ${DIAG_TAUS:-0.01 0.03} --diag_batches ${DIAG_BATCHES:-200} \
  --diag_out $OUT/diag.json
echo "TIMING diagnostic ${SECONDS}s"
