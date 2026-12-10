#!/bin/bash
#SBATCH --job-name=pait-diag-balance
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out

set -euo pipefail
[ $# -ge 1 ] || { echo "give run directories (under results/)"; exit 1; }
COURSE=/scratch/user/$USER/clip-project
PAIT=/scratch/user/$USER/clip_project/pait
RUNS=""
for r in "$@"; do [ -f $PAIT/results/$r/checkpoint_${BAL_EPOCH:-30}.pth ] || { echo "no checkpoint in $r"; exit 1; }; RUNS="$RUNS $PAIT/results/$r"; done

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export PYTHONPATH="$COURSE/iSogCLR/bimodal_exps:$PAIT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd $PAIT
python -m pytest -q tests/test_balance.py

DATA=${TMPDIR:-/tmp}/clipbal_$SLURM_JOB_ID
OUT=$PAIT/results/diag_balance_$SLURM_JOB_ID
mkdir -p $DATA $OUT
trap 'rm -rf "$DATA"' EXIT
echo "node: $(hostname)  job: $SLURM_JOB_ID  runs:$RUNS"
SECONDS=0
tar xzf $COURSE/cc3m_subset_100k.tar.gz -C $DATA
echo "TIMING extraction ${SECONDS}s"

cd $OUT
SECONDS=0
python $PAIT/pait/diag_balance.py \
  --data_path $DATA --ann_path $COURSE/clip_train \
  --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
  --output_dir $OUT --init_model --use_amp --no-distributed --ita_type gcl --batch_size_train 128 --seed 42 \
  --bal_runs $RUNS --bal_epoch ${BAL_EPOCH:-30} --bal_passes ${BAL_PASSES:-2} --bal_out $OUT/balance.json
echo "TIMING diagnostic ${SECONDS}s"
