#!/bin/bash
#SBATCH --job-name=pait-eval
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out


set -euo pipefail
RUN=${1:?usage: eval.slurm <run dir> <epoch> [epoch ...]}
shift
EPOCHS="$*"
[ -n "$EPOCHS" ] || { echo "give the epochs to evaluate"; exit 1; }
echo "run: $RUN  epochs: $EPOCHS"

COURSE=/scratch/user/$USER/clip-project
PAIT=/scratch/user/$USER/clip_project/pait
RUNDIR=$PAIT/results/$RUN
[ -d $RUNDIR ] || { echo "no run dir $RUNDIR"; exit 1; }

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export PYTHONPATH="$COURSE/iSogCLR/bimodal_exps:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

DATA=${TMPDIR:-/tmp}/clipeval_$SLURM_JOB_ID   # distinct from train.slurm's dir (it calls this script)
mkdir -p $DATA/imagenet $RUNDIR/eval
trap 'rm -rf "$DATA"' EXIT
SECONDS=0
tar xzf $COURSE/mscoco_val.tar.gz       -C $DATA   # CC3M images not needed: datasets load images lazily
tar xf  $COURSE/val.tar                 -C $DATA/imagenet
echo "TIMING extraction ${SECONDS}s"

# loss flags only affect model construction; sogclr is valid for loading any of our checkpoints
cd $RUNDIR/eval
for E in $EPOCHS; do
  SECONDS=0
  echo "=== EVAL epoch $E"
  python $COURSE/iSogCLR/bimodal_exps/clip.py \
    --data_path $DATA --ann_path $COURSE/clip_train \
    --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
    --output_dir $RUNDIR/eval --init_model --use_amp --no-distributed --ita_type sogclr \
    --evaluate --checkpoint $RUNDIR/checkpoint_$E.pth \
    --zs_dataset imagenet --zs_datafolder $DATA/imagenet/val
  echo "$E" >> $RUNDIR/eval/epochs.txt     # line k of epochs.txt = epoch of line k in the eval logs
  echo "TIMING eval epoch $E ${SECONDS}s"
done
