#!/bin/bash
#SBATCH --job-name=pait-train
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out


set -euo pipefail
LOSS=${1:?usage: train.slurm <loss> [seed] [extra args]}
SEED=${2:-42}
shift $(( $# > 1 ? 2 : 1 ))
EXTRA="$*"
EPOCHS=${EPOCHS:-30}
OPT=${OPT:-adamW}
case ${OPT,,} in lamb|lion) [ "$LOSS" = sogclr ] || [ "$LOSS" = isogclr ] && { echo "--opt $OPT needs a pait/train.py loss (e.g. sogclr_x, isogclr_x)"; exit 1; } ;; esac

COURSE=/scratch/user/$USER/clip-project
PAIT=/scratch/user/$USER/clip_project/pait
ENTRY=$COURSE/iSogCLR/bimodal_exps/clip.py

case $LOSS in
  sogclr)  LOSS_ARGS="--ita_type sogclr --temp 0.01 --sogclr_gamma 0.8" ;;
  # per-sample tau, course defaults: tau_init 0.01, rho 8, tau in [0.005, 0.05], step 1e-5 (hard-coded)
  isogclr) LOSS_ARGS="--ita_type isogclr_new --tau_init 0.01 --sogclr_gamma 0.8 --rho_I 8.0 --rho_T 8.0 --store_tau" ;;
  # NUCLR authors' CC3M settings (github.com/bokun-wang/NUCLR scripts/run_nuclr_cc3m_dist.slurm)
  nuclr)   ENTRY=$PAIT/pait/train.py
           LOSS_ARGS="--ita_type nuclr --temp 0.01 --sogclr_gamma 0.8 --zeta_init -0.05 --xi_init 0.0
                      --zeta_lr 5e-6 --zeta_theta 0.9 --zeta_start_epochs 5 --zeta_img_ratio 0.1" ;;
  isogclr_x) ENTRY=$PAIT/pait/train.py
           LOSS_ARGS="--ita_type gcl --use_tau_i --tau_init 0.01 --sogclr_gamma 0.8
                      --rho_I 8.0 --rho_T 8.0 --tau_eta 1e-5 --store_tau" ;;
  sogclr_x) ENTRY=$PAIT/pait/train.py
           LOSS_ARGS="--ita_type gcl --temp 0.01 --sogclr_gamma 0.8" ;;
  # matched control: exactly PAIT with per-sample tau off (global fixed tau)
  sogclr_zeta) ENTRY=$PAIT/pait/train.py
           LOSS_ARGS="--ita_type gcl --use_zeta --temp 0.01 --sogclr_gamma 0.8 --zeta_init 0.0
                      --zeta_lr 5e-6 --zeta_theta 0.9 --zeta_start_epochs 5 --zeta_img_ratio 0.1" ;;
  # PAIT: course iSogCLR tau_i settings + NUCLR zeta schedule (init 0: the objective is shift-invariant)
  pait)    ENTRY=$PAIT/pait/train.py
           LOSS_ARGS="--ita_type gcl --use_tau_i --use_zeta --tau_init 0.01 --sogclr_gamma 0.8
                      --rho_I 8.0 --rho_T 8.0 --tau_eta 1e-5 --zeta_init 0.0
                      --zeta_lr 5e-6 --zeta_theta 0.9 --zeta_start_epochs 5 --zeta_img_ratio 0.1 --store_tau" ;;
  *) echo "unknown loss $LOSS"; exit 1 ;;
esac

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export PYTHONPATH="$COURSE/iSogCLR/bimodal_exps:$PAIT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

DATA=${TMPDIR:-/tmp}/clipdata_$SLURM_JOB_ID
OUT=$PAIT/results/${LOSS}${TAG:+_$TAG}_${OPT,,}_e${EPOCHS}_s${SEED}_$SLURM_JOB_ID
mkdir -p $DATA $OUT
SMI=""
trap '[ -n "$SMI" ] && kill $SMI 2>/dev/null; rm -rf "$DATA"' EXIT
echo "node: $(hostname)  job: $SLURM_JOB_ID  opt: $OPT  loss: $LOSS  seed: $SEED  epochs: $EPOCHS  extra: $EXTRA  out: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv

SECONDS=0
tar xzf $COURSE/cc3m_subset_100k.tar.gz -C $DATA   # COCO images not needed: datasets load images lazily
echo "TIMING extraction ${SECONDS}s"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > $OUT/gpu.csv &
SMI=$!

cd $OUT
SECONDS=0
python $ENTRY \
  --data_path $DATA --ann_path $COURSE/clip_train \
  --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k \
  --output_dir $OUT --init_model --use_amp --no-distributed \
  $LOSS_ARGS \
  --opt $OPT --lr 2e-4 --sched cosine --batch_size_train 128 --epochs $EPOCHS --seed $SEED \
  --train_frac ${TRAIN_FRAC:-1.0} $EXTRA
echo "TIMING training ${SECONDS}s"

kill $SMI 2>/dev/null || true; SMI=""
rm -rf "$DATA"
EVAL_EPOCHS=${EVAL_EPOCHS-5 10 15 20 25 30}
if [ -n "$EVAL_EPOCHS" ]; then
  bash $PAIT/slurm/eval.slurm "$(basename $OUT)" $EVAL_EPOCHS
fi
