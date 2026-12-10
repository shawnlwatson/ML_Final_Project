#!/bin/bash
#SBATCH --job-name=pait-smoke-sogclr
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out


set -euo pipefail

COURSE=/scratch/user/$USER/clip-project          
PAIT=/scratch/user/$USER/clip_project/pait       

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export PYTHONPATH="$COURSE/iSogCLR/bimodal_exps:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   

DATA=${TMPDIR:-/tmp}/clipdata_$SLURM_JOB_ID
OUT=$PAIT/results/smoke_sogclr_e1_$SLURM_JOB_ID
mkdir -p $DATA/imagenet $OUT
SMI=""
trap '[ -n "$SMI" ] && kill $SMI 2>/dev/null; rm -rf "$DATA"' EXIT
echo "node: $(hostname)  job: $SLURM_JOB_ID  out: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv

SECONDS=0
tar xzf $COURSE/cc3m_subset_100k.tar.gz -C $DATA
tar xzf $COURSE/mscoco_val.tar.gz       -C $DATA
tar xf  $COURSE/val.tar                 -C $DATA/imagenet
echo "TIMING extraction ${SECONDS}s"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > $OUT/gpu.csv &
SMI=$!

COMMON="--data_path $DATA --ann_path $COURSE/clip_train
  --train_file cc3m_train_subset.json --train_image_root cc3m_subset_100k
  --output_dir $OUT --init_model --use_amp --no-distributed
  --ita_type sogclr --temp 0.01 --sogclr_gamma 0.8
  --opt adamW --lr 2e-4 --sched cosine --batch_size_train 128 --seed 42"

cd $OUT
SECONDS=0
python $COURSE/iSogCLR/bimodal_exps/clip.py $COMMON --epochs 1
echo "TIMING training ${SECONDS}s"

SECONDS=0
python $COURSE/iSogCLR/bimodal_exps/clip.py $COMMON --epochs 1 \
  --evaluate --checkpoint $OUT/checkpoint_1.pth \
  --zs_dataset imagenet --zs_datafolder $DATA/imagenet/val
echo "TIMING evaluation ${SECONDS}s"
