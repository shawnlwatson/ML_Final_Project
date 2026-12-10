#!/bin/bash
#SBATCH --job-name=pait-tests
#SBATCH --account=142699170713
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/user/%u/clip_project/pait/results/logs/%x-%j.out


set -euo pipefail
COURSE=/scratch/user/$USER/clip-project
PAIT=/scratch/user/$USER/clip_project/pait

module purge
module load GCC/13.2.0 OpenMPI/4.1.6 PyTorch/2.7.0-CUDA-12.6.0
source $COURSE/venv-clip/bin/activate
export COURSE_BIMODAL=$COURSE/iSogCLR/bimodal_exps

cd $PAIT
nvidia-smi --query-gpu=name --format=csv,noheader
python -m pytest -v -p no:cacheprovider tests "$@"
