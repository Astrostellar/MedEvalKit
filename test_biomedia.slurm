#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -o job.%j.out
#SBATCH -p gpus48
#SBATCH -J zs125_test


export PATH=/vol/biomedic/users/zs125/software/miniconda3/envs/vlm/:$PATH
source activate
conda activate vlm

bash eval.sh