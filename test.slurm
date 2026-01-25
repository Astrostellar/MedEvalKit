#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -o job.%j.out
#SBATCH -p a100
#SBATCH -J zs125_test
#SBATCH --mem-per-cpu=32G


export PATH=/vol/biomedic/users/zs125/software/miniconda3/envs/vlm/:$PATH
source activate
conda activate vlm

bash eval.sh