#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c 4
#SBATCH --mem 100G
#SBATCH --time 2-00:00:00
#SBATCH --account=pal-lab
#SBATCH --gres gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --job-name=%x
#SBATCH --mail-user=esdft@missouri.edu
#SBATCH --mail-type=ALL

echo "### Starting at: $(date) ###"

source activate sam2_real_time
cd /cluster/VAST/civalab/results/segment-anything-2-real-time

python dmaot_sam2_restart_sam2_with_dmaot.py $1

