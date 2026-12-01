#!/bin/bash
#-------------------------------------------------------------------------------
#  SBATCH CONFIG
#-------------------------------------------------------------------------------
## resources
#SBATCH -p pal-lab
##SBATCH --nodelist=g021,g024, g022, g023
#SBATCH -N1
##SBATCH -N1
##SBATCH --ntasks-per-node=1
#SBATCH -n1
#SBATCH -c 4
#SBATCH --mem 100G
#SBATCH --time 2-00:00:00
##SBATCH --reservation=pal-lab
#SBATCH --account=pal-lab
#SBATCH --gres gpu:V100-PCIE-32GB:1

## labels and outputs
#SBATCH --job-name=NVIDIA-SMI
#SBATCH --output=nvidia-smi-%j.out  # %j is the unique jobID

## notifications
#SBATCH --mail-user=esdft@missouri.edu  # email address for notifications
#SBATCH --mail-type=ALL  # which type of notifications to send
#-------------------------------------------------------------------------------


echo "### Starting at: $(date) ###"

## Module Commands
##module load miniconda3
##module list

## Activate your Python Virtual Environment (if needed)
source activate rmem

cd /cluster/VAST/civalab/results/RMem/aot_plus





python -m torch.distributed.run --master_port 25763 --nproc_per_node=1 train.py --exp_id retrain --stage 02
