#!/bin/bash
#-------------------------------------------------------------------------------
#  SBATCH CONFIG
#-------------------------------------------------------------------------------
## resources
##SBATCH -p pal-lab
##SBATCH --nodelist=g021,g024, g022, g023
##SBATCH -N4
#SBATCH -N1
##SBATCH --ntasks-per-node=1
#SBATCH -n1
#SBATCH -c 4
#SBATCH --mem 100G
#SBATCH --time 2-00:00:00
##SBATCH --reservation=pal-lab
#SBATCH --account=pal-lab
#SBATCH --gres gpu:1

## labels and outputs
#SBATCH --job-name=8994_disassemble_applience_dqasot
#SBATCH --output=8994_disassemble_applience_dqasot-%j.out  # %j is the unique jobID

## notifications
##SBATCH --mail-user=esdft@missouri.edu  # email address for notifications
##SBATCH --mail-type=ALL  # which type of notifications to send
#-------------------------------------------------------------------------------


echo "### Starting at: $(date) ###"

## Module Commands
##module load miniconda3
##module list

## Activate your Python Virtual Environment (if needed)
source activate rmem

##cd /cluster/VAST/civalab/results/development_data_2024

cd /cluster/VAST/civalab/public_datasets/RMem/aot_plus/tools

python not_integrate_vot_visualize_dqasot_swinb_deaotl.py 8994_disassemble_applience
