# Read all lines from the file
with open('sequences_2024.txt', 'r') as file:
    lines = file.readlines()

# Filter out the items to remove and store the remaining items in a list
objects = [line.strip() for line in lines if line.strip()]




# Define the SBATCH template
sbatch_template = """#!/bin/bash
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
#SBATCH --job-name={object}_dqasot
#SBATCH --output={object}_dqasot-%j.out  # %j is the unique jobID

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

python not_integrate_vot_visualize_dqasot_swinb_deaotl.py {object}
"""

# Loop through each object and create a new SBATCH file
for obj in objects:
    sbatch_content = sbatch_template.format(object=obj)
    
    # Write to a new file for each object
    with open(f"sbatch_files_dqasot/sbatch_{obj}.sh", "w") as f:
        f.write(sbatch_content)

print("SBATCH files created for each object.")

