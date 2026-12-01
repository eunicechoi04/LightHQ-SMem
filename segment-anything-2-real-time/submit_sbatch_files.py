import os
import subprocess

# Directory where your SBATCH files are located (or the current directory)
sbatch_directory = "../sbatch_files_vots_dqasot"  # Current directory, or you can specify a path

# List all files in the directory
sbatch_files = [f for f in os.listdir(sbatch_directory) if f.endswith(".sh")]

# Loop through each SBATCH file and submit it using sbatch
for sbatch_file in sbatch_files:
    sbatch_file_path = os.path.join(sbatch_directory, sbatch_file)
    print(f"Submitting {sbatch_file_path}...")
    
    # Run the sbatch command for each file
    try:
        subprocess.run(["sbatch", sbatch_file_path], check=True)
        print(f"Successfully submitted {sbatch_file_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error submitting {sbatch_file_path}: {e}")

print("All SBATCH files have been submitted.")

