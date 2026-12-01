#!/bin/bash

while IFS=":" read -r name rest; do
    name=$(echo "$name" | xargs)  # trim whitespace
    sbatch --job-name="$name" run_sequence.sh "$name"
done < extract_num_objects_frames_size_objects.txt

