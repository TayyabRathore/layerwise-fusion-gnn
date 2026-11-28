#!/bin/bash
#SBATCH --account=def-akilan
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

# Usage: sbatch --job-name=<name> run_job.sh <output_dir> <run_experiment.py arguments...>
# Every job writes to its own folder, so parallel jobs never overwrite each other.

OUT=$1
shift

module load python/3.11
source ~/envs/mmgraph/bin/activate
cd ~/projects/def-akilan/trathore/layerwise-fusion-gnn
mkdir -p $OUT

nvidia-smi
python -u run_experiment.py --data-dir ~/scratch/mmgraph/data \
    --results-dir $OUT --figures-dir $OUT/figures "$@"