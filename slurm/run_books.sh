#!/bin/bash
#SBATCH --account=def-akilan
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

# Usage: sbatch --job-name=<name> run_books.sh <feature> <modality_dropout>
#   feature: clip | imagebind | t5vit | t5dino
#   modality_dropout: 0.15 (identical settings) or 0 (no modality dropout)

FEAT=$1
MD=$2

module load python/3.11
source ~/envs/mmgraph/bin/activate
cd ~/projects/def-akilan/trathore/layerwise-fusion-gnn

if [ "$MD" = "0" ]; then
    OUT=results/cluster_no_moddrop
else
    OUT=results/cluster
fi

nvidia-smi
python -u run_experiment.py --dataset books-nc --feature $FEAT \
    --models fusion late sage --modality-dropout $MD \
    --data-dir ~/scratch/mmgraph/data --results-dir $OUT