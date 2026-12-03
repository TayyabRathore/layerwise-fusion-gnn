#!/bin/bash
#SBATCH --account=rrg-akilan
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Usage: sbatch --job-name=<name> slurm/run_sweep.sh --dataset <d> --feature <f> --model <m> [--trials N]
# One hyperparameter sweep (one model, one dataset, one encoder pair). Results go to
# results/sweeps/<dataset>_<feature>_<model>.json; a resubmitted job continues where it stopped.

module load python/3.11
source ~/envs/mmgraph/bin/activate
cd ~/projects/def-akilan/trathore/layerwise-fusion-gnn
mkdir -p logs

nvidia-smi
python -u run_sweep.py --data-dir ~/scratch/mmgraph/data "$@"
