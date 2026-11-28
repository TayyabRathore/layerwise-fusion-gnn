#!/bin/bash
# Runs run_analysis.py on every cluster result set.
# Each analysis is saved next to its results file; the printed tables go to analysis_log.txt.

analyse () {  # results file, dataset, feature, folder for the log and figures
  RES=$1; D=$2; F=$3; DEST=$4
  mkdir -p $DEST
  echo "=== $DEST ($D / $F)"
  python run_analysis.py --dataset $D --feature $F --reference fusion \
    --results $RES --figures-dir $DEST/figures > $DEST/analysis_log.txt 2>&1 \
    && echo "  done" || echo "  FAILED, see $DEST/analysis_log.txt"
}

# Ele-Fashion: main and no modality dropout, 4 encoders
for F in clip imagebind t5vit t5dino; do
  analyse results/cluster_fashion/main/$F/results.json       ele-fashion $F results/cluster_fashion/main/$F
  analyse results/cluster_fashion/no_moddrop/$F/results.json ele-fashion $F results/cluster_fashion/no_moddrop/$F
done

# Ele-Fashion ablations (CLIP)
analyse results/cluster_fashion/abl_no_edgedrop/clip/results.json ele-fashion clip results/cluster_fashion/abl_no_edgedrop/clip
analyse results/cluster_fashion/abl_no_ln/clip/results.json       ele-fashion clip results/cluster_fashion/abl_no_ln/clip

# Goodreads-NC with modality dropout 0.15
analyse results/cluster/clip/results.json books-nc clip results/cluster/clip
for F in imagebind t5vit t5dino; do
  analyse results/cluster/results.json books-nc $F results/cluster/$F
done

# Goodreads-NC without modality dropout
for F in clip imagebind t5vit t5dino; do
  analyse results/cluster_no_moddrop/results.json books-nc $F results/cluster_no_moddrop/$F
done