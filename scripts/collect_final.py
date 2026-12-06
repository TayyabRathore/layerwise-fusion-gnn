"""Collect the final runs (tuned settings, 5 seeds) into one table.

Reads every results/final/<dataset>_<feature>_<model>/results.json and writes
  results/final_runs.csv     one row per run (dataset, feature, model, seed)
  results/final_summary.csv  mean and std per (dataset, feature, model)
  results/final_tests.csv    Welch t-test of every model against the reference
                             model, Holm-corrected within each dataset/encoder pair
and prints an accuracy table and a win/tie/loss count for the reference model.

Usage: python scripts/collect_final.py [--final-dir results/final] [--reference fusion]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

METRICS = ("accuracy", "macro_f1")
MODEL_ORDER = ["fusion", "fusion-gate", "late", "sage", "gcn", "gat",
               "mmgcn-noid", "mgat-noid", "mmgcn", "mgat", "fusion-id", "fusion-idl"]


def load_runs(final_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(final_dir, "*", "results.json"))):
        with open(path) as f:
            runs = json.load(f)
        for key, res in runs.items():
            dataset, feature, model, seed = key.split("|")
            rows.append({"dataset": dataset, "feature": feature, "model": model,
                         "seed": int(seed.replace("seed", "")),
                         "accuracy": 100 * res["accuracy"],
                         "macro_f1": 100 * res["macro_f1"]})
    if not rows:
        raise SystemExit(f"no results.json found under {final_dir}")
    return pd.DataFrame(rows)


def holm(pvalues):
    """Holm step-down correction; NaN p-values stay NaN."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.where(~np.isnan(p))[0]
    order = valid[np.argsort(p[valid])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def welch_tests(runs, reference):
    rows = []
    for (dataset, feature), group in runs.groupby(["dataset", "feature"]):
        if reference not in set(group.model):
            continue
        ref = group[group.model == reference]
        block = []
        for model in sorted(set(group.model) - {reference}):
            other = group[group.model == model]
            row = {"dataset": dataset, "feature": feature, "model": model}
            for metric in METRICS:
                a, b = ref[metric].to_numpy(), other[metric].to_numpy()
                row[f"{metric}_diff"] = a.mean() - b.mean()
                p = ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else np.nan
                row[f"{metric}_p"] = p
            block.append(row)
        for metric in METRICS:  # family = all comparisons within one dataset/encoder pair
            adjusted = holm([r[f"{metric}_p"] for r in block])
            for r, p in zip(block, adjusted):
                r[f"{metric}_p_holm"] = p
        rows.extend(block)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--final-dir", default="results/final")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--reference", default="fusion")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    runs = load_runs(args.final_dir)
    summary = (runs.groupby(["dataset", "feature", "model"])[list(METRICS)]
               .agg(["mean", "std", "count"]).reset_index())
    summary.columns = ["_".join(c).strip("_") for c in summary.columns]
    tests = welch_tests(runs, args.reference)

    runs.to_csv(os.path.join(args.out_dir, "final_runs.csv"), index=False)
    summary.to_csv(os.path.join(args.out_dir, "final_summary.csv"), index=False)
    tests.to_csv(os.path.join(args.out_dir, "final_tests.csv"), index=False)

    # seeds per configuration (should be 5 everywhere)
    counts = summary["accuracy_count"]
    if (counts != 5).any():
        print("WARNING: configurations without 5 seeds:")
        print(summary.loc[counts != 5, ["dataset", "feature", "model", "accuracy_count"]].to_string(index=False))

    # accuracy table: rows dataset/encoder, columns models
    models = [m for m in MODEL_ORDER if m in set(runs.model)] + sorted(set(runs.model) - set(MODEL_ORDER))
    table = summary.pivot_table(index=["dataset", "feature"], columns="model", values="accuracy_mean")[models]
    pd.set_option("display.width", 250)
    print("\nTest accuracy (mean of seeds); * = best in row")
    shown = table.round(2).astype(str)
    for idx, row in table.iterrows():
        shown.loc[idx, row.idxmax()] += "*"
    print(shown.to_string())

    # win / tie / loss of the reference model, by significance after Holm
    for metric in METRICS:
        t = tests.dropna(subset=[f"{metric}_p_holm"])
        sig = t[f"{metric}_p_holm"] < args.alpha
        win = (sig & (t[f"{metric}_diff"] > 0)).sum()
        loss = (sig & (t[f"{metric}_diff"] < 0)).sum()
        print(f"\n{args.reference} vs. each other model ({metric}, Holm p < {args.alpha}): "
              f"{win} significant wins, {len(t) - win - loss} ties, {loss} significant losses")
        losses = t[sig & (t[f"{metric}_diff"] < 0)]
        if len(losses):
            print("  significant losses:")
            print(losses[["dataset", "feature", "model", f"{metric}_diff", f"{metric}_p_holm"]]
                  .round(4).to_string(index=False))

    print(f"\nwrote final_runs.csv, final_summary.csv, final_tests.csv to {args.out_dir}/")


if __name__ == "__main__":
    main()
