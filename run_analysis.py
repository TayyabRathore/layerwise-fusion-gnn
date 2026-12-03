#------------------------------------------------------------------------------#
# run_analysis.py -- builds the Results-section tables and figures from the     #
# saved runs in results/results.json.                                           #
#                                                                              #
# Example:                                                                      #
#   python run_analysis.py --dataset ele-fashion --feature clip --reference fusion
# Outputs go to results/analysis_<dataset>_<feature>/ (CSV tables, LaTeX table) #
# and figures/ (per-class F1).                                                  #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Command-line entry point for the statistical analysis."""
import argparse
import os

import pandas as pd

from src.analysis import (efficiency_table, per_class_table, published_comparison,
                          significance_table, summary_table, to_latex_summary)
from src.evaluate import load_results
from src.models import MODEL_NAMES
from src.plots import plot_per_class_f1


def main() -> None:
    """Load the saved runs, compute every table, print them and save them to disk."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="ele-fashion", choices=["ele-fashion", "books-nc", "movies", "toys", "grocery", "reddit-s", "reddit-m"])
    p.add_argument("--feature", default="clip", choices=["clip", "imagebind", "t5vit", "t5dino", "llama-clip", "qwen2vl", "roberta-convnext"])
    p.add_argument("--reference", default="fusion", help="model compared against all others in the t-tests")
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--figures-dir", default="figures")
    a = p.parse_args()

    results = load_results(a.results)
    models = [m for m in MODEL_NAMES if any(k.startswith(f"{a.dataset}|{a.feature}|{m}|") for k in results)]
    if not models:
        raise SystemExit(f"no runs found for {a.dataset} / {a.feature} in {a.results}")
    out_dir = os.path.join(os.path.dirname(a.results) or ".", f"analysis_{a.dataset}_{a.feature}")
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:.4g}"

    summary = summary_table(results, a.dataset, a.feature, models)
    sig = significance_table(results, a.dataset, a.feature, models, a.reference)
    per_class = per_class_table(results, a.dataset, a.feature, models)
    eff = efficiency_table(results, a.dataset, a.feature, models)
    pub = published_comparison(summary, a.dataset, a.feature)

    for name, df in (("summary", summary), ("significance", sig), ("per_class_f1", per_class),
                     ("efficiency", eff), ("published_comparison", pub)):
        if len(df):
            df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
            print(f"\n=== {name} ===\n" + df.to_string(index=False, float_format=fmt))
    with open(os.path.join(out_dir, "table_summary.tex"), "w") as f:
        f.write(to_latex_summary(summary, f"Test results on {a.dataset} with {a.feature} features "
                                          f"(mean $\\pm$ std over {int(summary.seeds.max())} seeds).",
                                 f"tab:results_{a.dataset}_{a.feature}".replace("-", "")))
    print(f"\nsaved tables in {out_dir}/")

    shown = [m for m in (a.reference, "late", "sage") if m in per_class.columns]
    plot_per_class_f1(per_class, shown, os.path.join(a.figures_dir, f"per_class_f1_{a.dataset}_{a.feature}"))


if __name__ == "__main__":
    main()
