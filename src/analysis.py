#------------------------------------------------------------------------------#
# analysis.py -- turns the saved runs (results/results.json) into the tables   #
# and figures of the Results section:                                          #
#   * accuracy and macro-F1, mean +/- std over seeds                           #
#   * Welch's t-tests of every model against a reference model                 #
#   * per-class F1 (are small classes helped?)                                 #
#   * efficiency: parameters, training time, inference time, GPU memory        #
#   * comparison with the published MM-Graph results (% improvement)           #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Statistical analysis and report tables."""
import numpy as np
import pandas as pd
from scipy import stats

# Published test accuracy (%) from the MM-Graph benchmark (Zhu et al., CVPR 2025),
# node classification, mean over its runs. Used only for comparison.
PUBLISHED = {
    ("ele-fashion", "clip"):      {"MMGCN": 86.10, "MGAT": 84.66, "GCN": 79.83, "GraphSAGE": 87.10, "MLP": 85.16},
    ("ele-fashion", "t5vit"):     {"MMGCN": 82.39, "MGAT": 84.01, "GCN": 79.63, "GraphSAGE": 84.41, "MLP": 84.98},
    ("ele-fashion", "imagebind"): {"MMGCN": 86.21, "MGAT": 86.12, "GCN": 80.35, "GraphSAGE": 87.71, "MLP": 88.73},
    ("ele-fashion", "t5dino"):    {"MMGCN": 85.53, "MGAT": 84.54, "GCN": 79.37, "GraphSAGE": 85.31, "MLP": 84.87},
    ("books-nc", "clip"):         {"MMGCN": 83.29, "MGAT": 76.48, "GCN": 81.61, "GraphSAGE": 83.30, "MLP": 72.29},
    ("books-nc", "t5vit"):        {"MMGCN": 81.85, "MGAT": 75.43, "GCN": 81.67, "GraphSAGE": 83.03, "MLP": 67.82},
    ("books-nc", "imagebind"):    {"MMGCN": 80.58, "MGAT": 69.45, "GCN": 78.91, "GraphSAGE": 80.39, "MLP": 58.75},
    ("books-nc", "t5dino"):       {"MMGCN": 82.44, "MGAT": 74.98, "GCN": 81.71, "GraphSAGE": 82.99, "MLP": 68.83},
}
MODEL_LABELS = {"fusion": "Layer-wise fusion (ours)", "fusion-gate": "Layer-wise fusion, gated (ours)",
                "late": "Late fusion (two streams)", "sage": "GraphSAGE (early)", "gcn": "GCN (early)",
                "gat": "GAT (early)"}


def runs_of(results: dict, dataset: str, feature: str, model: str) -> list:
    """All saved runs (one per seed) of one model on one dataset and feature."""
    return [v for k, v in results.items() if k.startswith(f"{dataset}|{feature}|{model}|")]


def summary_table(results: dict, dataset: str, feature: str, models: list) -> pd.DataFrame:
    """Accuracy and macro-F1 (%), mean and standard deviation over seeds, per model."""
    rows = []
    for m in models:
        runs = runs_of(results, dataset, feature, m)
        if not runs:
            continue
        acc = 100 * np.array([r["accuracy"] for r in runs])
        f1 = 100 * np.array([r["macro_f1"] for r in runs])
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
        rows.append({"model": m, "seeds": len(runs), "acc_mean": acc.mean(), "acc_std": sd(acc),
                     "f1_mean": f1.mean(), "f1_std": sd(f1)})
    return pd.DataFrame(rows)


def significance_table(results: dict, dataset: str, feature: str, models: list, reference: str) -> pd.DataFrame:
    """Welch's t-test (unequal variances) of the reference model against every other model.

    Reports the difference in mean accuracy and macro-F1 (reference minus other,
    in percentage points), the p-values and Cohen's d. With only 3 seeds per
    model the tests have little power, so p-values near 0.05 should be read with care.
    """
    ref = runs_of(results, dataset, feature, reference)
    rows = []
    for m in models:
        if m == reference:
            continue
        other = runs_of(results, dataset, feature, m)
        if len(ref) < 2 or len(other) < 2:
            continue
        row = {"reference": reference, "vs": m}
        for metric in ("accuracy", "macro_f1"):
            a = 100 * np.array([r[metric] for r in ref])
            b = 100 * np.array([r[metric] for r in other])
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            row[f"{metric}_diff"] = a.mean() - b.mean()
            row[f"{metric}_p"] = stats.ttest_ind(a, b, equal_var=False).pvalue
            row[f"{metric}_cohens_d"] = (a.mean() - b.mean()) / pooled if pooled > 0 else np.inf
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_table(results: dict, dataset: str, feature: str, models: list) -> pd.DataFrame:
    """Per-class test F1 (%), averaged over seeds, with each class's test-set size.

    The class size comes from the confusion matrix (row sums = test nodes per
    class), so small classes can be compared with large ones.
    """
    rows = {}
    for m in models:
        runs = runs_of(results, dataset, feature, m)
        if not runs:
            continue
        for cls in runs[0]["classes"]:
            vals = [r["per_class_f1"][str(cls)] for r in runs]
            rows.setdefault(cls, {})[m] = 100 * float(np.mean(vals))
        cm = np.array(runs[0]["confusion_matrix"])
        for cls, size in zip(runs[0]["classes"], cm.sum(1)):
            rows[cls]["test_nodes"] = int(size)
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("class").reset_index()
    return df.sort_values("test_nodes", ascending=False).reset_index(drop=True)


def efficiency_table(results: dict, dataset: str, feature: str, models: list) -> pd.DataFrame:
    """Parameters, training time per epoch, inference time per node and peak GPU memory (means over seeds)."""
    rows = []
    for m in models:
        runs = runs_of(results, dataset, feature, m)
        if not runs:
            continue
        rows.append({"model": m, "parameters": runs[0]["parameters"],
                     "train_s_per_epoch": float(np.mean([r["epoch_time_s"] for r in runs])),
                     "inference_us_per_node": float(np.mean([r["inference_us_per_node"] for r in runs])),
                     "peak_gpu_gb": float(np.mean([r["peak_memory_gb"] for r in runs]))})
    return pd.DataFrame(rows)


def published_comparison(summary: pd.DataFrame, dataset: str, feature: str) -> pd.DataFrame:
    """Our models' accuracy against the best published MM-Graph result for the same setting.

    Returns, per model, the absolute gain (percentage points) and the relative
    improvement (%) over the best published model. Note: the published numbers
    were obtained with the benchmark's own evaluation code; ours select the epoch
    on validation data only, which is the stricter protocol.
    """
    pub = PUBLISHED.get((dataset, feature))
    if pub is None or summary.empty:
        return pd.DataFrame()
    best_name, best_acc = max(pub.items(), key=lambda kv: kv[1])
    out = summary[["model", "acc_mean"]].copy()
    out["best_published"] = f"{best_name} ({best_acc:.2f})"
    out["gain_points"] = out["acc_mean"] - best_acc
    out["relative_improvement_pct"] = 100 * (out["acc_mean"] - best_acc) / best_acc
    return out


def to_latex_summary(summary: pd.DataFrame, caption: str, label: str) -> str:
    """LaTeX table of accuracy and macro-F1 (mean +/- std), best values in bold."""
    best_acc, best_f1 = summary["acc_mean"].max(), summary["f1_mean"].max()
    lines = [r"\begin{table}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             r"\begin{tabular}{lcc}", r"\hline", r"Model & Accuracy (\%) & Macro-F1 (\%) \\", r"\hline"]
    for _, r in summary.iterrows():
        acc = f"{r.acc_mean:.2f} $\\pm$ {r.acc_std:.2f}"
        f1 = f"{r.f1_mean:.2f} $\\pm$ {r.f1_std:.2f}"
        acc = rf"\textbf{{{acc}}}" if np.isclose(r.acc_mean, best_acc) else acc
        f1 = rf"\textbf{{{f1}}}" if np.isclose(r.f1_mean, best_f1) else f1
        lines.append(f"{MODEL_LABELS.get(r.model, r.model)} & {acc} & {f1} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)
