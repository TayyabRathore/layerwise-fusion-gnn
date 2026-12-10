"""Dataset properties that may explain WHEN each fusion position wins.

Step 1 (GPU job, a few minutes per dataset/encoder pair):
    python scripts/dataset_properties.py measure
  For every dataset/encoder pair in results/final it measures, on our own data and splits:
    * graph: nodes, undirected edges, average degree, classes
    * homophily: edge homophily and class-adjusted homophily (Platonov et al., 2023)
    * modality strength: test accuracy of a linear probe (softmax regression, weight
      decay chosen on validation) on text only, image only and both
    * graph benefit: the same probes on 1-hop smoothed features (mean of node + neighbours)
  -> results/dataset_properties.csv

Step 2 (CPU, seconds):
    python scripts/dataset_properties.py analyze
  Joins the properties with results/final_summary.csv (from collect_final.py), computes the
  advantage of layer-wise fusion over early fusion (sage) and late fusion, and prints the
  Spearman correlation of these advantages with every property.
  -> results/fusion_vs_properties.csv
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


# ----------------------------------------------------------------------------- measure
def homophily(src, dst, labels):
    import torch
    keep = (labels[src] >= 0) & (labels[dst] >= 0)
    s, d = src[keep], dst[keep]
    same = (labels[s] == labels[d]).float()
    h_edge = same.mean().item()
    # class-adjusted homophily: correct for the agreement expected from degree-weighted class sizes
    k = int(labels.max()) + 1
    deg_per_class = torch.bincount(labels[s], minlength=k).float()
    p = deg_per_class / deg_per_class.sum()
    expected = (p ** 2).sum().item()
    return h_edge, (h_edge - expected) / (1 - expected)


def linear_probe(x, y, splits, num_classes, device, epochs=300):
    """Test accuracy of softmax regression; weight decay chosen on validation accuracy."""
    import torch
    import torch.nn.functional as F
    x = x.to(device)
    y = y.to(device)
    tr, va, te = (splits[k].to(device) for k in ("train_idx", "val_idx", "test_idx"))
    best = (-1.0, 0.0)
    for wd in (0.0, 1e-5, 1e-4, 1e-3):
        torch.manual_seed(0)
        w = torch.nn.Linear(x.shape[1], num_classes).to(device)
        opt = torch.optim.Adam(w.parameters(), lr=1e-2, weight_decay=wd)
        best_val, test_at_best = -1.0, 0.0
        for epoch in range(epochs):
            opt.zero_grad()
            F.cross_entropy(w(x[tr]), y[tr]).backward()
            opt.step()
            if epoch % 10 == 9:
                with torch.no_grad():
                    pred = w(x).argmax(1)
                    val = (pred[va] == y[va]).float().mean().item()
                    if val > best_val:
                        best_val, test_at_best = val, (pred[te] == y[te]).float().mean().item()
        if best_val > best[0]:
            best = (best_val, test_at_best)
    return 100 * best[1]


def measure(a):
    import torch
    import dgl.function as fn
    from src.config import Config
    from src.data import load_dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = sorted({tuple(Path(p).name.split("_")[:2]) for p in glob.glob(str(REPO / "results/final/*_*_*"))})
    if a.only:
        pairs = [p for p in pairs if p[0] in a.only]
    out_path = REPO / "results/dataset_properties.csv"
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for dataset, feature in pairs:
        if any(r["dataset"] == dataset and r["feature"] == feature for r in rows):
            continue
        cfg = Config(dataset=dataset, feature=feature, data_dir=a.data_dir, device="cpu")
        data = load_dataset(cfg)
        g = data.graph
        labels = g.ndata["label"].long()
        x = g.ndata["feat"].float()
        src, dst = g.edges()
        h_edge, h_adj = homophily(src, dst, labels)

        g.ndata["x"] = x
        g.update_all(fn.copy_u("x", "m"), fn.sum("m", "s"))
        deg = g.in_degrees().float().unsqueeze(1)
        x_smooth = (x + g.ndata.pop("s")) / (deg + 1)
        del g.ndata["x"]

        td = data.text_dim
        splits = {k: torch.as_tensor(v).long() for k, v in data.splits.items()}
        row = {"dataset": dataset, "feature": feature, "nodes": g.num_nodes(),
               "edges_undirected": g.num_edges() // 2, "avg_degree": g.num_edges() / g.num_nodes(),
               "classes": data.num_classes, "train_nodes": len(splits["train_idx"]),
               "homophily_edge": h_edge, "homophily_adjusted": h_adj}
        for name, feats in (("raw", x), ("smooth", x_smooth)):
            for part, cols in (("text", slice(0, td)), ("image", slice(td, None)), ("both", slice(None))):
                row[f"probe_{part}_{name}"] = linear_probe(feats[:, cols], labels, splits, data.num_classes, device)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"wrote {out_path}")


# ----------------------------------------------------------------------------- analyze
def analyze(a):
    from scipy.stats import spearmanr
    props = pd.read_csv(REPO / "results/dataset_properties.csv")
    summ = pd.read_csv(REPO / "results/final_summary.csv")
    acc = summ.pivot_table(index=["dataset", "feature"], columns="model", values="accuracy_mean").reset_index()
    df = props.merge(acc, on=["dataset", "feature"])

    # derived properties
    df["text_minus_image"] = df.probe_text_raw - df.probe_image_raw
    df["weaker_modality"] = df[["probe_text_raw", "probe_image_raw"]].min(axis=1)
    df["complementarity"] = df.probe_both_raw - df[["probe_text_raw", "probe_image_raw"]].max(axis=1)
    df["graph_gain"] = df.probe_both_smooth - df.probe_both_raw
    df["graph_gain_text"] = df.probe_text_smooth - df.probe_text_raw
    df["graph_gain_image"] = df.probe_image_smooth - df.probe_image_raw
    df["log_nodes"] = np.log10(df.nodes)

    # advantages of layer-wise fusion (accuracy points)
    targets = {"fusion_minus_sage": ("fusion", "sage"), "fusion_minus_late": ("fusion", "late")}
    for extra in ("fusion-first", "fusion-last"):
        if extra in df:
            targets[f"fusion_minus_{extra.split('-')[1]}"] = ("fusion", extra)
    for name, (a_, b_) in targets.items():
        df[name] = df[a_] - df[b_]

    properties = ["homophily_edge", "homophily_adjusted", "probe_text_raw", "probe_image_raw",
                  "probe_both_raw", "text_minus_image", "weaker_modality", "complementarity",
                  "graph_gain", "graph_gain_text", "graph_gain_image", "log_nodes", "avg_degree", "classes"]
    pd.set_option("display.width", 250)
    print("\nPer dataset/encoder pair (accuracy points):")
    show = ["dataset", "feature", "homophily_adjusted", "probe_text_raw", "probe_image_raw",
            "complementarity", "graph_gain"] + list(targets)
    print(df[show].round(2).to_string(index=False))

    print(f"\nSpearman correlation over {len(df)} pairs (rho, p); pairs of one dataset are not independent")
    corr = []
    for t in targets:
        for prop in properties:
            rho, p = spearmanr(df[prop], df[t])
            corr.append({"advantage": t, "property": prop, "rho": rho, "p": p})
    corr = pd.DataFrame(corr)
    print(corr.pivot_table(index="property", columns="advantage", values="rho").round(2).to_string())
    df.to_csv(REPO / "results/fusion_vs_properties.csv", index=False)
    corr.to_csv(REPO / "results/fusion_vs_properties_corr.csv", index=False)
    print("\nwrote results/fusion_vs_properties.csv and results/fusion_vs_properties_corr.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["measure", "analyze"])
    p.add_argument("--data-dir", default=os.path.expanduser("~/scratch/mmgraph/data"))
    p.add_argument("--only", nargs="*", help="measure only these datasets")
    a = p.parse_args()
    measure(a) if a.step == "measure" else analyze(a)


if __name__ == "__main__":
    main()
