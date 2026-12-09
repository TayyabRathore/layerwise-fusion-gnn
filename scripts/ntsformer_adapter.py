"""Run the official NTSFormer code (Hu et al., AAAI 2026) inside our benchmark protocol.

The model and training code are imported unchanged from a separate clone of
https://github.com/CrawlScript/NTSFormer (GPL-3.0; not copied into this repository).
This adapter only replaces their data loading:
  * our datasets, encoder pairs and fixed splits (instead of their re-split),
  * the normal transductive setting: no isolated val/test nodes, no removed modalities
    ("--setting coldstart" keeps their original protocol, for a sanity check),
  * the same 20-trial random search with validation-only selection as all other models.

Modes
  run    one training run (one seed, given hyper-parameters); called by the other two modes
  sweep  20 trials on seed 0, best by validation accuracy -> results/sweeps/<d>_<f>_ntsformer.json
  final  best sweep configuration on seeds 0-4 -> results/final/<d>_<f>_ntsformer/results.json

Examples
  python scripts/ntsformer_adapter.py sweep --dataset movies --feature llama-clip
  python scripts/ntsformer_adapter.py final --dataset movies --feature llama-clip
"""
import argparse
import dataclasses
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_NTS_DIR = Path.home() / "projects/def-akilan/trathore/NTSFormer"
DEFAULT_DATA_DIR = Path.home() / "scratch/mmgraph/data"

# hyper-parameters of the authors' run_ntsformer.sh (trial 0 of every sweep)
AUTHOR_DEFAULTS = {"lr": 2e-3, "global_drop_rate": 0.5, "input_drop_rate": 0.2,
                   "pre_k": 2, "model_scale": 1.0}
FIXED_ARGS = ["--group_drop_rate", "0.1", "--global_input_drop_rate", "0.1",
              "--num_tf_layers", "1", "--lr_decay_power", "1.0", "--num_heads", "2"]
# search space, matched to the one of our own models (run_sweep.py):
# lr 3e-4..3e-3, dropout 0.2..0.6, 2-3 hops/layers, hidden width x0.5 / x1 / x2 (64 / 128 / 256)
SPACE = {"global_drop_rate": [0.2, 0.3, 0.4, 0.5, 0.6],
         "input_drop_rate": [0.1, 0.2, 0.3],
         "pre_k": [2, 3],
         "model_scale": [0.5, 1.0, 2.0]}


# ----------------------------------------------------------------------------- data
def load_our_data(data_dir, dataset, feature):
    """Graph, features, labels and split exactly as our own models see them."""
    import torch
    root = Path(data_dir) / dataset

    sys.path.insert(0, str(REPO))
    try:
        from src.data import FEATURE_FILES, text_width
    except Exception:
        FEATURE_FILES, text_width = {}, None
    name = FEATURE_FILES.get(feature, f"{feature}_feat.pt")
    if not str(name).endswith(".pt"):
        name = f"{name}_feat.pt"
    features = torch.as_tensor(torch.load(root / name, map_location="cpu")).float()
    num_nodes, total_dim = features.shape

    t_channels = None
    if text_width is not None:
        for arg in (root, data_dir):
            try:
                t_channels = int(text_width(arg, feature, total_dim))
                break
            except Exception:
                pass
    if t_channels is None:
        t_channels = total_dim // 2

    edges = torch.as_tensor(torch.load(root / "nc_edges-nodeid.pt", map_location="cpu")).long()
    if edges.dim() == 2 and edges.size(0) == 2 and edges.size(1) != 2:
        edges = edges.t()

    labels = torch.as_tensor(torch.load(root / "labels-w-missing.pt", map_location="cpu"))
    if labels.is_floating_point():
        labels = torch.nan_to_num(labels, nan=-1.0)
    labels = labels.long()

    split = torch.load(root / "split.pt", map_location="cpu")
    pick = lambda *keys: torch.as_tensor(next(split[k] for k in keys if k in split)).long()
    index = [pick("train_idx", "train"), pick("val_idx", "valid", "val"), pick("test_idx", "test")]
    dropped = [int((labels[i] < 0).sum()) for i in index]
    index = [i[labels[i] >= 0] for i in index]

    print(f"[adapter] {dataset}/{feature}: {num_nodes} nodes, {edges.size(0)} stored edges, "
          f"text/image {t_channels}/{total_dim - t_channels}, "
          f"train/val/test {[len(i) for i in index]}, unlabelled dropped {dropped}", flush=True)
    return edges, features, labels, index, (t_channels, total_dim - t_channels)


# ----------------------------------------------------------------------------- run mode
def stub_unused_imports():
    """Their load_data.py imports ogb, gensim and MM-Graph at module level. Only their
    own loaders use them, and those are replaced below, so empty stand-ins suffice."""
    for mod, attrs in {"ogb": [], "ogb.nodeproppred": ["DglNodePropPredDataset"],
                       "ogb.linkproppred": ["DglLinkPropPredDataset"],
                       "gensim": [], "gensim.models": ["Word2Vec"],
                       "mmgraph": [], "mmgraph.nc": [],
                       "mmgraph.nc.nc_dataset": ["NodeClassificationDataset",
                                                 "NodeClassificationEvaluator",
                                                 "MyNodeClassificationDataset"]}.items():
        if mod in sys.modules:
            continue
        try:
            __import__(mod)
        except Exception:
            stub = types.ModuleType(mod)
            for a in attrs:
                setattr(stub, a, None)
            sys.modules[mod] = stub


def run_once(a, overrides):
    import torch
    import dgl
    sys.path.insert(0, str(a.nts_dir))
    stub_unused_imports()
    import coldgnn.datasets.load_data as nts_data
    import coldgnn.configs.coldgnn_default_config as nts_config

    edges, features, labels, (tr, va, te), channels = load_our_data(a.data_dir, a.dataset, a.feature)

    def our_load_dgl_data(dataset_name, use_pre_train=False, device="cpu", config_name=None):
        g = dgl.graph((edges[:, 0], edges[:, 1]), num_nodes=features.size(0))
        # the same graph preprocessing as their load_dgl_data
        g = dgl.add_self_loop(dgl.to_simple(dgl.add_reverse_edges(dgl.remove_self_loop(g))))
        n = g.num_nodes()
        masks = []
        for idx in (tr, va, te):
            m = torch.zeros(n, dtype=torch.bool)
            m[idx] = True
            masks.append(m)
        num_classes = int(labels.max()) + 1
        return (g, features.clone(), labels.to(device), num_classes, False,
                (tr, va, te), tuple(masks), channels)

    original_update = nts_data.update_graph_or_config_or_split

    def normal_update(args, g, config, features, labels, train_index, valid_index, test_index,
                      train_mask, valid_mask, test_mask, t_channels, v_channels):
        if config.model_scale != 1.0:  # their version of this step raises an error
            s = config.model_scale
            config.feat_proj_units_list = [int(x * s) for x in config.feat_proj_units_list]
            config.ff_units_list = [int(x * s) for x in config.ff_units_list]
            config.global_units_list = [int(x * s) for x in config.global_units_list]
        empty = torch.empty(0, dtype=torch.long)
        return (g, config, features, labels, train_index, valid_index, test_index,
                train_mask, valid_mask, test_mask,
                (empty, empty, valid_index), (empty, empty, test_index))

    # Their released configs for ele-fashion and books-nc still pass keys that are no longer
    # fields of ColdGNNConfig (num_clusters, ema_alpha, gl_drop_rate). The model never reads
    # them, so they are kept as plain attributes instead of raising a TypeError.
    base_cls = nts_config.ColdGNNConfig
    known = {f.name for f in dataclasses.fields(base_cls)}

    class TolerantConfig(base_cls):
        def __init__(self, *args, **kwargs):
            extra = {k: kwargs.pop(k) for k in list(kwargs) if k not in known}
            super().__init__(*args, **kwargs)
            for k, v in extra.items():
                setattr(self, k, v)
            if extra:
                print(f"[adapter] unused keys in their config, kept as attributes: {extra}", flush=True)

    # main_ntsformer.py builds its command-line options from this class: keep the field list
    TolerantConfig.__annotations__ = dict(base_cls.__annotations__)
    TolerantConfig.__name__ = TolerantConfig.__qualname__ = base_cls.__name__
    nts_config.ColdGNNConfig = TolerantConfig
    original_config = nts_config.load_coldgnn_default_config

    def config_for(dataset_name, *args, **kwargs):
        # they ship configs for ele-fashion, books-nc and Movies; the MAGB datasets use the Movies one
        name = dataset_name if dataset_name in ("ele-fashion", "books-nc") else "magb-movies"
        return original_config(name, *args, **kwargs)

    nts_data.load_dgl_data = our_load_dgl_data
    nts_config.load_coldgnn_default_config = config_for
    if a.setting == "normal":
        nts_data.update_graph_or_config_or_split = normal_update
        split_args = ["--split_mode", "official"]
    else:
        nts_data.update_graph_or_config_or_split = original_update
        split_args = ["--split_mode", "official_uniform", "--split_ratios", "0.2,0.1,0.1",
                      "--isolate_val_test", "True", "--mm_miss_split_ratio", "0.3333,0.3333"]

    params = {**AUTHOR_DEFAULTS, **overrides}
    epoch_args = []
    if a.num_epochs:   # replaces their per-dataset schedule (e.g. only 50 epochs for books-nc)
        epoch_args = ["--num_epochs", str(a.num_epochs), "--patience", str(a.num_epochs)]
    out_dir = tempfile.mkdtemp(prefix="nts-")
    sys.argv = (["main_ntsformer.py", "--dataset", a.dataset, "--seed", str(a.seed), "--gpu", "0",
                 "--model_name", "ntsformer", "--output_dir", out_dir] + FIXED_ARGS + split_args + epoch_args
                + sum([[f"--{k}", str(v)] for k, v in params.items()], []))
    print("[adapter]", " ".join(sys.argv[1:]), flush=True)

    cwd = os.getcwd()
    os.chdir(a.nts_dir)
    try:
        runpy.run_path(str(Path(a.nts_dir) / "main_ntsformer.py"), run_name="__main__")
    except SystemExit:
        pass  # their script ends with exit()
    finally:
        os.chdir(cwd)

    result_files = [f for f in os.listdir(out_dir) if f.endswith(".json")]
    if not result_files:
        raise SystemExit(f"NTSFormer wrote no result file in {out_dir}")
    with open(os.path.join(out_dir, result_files[0])) as f:
        res = json.loads(f.readline())
    result = {"accuracy": res["accuracy"], "macro_f1": res["f1_macro"],
              "val_accuracy": res["val_accuracy"], "val_macro_f1": res["val_f1_macro"],
              "best_epoch": res["early_stop_epoch"], "params": params, "setting": a.setting}
    print("[adapter] result", json.dumps(result), flush=True)
    with open(a.json_out, "w") as f:
        json.dump(result, f)


# ----------------------------------------------------------------------------- sweep / final
def call_run(a, seed, params, setting="normal"):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out = tmp.name
    cmd = [sys.executable, "-u", __file__, "run", "--dataset", a.dataset, "--feature", a.feature,
           "--seed", str(seed), "--setting", setting, "--json-out", out,
           "--nts-dir", str(a.nts_dir), "--data-dir", str(a.data_dir),
           "--params", json.dumps(params)]
    if a.num_epochs:
        cmd += ["--num-epochs", str(a.num_epochs)]
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    subprocess.run(cmd, check=True, env=env)
    with open(out) as f:
        return json.load(f)


def sample_trials(n, search_seed):
    import numpy as np
    rng = np.random.default_rng(search_seed)
    trials = [dict(AUTHOR_DEFAULTS)]
    while len(trials) < n:
        t = {"lr": float(math.exp(rng.uniform(math.log(3e-4), math.log(3e-3))))}
        for k, values in SPACE.items():
            t[k] = values[int(rng.integers(len(values)))]
        trials.append(t)
    return trials


def sweep(a):
    path = REPO / "results/sweeps" / f"{a.dataset}_{a.feature}_ntsformer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = json.load(open(path)) if path.exists() else {
        "meta": {"dataset": a.dataset, "feature": a.feature, "model": "ntsformer",
                 "trials": a.trials, "search_seed": a.search_seed, "seed": 0,
                 "selection": "validation accuracy", "num_epochs": a.num_epochs or "authors' default"},
        "trials": []}
    for i, params in enumerate(sample_trials(a.trials, a.search_seed)):
        if i < len(state["trials"]):
            continue  # resume
        try:
            r = call_run(a, 0, params)
        except subprocess.CalledProcessError:
            if i == 0:   # the authors' own setting must run; otherwise something is wrong
                raise
            # e.g. a configuration that does not fit in GPU memory: recorded as failed
            state["trials"].append({"trial": i, "params": params, "val_accuracy": None,
                                    "error": "run failed (see log; usually out of GPU memory)"})
            json.dump(state, open(path, "w"), indent=1)
            print(f"[sweep] trial {i}: FAILED  {params}", flush=True)
            continue
        state["trials"].append({"trial": i, "params": params, "val_accuracy": r["val_accuracy"],
                                "val_macro_f1": r["val_macro_f1"], "best_epoch": r["best_epoch"]})
        json.dump(state, open(path, "w"), indent=1)
        print(f"[sweep] trial {i}: val {r['val_accuracy']:.4f}  {params}", flush=True)
    ok = [t for t in state["trials"] if t["val_accuracy"] is not None]
    state["best"] = max(ok, key=lambda t: t["val_accuracy"])
    json.dump(state, open(path, "w"), indent=1)
    print("[sweep] best", state["best"], flush=True)


def final(a):
    sweep_path = REPO / "results/sweeps" / f"{a.dataset}_{a.feature}_ntsformer.json"
    best = json.load(open(sweep_path))["best"]["params"]
    out_dir = REPO / "results/final" / f"{a.dataset}_{a.feature}_ntsformer"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.json"
    results = json.load(open(path)) if path.exists() else {}
    for seed in a.seeds:
        key = f"{a.dataset}|{a.feature}|ntsformer|seed{seed}"
        if key in results:
            continue
        r = call_run(a, seed, best)
        results[key] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                        "val_accuracy": r["val_accuracy"], "best_epoch": r["best_epoch"],
                        "params": best}
        json.dump(results, open(path, "w"), indent=1)
        print(f"[final] seed {seed}: test acc {r['accuracy']:.4f}  macro-F1 {r['macro_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["run", "sweep", "final"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--feature", required=True)
    p.add_argument("--nts-dir", type=Path, default=DEFAULT_NTS_DIR)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--search-seed", type=int, default=0)
    p.add_argument("--setting", choices=["normal", "coldstart"], default="normal")
    p.add_argument("--num-epochs", type=int, default=None,
                   help="training epochs (default: the authors' schedule for the dataset)")
    p.add_argument("--params", default="{}", help="JSON dict of hyper-parameters (run mode)")
    p.add_argument("--json-out", default="ntsformer_result.json")
    a = p.parse_args()
    if a.mode == "run":
        run_once(a, json.loads(a.params))
    elif a.mode == "sweep":
        sweep(a)
    else:
        final(a)


if __name__ == "__main__":
    main()
