#------------------------------------------------------------------------------#
# data.py -- loading, validating, cleaning and preprocessing the node-          #
# classification datasets: MM-Graph (Ele-Fashion, Goodreads-NC) and MAGB        #
# (Movies, Toys, Grocery, Reddit-S, Reddit-M; converted with                    #
# scripts/convert_magb.py into the same file layout).                           #
#                                                                              #
# Pipeline (Fig. 6 of the report, steps 1-4):                                   #
#   1. load the raw benchmark files                                             #
#   2. validate them (splits disjoint, labels valid, features finite, ...)      #
#   3. clean the graph (remove self-loops and duplicate edges, undirected)      #
#   4. preprocess features (L2-normalize the text and image parts separately)   #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Dataset loading, validation, cleaning and preprocessing."""
import json
import os
from typing import Dict, List, NamedTuple

import dgl
import numpy as np
import torch
import torch.nn.functional as F

from .config import Config

# Feature file of each encoder pair. Every file stores, per node, the text
# embedding followed by the image embedding (text part first).
#   MM-Graph pairs: text and image parts have equal width.
#   MAGB pairs: widths differ; the text width is stored in feature_dims.json.
FEATURE_FILES = {
    "clip": "clip_feat.pt",
    "imagebind": "imagebind_feat.pt",
    "t5vit": "t5vit_feat.pt",
    "t5dino": "t5dino_feat.pt",
    "llama-clip": "llama-clip_feat.pt",               # Llama 3.1 8B + CLIP ViT-L/14
    "qwen2vl": "qwen2vl_feat.pt",                     # Qwen2-VL 7B text + visual
    "roberta-convnext": "roberta-convnext_feat.pt",   # RoBERTa-base + ConvNeXt-V2
}
DATASETS = ("ele-fashion", "books-nc", "movies", "toys", "grocery", "reddit-s", "reddit-m")
SPLIT_KEYS = ("train_idx", "val_idx", "test_idx")


class GraphData(NamedTuple):
    """A dataset ready for training.

    Attributes:
        graph: DGL graph on the target device with node data ``feat`` and ``label``.
        splits: node ids of the train / validation / test sets (on the device).
        num_classes: number of classes among labeled nodes.
        text_dim: width of the text part of each feature vector.
    """
    graph: dgl.DGLGraph
    splits: Dict[str, torch.Tensor]
    num_classes: int
    text_dim: int


def _to_numpy(x) -> np.ndarray:
    """Convert a tensor, list or array loaded from a .pt file to a numpy array."""
    if hasattr(x, "numpy"):
        x = x.float() if x.is_floating_point() else x
        x = x.numpy()
    return np.asarray(x)


def text_width(root: str, feature: str, total_dim: int) -> int:
    """Width of the text part of a feature file.

    Read from ``feature_dims.json`` when the dataset folder has one (MAGB),
    otherwise half of the feature width (MM-Graph, equal halves).

    Args:
        root: dataset folder.
        feature: encoder pair.
        total_dim: width of the whole feature vector.

    Returns:
        The number of leading columns that hold the text embedding.
    """
    path = os.path.join(root, "feature_dims.json")
    if os.path.exists(path):
        with open(path) as f:
            dims = json.load(f)
        if feature in dims:
            return int(dims[feature])
    return total_dim // 2


def load_raw(data_dir: str, name: str, feature: str) -> Dict[str, np.ndarray]:
    """Load the raw benchmark files of one dataset, without any cleaning.

    Args:
        data_dir: folder containing the dataset folders.
        name: dataset folder name, one of ``DATASETS``.
        feature: encoder pair, one of the keys of ``FEATURE_FILES``.

    Returns:
        A dict with ``edges`` (E x 2), ``labels`` (N), the three split arrays,
        ``feat`` (N x D, float32) and ``text_dim`` (int).
    """
    root = os.path.join(data_dir, name)
    edges = _to_numpy(torch.load(os.path.join(root, "nc_edges-nodeid.pt"))).astype(np.int64)
    if edges.shape[0] == 2 and edges.shape[1] != 2:          # accept a 2 x E layout too
        edges = edges.T
    labels = _to_numpy(torch.load(os.path.join(root, "labels-w-missing.pt"))).astype(np.int64)
    split = torch.load(os.path.join(root, "split.pt"))
    feat = _to_numpy(torch.load(os.path.join(root, FEATURE_FILES[feature]), map_location="cpu"))
    raw = {"edges": edges, "labels": labels, "feat": feat.astype(np.float32),
           "text_dim": text_width(root, feature, feat.shape[1])}
    for k in SPLIT_KEYS:
        raw[k] = _to_numpy(split[k]).astype(np.int64)
    return raw


def validate(raw: Dict[str, np.ndarray]) -> List[dict]:
    """Run data-quality checks on the raw files (Section III-B of the report).

    Checks that the splits are mutually exclusive and valid, that every split
    node is labeled, that edges point to existing nodes, and that the features
    contain no NaN, infinite or all-zero vectors. It also reports classes that
    are missing from a split (possible with MAGB's non-stratified split).

    Args:
        raw: output of :func:`load_raw`.

    Returns:
        A list of dicts with keys ``check``, ``result`` and ``ok`` (True, False,
        or None for purely informative entries).
    """
    n = len(raw["labels"])
    tr, va, te = (raw[k] for k in SPLIT_KEYS)
    rows = []

    def add(check, result, ok=None):
        rows.append({"check": check, "result": result, "ok": ok})

    # splits: disjoint, no repeats, valid indices, labeled
    for (a, b, name) in ((tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")):
        overlap = len(np.intersect1d(a, b))
        add(f"{name} overlap (nodes)", overlap, overlap == 0)
    repeats = sum(len(s) - len(np.unique(s)) for s in (tr, va, te))
    add("repeated nodes inside a split", repeats, repeats == 0)
    idx = np.concatenate([tr, va, te])
    add("split indices within [0, N)", f"{idx.min()}..{idx.max()} of {n}", idx.min() >= 0 and idx.max() < n)
    add("split ratio train/val/test (%)", "/".join(f"{100 * len(s) / len(idx):.0f}" for s in (tr, va, te)))
    add("nodes outside all splits (not used for training/evaluation)", int(n - len(np.unique(idx))))

    # classes: every class seen in training must be present in validation and test
    train_classes = set(np.unique(raw["labels"][tr]).tolist())
    for split_name, s in (("validation", va), ("test", te)):
        missing = sorted(train_classes - set(np.unique(raw["labels"][s]).tolist()))
        add(f"training classes missing from {split_name}", missing if missing else "none")

    # edges: valid endpoints, self-loops, duplicates
    u, v = raw["edges"][:, 0], raw["edges"][:, 1]
    bad = int(((u < 0) | (u >= n) | (v < 0) | (v >= n)).sum())
    add("edge endpoints outside [0, N)", bad, bad == 0)
    add("edges in file", len(u))
    add("self-loops (removed during cleaning)", int((u == v).sum()))

    # features: shape and finite values
    x = raw["feat"]
    t = int(raw.get("text_dim", x.shape[1] // 2))
    add("feature rows equal number of nodes", f"{x.shape[0]} x {x.shape[1]}", x.shape[0] == n)
    add("text / image width", f"{t} / {x.shape[1] - t}", 0 < t < x.shape[1])
    bad_vals = int((~np.isfinite(x)).sum())
    add("NaN or infinite feature values", bad_vals, bad_vals == 0)
    zeros = int((np.abs(x[:, :t]).sum(1) == 0).sum() + (np.abs(x[:, t:]).sum(1) == 0).sum())
    add("all-zero text or image vectors", zeros, zeros == 0)
    return rows


def clean_edges(edges: np.ndarray, n: int) -> np.ndarray:
    """Remove self-loops and duplicate edges, and return each undirected edge once.

    Duplicates include an edge stored in both directions, (u, v) and (v, u).

    Args:
        edges: raw edge list, shape (E, 2).
        n: number of nodes.

    Returns:
        Unique undirected edges, shape (E_clean, 2), with u < v.
    """
    u, v = edges[:, 0], edges[:, 1]
    keep = u != v                                           # drop self-loops
    a, b = np.minimum(u[keep], v[keep]), np.maximum(u[keep], v[keep])
    key = np.unique(a * n + b)                              # one id per unordered pair
    return np.stack([key // n, key % n], axis=1)


def normalize_per_modality(feat: np.ndarray, text_dim: int) -> np.ndarray:
    """L2-normalize the text part and the image part of every feature vector separately.

    The EDA (Fig. 4) showed that the two parts differ in scale by up to 100x
    (ImageBind), so without this step one modality would dominate.

    Args:
        feat: features, shape (N, D), text part first.
        text_dim: width of the text part.

    Returns:
        Normalized features with each part of unit length.
    """
    x = torch.from_numpy(feat)
    x = torch.cat([F.normalize(x[:, :text_dim], dim=1), F.normalize(x[:, text_dim:], dim=1)], dim=1)
    return x.numpy()


def load_dataset(cfg: Config, verbose: bool = True) -> GraphData:
    """Load, validate, clean and preprocess one dataset (steps 1-4 of the pipeline).

    Args:
        cfg: configuration; uses ``data_dir``, ``dataset``, ``feature``,
            ``fp16_features`` and ``device``.
        verbose: print a short summary and any failed validation check.

    Returns:
        A :class:`GraphData` with a bidirected graph on ``cfg.device``.

    Raises:
        ValueError: if a validation check fails.
    """
    raw = load_raw(cfg.data_dir, cfg.dataset, cfg.feature)
    n = len(raw["labels"])

    # 2. validation: stop early if the data is broken
    checks = validate(raw)
    failed = [r for r in checks if r["ok"] is False]
    if failed:
        raise ValueError(f"Data validation failed: {failed}")
    if verbose:
        for r in checks:
            if r["check"].startswith("training classes missing") and r["result"] != "none":
                print(f"  note: {r['check']}: {r['result']}")

    # 3. cleaning: unique undirected edges, then both directions for message passing
    #    (MAGB stores each edge once; MM-Graph sometimes twice; both end up the same)
    und = clean_edges(raw["edges"], n)
    src = np.concatenate([und[:, 0], und[:, 1]])
    dst = np.concatenate([und[:, 1], und[:, 0]])
    g = dgl.graph((torch.from_numpy(src), torch.from_numpy(dst)), num_nodes=n)

    # 4. preprocessing: per-modality L2 normalization
    text_dim = int(raw["text_dim"])
    feat = torch.from_numpy(normalize_per_modality(raw["feat"], text_dim))
    g.ndata["feat"] = feat.half() if cfg.fp16_features else feat
    g.ndata["label"] = torch.from_numpy(raw["labels"])
    g = g.to(cfg.device)

    splits = {k: torch.from_numpy(raw[k]).to(cfg.device) for k in SPLIT_KEYS}
    # classes = labels that occur in the splits (Goodreads-NC uses value 10 for
    # unlabeled books outside the splits; Ele-Fashion never uses class 5)
    used = np.concatenate([raw["labels"][raw[k]] for k in SPLIT_KEYS])
    num_classes = int(used.max()) + 1

    if verbose:
        print(f"{cfg.dataset} [{cfg.feature}]: {n:,} nodes | {len(und):,} undirected edges | "
              f"{len(np.unique(used))} classes present (ids 0..{num_classes - 1}) | "
              f"text/image {text_dim}/{raw['feat'].shape[1] - text_dim} | "
              f"train/val/test {len(raw['train_idx']):,}/{len(raw['val_idx']):,}/{len(raw['test_idx']):,}")
    return GraphData(g, splits, num_classes, text_dim)
