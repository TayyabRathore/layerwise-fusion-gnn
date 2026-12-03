#------------------------------------------------------------------------------#
# convert_magb.py -- convert the MAGB node-classification datasets (Movies,     #
# Toys, Grocery, Reddit-S, Reddit-M) into the same file layout as the MM-Graph  #
# datasets, so that src/data.py loads all seven datasets the same way.          #
#                                                                              #
# Output per dataset (in <out-dir>/<name>/):                                    #
#   nc_edges-nodeid.pt  edges as stored by MAGB, shape (E, 2), int64            #
#   labels-w-missing.pt node labels, shape (N,), int64                          #
#   split.pt            {"train_idx", "val_idx", "test_idx"} (MAGB's split)     #
#   <pair>_feat.pt      text features followed by image features, float32       #
#   feature_dims.json   {"<pair>": text_dim, ...}, where the text part ends     #
#                                                                              #
# The split reproduces MAGB exactly (GNN/GraphData.py, split_graph): seed 42,   #
# one random permutation of all nodes, first 60% train, next 20% validation,    #
# the rest test, not stratified by class.                                       #
#                                                                              #
# Usage (needs about 16 GB RAM for Reddit-M; run it inside a short CPU job):     #
#   python scripts/convert_magb.py --magb-dir ~/scratch/mmgraph/magb \          #
#       --out-dir ~/scratch/mmgraph/data                                        #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Convert MAGB datasets to the MM-Graph file layout used by src/data.py."""
import argparse
import glob
import json
import os

import numpy as np

# output folder name -> (MAGB folder, file prefix used inside that folder)
DATASETS = {
    "movies": ("Movies", "Movies"),
    "toys": ("Toys", "Toys"),
    "grocery": ("Grocery", "Grocery"),
    "reddit-s": ("Reddit-S", "RedditS"),
    "reddit-m": ("Reddit-M", "RedditM"),
}

# encoder pair -> (text feature pattern, image feature pattern); {p} = file prefix.
# The text files carry the maximum token length in their name (100, 256 or 512),
# which differs between datasets, hence the wildcard.
PAIRS = {
    "llama-clip": ("TextFeature/{p}_Llama_3.1_8B_Instruct_*_mean.npy",
                   "ImageFeature/{p}_openai_clip-vit-large-patch14.npy"),
    "qwen2vl": ("TextFeature/{p}_Qwen2_VL_7B_Instruct_*_mean.npy",
                "ImageFeature/{p}_Qwen2-VL-7B-Instruct_visual.npy"),
    "roberta-convnext": ("TextFeature/{p}_roberta_base_*_mean.npy",
                         "ImageFeature/{p}_convnextv2*.npy"),
}

TRAIN_RATIO, VAL_RATIO, SPLIT_SEED = 0.6, 0.2, 42   # MAGB defaults


def magb_split(num_nodes: int):
    """Reproduce MAGB's node split (GNN/GraphData.py, split_graph, no few-shot).

    Uses NumPy's global legacy generator exactly as MAGB does, so the node ids
    are identical to the ones in MAGB's own experiments.

    Args:
        num_nodes: number of nodes in the graph.

    Returns:
        train, validation and test node ids (int64 arrays).
    """
    np.random.seed(SPLIT_SEED)
    indices = np.random.permutation(num_nodes)
    train_size = int(num_nodes * TRAIN_RATIO)
    val_size = int(num_nodes * VAL_RATIO)
    train = indices[:train_size]
    val = indices[train_size:train_size + val_size]
    test = indices[train_size + val_size:]
    return train.astype(np.int64), val.astype(np.int64), test.astype(np.int64)


def find_one(folder: str, pattern: str) -> str:
    """Return the single file matching ``pattern`` inside ``folder``; fail otherwise."""
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern} in {folder}, found {hits}")
    return hits[0]


def convert(magb_dir: str, out_dir: str, name: str, pairs) -> None:
    """Convert one MAGB dataset and print a short summary."""
    import dgl      # imported here so the split logic can be tested without DGL
    import torch

    folder, prefix = DATASETS[name]
    src = os.path.join(magb_dir, folder)
    dst = os.path.join(out_dir, name)
    os.makedirs(dst, exist_ok=True)

    # graph and labels, exactly as stored by MAGB (cleaning happens in data.py)
    g = dgl.load_graphs(find_one(src, "*Graph.pt"))[0][0]
    u, v = g.edges()
    edges = torch.stack([u, v], dim=1).long()
    labels = g.ndata["label"].long()
    n = g.num_nodes()
    torch.save(edges, os.path.join(dst, "nc_edges-nodeid.pt"))
    torch.save(labels, os.path.join(dst, "labels-w-missing.pt"))

    # split
    tr, va, te = magb_split(n)
    torch.save({"train_idx": torch.from_numpy(tr), "val_idx": torch.from_numpy(va),
                "test_idx": torch.from_numpy(te)}, os.path.join(dst, "split.pt"))
    lab = labels.numpy()
    num_classes = len(np.unique(lab))
    missing = {k: num_classes - len(np.unique(lab[s])) for k, s in (("train", tr), ("val", va), ("test", te))}

    # features: text first, then image; remember where the text part ends
    dims_path = os.path.join(dst, "feature_dims.json")
    dims = json.load(open(dims_path)) if os.path.exists(dims_path) else {}
    for pair in pairs:
        text_pat, img_pat = (p.format(p=prefix) for p in PAIRS[pair])
        text = np.load(find_one(src, text_pat), mmap_mode="r")
        img = np.load(find_one(src, img_pat), mmap_mode="r")
        if text.shape[0] != n or img.shape[0] != n:
            raise ValueError(f"{name}/{pair}: feature rows {text.shape[0]}, {img.shape[0]} != {n} nodes")
        feat = np.concatenate([np.asarray(text, dtype=np.float32), np.asarray(img, dtype=np.float32)], axis=1)
        torch.save(torch.from_numpy(feat), os.path.join(dst, f"{pair}_feat.pt"))
        dims[pair] = int(text.shape[1])
        print(f"  {pair:17s} text {text.shape[1]} + image {img.shape[1]} = {feat.shape[1]}")
        del feat
    with open(dims_path, "w") as f:
        json.dump(dims, f, indent=2)

    print(f"{name}: {n:,} nodes | {len(edges):,} edges in file | {num_classes} classes | "
          f"train/val/test {len(tr):,}/{len(va):,}/{len(te):,} | classes missing per split {missing}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--magb-dir", required=True, help="folder with Movies/, Toys/, ... from Hugging Face")
    ap.add_argument("--out-dir", required=True, help="folder that also holds ele-fashion/ and books-nc/")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    args = ap.parse_args()
    for name in args.datasets:
        print(f"######## {name}")
        convert(os.path.expanduser(args.magb_dir), os.path.expanduser(args.out_dir), name, args.pairs)


if __name__ == "__main__":
    main()
