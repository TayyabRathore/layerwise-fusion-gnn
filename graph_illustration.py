#------------------------------------------------------------------------------#
# graph_illustration.py -- draws a small REAL piece of the Ele-Fashion graph    #
# for the introduction: one product to classify, its co-purchased neighbors,   #
# their titles (text modality), an image symbol (image modality) and classes.  #
# Training nodes show their known class; validation/test nodes show "?".       #
#                                                                              #
# Run:  python graph_illustration.py                                           #
# Output: graph_illustration.pdf (vector, for LaTeX) and .png (600 dpi)         #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Illustration of a multimodal graph and the node-classification task."""
import html
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

# ---------------------------------------------------------------- settings
DATA_DIR = os.path.expanduser("~/mm-graph-benchmark/data")
RAW_TEXT = os.path.join(DATA_DIR, "raw-data", "ele-fashion-raw-text.jsonl")
CENTER_NODE = None        # set a node id to draw that product; None = pick one automatically
MAX_NEIGHBORS = 6         # neighbors shown around the center node
SEED = 0                  # change to get a different automatically chosen example
TITLE_CHARS = 34          # product titles are shortened to this many characters

# Category names inferred from the most frequent title words (the dataset only provides ids)
CLASS_NAMES = {0: "Footwear", 1: "Mixed (dresses, watches)", 2: "Jewelry", 3: "Lingerie",
               4: "Socks and basic tops", 6: "Accessories", 7: "Novelty and baby shirts",
               8: "T-shirts", 9: "Shirts and polos", 10: "Dresses", 11: "Footwear (B)"}


def load_ele_fashion():
    """Load edges, labels, splits and product titles of Ele-Fashion.

    Returns:
        neighbors: list of neighbor arrays per node (undirected, no self-loops, no duplicates)
        labels: class id per node
        split_of: "train", "val" or "test" per node
        titles: dict node id -> product title
    """
    root = os.path.join(DATA_DIR, "ele-fashion")
    edges = np.asarray(torch.load(os.path.join(root, "nc_edges-nodeid.pt"))).astype(np.int64)
    if edges.shape[0] == 2 and edges.shape[1] != 2:
        edges = edges.T
    labels = np.asarray(torch.load(os.path.join(root, "labels-w-missing.pt"))).astype(np.int64)
    split = torch.load(os.path.join(root, "split.pt"))
    mapping = torch.load(os.path.join(root, "node_mapping.pt"))          # product id (asin) -> node id
    n = len(labels)

    split_of = np.array(["none"] * n, dtype=object)
    for key, name in (("train_idx", "train"), ("val_idx", "val"), ("test_idx", "test")):
        split_of[np.asarray(split[key])] = name

    u, v = edges[:, 0], edges[:, 1]
    keep = u != v
    a, b = np.minimum(u[keep], v[keep]), np.maximum(u[keep], v[keep])
    key = np.unique(a * n + b)
    a, b = key // n, key % n
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(src, np.arange(n + 1))
    neighbors = [dst[starts[i]:starts[i + 1]] for i in range(n)]

    titles = {}
    with open(RAW_TEXT) as f:
        for line in f:
            rec = json.loads(line)
            titles[mapping[rec["asin"]]] = html.unescape(rec["raw_text"])
    return neighbors, labels, split_of, titles


def pick_center(neighbors, labels, split_of, titles, rng):
    """Choose a test product whose neighborhood makes a clear example.

    Wanted: a test node with 4 to MAX_NEIGHBORS neighbors, at least two of them
    training nodes (known classes), at least one more unlabeled-for-the-model
    node (validation or test), and at least two different classes present.
    """
    candidates = np.where(split_of == "test")[0]
    rng.shuffle(candidates)
    for relaxed in (False, True):
        for c in candidates[:50000]:
            nb = neighbors[c]
            if not (4 <= len(nb) <= MAX_NEIGHBORS) or c not in titles or any(x not in titles for x in nb):
                continue
            n_train = int(np.sum(split_of[nb] == "train"))
            n_hidden = int(np.sum(split_of[nb] != "train"))
            n_classes = len(set(labels[nb].tolist()) | {int(labels[c])})
            if n_train >= 2 and (relaxed or (n_hidden >= 1 and n_classes >= 2)):
                return int(c)
    raise RuntimeError("no suitable example found; set CENTER_NODE manually")


def short(title: str) -> str:
    """Shorten a product title and wrap it onto two lines."""
    t = title if len(title) <= TITLE_CHARS else title[:TITLE_CHARS - 1].rstrip() + "…"
    return "\n".join(textwrap.wrap(t, 19)[:2])


def image_icon(ax, x, y, s=0.085):
    """A small 'picture' symbol (frame, mountain, sun) that stands for a node's image."""
    ax.add_patch(Rectangle((x - s, y - s * 0.8), 2 * s, 1.6 * s, facecolor="white", edgecolor="#555555", lw=0.6, zorder=5))
    ax.add_patch(Polygon([[x - s * 0.8, y - s * 0.65], [x - s * 0.15, y + s * 0.25], [x + s * 0.35, y - s * 0.65]],
                         facecolor="#9aa7b4", edgecolor="none", zorder=6))
    ax.add_patch(Circle((x + s * 0.5, y + s * 0.35), s * 0.2, facecolor="#e0a030", edgecolor="none", zorder=6))


def draw(center, neighbors, labels, split_of, titles, path="graph_illustration"):
    """Draw the center product, its neighbors and the edges among them."""
    nb = [int(x) for x in neighbors[center][:MAX_NEIGHBORS]]
    nodes = [center] + nb
    angles = np.linspace(90, 450, len(nb), endpoint=False) + (0 if len(nb) % 2 else 180 / len(nb))
    pos = {center: (0.0, 0.0)}
    for a, x in zip(angles, nb):
        pos[x] = (1.02 * np.cos(np.radians(a)), 0.9 * np.sin(np.radians(a)))

    shown_classes = sorted({int(labels[x]) for x in nodes if split_of[x] == "train"})
    cmap = plt.get_cmap("tab10")
    color = {c: cmap(i % 10) for i, c in enumerate(shown_classes)}

    fig, ax = plt.subplots(figsize=(3.5, 3.55))
    ax.set_xlim(-1.95, 1.95); ax.set_ylim(-1.75, 1.62); ax.set_aspect("equal"); ax.axis("off")

    # edges: center to neighbors, and neighbor-to-neighbor edges that exist in the data
    node_set = set(nodes)
    drawn = set()
    for x in nodes:
        for y in neighbors[x]:
            y = int(y)
            if y in node_set and (min(x, y), max(x, y)) not in drawn:
                drawn.add((min(x, y), max(x, y)))
                ax.plot([pos[x][0], pos[y][0]], [pos[x][1], pos[y][1]], color="#888888", lw=0.9, zorder=1)

    for x in nodes:
        px, py = pos[x]
        known = split_of[x] == "train"
        r = 0.17 if x == center else 0.14
        ax.add_patch(Circle((px, py), r, zorder=3, facecolor=color[int(labels[x])] if known else "white",
                            edgecolor="black" if x == center else "#444444",
                            lw=1.6 if x == center else 0.9, linestyle="-" if known else (0, (2, 1.5))))
        if not known:
            ax.text(px, py, "?", ha="center", va="center", fontsize=8 if x == center else 7, fontweight="bold", zorder=4)
        # label: image symbol + shortened title, placed away from the center
        if x == center:
            lx, ly, ha, va = px + 0.24, py - 0.02, "left", "center"
        else:
            out = np.array([px, py]) / np.hypot(px, py)
            lx, ly = px + 0.2 * out[0], py + 0.26 * out[1]
            ha = "left" if out[0] > 0.3 else "right" if out[0] < -0.3 else "center"
            va = "bottom" if out[1] > 0.3 else "top" if out[1] < -0.3 else "center"
        ix = lx + (0.09 if ha == "left" else -0.09 if ha == "right" else -0.42)
        iy = ly + (0.1 if va == "bottom" else -0.1 if va == "top" else 0)
        image_icon(ax, ix, iy)
        tx = ix + (0.13 if ha != "right" else -0.13)
        ax.text(tx, iy, short(titles[x]), ha="right" if ha == "right" else "left", va="center",
                fontsize=5.2, style="italic", linespacing=1.05, zorder=5)

    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=color[c], mec="#444444", mew=0.6,
                      label=f"class {c}: {CLASS_NAMES.get(c, 'unnamed')}") for c in shown_classes]
    handles += [Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec="#444444", mew=0.8,
                       label="? : class to predict (validation/test node)"),
                Line2D([], [], color="#888888", lw=0.9, label="edge: products bought together")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=5.4, frameon=False,
              ncol=2, columnspacing=1.0, handletextpad=0.4, labelspacing=0.35)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=600, bbox_inches="tight")
    print(f"saved {path}.pdf and {path}.png")


def main():
    neighbors, labels, split_of, titles = load_ele_fashion()
    center = CENTER_NODE if CENTER_NODE is not None else pick_center(neighbors, labels, split_of, titles,
                                                                    np.random.default_rng(SEED))
    print(f"\nCenter node {center} (true class {labels[center]}: {CLASS_NAMES.get(int(labels[center]), '?')}, "
          f"split: {split_of[center]})\n  title: {titles[center]}")
    print("Neighbors:")
    for x in neighbors[center][:MAX_NEIGHBORS]:
        print(f"  node {int(x):6d} | {split_of[x]:5s} | class {labels[x]:2d} ({CLASS_NAMES.get(int(labels[x]), '?')}) | {titles[int(x)][:70]}")
    draw(center, neighbors, labels, split_of, titles)


if __name__ == "__main__":
    main()
