#------------------------------------------------------------------------------#
# run_sweep.py -- random hyperparameter search for one model on one dataset,    #
# selected on VALIDATION accuracy only (the test set is never evaluated here).  #
#                                                                              #
# Fairness: every model gets the SAME list of trial configurations (drawn from  #
# --search-seed, independent of the model), the same number of trials, and the  #
# same training protocol. Trial 0 is always the default configuration, so a     #
# tuned model is never worse on validation than its untuned version.            #
#                                                                              #
# Example (20 trials of the proposed model on Movies, Llama + CLIP features):   #
#   python run_sweep.py --dataset movies --feature llama-clip --model fusion    #
# Then train the best configuration with several seeds and test it once:        #
#   python run_experiment.py --dataset movies --feature llama-clip \            #
#       --models fusion --seeds 0 1 2 3 4 \                                     #
#       --tuned-from results/sweeps/movies_llama-clip_fusion.json \             #
#       --results-dir results/tuned/movies/llama-clip                           #
# An interrupted sweep continues where it stopped when run again.               #
# Author: Tayyab Ur Rehman Rathore                                              #
#------------------------------------------------------------------------------#
"""Random hyperparameter search with validation-only model selection."""
import argparse
import dataclasses
import json
import os

import numpy as np
import torch

from src.config import Config
from src.data import DATASETS, FEATURE_FILES, load_dataset
from src.models import MODEL_NAMES, build_model, count_parameters
from src.train import train_model

# The search space, the same for every model.
SPACE = {
    "lr": ("loguniform", 3e-4, 3e-3),
    "dropout": ("choice", [0.2, 0.3, 0.4, 0.5, 0.6]),
    "weight_decay": ("choice", [0.0, 1e-5, 1e-4, 5e-4]),
    "hidden_dim": ("choice", [64, 128, 256]),
    "num_layers": ("choice", [2, 3]),
    "modality_dropout": ("choice", [0.0, 0.15, 0.3]),
    "edge_dropout": ("choice", [0.0, 0.15]),
}


def default_trial() -> dict:
    """The default configuration from Config (the 'identical settings' of the course project)."""
    d = Config()
    return {k: getattr(d, k) for k in SPACE}


def sample_trials(num_trials: int, search_seed: int) -> list:
    """The list of trial configurations: the default first, then random draws.

    The draws depend only on ``search_seed``, never on the model, so every model
    is tuned over exactly the same configurations.
    """
    rng = np.random.default_rng(search_seed)
    trials = [default_trial()]
    while len(trials) < num_trials:
        t = {}
        for name, (kind, *spec) in SPACE.items():
            if kind == "loguniform":
                t[name] = float(np.exp(rng.uniform(np.log(spec[0]), np.log(spec[1]))))
            else:
                options = spec[0]
                t[name] = options[int(rng.integers(len(options)))]
        trials.append(t)
    return trials


def save_json(path: str, obj: dict) -> None:
    """Write JSON atomically, so an interrupted job never leaves a broken file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--feature", required=True, choices=list(FEATURE_FILES))
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--trials", type=int, default=20, help="number of configurations (incl. the default)")
    p.add_argument("--search-seed", type=int, default=0, help="seed of the configuration draws")
    p.add_argument("--seed", type=int, default=0, help="training seed used for every trial")
    p.add_argument("--epochs", type=int, default=Config().epochs)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--data-dir", default=Config().data_dir)
    p.add_argument("--out-dir", default="results/sweeps")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    out_file = os.path.join(a.out_dir, f"{a.dataset}_{a.feature}_{a.model}.json")
    record = json.load(open(out_file)) if os.path.exists(out_file) else {}
    record.setdefault("meta", {"dataset": a.dataset, "feature": a.feature, "model": a.model,
                               "search_seed": a.search_seed, "seed": a.seed, "epochs": a.epochs,
                               "space": {k: list(v) for k, v in SPACE.items()}})
    record.setdefault("trials", {})

    base = Config(dataset=a.dataset, feature=a.feature, data_dir=a.data_dir, epochs=a.epochs,
                  fp16_features=a.fp16, device="cuda" if torch.cuda.is_available() else "cpu")
    data = load_dataset(base)
    in_dim = data.graph.ndata["feat"].shape[1]
    print(f"sweep: {a.model} | {a.trials} trials | results: {out_file}")

    for i, params in enumerate(sample_trials(a.trials, a.search_seed)):
        key = f"trial{i:02d}"
        if key in record["trials"]:
            print(f"[skip] {key} (done)")
            continue
        cfg = dataclasses.replace(base, **params)
        torch.manual_seed(a.seed)
        model = build_model(a.model, in_dim, data.text_dim, data.num_classes, cfg, graph=data.graph).to(cfg.device)
        out = train_model(model, data, cfg, a.seed, verbose=False)
        record["trials"][key] = {
            "params": params, "val_acc": out["best_val_acc"], "best_epoch": out["best_epoch"],
            "epoch_time_s": float(np.mean([h["epoch_time"] for h in out["history"]])),
            "parameters": count_parameters(model),
        }
        save_json(out_file, record)
        shown = ", ".join(f"{k}={v:.2g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
        print(f"[{key}] val acc {out['best_val_acc']:.4f} | {shown}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_key = max(record["trials"], key=lambda k: record["trials"][k]["val_acc"])
    record["best"] = {"trial": best_key, **record["trials"][best_key]}
    save_json(out_file, record)
    print(f"\nbest: {best_key} | val acc {record['best']['val_acc']:.4f} | {record['best']['params']}")


if __name__ == "__main__":
    main()
