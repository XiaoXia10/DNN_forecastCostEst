#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-dataset LSTM hyperparameter search with Optuna.

One Optuna study per dataset, tuned against a single fixed proxy cell
(resolution=4h, horizon=6 — chosen because x/y .npy splits already exist
for that cell in every dataset), NOT per (resolution, horizon) cell. The
scaling-law fit in framework/fit_surface.py assumes one fixed hyperparameter
set across the whole sampled grid, so a single per-dataset result feeds
back into that dataset's experiment.yaml once, rather than re-tuning for
every cell.

This intentionally reuses the already-working model/training code in
framework/ and models/lstm.py rather than the broken legacy scripts in
this same folder (train_bayesian_lstm.py imports a deleted bayesian_lstm
module and an uninstalled `durbango` package — left untouched, not used
here).

Run:
    cd src/
    python legacy/lstm/optimize_hyperparams.py \
        --config configs/experiment.yaml \
        --n-trials 50

Writes one results file per dataset to
    legacy/lstm/tuned_hyperparams/<dataset>.yaml
with the winning hyperparameters and best validation loss, for you to
copy into that dataset's experiment.yaml by hand.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import argparse
import importlib

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from optuna.pruners import MedianPruner

from framework.model_registry import build_model
from framework.train_one_cell import load_config, data_dir_path, _load_split_pt


DATASETS = ["gw_confined_data", "gw_unconfined_data", "karst_data", "sw_data"]

# Proxy cell used for every dataset's search — already-prepared data exists
# here for all 4 datasets (timestep666 under 4h/), so no new data prep is
# needed to run this.
PROXY_RESOLUTION = "4h"
PROXY_HORIZON    = 6

# Search space — defaults centered on the current experiment.yaml values.
HIDDEN_DIM_CHOICES = [4, 8, 16, 32, 64]
NUM_LAYERS_RANGE    = (1, 6)
DROPOUT_RANGE       = (0.1, 0.5)
LEARNING_RATE_RANGE = (1e-5, 1e-2)   # sampled log-uniform
BATCH_SIZE_CHOICES  = [8, 16, 32, 64]

TUNED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_hyperparams")


def _suggest_hyperparams(trial):
    return {
        "hidden_dim":    trial.suggest_categorical("hidden_dim", HIDDEN_DIM_CHOICES),
        "num_layers":    trial.suggest_int("num_layers", *NUM_LAYERS_RANGE),
        "dropout_rate":  trial.suggest_float("dropout_rate", *DROPOUT_RANGE),
        "learning_rate": trial.suggest_float("learning_rate", *LEARNING_RATE_RANGE, log=True),
        "batch_size":    trial.suggest_categorical("batch_size", BATCH_SIZE_CHOICES),
    }


def _train_and_validate(trial, config, hp):
    """One trial: build the registered model with `hp`, train with early
    stopping + Optuna pruning on the proxy cell, return best val loss."""
    ddir = data_dir_path(config, PROXY_RESOLUTION, PROXY_HORIZON)

    model = build_model(
        config["model"],
        input_size=config["input_dim"],
        hidden_size=hp["hidden_dim"],
        output_size=config["output_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout_rate"],
    )

    train_loader = _load_split_pt(ddir, "train", hp["batch_size"], shuffle=True)
    val_loader   = _load_split_pt(ddir, "val",   hp["batch_size"], shuffle=False)

    optimizer = optim.Adam(model.parameters(), lr=hp["learning_rate"])
    criterion = nn.L1Loss()

    best_val_loss = float("inf")
    counter = 0

    for epoch in range(config["epochs"]):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xv, yv in val_loader:
                val_loss += criterion(model(xv), yv).item()
        avg_val_loss = val_loss / len(val_loader)

        trial.report(avg_val_loss, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
        else:
            counter += 1
            if counter >= config["patience"]:
                break

    return best_val_loss


def optimize_dataset(base_config, dataset, n_trials):
    config = dict(base_config)
    config["dataset"] = dataset

    def objective(trial):
        hp = _suggest_hyperparams(trial)
        return _train_and_validate(trial, config, hp)

    study = optuna.create_study(direction="minimize", pruner=MedianPruner())
    print(f"\n{'='*60}\n  {dataset}  —  {n_trials} trials on "
          f"{PROXY_RESOLUTION}/h={PROXY_HORIZON}\n{'='*60}")
    study.optimize(objective, n_trials=n_trials)

    print(f"  Best val loss: {study.best_value:.6f}")
    print(f"  Best params:   {study.best_params}")

    os.makedirs(TUNED_DIR, exist_ok=True)
    out_path = os.path.join(TUNED_DIR, f"{dataset}.yaml")
    with open(out_path, "w") as f:
        yaml.safe_dump({
            "dataset":            dataset,
            "proxy_resolution":   PROXY_RESOLUTION,
            "proxy_horizon":      PROXY_HORIZON,
            "n_trials":           n_trials,
            "best_val_loss":      study.best_value,
            "best_hyperparams":   study.best_params,
        }, f, sort_keys=False)
    print(f"  Saved: {out_path}")

    return study


def main(config_path, datasets, n_trials):
    base_config = load_config(config_path)

    for module in base_config.get("model_modules", []):
        importlib.import_module(module)

    for dataset in datasets:
        optimize_dataset(base_config, dataset, n_trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-dataset Optuna hyperparameter search for the registered LSTM model."
    )
    parser.add_argument("--config", required=True,
                        help="Path to YAML experiment config (used as the template for "
                             "base_dir/model/model_modules/epochs/patience; its own "
                             "`dataset` key is overridden per dataset below)")
    parser.add_argument("--datasets", nargs="+", default=DATASETS,
                        help=f"Datasets to tune, one study each (default: all of {DATASETS})")
    parser.add_argument("--n-trials", type=int, default=50,
                        help="Optuna trials per dataset (default: 150)")
    args = parser.parse_args()

    main(args.config, args.datasets, args.n_trials)
