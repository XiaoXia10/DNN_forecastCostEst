#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fit the log-log power-law scaling surface to the full (already-trained) grid
of each dataset, using observed_grid.csv (written by collect_observed_grid.py)
rather than a hand-picked sparse subset of cells.

For each dataset in DATASETS, reads
    {repo_root}/{dataset}/results/observed_grid.csv
fits E = C * r^alpha * h^beta over every trained cell, and writes the fitted
parameters to
    {repo_root}/{dataset}/results/{METRIC}_full_grid_powerlaw.csv

Run:
    cd src/
    python framework/fit_full_grid.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from framework.fit_surface import fit_power_law, print_fit_summary

# ── Edit these to change what gets fit ──────────────────────────────────────
METRIC   = "MAE"   # RMSE | MAE | MSE | MAPE 
DATASETS = ["gw_confined_data", "gw_unconfined_data", "karst_data", "sw_data"]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_observed_grid(dataset):
    """Read observed_grid.csv for one dataset and keep only trained cells."""
    path = os.path.join(REPO_ROOT, dataset, "results", "observed_grid.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No observed_grid.csv for '{dataset}' at:\n  {path}\n"
            f"  Run collect_observed_grid.py for this dataset first."
        )

    df = pd.read_csv(path)
    if METRIC not in df.columns:
        raise KeyError(
            f"Metric '{METRIC}' not in {path}. "
            f"Available: {[c for c in df.columns if c not in ('resolution', 'horizon', 'trained')]}"
        )

    return df[df["trained"] == True].reset_index(drop=True)


def fit_params_row(dataset, fit):
    """One row of fitted parameters, matching the fit_params.csv convention
    used by get_fit_surface.py."""
    return {
        "dataset":      dataset,
        "form":         fit["form"],
        "metric":       METRIC,
        "n_samples":    fit["n_samples"],
        "C":            fit["C"],
        "log_C":        fit["log_C"],
        "se_log_C":     fit["se_log_C"],
        "ci_log_C_lo":  fit["ci_log_C"][0],
        "ci_log_C_hi":  fit["ci_log_C"][1],
        "alpha":        fit["alpha"],
        "se_alpha":     fit["se_alpha"],
        "ci_alpha_lo":  fit["ci_alpha"][0],
        "ci_alpha_hi":  fit["ci_alpha"][1],
        "beta":         fit["beta"],
        "se_beta":      fit["se_beta"],
        "ci_beta_lo":   fit["ci_beta"][0],
        "ci_beta_hi":   fit["ci_beta"][1],
        "r2":           fit["r2"],
        "t_stat_alpha": fit["t_stat_alpha"],
        "t_stat_beta":  fit["t_stat_beta"],
        "p_alpha":      fit["p_alpha"],
        "p_beta":       fit["p_beta"],
        "confidence":   fit["confidence"],
    }


def fit_full_grid(dataset):
    """Fit the power-law surface to every trained cell of one dataset and
    save the result to {dataset}/results/{METRIC}_full_grid_powerlaw.csv."""
    grid = load_observed_grid(dataset)

    cells   = list(zip(grid["resolution"], grid["horizon"].astype(int)))
    metrics = grid[METRIC].astype(float).tolist()

    fit = fit_power_law(cells, metrics, confidence=0.95)

    print(f"\n{'='*60}\n  {dataset}  (n={fit['n_samples']} trained cells)\n{'='*60}")
    print_fit_summary(fit)

    out_dir  = os.path.join(REPO_ROOT, dataset, "results")
    out_path = os.path.join(out_dir, f"{METRIC}_full_grid_powerlaw.csv")
    pd.DataFrame([fit_params_row(dataset, fit)]).to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

    return fit


if __name__ == "__main__":
    for dataset in DATASETS:
        fit_full_grid(dataset)
