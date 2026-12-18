"""Settings and functions shared by the risk and calibration figures
(combined_analysis/plot_risk_calibration_by_site_combined.py)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))
COHORTS_TO_RUN = [c.strip().lower() for c in
                  os.environ.get("FL_COHORTS", "sepsis,ami,diabetes").split(",") if c.strip()]
OUT_DIR = OUTPUT_ROOT / "risk_calibration_figures"

# Site label -> FedEMR.ai site number; held-out n (Table 1).
COHORTS = {
    "sepsis": {"folder": "Sepsis", "title": "Sepsis",
               "sites": {"1": 1, "2": 2, "3": 3, "4": 4},
               "heldout_n": {"1": 1026, "2": 351, "3": 467, "4": 149}},
    "ami": {"folder": "AMI", "title": "AMI",
            "sites": {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6},
            "heldout_n": {"1": 637, "2": 177, "3": 66, "4": 98, "5": 173, "6": 117}},
    "diabetes": {"folder": "Diabetes", "title": "Diabetes",
                 "sites": {"A": 1, "B": 2, "C": 3},
                 "heldout_n": {"A": 1203, "B": 934, "C": 695}},
}

# Colours (light mode): slot 1 blue, slot 2 orange; ink and grid.
C_ABSENT = "#2a78d6"
C_PRESENT = "#eb6834"
C_INK = "#0b0b0b"
C_INK_2 = "#52514e"
C_GRID = "#d9d8d3"
HIST_BIN = 0.02
N_CAL_BINS = 10


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def calibration_bins(y, p):
    """About ten groups of equal size by predicted risk; tied predictions are never split."""
    values, counts = np.unique(p, return_counts=True)
    target = len(p) / N_CAL_BINS
    group_of_value, g, filled = np.zeros(len(values), int), 0, 0
    for i, c in enumerate(counts):
        if filled > 0 and (filled >= target - 1e-9 or c >= target):
            g, filled = g + 1, 0
        group_of_value[i] = g
        filled += c
    group = group_of_value[np.searchsorted(values, p)]
    rows = []
    for g in np.unique(group):
        m = group == g
        n, e = int(m.sum()), int(y[m].sum())
        obs = e / n
        z = 1.96
        den = 1 + z ** 2 / n
        centre = (obs + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(obs * (1 - obs) / n + z ** 2 / (4 * n ** 2)) / den
        rows.append({"bin": len(rows) + 1, "n": n, "events": e, "mean_predicted": float(p[m].mean()),
                     "observed": obs, "ci_lower": max(0.0, centre - half), "ci_upper": min(1.0, centre + half)})
    return pd.DataFrame(rows)


def histogram_bins(y, p):
    edges = np.linspace(0, 1, int(round(1 / HIST_BIN)) + 1)
    present, _ = np.histogram(np.clip(p[y == 1], 0, 1), bins=edges)
    absent, _ = np.histogram(np.clip(p[y == 0], 0, 1), bins=edges)
    return pd.DataFrame({"bin_lower": edges[:-1], "bin_upper": edges[1:],
                         "n_outcome_present": present, "n_outcome_absent": absent})


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_INK_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=C_INK_2, labelsize=6.5, width=0.6, length=2.5)
