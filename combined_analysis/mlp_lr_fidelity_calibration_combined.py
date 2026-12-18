"""Local model fidelity and calibration of the federated MLP and logistic regression models (Supplementary Tables 24
and 25).

For every task, model class, federation algorithm (FedAvg, FedAvgM, FedProx) and site: the Brier-score difference
from the local model of the same class (FL minus local) with a paired 95% CI. The bootstrap is the one used for
Supplementary Tables 2, 13 and 19: 1,000 replicates, records with and without the outcome resampled separately,
seed 1111, the same resampled records for every model. Classification against the +/-0.01 margin, by CI: worse
than local (lower limit > 0.01), better than local (upper limit < -0.01), within the margin (CI within +/-0.01),
inconclusive. Calibration intercept and slope (95% CI) and ECE for the local and FL models, as in Supplementary
Tables 21 and 22.

Input: <FL_OUTPUT_ROOT>/mlp_lr_fidelity/predictions/<task>_mlp_lr_heldout_predictions.csv
       (condition_specific_analysis/export_mlp_lr_heldout_predictions.py)
Output (aggregate): <FL_OUTPUT_ROOT>/mlp_lr_fidelity/mlp_lr_fl_minus_local.csv, mlp_lr_calibration.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))   # folder with Sepsis, AMI, Diabetes
HERE = OUTPUT_ROOT / "mlp_lr_fidelity"
OUT = HERE
OUT.mkdir(exist_ok=True)
B, SEED, EPS, MARGIN = 1000, 1111, 1e-6, 0.01
TASKS = [("sepsis", "Sepsis"), ("ami", "AMI"), ("diabetes", "Diabetes")]
FAMILIES = ["mlp", "lr"]
ALGS = ["fedavg", "fedavgm", "fedprox"]


def strat_indices(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty((B, len(y)), dtype=np.int64)
    for r in range(B):
        out[r] = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
    return out


def pct(a):
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# Calibration fits: Newton-Raphson with backtracking line search (functions/common/calibration.py).
import sys  # noqa: E402
sys.path.insert(0, str(REPO_DIR))
from functions.common.calibration import fit_intercept, fit_slope as _fit_slope  # noqa: E402


def fit_slope(z, y):
    _, b, ok = _fit_slope(z, y)
    return b, ok


def ece(p, y, bins=10):
    o = np.argsort(p, kind="stable")
    ps, ys = p[o], y[o]
    e = np.linspace(0, len(p), bins + 1).round().astype(int)
    return float(sum((hi - lo) / len(p) * abs(ys[lo:hi].mean() - ps[lo:hi].mean()) for lo, hi in zip(e[:-1], e[1:])))


def classify(lo, hi):
    if lo > MARGIN:
        return "worse than local"
    if hi < -MARGIN:
        return "better than local"
    if lo >= -MARGIN and hi <= MARGIN:
        return "within margin"
    return "inconclusive"


diff_rows, cal_rows = [], []
for task, label in TASKS:
    df = pd.read_csv(HERE / "predictions" / f"{task}_mlp_lr_heldout_predictions.csv", dtype={"site": str})
    for site, g in df.groupby("site", sort=False):
        y = g.outcome.to_numpy(int)
        idx = strat_indices(y, np.random.default_rng(SEED))
        yb = y[idx]
        for fam in FAMILIES:
            P = {m: g[f"p_{fam}_{m}"].to_numpy(float) for m in ["local", *ALGS]}
            Bs = {m: float(np.mean((p - y) ** 2)) for m, p in P.items()}
            Bb = {m: ((p[idx] - yb) ** 2).mean(1) for m, p in P.items()}
            for m in ALGS:
                d, db = Bs[m] - Bs["local"], Bb[m] - Bb["local"]
                lo, hi = pct(db)
                diff_rows.append({"task": label, "site": site, "model_class": fam.upper(), "algorithm": m,
                                  "brier_fl": Bs[m], "brier_local": Bs["local"], "fl_minus_local": d, "lo": lo, "hi": hi,
                                  "classification": classify(lo, hi),
                                  "point_classification": "worse than local" if d > MARGIN else "better than local" if d < -MARGIN else "within margin"})
            for m, p in P.items():
                z, zb = logit(p)[None, :], logit(p)[idx]
                a0, _ = fit_intercept(z, y[None, :].astype(float))
                b0, _ = fit_slope(z, y[None, :].astype(float))
                ai, oki = fit_intercept(zb, yb.astype(float))
                bi, oks = fit_slope(zb, yb.astype(float))
                ai[~oki] = np.nan
                bi[~oks] = np.nan
                cal_rows.append({"task": label, "site": site, "model_class": fam.upper(), "model": m, "n": len(y),
                                 "observed_rate": float(y.mean()), "mean_predicted": float(p.mean()), "brier": Bs[m],
                                 "intercept": float(a0[0]), "intercept_lo": pct(ai)[0], "intercept_hi": pct(ai)[1],
                                 "slope": float(b0[0]), "slope_lo": pct(bi)[0], "slope_hi": pct(bi)[1],
                                 "ece": ece(p, y.astype(float)), "intercept_failed_replicates": int((~oki).sum()), "slope_failed_replicates": int((~oks).sum())})
D = pd.DataFrame(diff_rows)
D.to_csv(OUT / "mlp_lr_fl_minus_local.csv", index=False)
pd.DataFrame(cal_rows).to_csv(OUT / "mlp_lr_calibration.csv", index=False)
pd.set_option("display.width", 220)
print(D.round(3).to_string())
print(D.groupby(["task", "model_class", "algorithm"]).classification.value_counts().unstack(fill_value=0))
