"""Paired bootstrap CIs for the relative fidelity and gap contrasts, their classification under alternative margins,
and calibration measures of the XGBoost strategies (Supplementary Tables 19 to 22).

Input: <FL_OUTPUT_ROOT>/compact_predictions/<cohort>_compact_predictions.csv (build_compact_predictions_combined.py).

Paired bootstrap: within each site, held-out records with and without the outcome are resampled separately
(1,000 replicates, seed 1111, the same resamples as the CIs in Supplementary Tables 2 and 13); the same resampled
records are used for every strategy, so every Brier difference and contrast is paired. 95% CIs are the 2.5th and
97.5th percentiles.

Quantities (Brier score B, lower is better; shared minus local):
  within-network   d_FL = B(FL) - B(local),        d_C = B(centralised) - B(local)
  leave-site-out   d_FL = B(FL_lso) - B(local),    d_C = B(centralised_lso) - B(local)
  relative fidelity contrast            |d_C| - |d_FL|           (> 0 closer fidelity for FL)
  participation effect (gap)            g = d(within-network) - d(leave-site-out)
  relative gap contrast                 |g_C| - |g_FL|           (> 0 smaller gap for FL)
each for the centralised model with site standardisation (primary) and pooled standardisation (sensitivity).

Classification against a margin m (0.01 primary; 0.005 and 0.02 sensitivity):
  point estimate:  > m favours FL, < -m favours centralised, otherwise no meaningful difference
  CI:              lower limit > m favours FL; upper limit < -m favours centralised; CI within [-m, m] negligible;
                   otherwise inconclusive

Calibration (per strategy and site, CIs from the same resamples), predictions clipped to [1e-6, 1 - 1e-6]:
  calibration intercept   a in logit P(y=1) = a + logit(p)          (ideal 0; < 0 predictions too high)
  calibration slope       b in logit P(y=1) = a + b * logit(p)      (ideal 1; < 1 predictions too extreme)
  ECE                     sum over 10 equal-frequency bins of n_bin/n * |observed rate - mean predicted|

Output (aggregate): <FL_OUTPUT_ROOT>/paired_contrasts_calibration/contrast_paired_bootstrap.csv, calibration_measures.csv
"""
import os
from pathlib import Path

import sys

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))   # folder with Sepsis, AMI, Diabetes
IN = OUTPUT_ROOT / "compact_predictions"
OUT = OUTPUT_ROOT / "paired_contrasts_calibration"
OUT.mkdir(exist_ok=True)
B, SEED, MARGINS, EPS = 1000, 1111, (0.005, 0.01, 0.02), 1e-6
STRATS = ["p_local", "p_fl_wn", "p_c_site_wn", "p_c_pool_wn", "p_fl_lso", "p_c_site_lso", "p_c_pool_lso"]
LABEL = {"p_local": "Local", "p_fl_wn": "FL-HistAgg", "p_c_site_wn": "Centralised, site standardisation",
         "p_c_pool_wn": "Centralised, pooled standardisation", "p_fl_lso": "FL-HistAgg",
         "p_c_site_lso": "Centralised, site standardisation", "p_c_pool_lso": "Centralised, pooled standardisation"}
SETTING = {"p_local": "Local reference", "p_fl_wn": "Within-network", "p_c_site_wn": "Within-network",
           "p_c_pool_wn": "Within-network", "p_fl_lso": "Leave-site-out", "p_c_site_lso": "Leave-site-out",
           "p_c_pool_lso": "Leave-site-out"}


def strat_indices(y, rng):
    """Same resampling as functions.common.paired_comparisons.paired_stratified_bootstrap_difference_ci (Supplementary
    Tables 2 and 13): per replicate, rng.choice of the records with the outcome, then of those without it."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty((B, len(y)), dtype=np.int64)
    for r in range(B):
        out[r] = np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                                 rng.choice(neg, size=len(neg), replace=True)])
    return out


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# Calibration fits: Newton-Raphson with backtracking line search (functions/common/calibration.py).
sys.path.insert(0, str(REPO_DIR))
from functions.common.calibration import fit_intercept, fit_slope  # noqa: E402


def ece(p, y, bins=10):
    """p, y: (R, n). Equal-frequency bins on the predicted probability."""
    order = np.argsort(p, axis=1, kind="stable")
    ps, ys = np.take_along_axis(p, order, 1), np.take_along_axis(y, order, 1)
    n = p.shape[1]
    edges = np.linspace(0, n, bins + 1).round().astype(int)
    tot = np.zeros(p.shape[0])
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            tot += (hi - lo) / n * np.abs(ys[:, lo:hi].mean(1) - ps[:, lo:hi].mean(1))
    return tot


def classify_point(v, m):
    return "favours FL" if v > m else ("favours centralised" if v < -m else "no meaningful difference")


def classify_ci(lo, hi, m):
    if lo > m:
        return "favours FL"
    if hi < -m:
        return "favours centralised"
    if lo >= -m and hi <= m:
        return "negligible"
    return "inconclusive"


def pct(a):
    a = a[np.isfinite(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


contrast_rows, diff_rows, cal_rows, se_rows = [], [], [], []
for f in sorted(IN.glob("*_compact_predictions.csv")):
    df = pd.read_csv(f)
    for (cohort, site), g in df.groupby(["cohort", "site"], sort=False):
        y = g["outcome"].to_numpy(int)
        P = {s: g[s].to_numpy(float) for s in STRATS}
        rng = np.random.default_rng(SEED)
        idx = strat_indices(y, rng)
        yb = y[idx].astype(float)
        brier = {s: float(np.mean((P[s] - y) ** 2)) for s in STRATS}
        brier_b = {s: ((P[s][idx] - yb) ** 2).mean(1) for s in STRATS}

        def d(s, boot=False):
            return (brier_b[s] - brier_b["p_local"]) if boot else (brier[s] - brier["p_local"])

        for std, cw, cl in (("site", "p_c_site_wn", "p_c_site_lso"), ("pooled", "p_c_pool_wn", "p_c_pool_lso")):
            items = {
                "Within-network": (d("p_fl_wn"), d(cw), d("p_fl_wn", 1), d(cw, 1)),
                "Leave-site-out": (d("p_fl_lso"), d(cl), d("p_fl_lso", 1), d(cl, 1)),
            }
            items["Participation effect"] = tuple(items["Within-network"][k] - items["Leave-site-out"][k] for k in range(4))
            for setting, (fl, c, flb, cb) in items.items():
                con, conb = abs(c) - abs(fl), np.abs(cb) - np.abs(flb)
                lo, hi = pct(conb)
                fl_lo, fl_hi = pct(flb)
                c_lo, c_hi = pct(cb)
                row = {"cohort": cohort, "site": site, "standardisation": std, "setting": setting,
                       "fl": fl, "fl_lo": fl_lo, "fl_hi": fl_hi, "central": c, "central_lo": c_lo, "central_hi": c_hi,
                       "contrast": con, "contrast_lo": lo, "contrast_hi": hi, "contrast_se": float(np.std(conb, ddof=1)),
                       "fl_se": float(np.std(flb, ddof=1)), "central_se": float(np.std(cb, ddof=1)),
                       "replicates": B}
                for m in MARGINS:
                    row[f"point_{m}"] = classify_point(con, m)
                    row[f"ci_{m}"] = classify_ci(lo, hi, m)
                contrast_rows.append(row)
        # calibration
        for s in STRATS:
            p = np.clip(P[s], EPS, 1 - EPS)
            z, zb = logit(p)[None, :], logit(p)[idx]
            a0, ok0 = fit_intercept(z, y[None, :].astype(float))
            ab, bb, okb = fit_slope(z, y[None, :].astype(float))
            e0 = ece(p[None, :], y[None, :].astype(float))[0]
            ai, oki = fit_intercept(zb, yb)
            asl, bsl, oks = fit_slope(zb, yb)
            eb = ece(p[idx], yb)
            ai[~oki] = np.nan
            bsl[~oks] = np.nan
            cal_rows.append({
                "cohort": cohort, "site": site, "setting": SETTING[s], "strategy": LABEL[s], "column": s,
                "n": len(y), "events": int(y.sum()), "brier": brier[s],
                "mean_predicted": float(P[s].mean()), "observed_rate": float(y.mean()),
                "min_predicted": float(P[s].min()), "max_predicted": float(P[s].max()),
                "intercept": float(a0[0]) if ok0[0] else np.nan, "intercept_lo": pct(ai)[0], "intercept_hi": pct(ai)[1],
                "slope": float(bb[0]) if okb[0] else np.nan, "slope_lo": pct(bsl)[0], "slope_hi": pct(bsl)[1],
                "ece": float(e0), "ece_lo": pct(eb)[0], "ece_hi": pct(eb)[1],
                "intercept_failed_replicates": int((~oki).sum()), "slope_failed_replicates": int((~oks).sum()),
                "brier_lo": pct(brier_b[s])[0], "brier_hi": pct(brier_b[s])[1]})

pd.DataFrame(contrast_rows).to_csv(OUT / "contrast_paired_bootstrap.csv", index=False)
pd.DataFrame(cal_rows).to_csv(OUT / "calibration_measures.csv", index=False)
c = pd.DataFrame(contrast_rows)
print(c[["cohort", "site", "standardisation", "setting", "fl", "central", "contrast", "contrast_lo", "contrast_hi",
         "point_0.01", "ci_0.01"]].round(3).to_string())
