"""Centralised XGBoost trained with site standardisation, all three tasks (Supplementary Table 23).

The centralised model was retrained with each site's records standardised with that site's training mean and SD
(the statistics used in FL) before pooling, with everything else unchanged: hyperparameters (Supplementary Table 29),
seed 1111, the same training, validation and held-out records, 500 rounds, and selection at the round with the
highest pooled validation AUC. It is evaluated on each site's held-out partition standardised with the site's
training mean and SD.

Inputs (FL_SITESTD_CENTRAL_DIR, default <FL_OUTPUT_ROOT>/central_site_standardisation)
  sepsis_centralised_sitestd_test_predictions.csv   sepsis held-out predictions, in local-partition order (checked
                                                     against the local model's predictions)
  models/<task>_centralised_sitestd_BEST.json and models/<task>_centralised_sitestd_GLOBAL_round_<r>.json
          AMI and diabetes (r = common FL-HistAgg round), scored here on
          <FL_OUTPUT_ROOT>/<Cohort>/heldout_seed1111/site_<s>_heldout.csv standardised with
          site_scalers/site_<s>_scaler_xgb.json, as the platform does it; per-site Brier scores are checked
          against models/run_checks.csv
  <FL_OUTPUT_ROOT>/compact_predictions/<task>_compact_predictions.csv (local, FL-HistAgg, centralised) (build_compact_predictions_combined.py)
Paired bootstrap: the same 1,000 stratified resamples (seed 1111) as Supplementary Tables 2, 13 and 19.
Calibration fits: functions/common/calibration.py, as in Supplementary Tables 21, 22 and 25.
Output (aggregate): results_site_std_centralised.csv, calibration_site_std_centralised.csv in FL_SITESTD_CENTRAL_DIR
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

REPO_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))   # folder with Sepsis, AMI, Diabetes
HERE = Path(os.environ.get("FL_SITESTD_CENTRAL_DIR", OUTPUT_ROOT / "central_site_standardisation"))
sys.path.insert(0, str(REPO_DIR))
from functions.common.calibration import fit_intercept, fit_slope  # noqa: E402

B, SEED, EPS = 1000, 1111, 1e-6
ROOT = OUTPUT_ROOT
CMP = OUTPUT_ROOT / "compact_predictions"
TASKS = {"Sepsis": {"prefix": "sepsis", "sites": ["1", "2", "3", "4"], "fl_round": 359},
         "AMI": {"prefix": "ami", "sites": ["1", "2", "3", "4", "5", "6"], "fl_round": 200},
         "Diabetes": {"prefix": "diabetes", "sites": ["A", "B", "C"], "fl_round": 448}}


def strat_indices(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty((B, len(y)), dtype=np.int64)
    for r in range(B):
        out[r] = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
    return out


def pct(a):
    a = a[np.isfinite(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ece(p, y, bins=10):
    o = np.argsort(p, kind="stable")
    ps, ys = p[o], y[o]
    e = np.linspace(0, len(p), bins + 1).round().astype(int)
    return float(sum((hi - lo) / len(p) * abs(ys[lo:hi].mean() - ps[lo:hi].mean()) for lo, hi in zip(e[:-1], e[1:])))


def standardise(X, mean, scale):
    """(X - mean) / scale exactly as the FedEMR.ai platform (each step in float64, rounded back to float32)."""
    X = (X.astype(np.float64) - np.asarray(mean, dtype=np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(scale, dtype=np.float64)).astype(np.float32)


def score(model_path, scaler_path, raw):
    j = json.loads(Path(scaler_path).read_text())
    X = standardise(raw[j["feature_names"]].to_numpy(np.float32), j["mean"], j["scale"])
    b = xgb.Booster()
    b.load_model(str(model_path))
    return b.predict(xgb.DMatrix(X)).astype(np.float64), len(b.get_dump())


rows, cal, checks = [], [], []
chk_path = HERE / "models" / "run_checks.csv"
cchk = pd.read_csv(chk_path, dtype={"site": str}) if chk_path.exists() else None
for task, cfg in TASKS.items():
    cmp_ = pd.read_csv(CMP / f"{cfg['prefix']}_compact_predictions.csv", dtype={"site": str})
    if task == "Sepsis":
        new = pd.read_csv(HERE / "sepsis_centralised_sitestd_test_predictions.csv")
    for s in cfg["sites"]:
        label = f"Site {s}"
        c = cmp_[cmp_.site == label].reset_index(drop=True)
        y = c.outcome.to_numpy(int)
        if task == "Sepsis":
            a = new[new.site == f"Site{s}"].reset_index(drop=True)
            assert np.array_equal(a.outcome.to_numpy(int), y), "record order"
            assert np.abs(a.p_local_rerun - c.p_local).max() < 2e-6, "local predictions differ: record order"
            p_best, p_flr = a.p_c_sitestd_best.to_numpy(), a.p_c_sitestd_r359.to_numpy()
        else:
            raw = pd.read_csv(ROOT / task / "heldout_seed1111" / f"site_{s}_heldout.csv")
            assert np.array_equal(raw[raw.columns[0]].to_numpy(int), y), (task, s, "record order")
            scaler = ROOT / task / "site_scalers" / f"site_{s}_scaler_xgb.json"
            p_best, _ = score(HERE / "models" / f"{cfg['prefix']}_centralised_sitestd_BEST.json", scaler, raw)
            p_flr, n_flr = score(HERE / "models" / f"{cfg['prefix']}_centralised_sitestd_GLOBAL_round_{cfg['fl_round']}.json", scaler, raw)
            assert n_flr == cfg["fl_round"] + 1
            ref = cchk[(cchk.task == task) & (cchk.site == s)].iloc[0]
            d1 = abs(float(np.mean((p_best - y) ** 2)) - ref.brier_best)
            d2 = abs(float(np.mean((p_flr - y) ** 2)) - ref.brier_fl_round)
            checks.append({"task": task, "site": label, "n": len(y), "n_run": int(ref.n),
                           "brier_best_absdiff_vs_run": d1, "brier_flround_absdiff_vs_run": d2})
            assert len(y) == int(ref.n) and d1 < 1e-6 and d2 < 1e-6, (task, s, d1, d2)
        P = {"local": c.p_local.to_numpy(), "fl": c.p_fl_wn.to_numpy(), "c_site": c.p_c_site_wn.to_numpy(),
             "c_pool": c.p_c_pool_wn.to_numpy(), "c_sitestd": p_best, "c_sitestd_flr": p_flr}
        idx = strat_indices(y, np.random.default_rng(SEED))
        yb = y[idx]
        Bs = {k: float(np.mean((v - y) ** 2)) for k, v in P.items()}
        Bb = {k: ((v[idx] - yb) ** 2).mean(1) for k, v in P.items()}
        d = lambda q: (Bs[q] - Bs["local"], Bb[q] - Bb["local"])  # noqa: E731
        for q in ("fl", "c_site", "c_pool", "c_sitestd"):
            v, vb = d(q)
            rows.append({"task": task, "site": label, "quantity": f"{q} - local", "estimate": v, "lo": pct(vb)[0],
                         "hi": pct(vb)[1], "brier": Bs[q]})
        (fl, flb), (cs, csb) = d("fl"), d("c_sitestd")
        con, conb = abs(cs) - abs(fl), np.abs(csb) - np.abs(flb)
        lo, hi = pct(conb)
        cls = ("favours FL" if lo > 0.01 else "favours centralised" if hi < -0.01
               else "negligible" if (lo >= -0.01 and hi <= 0.01) else "inconclusive")
        rows.append({"task": task, "site": label, "quantity": "contrast |c_sitestd - local| - |fl - local|", "estimate": con,
                     "lo": lo, "hi": hi, "classification": cls})
        diff = P["c_sitestd_flr"] - P["fl"]
        bd = Bb["c_sitestd_flr"] - Bb["fl"]
        rows.append({"task": task, "site": label, "quantity": "c_sitestd(FL round) - fl, Brier", "fl_round": cfg["fl_round"],
                     "trees": cfg["fl_round"] + 1, "estimate": Bs["c_sitestd_flr"] - Bs["fl"], "lo": pct(bd)[0], "hi": pct(bd)[1],
                     "brier": Bs["c_sitestd_flr"], "max_abs_prediction_difference": float(np.abs(diff).max()),
                     "median_abs_prediction_difference": float(np.median(np.abs(diff))),
                     "correlation_logit": float(np.corrcoef(logit(P["c_sitestd_flr"]), logit(P["fl"]))[0, 1])})
        p = P["c_sitestd"]
        z, zb = logit(p)[None, :], logit(p)[idx]
        ai, oki = fit_intercept(zb, yb.astype(float))
        _, bi, oks = fit_slope(zb, yb.astype(float))
        a0, _ = fit_intercept(z, y[None, :].astype(float))
        _, b0, _ = fit_slope(z, y[None, :].astype(float))
        ai[~oki], bi[~oks] = np.nan, np.nan
        cal.append({"task": task, "site": label, "n": len(y), "observed_rate": float(y.mean()), "mean_predicted": float(p.mean()),
                    "brier": Bs["c_sitestd"], "intercept": float(a0[0]), "intercept_lo": pct(ai)[0], "intercept_hi": pct(ai)[1],
                    "slope": float(b0[0]), "slope_lo": pct(bi)[0], "slope_hi": pct(bi)[1], "ece": ece(p, y.astype(float)),
                    "failed_replicates": int((~oki).sum() + (~oks).sum())})
R = pd.DataFrame(rows)
R.to_csv(HERE / "results_site_std_centralised.csv", index=False)
pd.DataFrame(cal).to_csv(HERE / "calibration_site_std_centralised.csv", index=False)
if checks:
    pd.DataFrame(checks).to_csv(HERE / "models" / "device_checks.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
print(pd.DataFrame(cal).round(3).to_string())
