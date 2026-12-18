"""One prediction file per cohort with every XGBoost strategy's predicted risk for each held-out record, for the
paired contrasts and calibration measures (paired_contrasts_calibration_combined.py).

For every held-out record (15% held-out partition of each site, seed-1111 split) the file holds the outcome and the
predicted probability of each XGBoost strategy in Supplementary Tables 2, 3, 13 and 14:

  p_local          local XGBoost of the site
  p_fl_wn          FL-HistAgg, within-network (common round of the primary analysis)
  p_c_site_wn      centralised XGBoost, within-network, site standardisation (primary)
  p_c_pool_wn      centralised XGBoost, within-network, pooled standardisation (sensitivity)
  p_fl_lso         FL-HistAgg trained without the site (leave-site-out)
  p_c_site_lso     centralised XGBoost trained without the site, site standardisation (primary)
  p_c_pool_lso     centralised XGBoost trained without the site, standardised with the pooled training mean and SD of
                   the included sites (sensitivity). Scored here from central_leave_site_out_models
                   (model + scaler_params_leave_site_<s>_xgb.json) and the raw held-out records in heldout_seed1111,
                   with the platform's float32 standardisation.

Checks (the script stops if one fails):
  * the record order and outcomes of patient_predictions and of the held-out-run prediction files agree;
  * the local, FL and centralised predictions in the two sources agree;
  * re-scoring reproduces the saved predictions: within-network pooled standardisation (patient_predictions) and
    leave-site-out site standardisation (held-out run), so the same code path is valid for p_c_pool_lso.

Output (patient-level; outcomes and probabilities only, no predictors; keep with the data):
    <FL_OUTPUT_ROOT>/compact_predictions/<cohort>_compact_predictions.csv and build_checks.csv
Settings: FL_OUTPUT_ROOT (default: the folder containing this repository)
"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

REPO_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))   # folder with Sepsis, AMI, Diabetes
ROOT = OUTPUT_ROOT
OUT = OUTPUT_ROOT / "compact_predictions"
OUT.mkdir(exist_ok=True)

COHORTS = {
    "Sepsis": {"prefix": "sepsis", "sites": ["1", "2", "3", "4"], "run": "xgb_hist_agg_analysis_20261122_113654"},
    "AMI": {"prefix": "ami", "sites": ["1", "2", "3", "4", "5", "6"], "run": "xgb_hist_agg_analysis_20261122_114017"},
    "Diabetes": {"prefix": "diabetes", "sites": ["A", "B", "C"], "run": "xgb_hist_agg_analysis_20261122_114510"},
}
TOL = 2e-6  # saved probabilities are rounded to 8 decimals (patient_predictions) or float32


def standardise(X, mean, scale):
    """(X - mean) / scale exactly as the FedEMR.ai platform (each step in float64, rounded back to float32)."""
    X = np.asarray(X, dtype=np.float32)
    X = (X.astype(np.float64) - np.asarray(mean, dtype=np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(scale, dtype=np.float64)).astype(np.float32)


def score(model_path, scaler_path, raw):
    j = json.loads(Path(scaler_path).read_text())
    X = standardise(raw[j["feature_names"]].to_numpy(np.float32), j["mean"], j["scale"])
    b = xgb.Booster()
    b.load_model(str(model_path))
    assert b.num_features() == X.shape[1], (model_path, b.num_features(), X.shape)
    return b.predict(xgb.DMatrix(X)).astype(np.float64)


def one(pattern):
    hits = sorted(glob.glob(str(pattern)))
    assert len(hits) == 1, (str(pattern), hits)
    return Path(hits[0])


def pred_file(path):
    d = pd.read_csv(path, usecols=lambda c: True, nrows=0)
    outcome = d.columns[0]
    d = pd.read_csv(path, usecols=[outcome, "pred_prob"])
    return d[outcome].to_numpy(int), d["pred_prob"].to_numpy(np.float64)


def check(a, b, what):
    diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert diff < TOL, (what, diff)
    return diff


log = []
for cohort, cfg in COHORTS.items():
    base = ROOT / cohort
    he = base / "xgb_hist_agg_analysis" / cfg["run"] / "heldout_eval"
    pp = pd.read_csv(base / "patient_predictions" / f"{cfg['prefix']}_xgb_heldout_predictions.csv")
    pc = pd.read_csv(base / "patient_predictions" / f"{cfg['prefix']}_centralised_xgboost_heldout_predictions.csv")
    assert (pp["record_id"].to_numpy() == pc["record_id"].to_numpy()).all()
    lso_man = json.loads((base / "central_leave_site_out_models" / "manifest.json").read_text())
    central_json = one(base / "central_selected_models" / "*_xgb_central_*.json")
    frames = []
    for s in cfg["sites"]:
        label = f"Site {s}"
        rows = pp[pp["site"] == label].reset_index(drop=True)
        crow = pc[pc["site"] == label].reset_index(drop=True)
        raw = pd.read_csv(base / "heldout_seed1111" / f"site_{s}_heldout.csv")
        y_raw = raw[raw.columns[0]].to_numpy(int)
        y = rows["outcome"].to_numpy(int)
        assert len(raw) == len(rows) and (y_raw == y).all(), (cohort, s, "raw order")
        # held-out run files (same record order)
        y_l, p_l = pred_file(one(he / f"site_{s}_local_primary_heldout_round_*_predictions.csv"))
        y_f, p_f = pred_file(one(he / f"site_{s}_fl_site_primary_heldout_round_*_predictions.csv"))
        y_c, p_c = pred_file(he / f"site_{s}_central_primary_heldout_predictions.csv")
        y_fl, p_fl_lso = pred_file(one(he / f"site_{s}_fl_site_leave_site_out_leave_site_out_round_*_predictions.csv"))
        y_cl, p_c_site_lso = pred_file(he / f"site_{s}_central_leave_site_out_leave_site_out_predictions.csv")
        for yy in (y_l, y_f, y_c, y_fl, y_cl):
            assert (yy == y).all(), (cohort, s, "outcome order")
        d = {"local": check(p_l, rows["prob_xgb_local"], (cohort, s, "local")),
             "fl": check(p_f, rows["prob_xgb_fl_histagg"], (cohort, s, "fl")),
             "central_site": check(p_c, rows["prob_xgb_centralised_site_standardisation"], (cohort, s, "central site"))}
        # re-scoring checks
        p_pool_wn = score(central_json, base / "central_selected_models" / "scaler_params_xgb.json", raw)
        d["rescore_pool_wn"] = check(p_pool_wn, crow["predicted_probability_pooled_standardised"], (cohort, s, "rescore pooled wn"))
        m = [v for v in lso_man["models"].values() if str(v["excluded_site"]) == s]
        assert len(m) == 1, (cohort, s, "lso manifest")
        m = m[0]
        lso_model = base / "central_leave_site_out_models" / m["model_file"]
        p_site_lso_rs = score(lso_model, base / "site_scalers" / f"site_{s}_scaler_xgb.json", raw)
        d["rescore_site_lso"] = check(p_site_lso_rs, p_c_site_lso, (cohort, s, "rescore site lso"))
        p_c_pool_lso = score(lso_model, base / "central_leave_site_out_models" / m["scaler_params"], raw)
        frames.append(pd.DataFrame({
            "cohort": cohort, "site": label, "record_id": rows["record_id"], "outcome": y,
            "p_local": rows["prob_xgb_local"], "p_fl_wn": rows["prob_xgb_fl_histagg"],
            "p_c_site_wn": rows["prob_xgb_centralised_site_standardisation"],
            "p_c_pool_wn": crow["predicted_probability_pooled_standardised"],
            "p_fl_lso": p_fl_lso, "p_c_site_lso": p_c_site_lso, "p_c_pool_lso": p_c_pool_lso}))
        log.append({"cohort": cohort, "site": label, "n": len(y), "events": int(y.sum()),
                    "lso_model": m["model_file"], "lso_scaler": m["scaler_params"],
                    "fl_lso_file": one(he / f"site_{s}_fl_site_leave_site_out_leave_site_out_round_*_predictions.csv").name,
                    **{f"maxabs_{k}": v for k, v in d.items()}})
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / f"{cfg['prefix']}_compact_predictions.csv", index=False, float_format="%.8f")
pd.DataFrame(log).to_csv(OUT / "build_checks.csv", index=False)
print(pd.DataFrame(log).to_string())
