"""
Patient-level held-out predictions of the three XGBoost models in the main analyses, one file per
clinical task: local XGBoost, centralised XGBoost (site standardisation) and FL-HistAgg.

Source: the prediction files of the latest complete XGBoost HistAgg analysis run of each task
    <DATA_ROOT>/<Cohort>/xgb_hist_agg_analysis/xgb_hist_agg_analysis_<timestamp>/heldout_eval/
        site_<s>_local_primary_heldout_round_*_predictions.csv
        site_<s>_central_primary_heldout_predictions.csv
        site_<s>_fl_site_primary_heldout_round_*_predictions.csv
made by run_xgb_hist_agg_heldout_eval.py (or run_xgb_hist_agg_all_cohorts.py). At each site, all three
models were given the same input: the site's held-out records standardised with the site's
training mean and SD.

Records are the fixed held-out partition of each site (Table 1), in partition order. Record IDs
are the ones in <Cohort>/patient_predictions/linkage_key_DO_NOT_SHARE.csv (made by
export_patient_predictions.py); the script checks that each record's row in the site file matches
the key, and that every prediction file has the same outcomes in the same order.

Output: <DATA_ROOT>/<Cohort>/patient_predictions/<cohort>_xgb_heldout_predictions.csv
    cohort                                     Sepsis, AMI or Diabetes
    site                                       site label as in the manuscript
    record_id                                  study record identifier (see the linkage key)
    outcome                                    1 = outcome present, 0 = absent
    prob_xgb_local                             local XGBoost (the site's own model)
    prob_xgb_centralised_site_standardisation  centralised XGBoost, site training mean/SD
    prob_xgb_fl_histagg                        FL-HistAgg, global model at the common selected round
Patient-level data: keep on this computer.

Settings (environment variables, as in run_xgb_hist_agg_all_cohorts.py)
    FL_PROJECT_ROOT, FL_OUTPUT_ROOT (DATA_ROOT), FL_COHORTS
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_xgb_hist_agg_all_cohorts as D  # noqa: E402

LABELS = {"sepsis": "Sepsis", "ami": "AMI", "diabetes": "Diabetes"}
MODELS = [("prob_xgb_local", "local", "site_{s}_local_primary_heldout_round_*_predictions.csv"),
          ("prob_xgb_centralised_site_standardisation", "central", "site_{s}_central_primary_heldout_predictions.csv"),
          ("prob_xgb_fl_histagg", "fl_site", "site_{s}_fl_site_primary_heldout_round_*_predictions.csv")]
TOL = 1e-6


def latest_run(name):
    base = D.OUTPUT_ROOT / D.COHORTS[name]["folder"] / "xgb_hist_agg_analysis"
    runs = sorted(p for p in base.glob("xgb_hist_agg_analysis_*")
                  if (p / "heldout_eval" / "heldout_primary_all_model_metrics.csv").is_file())
    if not runs:
        sys.exit(f"No held-out run in {base}: run run_xgb_hist_agg_heldout_eval.py first.")
    return runs[-1] / "heldout_eval"


def one(folder, pattern):
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {pattern} in {folder}, found {len(hits)}.")
    return hits[0]


def export(name):
    cfg = D.cohort_config(name)
    ev = latest_run(name)
    metrics = pd.read_csv(ev / "heldout_primary_all_model_metrics.csv", dtype={"site_id": str})
    base = D.OUTPUT_ROOT / D.COHORTS[name]["folder"] / "patient_predictions"
    key = pd.read_csv(base / "linkage_key_DO_NOT_SHARE.csv")
    parts = []
    for s in D.COHORTS[name]["sites"]:
        # held-out partition of the site, as used in the analysis (row_id = row of the site file)
        test = pd.read_csv(sorted(Path(cfg["fl_site_results_dirs"][s]).rglob("test_partition_scaled.csv"))[0])
        k = key[key["site"] == f"Site {s}"]
        if len(k) != len(test) or not np.array_equal(k["site_row"].to_numpy(), test["row_id"].to_numpy()):
            raise ValueError(f"{name} site {s}: held-out records do not match the linkage key.")
        y_ref = test.iloc[:, 1].to_numpy(int)
        part = pd.DataFrame({"cohort": LABELS[name], "site": f"Site {s}",
                             "record_id": k["record_id"].to_numpy(), "outcome": y_ref})
        for col, model_type, pattern in MODELS:
            f = one(ev, pattern.format(s=s))
            cols = pd.read_csv(f, nrows=0).columns
            p = pd.read_csv(f, usecols=[cols[0], "pred_prob"])
            if not np.array_equal(p[cols[0]].to_numpy(int), y_ref):
                raise ValueError(f"{f.name}: outcomes differ from the held-out partition.")
            ref = metrics.loc[(metrics["site_id"] == s) & (metrics["model_type"] == model_type), "brier"]
            brier = float(np.mean((p["pred_prob"].to_numpy() - y_ref) ** 2))
            if len(ref) != 1 or abs(float(ref.iloc[0]) - brier) > TOL:
                raise ValueError(f"{f.name}: Brier score differs from the analysis metrics.")
            part[col] = p["pred_prob"].to_numpy()
        n = D.COHORTS[name]["heldout_n"][s]
        if len(part) != n:
            raise ValueError(f"{name} site {s}: n={len(part)}, Table 1 says {n}.")
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    path = base / f"{name}_xgb_heldout_predictions.csv"
    out.to_csv(path, index=False, float_format="%.9g")  # 9 significant digits: exact for float32
    print(f"{name}: {len(out)} records from {ev.parent.name} -> {path}")
    return out


def main():
    for name in D.COHORTS_TO_RUN:
        export(name)


if __name__ == "__main__":
    main()
