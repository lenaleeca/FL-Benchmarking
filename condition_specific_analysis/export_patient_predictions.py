"""
De-identified patient-level predictions on the held-out data, for the two XGBoost models compared
in the main analyses: centralised XGBoost and FL-HistAgg (the primary FL configuration).

Standardisation (as in the analysis): site-level results use each site's held-out records
standardised with that site's training mean/SD, the same input for both models; the pooled result
of the centralised model uses all held-out records standardised with the pooled training mean/SD.
    prob_centralised_xgboost_site    centralised XGBoost, site training mean/SD
                                     (site_scalers/site_<k>_scaler_xgb.json)
    prob_centralised_xgboost_pooled  centralised XGBoost, pooled training mean/SD
                                     (central_selected_models/scaler_params_xgb.json)
    prob_fl_histagg                  FL-HistAgg, site training mean/SD, as in FL training; global
                                     model at the common round (fl_histagg_selected_model/)
The models are on the same rows, so they can be compared on the same records (paired).

De-identification: no predictors, dates or identifiers are kept. Records stay in the order of the
held-out partition, which is already a random order (the seed-1111 permutation of the site file),
and get record IDs in that order. Keeping this order means the bootstrap CIs computed from the
shared files reproduce the reported CIs exactly (the bootstrap resamples records by position).
The key linking record IDs to rows of the site files is written only to the cohort folder and
must not be shared.

Inputs (DATA_ROOT, default: the folder containing this repository)
    <Cohort>/heldout_seed1111/central_heldout.csv, heldout_counts.csv
    <Cohort>/central_selected_models/, <Cohort>/fl_histagg_selected_model/, <Cohort>/site_scalers/
Outputs
    Per model (step 3), in <DATA_ROOT>/<Cohort>/patient_predictions/:
        <cohort>_centralised_xgboost_heldout_predictions.csv
        <cohort>_fl_histagg_heldout_predictions.csv
        linkage_key_DO_NOT_SHARE.csv
    Combined per cohort (step 4), in <DATA_ROOT>/shared_patient_predictions/:
        <cohort>_heldout_predictions.csv        one row per held-out record, both models
        README.txt                               data dictionary and methods
        compute_metrics_from_shared_predictions.py   reproduces the metrics (numpy, pandas, scikit-learn)
        metrics_from_shared_predictions.csv      output of that script

Run after package_central_models.py (steps site_scalers and fl_histagg). No settings needed.
Settings (optional): FL_PROJECT_ROOT = DATA_ROOT; FL_COHORTS.
"""

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("central_eval", HERE / "run_central_heldout_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

SHARED = "shared_patient_predictions"
METRICS_SCRIPT = HERE / "compute_metrics_from_shared_predictions.py"
PROB_FORMAT = "%.8f"
LABELS = {  # cohort label, record-ID prefix, outcome definition
    "sepsis": ("Sepsis", "SEP", "Adult Sepsis Event (ASE)"),
    "ami": ("AMI", "AMI", "acute myocardial infarction"),
    "diabetes": ("Diabetes", "DIA", "diabetes mellitus"),
}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_fl_model(folder):
    import xgboost as xgb
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    entry = manifest["files"][0]
    if md5(folder / entry["file"]) != entry["md5"]:
        raise ValueError(f"{folder}/{entry['file']} differs from manifest.json.")
    booster = xgb.Booster()
    booster.load_model(str(folder / entry["file"]))
    selection = json.loads((folder / "selection.json").read_text())
    return {"family": "xgb", "booster": booster, "path": folder / entry["file"]}, selection


def site_label(s):
    return f"Site {s}"


def run_cohort(name, cfg, data_root=ev.DATA_ROOT):
    label, prefix, outcome_def = LABELS[name]
    base = Path(data_root) / cfg["folder"]
    held = pd.read_csv(base / "heldout_seed1111" / "central_heldout.csv", dtype={"site_id": str})
    outcome = [c for c in held.columns if c not in ev.META][0]
    sites = cfg["sites"]
    n_by_site = held["site_id"].value_counts().reindex(sites).fillna(0).astype(int)
    if not n_by_site.equals(pd.Series(cfg["table1_heldout_n"]).reindex(sites)):
        raise ValueError(f"{name}: held-out counts {n_by_site.to_dict()} differ from Table 1.")

    # models and preprocessing
    ev.check_manifest(base / "central_selected_models")
    central = ev.load_model("xgb", base / "central_selected_models")
    mean, scale, features = ev.load_scaler(base / "central_selected_models" / "scaler_params_xgb.json")
    if [c for c in held.columns if c not in ev.META][1:] != features:
        raise ValueError(f"{name}: predictor columns differ from the model's scaler_params.")
    fl, selection = load_fl_model(base / "fl_histagg_selected_model")
    site_scalers = ev.load_site_scalers(base / "site_scalers", "xgb", sites, features)

    X = held[features].to_numpy(np.float32)
    p_central_pooled = ev.predict(central, ev.standardise(X, mean, scale))
    p_central_site = np.full(len(held), np.nan)
    p_fl = np.full(len(held), np.nan)
    for s in sites:
        rows = (held["site_id"] == s).to_numpy()
        s_mean, s_scale = site_scalers[s]
        X_site = ev.standardise(X[rows], s_mean, s_scale)
        p_central_site[rows] = ev.predict(central, X_site)
        p_fl[rows] = ev.predict(fl, X_site)

    # de-identify: record IDs in the (random) order of the held-out partition
    parts, keys = [], []
    for s in sites:
        idx = np.flatnonzero((held["site_id"] == s).to_numpy())
        ids = [f"{prefix}-{s}-{i:04d}" for i in range(1, len(idx) + 1)]
        parts.append(pd.DataFrame({"cohort": label, "site": site_label(s), "record_id": ids,
                                   "outcome": held[outcome].to_numpy(int)[idx],
                                   "prob_centralised_xgboost_site": p_central_site[idx],
                                   "prob_centralised_xgboost_pooled": p_central_pooled[idx],
                                   "prob_fl_histagg": p_fl[idx]}))
        keys.append(pd.DataFrame({"record_id": ids, "site": site_label(s), "site_row": held["site_row"].to_numpy()[idx]}))
    combined = pd.concat(parts, ignore_index=True)

    # step 3: one file per model
    out = base / "patient_predictions"
    out.mkdir(exist_ok=True)
    keep = ["cohort", "site", "record_id", "outcome"]
    combined[keep].assign(model="Centralised XGBoost",
                          predicted_probability_site_standardised=combined["prob_centralised_xgboost_site"],
                          predicted_probability_pooled_standardised=combined["prob_centralised_xgboost_pooled"]).to_csv(
        out / f"{name}_centralised_xgboost_heldout_predictions.csv", index=False, float_format=PROB_FORMAT)
    combined[keep].assign(model="FL-HistAgg", predicted_probability=combined["prob_fl_histagg"]).to_csv(
        out / f"{name}_fl_histagg_heldout_predictions.csv", index=False, float_format=PROB_FORMAT)
    pd.concat(keys, ignore_index=True).to_csv(out / "linkage_key_DO_NOT_SHARE.csv", index=False)

    # step 4: combined file for sharing
    shared = Path(data_root) / SHARED
    shared.mkdir(exist_ok=True)
    path = shared / f"{name}_heldout_predictions.csv"
    combined.to_csv(path, index=False, float_format=PROB_FORMAT)

    # checks: written files reproduce the predictions; centralised results match the main analysis
    back = pd.read_csv(path, dtype={"site": str})
    for col in ("prob_centralised_xgboost_site", "prob_centralised_xgboost_pooled", "prob_fl_histagg"):
        if np.abs(back[col].to_numpy() - combined[col].to_numpy()).max() > 5e-9:
            raise ValueError(f"{name}: {col} in {path.name} does not reproduce the predictions.")
    main = Path(data_root) / "standardised_heldout_metrics_all_cohorts.csv"
    if main.exists():
        m = pd.read_csv(main, dtype={"site_id": str})
        m = m[(m["cohort"] == name) & (m["model"] == "xgb")]
        checks = [("pooled", "All", combined, "prob_centralised_xgboost_pooled")]
        checks += [("site", s, combined[combined["site"] == site_label(s)], "prob_centralised_xgboost_site") for s in sites]
        for evaluation, s, rows, col in checks:
            ref = m[(m["evaluation"] == evaluation) & (m["site_id"] == s)]
            brier = float(np.mean((rows[col] - rows["outcome"]) ** 2))
            if len(ref) != 1 or abs(ref["brier"].iloc[0] - brier) > 1e-9:
                raise ValueError(f"{name}: centralised {evaluation} {s} predictions differ from the main analysis.")
    print(f"[{name}] {len(combined)} records ({', '.join(f'{site_label(s)} {int(n)}' for s, n in n_by_site.items())}); "
          f"FL-HistAgg round {selection['best_round']}; files: {out.name}/ and {SHARED}/{path.name}")
    return {"cohort": label, "key": name, "n": len(combined), "outcome": outcome_def, "sites": n_by_site,
            "events": combined.groupby("site")["outcome"].sum(), "fl_round": selection["best_round"],
            "fl_trees": selection["n_trees"], "fl_val_auc": selection["mean_validation_auc"],
            "central_selection": central["selection"]}


def write_readme(folder, info):
    L = ["De-identified held-out predictions: centralised XGBoost and FL-HistAgg", "=" * 72, "",
         "Study: Federated versus centralised learning across clinical prediction tasks: fidelity to local",
         "model performance and transportability.", "",
         "FILES",
         "  <cohort>_heldout_predictions.csv          one row per held-out record (see DATA DICTIONARY)"]
    for i in info:
        L.append(f"      {i['key']}_heldout_predictions.csv: {i['n']:,} records")
    L += ["  compute_metrics_from_shared_predictions.py   reproduces the metrics (Python 3, numpy, pandas,",
          "                                             scikit-learn): python compute_metrics_from_shared_predictions.py",
          "  metrics_from_shared_predictions.csv        output of that script", "",
          "DATA DICTIONARY",
          "  cohort                     Sepsis, AMI or Diabetes (clinical task)",
          "  site                       site label as in the manuscript (task-specific; the same label does not",
          "                             indicate the same institution across tasks)",
          "  record_id                  study record identifier (cohort, site, sequence number), unique within the file",
          "  outcome                    1 = outcome present, 0 = absent",
          "  prob_centralised_xgboost_site    predicted probability, centralised XGBoost, predictors standardised",
          "                                   with the site's training mean and SD (site-level results)",
          "  prob_centralised_xgboost_pooled  predicted probability, centralised XGBoost, predictors standardised",
          "                                   with the pooled training mean and SD (pooled result)",
          "  prob_fl_histagg                  predicted probability, FL-HistAgg, predictors standardised with the",
          "                                   site's training mean and SD (as in FL training)", "",
          "OUTCOMES AND RECORDS"]
    for i in info:
        per_site = ", ".join(f"Site {s} {int(n)} ({int(i['events'][f'Site {s}'])} outcomes)"
                             for s, n in i["sites"].items())
        L.append(f"  {i['cohort']}: outcome = {i['outcome']}; {i['n']:,} records: {per_site}")
    L += ["  The records are the 15% held-out evaluation partitions of all sites (Table 1), the same fixed records",
          "  for both models. None of them was used to train or select either model.", "",
          "MODELS",
          "  Centralised XGBoost: one model trained on the combined training partitions of all sites (70% of each",
          "    site) and selected on their combined validation partitions.",
          "  FL-HistAgg: the global federated XGBoost model (histogram aggregation) at the common communication",
          "    round with the highest mean validation AUC across sites (primary FL analysis).",
          "  Standardisation: at site level, both models were given the same input, each site's records",
          "    standardised with that site's training mean and SD. For the pooled result, the centralised model",
          "    was given all records standardised with the pooled training mean and SD."]
    for i in info:
        L.append(f"    {i['cohort']}: FL-HistAgg round {i['fl_round']} ({i['fl_trees']} trees; mean validation AUC "
                 f"{i['fl_val_auc']:.3f}); centralised XGBoost {i['central_selection']}")
    L += ["  Site-level centralised metrics use prob_centralised_xgboost_site; the pooled centralised metric uses",
          "  prob_centralised_xgboost_pooled. FL-HistAgg has one set of predictions for site-level and pooled",
          "  metrics. All models are on the same rows, so they can be compared on the same records (paired).", "",
          "HOW THE STUDY METRICS ARE CALCULATED",
          "  AUC: area under the ROC curve (scikit-learn roc_auc_score).",
          "  Brier score: mean of (predicted probability - outcome)^2.",
          "  AUPRC: average precision (scikit-learn average_precision_score).",
          "  95% CIs: 2.5th and 97.5th percentiles of 1,000 bootstrap replicates, resampling records with and",
          "  without the outcome separately (random seed 1111).",
          "  The script also reports calibration intercept and slope and the paired Brier difference",
          "  (FL-HistAgg minus centralised XGBoost; site level: prob_centralised_xgboost_site, pooled:",
          "  prob_centralised_xgboost_pooled) with a paired bootstrap 95% CI.", "",
          "DE-IDENTIFICATION",
          "  The files contain no predictors, dates, ages, sex, or institutional or patient identifiers.",
          "  Records are in the random order in which they were drawn into the held-out partition, and record",
          "  IDs were assigned in that order. They cannot be linked to source records without the study data.",
          "  Predicted probabilities are rounded to 8 decimal places.",
          "  Keep the records in this order to reproduce the reported bootstrap CIs exactly; the bootstrap",
          "  resamples records by position, so another order gives slightly different CIs.", ""]
    (folder / "README.txt").write_text("\r\n".join(L) + "\r\n", encoding="utf-8")


if __name__ == "__main__":
    unknown = [c for c in ev.COHORTS_TO_RUN if c not in ev.COHORTS]
    if unknown:
        sys.exit(f"Unknown cohort(s) {unknown}; choose from {list(ev.COHORTS)}.")
    print(f"Data folder: {ev.DATA_ROOT}\nCohorts: {ev.COHORTS_TO_RUN}")
    info = [run_cohort(c, ev.COHORTS[c]) for c in ev.COHORTS_TO_RUN]
    shared = ev.DATA_ROOT / SHARED
    write_readme(shared, info)
    shutil.copy2(METRICS_SCRIPT, shared / METRICS_SCRIPT.name)
    sys.dont_write_bytecode = True   # no __pycache__ in the shared folder
    spec = importlib.util.spec_from_file_location("shared_metrics", shared / METRICS_SCRIPT.name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.compute(str(shared))
    res.round(6).to_csv(shared / "metrics_from_shared_predictions.csv", index=False)
    print(f"\nShared folder: {shared}\n  " + "\n  ".join(sorted(p.name for p in shared.iterdir())))
    print("Done.")
