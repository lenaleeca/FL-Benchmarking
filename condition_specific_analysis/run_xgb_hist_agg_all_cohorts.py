"""
Run the XGBoost HistAgg analysis (functions.executor.run_analysis) for the three clinical tasks
with the FedEMR.ai run folders.

This analysis produces the values of the supplementary tables that involve XGBoost:
    Supplementary Tables 2 and 3   fidelity recovery and transportability (FL - local, centralised - local,
                                   within-network and leave-site-out, paired bootstrap 95% CIs)
    Supplementary Tables 4 and 5   AUC and Brier score, XGBoost rows (Supplementary Tables 11 and 12 use
                                   the same centralised values)
    Supplementary Tables 7 and 8   sex- and age-stratified AUC
    Supplementary Table 9          AMI AUPRC, XGBoost rows

Evaluation (all models use the same fixed held-out records: each site's 15% held-out
partition, seed 1111, as in manuscript Table 1)
    Site level            every model (local, FL, centralised) gets the same input: the site's
                          held-out records standardised with the site's training mean/SD.
    Pooled (centralised)  all sites' held-out records combined, standardised with the pooled
                          training mean/SD.
    Leave-site-out        the excluded site's held-out records standardised with that site's
                          training mean/SD, for the FL and the centralised model.
    FL_CENTRAL_SITE_STANDARDISATION=model gives the centralised model its own training mean/SD at
    site level instead (a comparison; output in xgb_hist_agg_analysis_central_model_standardisation).
    Strata                the stratum files saved in each FL site's partitions/stratified folder
                          (reuse_saved_strata=True), for Supplementary Tables 7 and 8.

Centralised models: the models packaged by package_central_models.py (step central):
    <FL_OUTPUT_ROOT>/<Cohort>/central_selected_models/          within-network XGBoost and its scaler
    <FL_OUTPUT_ROOT>/<Cohort>/central_leave_site_out_models/    one XGBoost model and scaler per
                                                                excluded site
    They were trained on the combined site-level training partitions (leave-site-out: of the
    other sites), so no held-out record was used to train or select them.
FL and local run folders are found by pattern in <FL_PROJECT_ROOT>/<Cohort>/federated_learning_result;
each pattern must match exactly one folder. The held-out size of every site is checked
against Table 1 before the analysis runs.

Outputs
    <FL_OUTPUT_ROOT>/<Cohort>/xgb_hist_agg_analysis/xgb_hist_agg_analysis_<timestamp>/
        heldout_eval/   metrics and prediction CSVs (patient-level: keep on this computer),
                        central_model_inputs/, heldout_primary_central_pooled_metrics.csv,
                        fidelity_recovery_differences.csv, heldout_stratified_all_model_metrics.csv
        xgb_hist_agg_analysis_report_<timestamp>.docx

Settings (environment variables, e.g. in a PyCharm run configuration)
    FL_PROJECT_ROOT   folder with Sepsis, AMI and Diabetes (default: the folder containing this repository)
    FL_OUTPUT_ROOT    default: the folder containing this repository (the data folder)
    FL_COHORTS        comma-separated, default "sepsis,ami,diabetes"

Run: right-click > Run in PyCharm (takes a few minutes per cohort).

Separate runs
    run_xgb_hist_agg_heldout_eval.py      held-out evaluation only (site-level, pooled, stratified,
                                          within-network paired differences)
    run_xgb_hist_agg_leave_site_out.py    leave-site-out analysis only, added to the latest held-out
                                          run of each cohort
    Both use the settings and the cohort configuration of this script.

Model files and long paths (Windows)
    XGBoost 2 and later resolve a model file's path to its real location before opening it
    (std::filesystem::weakly_canonical), so a drive letter made with subst does not shorten it,
    and paths longer than 259 characters cannot be opened. use_long_path_safe_model_loading()
    makes functions.xgb.load_models read each model file in Python (with the Windows extended-length
    path prefix, which has no length limit) and pass the bytes to XGBoost. The model is the same; nothing else changes.
"""

import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from functions.executor import run_analysis  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("FL_PROJECT_ROOT", REPO_DIR.parent))
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))
COHORTS_TO_RUN = [c.strip().lower() for c in
                  os.environ.get("FL_COHORTS", "sepsis,ami,diabetes").split(",") if c.strip()]
FLR = "federated_learning_result"
CENTRAL_SITE_STANDARDISATION = os.environ.get("FL_CENTRAL_SITE_STANDARDISATION", "site").strip().lower()
if CENTRAL_SITE_STANDARDISATION not in ("site", "model"):
    sys.exit("FL_CENTRAL_SITE_STANDARDISATION must be 'site' or 'model'.")
OUT_NAME = "xgb_hist_agg_analysis" + ("" if CENTRAL_SITE_STANDARDISATION == "site" else "_central_model_standardisation")

# Site label (manuscript) -> FedEMR.ai site number; site size (Table 1, n) and held-out n.
COHORTS = {
    "sepsis": {"folder": "Sepsis",
               "sites": {"1": 1, "2": 2, "3": 3, "4": 4},
               "n": {"1": 6837, "2": 2337, "3": 3112, "4": 993},
               "heldout_n": {"1": 1026, "2": 351, "3": 467, "4": 149}},
    "ami": {"folder": "AMI",
            "sites": {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6},
            "n": {"1": 4248, "2": 1180, "3": 442, "4": 650, "5": 1152, "6": 778},
            "heldout_n": {"1": 637, "2": 177, "3": 66, "4": 98, "5": 173, "6": 117}},
    "diabetes": {"folder": "Diabetes",
                 "sites": {"A": 1, "B": 2, "C": 3},
                 "n": {"A": 8018, "B": 6228, "C": 4635},
                 "heldout_n": {"A": 1203, "B": 934, "C": 695}},
}


def _extended_path(path):
    """Absolute path; on Windows with the extended-length prefix, not limited to 260 characters."""
    p = os.path.abspath(os.fspath(path))
    if os.name != "nt" or p.startswith("\\\\?\\"):
        return p
    if p.startswith("\\\\"):  # network share
        return "\\\\?\\UNC\\" + p[2:]
    return "\\\\?\\" + p


def use_long_path_safe_model_loading():
    """Load XGBoost model files from bytes read in Python (see 'Model files and long paths')."""
    import xgboost as xgb
    from functions.xgb import load_models

    def _load_xgb_model(model_path):
        with open(_extended_path(model_path), "rb") as f:
            raw = f.read()
        booster = xgb.Booster()
        booster.load_model(bytearray(raw))
        return booster

    load_models._load_xgb_model = _load_xgb_model


def one(pattern):
    hits = sorted(p for p in glob.glob(str(pattern)) if Path(p).is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one folder for {pattern}, found {len(hits)}: {hits}")
    return Path(hits[0])


def lso_fl_dir(base, k):
    for name in ("fl", "federated_learning"):
        d = base / "xgb_hist_agg_leave_site_out" / f"leave_site_{k}" / name
        if d.is_dir():
            return d
    raise FileNotFoundError(f"No fl or federated_learning folder for leave_site_{k} in {base}.")


def packaged(name, folder_name):
    """Manifest of a package_central_models.py output folder, checked against its MD5s."""
    import hashlib
    folder = OUTPUT_ROOT / COHORTS[name]["folder"] / folder_name
    manifest = json.loads((folder / "manifest.json").read_text())
    for m in manifest["models"].values():
        for f in m["files"]:
            if hashlib.md5((folder / f["file"]).read_bytes()).hexdigest() != f["md5"]:
                raise ValueError(f"{folder / f['file']} differs from manifest.json.")
    return folder, manifest


def cohort_config(name):
    cfg = COHORTS[name]
    base = PROJECT_ROOT / cfg["folder"] / FLR
    sites = cfg["sites"]
    central_dir, central = packaged(name, "central_selected_models")
    lso_dir, lso_models = packaged(name, "central_leave_site_out_models")
    fl_sites = {s: one(base / "xgb_hist_agg" / f"site-aa68-{k:02d}_xgb_hist_agg_*") for s, k in sites.items()}
    lso = {}
    for s, k in sites.items():
        fl_dir = lso_fl_dir(base, k)
        lso[s] = {
            "fl_site_results_dirs": {o: one(fl_dir / f"site-aa68-{j:02d}_xgb_hist_agg_*")
                                     for o, j in sites.items() if o != s},
            "server_results_dir": one(fl_dir / "server_run_xgb_hist_agg_*"),
            "central_results_dir": lso_dir / lso_models["models"][s]["model_file"],
            "central_scaler_params": lso_dir / lso_models["models"][s]["scaler_params"],
        }
    return {
        "site_sample_sizes": cfg["n"],
        "fl_site_results_dirs": fl_sites,
        "server_results_dir": one(base / "xgb_hist_agg" / "server_run_xgb_hist_agg_*"),
        "central_results_dir": central_dir / central["models"]["xgb"]["model_file"],
        "central_scaler_params": central_dir / central["models"]["xgb"]["scaler_params"],
        "local_results_dirs": {s: one(base / "xgb_local" / f"site_{k}" / "site-aa68-07_xgb_hist_agg_*")
                               for s, k in sites.items()},
        "leave_site_out_runs": lso,
    }


def check_heldout_sizes(name, run_cfg):
    """Each site's held-out partition must have the Table 1 size."""
    for s, d in run_cfg["fl_site_results_dirs"].items():
        files = sorted(Path(d).rglob("test_partition_raw.csv"))
        if len(files) != 1:
            raise FileNotFoundError(f"{d}: expected one test_partition_raw.csv, found {len(files)}.")
        n = len(pd.read_csv(files[0], usecols=[0]))
        expected = COHORTS[name]["heldout_n"][s]
        if n != expected:
            raise ValueError(f"{name} site {s}: held-out n={n}, Table 1 says {expected}.")


def main():
    use_long_path_safe_model_loading()
    for name in COHORTS_TO_RUN:
        run_cfg = cohort_config(name)
        check_heldout_sizes(name, run_cfg)
        out_root = OUTPUT_ROOT / COHORTS[name]["folder"] / OUT_NAME
        print("=" * 80)
        print(f"{name}: XGBoost HistAgg analysis -> {out_root}")
        print("=" * 80)
        run_analysis(
            model_family="xgb",
            algorithm_name="xgb_hist_agg",
            output_root_dir=out_root,
            site_sample_sizes=run_cfg["site_sample_sizes"],
            fl_site_results_dirs=run_cfg["fl_site_results_dirs"],
            server_results_dir=run_cfg["server_results_dir"],
            central_results_dir=run_cfg["central_results_dir"],
            central_scaler_params=run_cfg["central_scaler_params"],
            central_site_standardisation=CENTRAL_SITE_STANDARDISATION,
            local_results_dirs=run_cfg["local_results_dirs"],
            best_round=None,
            include_timing_data_summary=False,
            secondary_analysis=False,
            stratified_analysis=True,
            reuse_saved_strata=True,
            age_col="age",
            sex_col="sex",
            paired_comparison_analysis=True,
            leave_site_out_analysis=True,
            leave_site_out_runs=run_cfg["leave_site_out_runs"],
            verbose=False,
        )
    print("\nDone.")


if __name__ == "__main__":
    main()
