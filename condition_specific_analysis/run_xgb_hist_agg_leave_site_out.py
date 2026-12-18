"""
XGBoost HistAgg analysis, part 2: leave-site-out analysis only.

Adds the leave-site-out results to a held-out run made by run_xgb_hist_agg_heldout_eval.py (or by
run_xgb_hist_agg_all_cohorts.py). It uses the same functions and settings as the combined run:
functions.xgb.leave_site_out_analysis.run_leave_site_out_analysis, then
functions.common.paired_comparisons.run_paired_comparison_analysis with the held-out and the
leave-site-out metrics (1,000 bootstrap replicates, seed 1111).

Evaluation at each excluded site: its held-out records standardised with its own training mean/SD,
for the leave-site-out FL model and the leave-site-out centralised model (the same input as the
local model). Models: the FL run of the other sites (round with the highest mean validation AUC
across them) and the centralised model trained on the other sites' combined training partitions
(central_leave_site_out_models, from package_central_models.py).

Held-out run used: the latest <FL_OUTPUT_ROOT>/<Cohort>/xgb_hist_agg_analysis/xgb_hist_agg_analysis_*
folder with heldout_eval/heldout_primary_all_model_metrics.csv, or the folder named in
FL_HELDOUT_RUN (one cohort at a time). The held-out run's within-network results are not changed.

Outputs, written to that run's heldout_eval folder
    heldout_leave_site_out_all_model_metrics.csv   leave-site-out metrics (Supplementary Tables 2 and 3)
    heldout_leave_site_out_summary.csv             AUC summary by excluded site
    site_<s>_*_leave_site_out_*_predictions.csv    predictions (patient-level: keep on this computer)
    fidelity_recovery_differences.csv              within-network and leave-site-out Brier and AUC
                                                   differences from the local model (Supplementary Tables 2 and 3)
    paired_within_site_differences.csv             rewritten; recomputed from the same predictions
                                                   with the same seed, so it does not change
    leave_site_out_run_info.txt                    the settings and model folders used

Settings (environment variables, as in run_xgb_hist_agg_all_cohorts.py)
    FL_PROJECT_ROOT, FL_OUTPUT_ROOT, FL_COHORTS ("sepsis,ami,diabetes" by default)
    FL_HELDOUT_RUN   optional: name of the held-out run folder to use (with one cohort only)

Run: right-click > Run in PyCharm.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_xgb_hist_agg_all_cohorts as D  # noqa: E402  (also puts the repository on sys.path)
from functions.common.paired_comparisons import run_paired_comparison_analysis  # noqa: E402
from functions.xgb.leave_site_out_analysis import run_leave_site_out_analysis  # noqa: E402

HELDOUT_RUN = os.environ.get("FL_HELDOUT_RUN", "").strip()
PRIMARY_METRICS = "heldout_primary_all_model_metrics.csv"
LSO_METRICS = "heldout_leave_site_out_all_model_metrics.csv"


def heldout_run(name):
    base = D.OUTPUT_ROOT / D.COHORTS[name]["folder"] / D.OUT_NAME
    if HELDOUT_RUN:
        if len(D.COHORTS_TO_RUN) != 1:
            sys.exit("FL_HELDOUT_RUN can be used with one cohort only (set FL_COHORTS).")
        run = base / HELDOUT_RUN
        if not (run / "heldout_eval" / PRIMARY_METRICS).is_file():
            sys.exit(f"{run} has no heldout_eval/{PRIMARY_METRICS}.")
        return run
    runs = sorted(p for p in base.glob("xgb_hist_agg_analysis_*")
                  if (p / "heldout_eval" / PRIMARY_METRICS).is_file())
    if not runs:
        sys.exit(f"No held-out run in {base}: run run_xgb_hist_agg_heldout_eval.py first.")
    return runs[-1]


def main():
    D.use_long_path_safe_model_loading()
    for name in D.COHORTS_TO_RUN:
        run_cfg = D.cohort_config(name)
        D.check_heldout_sizes(name, run_cfg)
        run = heldout_run(name)
        out = run / "heldout_eval"
        print("=" * 80)
        print(f"{name}: XGBoost HistAgg leave-site-out analysis -> {out}")
        print("=" * 80)
        if (out / LSO_METRICS).is_file():
            print(f"Note: {out / LSO_METRICS} exists and will be replaced.")

        primary_results_df = pd.read_csv(out / PRIMARY_METRICS)
        lso = run_leave_site_out_analysis(
            primary_fl_site_results_dirs=run_cfg["fl_site_results_dirs"],
            leave_site_out_runs=run_cfg["leave_site_out_runs"],
            primary_results_df=primary_results_df,
            output_dir=out,
            central_site_standardisation=D.CENTRAL_SITE_STANDARDISATION,
            verbose=False,
        )
        run_paired_comparison_analysis(
            primary_metrics_csv=out / PRIMARY_METRICS,
            leave_site_out_metrics_csv=lso["leave_site_out_metrics_out"],
            output_dir=out,
            n_boot=1000,
            ci_level=0.95,
            random_state=1111,
            verbose=False,
        )

        lines = [f"Leave-site-out analysis added on {datetime.now():%Y-%m-%d %H:%M:%S}",
                 f"Cohort: {name}",
                 f"Held-out run: {run.name}",
                 f"Centralised model at the excluded site: {D.CENTRAL_SITE_STANDARDISATION} standardisation",
                 "Excluded site: FL server run / centralised model"]
        for s, c in run_cfg["leave_site_out_runs"].items():
            lines.append(f"  {s}: {c['server_results_dir']} / {c['central_results_dir']}")
        (out / "leave_site_out_run_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: leave-site-out results saved in {out}")
    print("\nDone.")


if __name__ == "__main__":
    main()
