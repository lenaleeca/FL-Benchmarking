"""
XGBoost HistAgg analysis, part 1: held-out evaluation (no leave-site-out analysis).

Same settings, models, records and standardisation as run_xgb_hist_agg_all_cohorts.py; only the
leave-site-out step is left out. Run run_xgb_hist_agg_leave_site_out.py afterwards to add it.

Evaluation (all models use the same fixed held-out records: each site's 15% held-out partition)
    Site level            every model (local, FL, centralised) gets the same input: the site's
                          held-out records standardised with the site's training mean/SD.
    Pooled (centralised)  all sites' held-out records combined, standardised with the pooled
                          training mean/SD.
    Strata                the stratum files saved in each FL site's partitions/stratified folder.

Outputs, per cohort
    <FL_OUTPUT_ROOT>/<Cohort>/xgb_hist_agg_analysis/xgb_hist_agg_analysis_<timestamp>/
        heldout_eval/   heldout_primary_*.csv, heldout_primary_central_pooled_metrics.csv,
                        central_pooled_evaluation/, heldout_stratified_all_model_metrics.csv,
                        heldout_sex_auc_differences.csv, heldout_age_auc_summary.csv,
                        paired_within_site_differences.csv, prediction CSVs (patient-level:
                        keep on this computer). fidelity_recovery_differences.csv (Supplementary Tables 2,
                        3) is written by the leave-site-out script.
        xgb_hist_agg_analysis_report_<timestamp>.docx
    Values for Supplementary Tables 4, 5, 9 (XGBoost rows), 7 and 8.

Settings (environment variables, as in run_xgb_hist_agg_all_cohorts.py)
    FL_PROJECT_ROOT, FL_OUTPUT_ROOT, FL_COHORTS ("sepsis,ami,diabetes" by default)

Run: right-click > Run in PyCharm.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_xgb_hist_agg_all_cohorts as D  # noqa: E402  (also puts the repository on sys.path)
from functions.executor import run_analysis  # noqa: E402


def main():
    D.use_long_path_safe_model_loading()
    for name in D.COHORTS_TO_RUN:
        run_cfg = D.cohort_config(name)
        D.check_heldout_sizes(name, run_cfg)
        out_root = D.OUTPUT_ROOT / D.COHORTS[name]["folder"] / D.OUT_NAME
        print("=" * 80)
        print(f"{name}: XGBoost HistAgg held-out evaluation -> {out_root}")
        print("=" * 80)
        out = run_analysis(
            model_family="xgb",
            algorithm_name="xgb_hist_agg",
            output_root_dir=out_root,
            site_sample_sizes=run_cfg["site_sample_sizes"],
            fl_site_results_dirs=run_cfg["fl_site_results_dirs"],
            server_results_dir=run_cfg["server_results_dir"],
            central_results_dir=run_cfg["central_results_dir"],
            central_scaler_params=run_cfg["central_scaler_params"],
            central_site_standardisation=D.CENTRAL_SITE_STANDARDISATION,
            local_results_dirs=run_cfg["local_results_dirs"],
            best_round=None,
            include_timing_data_summary=False,
            secondary_analysis=False,
            stratified_analysis=True,
            reuse_saved_strata=True,
            age_col="age",
            sex_col="sex",
            paired_comparison_analysis=True,
            leave_site_out_analysis=False,
            verbose=False,
        )
        print(f"{name}: held-out evaluation saved in {out['run_output_dir']}")
    print("\nDone. Next: run_xgb_hist_agg_leave_site_out.py")


if __name__ == "__main__":
    main()
