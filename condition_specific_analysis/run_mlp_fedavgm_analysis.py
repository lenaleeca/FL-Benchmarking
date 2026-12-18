"""
Run the MLP FedAvgM analysis using the shared FL analysis executor.

This condition-specific script supplies manually configured file paths and analysis settings to
``functions.executor.run_analysis()``. With ``model_family="mlp"`` and
``algorithm_name="tabnn_fedavgm"``, the executor uses the MLP-specific
loading and evaluation modules together with shared reporting and comparison functions.

The current configuration uses Sepsis as an example. The script can also
be used for other clinical tasks (AMI and Diabetes) by manually updating
the cohort-specific paths, model filenames, site identifiers, and
analysis settings. Each clinical task must be configured and run
separately.

Inputs
This script requires paths to:
- FL site result directories (FedEMR.ai output).
- The FL server result directory (FedEMR.ai output).
- Independently trained local model results (FedEMR.ai output).
- Directory containing the selected centralised model checkpoint and its
  corresponding pooled training standardisation parameters (mean and SD),
  including both filenames, as packaged by package_central_models.py
  (step "central").

Evaluation (all models use the same fixed held-out records: each site's 15% held-out
partition, seed 1111, as in manuscript Table 1)
    Site level            every model (local, FL, centralised) gets the same input: the site's
                          held-out records standardised with the site's training mean/SD.
    Pooled (centralised)  all sites' held-out records combined, standardised with the pooled
                          training mean/SD.
                              
Outputs
A timestamped analysis folder is created under the manually configured
output_root_dir:
    <OUTPUT_DIR>/<algorithm_name>_analysis_<timestamp>/
        heldout_eval/   metrics and prediction CSVs (patient-level: keep on this computer),
                        central_model_inputs/, heldout_primary_central_pooled_metrics.csv,
                        paired_within_site_differences.csv.
        <algorithm_name>_analysis_report_<timestamp>.docx

Run
Manually configure the script for the selected clinical task, activate
the project's virtual environment, and run from the repository root:

    python condition_specific_analysis/run_mlp_fedavgm_analysis.py
"""
import sys
import pandas as pd
from pathlib import Path

# Directory configuration

# Add the FL-Benchmarking repository to the Python import path.
FUNCTIONS_DIR = Path(r"C:\path\to\FL-Benchmarking")

FL_RESULTS_ROOT = Path(
    r"C:\path\to\federated_learning_result"
)

# File path for centralised models and their standardisation for this cohort
# (output of package_central_models.py, step central).
CENTRAL_MODELS_DIR = Path(r"C:\path\to\Sepsis\central_selected_models")

OUTPUT_DIR = Path(r"C:\path\to\analysis_outputs")

sys.path.insert(0, str(FUNCTIONS_DIR))

from functions.executor import run_analysis


out = run_analysis(
    model_family="mlp",

    output_root_dir=OUTPUT_DIR,
    algorithm_name="tabnn_fedavgm",

    site_sample_sizes={
        "1": 6837,
        "2": 2337,
        "3": 3112,
        "4": 993,
    },

    fl_site_results_dirs={
        "1": FL_RESULTS_ROOT / "mlp_fedavgm" / "site-aa68-01_tabnn_fedavgm_20260528_183404",
        "2": FL_RESULTS_ROOT / "mlp_fedavgm" / "site-aa68-02_tabnn_fedavgm_20260528_183404",
        "3": FL_RESULTS_ROOT / "mlp_fedavgm" / "site-aa68-03_tabnn_fedavgm_20260528_183404",
        "4": FL_RESULTS_ROOT / "mlp_fedavgm" / "site-aa68-04_tabnn_fedavgm_20260528_183405",
    },

    server_results_dir=FL_RESULTS_ROOT / "mlp_fedavgm" / "server_run_tabnn_fedavgm_20260528_183403",

    
    # Centralised model (trained on the combined site-level training
    # partitions) and its training mean/SD.
    central_results_dir=CENTRAL_MODELS_DIR / "ASE_tabnn_central_round_0_epoch_6_19112026.pt",
    central_scaler_params=CENTRAL_MODELS_DIR / "scaler_params_mlp.json",

    local_results_dirs={
        "1": FL_RESULTS_ROOT / "mlp_local" / "site_1" / "site-aa68-01_tabnn_fedavg_20260529_230147",
        "2": FL_RESULTS_ROOT / "mlp_local" / "site_2" / "site-aa68-02_tabnn_fedavg_20260529_231449",
        "3": FL_RESULTS_ROOT / "mlp_local" / "site_3" / "site-aa68-03_tabnn_fedavg_20260529_232200",
        "4": FL_RESULTS_ROOT / "mlp_local" / "site_4" / "site-aa68-04_tabnn_fedavg_20260529_224953",
    },

    # MLP-specific arguments.
    # Use label_col="ase01" if the outcome is a named column and not the first column.
    label_col="ase01",

    # Timing/data summary.
    include_timing_data_summary=True,

    # Secondary analysis.
    secondary_analysis=True,
    
    # Validation AUC figure settings
            val_auc_plot_kwargs={
                "figsize": (7, 2.5),
        
                "x_label": "FL communication round",
                "y_label": "Site-specific validation AUC",
        
                "y_axis_min": 0.50,
                "y_axis_max": 1.00,
                "x_tick_interval": 50,
        
                "line_width": 2.2,
                "marker_size": 80,
        
                "axis_label_fontsize": 7,
                "tick_label_fontsize": 8,
                "legend_fontsize": 6.8,
        
                "legend_ncol": None,
                "max_legend_rows": 2,
                "legend_bottom_y": 0.015,
        
                "bottom_margin": 0.28,
                "left_margin": 0.10,
                "right_margin": 0.98,
                "top_margin": 0.95,
        
                "width_inches": 6.5,
        
                "dpi": 300,
                "formats": ("png", "pdf"),
            },

    verbose=True,
)

print("\nDone.")

