"""
Held-out input data for a centralised model.

Use in this study (functions/executor.py): the site-level results give every model, including the
centralised model, each site's held-out records standardised with the site's training mean/SD
(the same input for all models). This module provides the pooled-standardised input: all sites'
held-out records standardised with the pooled training mean/SD, for the pooled result of the
centralised model (and for the optional central_site_standardisation="model").

A centralised model is trained on predictors standardised with the mean and SD of its own
training partition (the pooled training data). That mean and SD are part of the model, so
whenever the model is applied to held-out data, pooled or at one site, the predictors are
standardised with them.

Each site's saved ``test_partition_scaled.csv`` was standardised with that site's own training
mean and SD. This is the correct input for the site's local model and for the FL models, but not
for the centralised model. This module builds the centralised model's input from the same
records: each site's raw held-out partition (``test_partition_raw.csv``, the same records in the
same order as ``test_partition_scaled.csv``), standardised with the centralised model's training
mean and SD (``partitions/scaler_params.json`` of the centralised run).

The held-out records are therefore the fixed site-level held-out partitions (15% of each site,
seed 1111; manuscript Table 1) for every model. The pooled held-out set is all sites' held-out
records together, scored once by the centralised model, so the pooled and the site-level results
come from the same predictions.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from functions.common.metrics import compute_binary_prob_metrics

ROW_ID_COL = "row_id"
CENTRAL_INPUT_DIR = "central_model_inputs"
STANDARDISATION_SITE = "site training mean/SD"
STANDARDISATION_CENTRAL = "centralised model training mean/SD"


def standardise(X, mean, scale):
    """
    (X - mean) / scale with the arithmetic of the FedEMR.ai platform (scikit-learn <= 1.7
    StandardScaler on float32 data): each step in float64, rounded back to float32.

    Do not replace this with StandardScaler.transform: scikit-learn >= 1.8 keeps float32
    throughout, which changes the last digit of some values. XGBoost can be sensitive to that
    digit, because a standardised binary predictor takes only two values and a split threshold
    can equal one of them. Missing values stay missing.
    """
    X = np.asarray(X, dtype=np.float32)
    X = (X.astype(np.float64) - np.asarray(mean, dtype=np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(scale, dtype=np.float64)).astype(np.float32)


def find_central_scaler_params(central_results_dir, scaler_params=None):
    """
    Return the scaler_params.json of a centralised run.

    scaler_params:
        Optional explicit path. Needed for runs that saved no partitions folder (the
        centralised logistic regression runs): pass the scaler of the run that used the same
        data and the same split (the centralised MLP run's partitions/scaler_params.json).
    """
    if scaler_params is not None:
        path = Path(scaler_params)
        if not path.is_file():
            raise FileNotFoundError(f"central_scaler_params not found: {path}")
        return path

    central_results_dir = Path(central_results_dir)
    hits = sorted(central_results_dir.rglob("scaler_params.json"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(
            f"No partitions/scaler_params.json under the centralised run folder {central_results_dir}. "
            "The centralised model must be applied with its own training mean/SD. Pass "
            "central_scaler_params= the scaler of the run that used the same data and split "
            "(for logistic regression: the centralised MLP run's partitions/scaler_params.json)."
        )
    raise FileNotFoundError(
        "Several scaler_params.json files under "
        f"{central_results_dir}; pass central_scaler_params explicitly:\n"
        + "\n".join(f" - {h}" for h in hits)
    )


def load_scaler_params(path):
    path = Path(path)
    payload = json.loads(path.read_text())
    for key in ("feature_names", "mean", "scale"):
        if payload.get(key) is None:
            raise ValueError(f"{path} has no '{key}'.")
    if not (len(payload["feature_names"]) == len(payload["mean"]) == len(payload["scale"])):
        raise ValueError(f"{path}: feature_names, mean and scale differ in length.")
    return {
        "feature_names": [str(c) for c in payload["feature_names"]],
        "mean": np.asarray(payload["mean"], dtype=np.float64),
        "scale": np.asarray(payload["scale"], dtype=np.float64),
        "path": str(path),
    }


def load_central_scaler(central_results_dir, scaler_params=None):
    return load_scaler_params(find_central_scaler_params(central_results_dir, scaler_params))


def find_heldout_partition_files(site_dir):
    """The site's held-out partition: (test_partition_scaled.csv, test_partition_raw.csv)."""
    site_dir = Path(site_dir)
    scaled = sorted(p for p in site_dir.rglob("test_partition_scaled.csv") if p.is_file())
    if len(scaled) != 1:
        raise FileNotFoundError(
            f"Expected one test_partition_scaled.csv under {site_dir}, found {len(scaled)}."
        )
    raw = scaled[0].parent / "test_partition_raw.csv"
    if not raw.is_file():
        raise FileNotFoundError(f"test_partition_raw.csv not found next to {scaled[0]}.")
    return scaled[0], raw


def write_central_heldout_csv(*, site_dir, scaler, out_csv):
    """
    Write the centralised model's input for one site's held-out partition: the raw held-out
    records standardised with the centralised model's training mean/SD, in the layout and row
    order of the site's test_partition_scaled.csv (row_id, outcome, predictors).

    Checks: same columns, records and outcomes as test_partition_scaled.csv; predictor names
    equal to the scaler's feature names; the written values read back exactly.
    """
    scaled_csv, raw_csv = find_heldout_partition_files(site_dir)
    raw = pd.read_csv(raw_csv)
    ref = pd.read_csv(scaled_csv)

    if list(raw.columns) != list(ref.columns):
        raise ValueError(f"Columns differ between {raw_csv} and {scaled_csv}.")
    if raw.columns[0] != ROW_ID_COL:
        raise ValueError(f"{raw_csv}: first column must be {ROW_ID_COL}.")
    if not np.array_equal(raw[ROW_ID_COL].to_numpy(), ref[ROW_ID_COL].to_numpy()):
        raise ValueError(f"{raw_csv} and {scaled_csv} hold different records or a different order.")

    label_col = raw.columns[1]
    predictors = list(raw.columns[2:])
    if not np.array_equal(raw[label_col].to_numpy(), ref[label_col].to_numpy()):
        raise ValueError(f"Outcome differs between {raw_csv} and {scaled_csv}.")
    if predictors != list(scaler["feature_names"]):
        raise ValueError(
            f"Predictors in {raw_csv} differ from the centralised model's scaler "
            f"({scaler.get('path')}): the model and the held-out data do not match."
        )

    X = standardise(raw[predictors].to_numpy(dtype=np.float32), scaler["mean"], scaler["scale"])
    out = pd.concat(
        [raw[[ROW_ID_COL, label_col]].reset_index(drop=True),
         pd.DataFrame(X, columns=predictors)],
        axis=1,
    )

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    back = pd.read_csv(out_csv)[predictors].to_numpy(dtype=np.float32)
    if not np.array_equal(back, X, equal_nan=True):
        raise ValueError(f"{out_csv} does not read back exactly.")
    return out_csv


def subset_by_row_ids(*, source_csv, row_id_csv, out_csv):
    """
    Rows of source_csv whose row_id is in row_id_csv, in row_id_csv's order (used to give the
    centralised model the same age and sex strata as the site-standardised stratum files).
    """
    source = pd.read_csv(source_csv)
    wanted = pd.read_csv(row_id_csv)
    if ROW_ID_COL not in wanted.columns or ROW_ID_COL not in source.columns:
        raise ValueError(f"{ROW_ID_COL} missing in {row_id_csv} or {source_csv}.")
    idx = pd.Index(source[ROW_ID_COL]).get_indexer(wanted[ROW_ID_COL])
    if (idx < 0).any():
        raise ValueError(f"{int((idx < 0).sum())} records of {row_id_csv} are not in {source_csv}.")
    sub = source.iloc[idx].reset_index(drop=True)
    label_col = source.columns[1]
    if label_col in wanted.columns and not np.array_equal(sub[label_col].to_numpy(), wanted[label_col].to_numpy()):
        raise ValueError(f"Outcome differs between {row_id_csv} and {source_csv}.")
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
    return out_csv


def _site_order(site_id):
    text = str(site_id)
    return (0, int(text), "") if text.isdigit() else (1, 0, text)


def pooled_central_metrics(
    central_results_df,
    *,
    output_dir,
    dataset_name,
    n_boot=1000,
    random_state=1111,
):
    """
    Pooled held-out performance of the centralised model: all sites' held-out records together
    (site order, then the record order of each site's held-out partition), scored with the
    predictions already made for the site-level results. Writes the pooled predictions and
    returns a one-row DataFrame of metrics (auc, brier, auprc with 95% CIs).
    """
    if central_results_df is None or central_results_df.empty:
        return pd.DataFrame()

    rows = central_results_df.copy()
    rows = rows[rows["dataset"].astype(str) == str(dataset_name)]
    if rows["site_id"].duplicated().any():
        raise ValueError("More than one centralised result per site; cannot pool.")
    rows = rows.iloc[sorted(range(len(rows)), key=lambda i: _site_order(rows.iloc[i]["site_id"]))]

    parts = []
    for _, r in rows.iterrows():
        pred = pd.read_csv(r["prediction_csv"])
        parts.append(pd.DataFrame({
            "site_id": str(r["site_id"]),
            "outcome": pd.to_numeric(pred.iloc[:, 0], errors="raise").astype(int),
            "pred_prob": pd.to_numeric(pred["pred_prob"], errors="raise").astype(float),
        }))
    pooled = pd.concat(parts, ignore_index=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_out = out_dir / f"pooled_central_{dataset_name}_predictions.csv"
    pooled.to_csv(pred_out, index=False)

    metrics = compute_binary_prob_metrics(
        pooled["outcome"].to_numpy(),
        pooled["pred_prob"].to_numpy(),
        n_boot=n_boot,
        random_state=random_state,
    )
    metrics.update({
        "site_id": "pooled",
        "model_type": "central",
        "dataset": f"{dataset_name}_pooled",
        "n_sites": int(len(rows)),
        "sites": ",".join(rows["site_id"].astype(str)),
        "standardisation": STANDARDISATION_CENTRAL,
        "heldout_definition": "all sites' held-out partitions combined (fixed site-level held-out records)",
        "prediction_csv": str(pred_out),
        "model_path": str(rows.iloc[0].get("model_path", "")),
    })
    return pd.DataFrame([metrics])
