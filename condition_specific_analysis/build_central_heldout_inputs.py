"""
Build the inputs for run_central_heldout_eval.py from the project data (site files,
central_data and the FedEMR.ai run folders): the Table 1 held-out sets (seed 1111) and the
central-run partition of each held-out row. It also scores the centralised models, as a
cross-check of run_central_heldout_eval.py. Run package_central_models.py to collect the
selected models.

Part 1  Split each site file exactly as FedEMR.ai did (split_mode="global": numpy
        RandomState(1111).permutation(n); last 15% = test, the 15% before it =
        validation). Save each site's held-out rows and the centralised held-out set (all
        sites' held-out rows together). Counts must equal Table 1.
Part 2  Rebuild the centralised run's own split of central_data.csv (same rule) and its
        StandardScaler, fitted on that split's training rows in 32-bit floats as the
        platform does; check that XGB predictions on the run's own test rows are identical
        from the rebuilt and the saved standardised data.
Part 3  Score each selected centralised model (XGB BEST_round, MLP best epoch, LR best
        iteration) on the centralised held-out set, standardised with the central scaler.
        Brier score, ROC AUC and AUPRC (repo's compute_binary_prob_metrics, bootstrap CIs)
        pooled and by site, from the same predictions.

        The central models were trained on their own split of central_data.csv, so some
        Table 1 held-out rows were in their training or validation data. Each row is
        labelled with its central-run partition, and metrics are reported for all Table 1
        held-out rows ("table1_heldout") and for the rows the central models never saw
        ("unseen_by_central").

        A model trained on a different version of central_data (diabetes MLP and LR used the
        imputed file) is listed under "model_data": its data are rebuilt from that run's
        saved raw partitions (row_id = row position), checked against central_data, and its
        held-out rows are the same patients with that version's values.

Part 1b (Diabetes) Each site's own imputed values for its held-out rows (site file
        <site>_Imputation.csv, same rows as <site>_No_Imputation.csv): the MLP/LR inputs that
        the FL sites used, for site-level scoring with each site's own scaler.

Outputs
    <cohort>/heldout_seed1111/site_<k>_heldout.csv, central_heldout.csv,
        heldout_counts.csv, central_heldout_mlp_site_input.csv (Diabetes)
                                                            (patient-level, stay in cohort folder)
    <cohort>/reports/central_heldout_eval/central_heldout_metrics_<cohort>.csv,
        central_heldout_predictions_<cohort>.csv

Settings (environment variables, e.g. in a PyCharm run configuration)
    FL_PROJECT_ROOT  folder containing Sepsis, AMI and Diabetes  (default: the folder containing this repository)
    FL_COHORTS       comma-separated, e.g. "sepsis"        (default: sepsis,ami,diabetes)
    FL_N_BOOT        bootstrap replicates for 95% CIs; 0 = none, fast        (default: 1000)
    FL_STEP          "all" (default) or "site_imputed": only write Part 1b, from the
                     central_heldout.csv already in <FL_OUTPUT_ROOT>/<Cohort>/heldout_seed1111
    FL_OUTPUT_ROOT   for FL_STEP=site_imputed: the folder holding <Cohort>/heldout_seed1111
                     (default: the folder containing this repository, as in
                     run_central_heldout_eval.py)
"""

import glob
import importlib.util
import json
import os
import pickle
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("FL_PROJECT_ROOT", REPO_DIR.parent))
COHORTS_TO_RUN = [c.strip().lower() for c in
                  os.environ.get("FL_COHORTS", "sepsis,ami,diabetes").split(",") if c.strip()]
N_BOOT = int(os.environ.get("FL_N_BOOT", "1000"))
STEP = os.environ.get("FL_STEP", "all").strip().lower()
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO_DIR.parent))

SEED, VAL_RATIO, TEST_RATIO = 1111, 0.15, 0.15     # FedEMR.ai data loader settings
FLR = "federated_learning_result"

COHORTS = {
    "sepsis": {
        "folder": "Sepsis",
        "site_files": {s: f"data_processed/site_data/federated_learning/site_{s}.csv"
                       for s in ["1", "2", "3", "4"]},
        # pooled data file of the centralised runs
        "central_data": "data_processed/central_data_indep_split/central_data.csv",
        "table1_heldout_n": {"1": 1026, "2": 351, "3": 467, "4": 149},
        "models": {
            "xgb": f"{FLR}/xgb_central_indep_split/site-aa68-07_xgb_hist_agg_20260610_042133",
            "mlp": f"{FLR}/mlp_central_indep_split/site-aa68-07_tabnn_fedavg_20260529_195857",
            "lr": f"{FLR}/lr_central_indep_split/site-aa68-07_glm_fedavg_20260602_205232",
        },
    },
    "ami": {
        "folder": "AMI",
        "site_files": {s: f"data_processed/site_data/federated_learning/site_{s}.csv"
                       for s in ["1", "2", "3", "4", "5", "6"]},
        "central_data": "data_processed/central_data_indep_split/central_data.csv",
        "table1_heldout_n": {"1": 637, "2": 177, "3": 66, "4": 98, "5": 173, "6": 117},
        "models": {
            "xgb": f"{FLR}/xgb_central_indep_split/site-aa68-07_xgb_hist_agg_20260610_172941",
            "mlp": f"{FLR}/mlp_central_indep_split/site-aa68-07_tabnn_fedavg_20260529_232836",
            "lr": f"{FLR}/lr_central_indep_split/site-aa68-07_glm_fedavg_20260602_210515",
        },
    },
    "diabetes": {
        "folder": "Diabetes",
        "site_files": {s: f"data_processed/Diabetes Data/{s}_No_Imputation.csv" for s in ["A", "B", "C"]},
        # MLP and LR used each site's imputed file at the FL sites (same rows as above)
        "site_files_imputed": {s: f"data_processed/Diabetes Data/{s}_Imputation.csv" for s in ["A", "B", "C"]},
        "imputed_families": ["mlp", "lr"],
        "central_data": "data_processed/Diabetes Data/Central_No_Imputation.csv",
        "table1_heldout_n": {"A": 1203, "B": 934, "C": 695},
        "models": {
            "xgb": f"{FLR}/xgb_central_indep_split/site-aa68-07_xgb_hist_agg_20260531_172635",
            "mlp": f"{FLR}/mlp_central_indep_split/site-aa68-07_tabnn_fedavg_20260531_182850",
            "lr": f"{FLR}/lr_central_indep_split/site-aa68-07_glm_fedavg_20260602_204117",
        },
        # MLP and LR were trained on the imputed central file: rebuild it from the MLP central
        # run's raw partitions (the LR run saved none; same split, same file).
        "model_data": {"mlp": f"{FLR}/mlp_central_indep_split/site-aa68-07_tabnn_fedavg_20260531_182850",
                       "lr": f"{FLR}/mlp_central_indep_split/site-aa68-07_tabnn_fedavg_20260531_182850"},
    },
}


# ---------------------------------------------------------------------------
# Splitting (identical to the FedEMR.ai loader, split_mode="global")
# ---------------------------------------------------------------------------

def split_indices(n, seed=SEED, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO):
    perm = np.random.RandomState(seed).permutation(n)
    n_test = min(int(round(n * test_ratio)), n)
    n_val = min(int(round(n * val_ratio)), n - n_test)
    n_train = n - n_val - n_test
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def partition_labels(n):
    labels = np.empty(n, dtype=object)
    for name, idx in zip(("train", "val", "test"), split_indices(n)):
        labels[idx] = name
    return labels


def _row_keys(df, columns, decimals=8):
    values = df[columns].apply(pd.to_numeric, errors="raise").astype("float64").round(decimals) + 0.0
    return pd.Series(pd.util.hash_pandas_object(values, index=False).to_numpy(), index=df.index)


def central_positions_of(rows, central, columns):
    """Row position in central_data of each row of `rows`, by exact row match;
    duplicate rows are matched by count."""
    ck, rk = _row_keys(central, columns), _row_keys(rows, columns)
    left = pd.DataFrame({"key": ck.to_numpy(), "occ": ck.groupby(ck.to_numpy()).cumcount().to_numpy(),
                         "pos": np.arange(len(central))})
    right = pd.DataFrame({"key": rk.to_numpy(), "occ": rk.groupby(rk.to_numpy()).cumcount().to_numpy()})
    out = right.merge(left, on=["key", "occ"], how="left")["pos"]
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} held-out rows are not in central_data.")
    return out.to_numpy().astype(int)


def central_from_partitions(run_dir, central, columns):
    """The central dataset a run was trained on, rebuilt from its saved raw partitions
    (row_id = row position in its input file). Must hold the same patients as central_data:
    same size, same outcome, identical wherever central_data has a value."""
    parts = [pd.read_csv(Path(run_dir) / "partitions" / f"{p}_partition_raw.csv") for p in ("train", "val", "test")]
    data = pd.concat(parts, ignore_index=True).sort_values("row_id")
    if not np.array_equal(data["row_id"].to_numpy(), np.arange(len(central))):
        raise ValueError(f"{run_dir}: partitions do not cover rows 0..{len(central) - 1} of central_data.")
    data = data.drop(columns="row_id").reset_index(drop=True)
    if list(data.columns) != columns or not np.array_equal(data[columns[0]].to_numpy(), central[columns[0]].to_numpy()):
        raise ValueError(f"{run_dir}: columns or outcome differ from central_data.")
    observed = central[columns].notna().to_numpy()
    if not np.allclose(data[columns].to_numpy(float)[observed], central[columns].to_numpy(float)[observed]):
        raise ValueError(f"{run_dir}: values differ from central_data where central_data is observed.")
    return data


def standardise(X, mean, scale):
    """(X - mean) / scale exactly as the FedEMR.ai platform computed it (scikit-learn <= 1.7
    on float32 data): each step in float64, rounded back to float32. Do not replace this with
    StandardScaler.transform: scikit-learn >= 1.8 works in float32 throughout, which changes the
    last digit of some values. XGBoost is sensitive to that digit: a standardised binary
    predictor takes only two values and a split threshold can equal one of them, so the sepsis
    XGB Brier score moves from 0.033 to 0.119. MLP and LR are not visibly affected."""
    X = np.asarray(X, dtype=np.float32)
    X = (X.astype(np.float64) - np.asarray(mean, dtype=np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(scale, dtype=np.float64)).astype(np.float32)

def write_site_imputed_heldout(name, cfg, project_root, heldout_dir):
    """Part 1b: central_heldout_mlp_site_input.csv = the rows of central_heldout.csv (same order)
    with each site's own imputed values, taken from <site>_Imputation.csv at row site_row.
    Checks that the imputed file has the same columns and outcome as the held-out rows, the same
    values wherever these are observed, and no missing predictor values."""
    if "site_files_imputed" not in cfg:
        return None
    base, heldout_dir = Path(project_root) / cfg["folder"], Path(heldout_dir)
    held = pd.read_csv(heldout_dir / "central_heldout.csv", dtype={"site_id": str})
    if "site_row" not in held.columns:
        raise ValueError(f"{heldout_dir}/central_heldout.csv has no site_row column; rerun Part 1.")
    meta = [c for c in ("site_id", "site_row", "central_partition", "central_row") if c in held.columns]
    columns = [c for c in held.columns if c not in meta]
    out = held.copy()
    for site, rel in cfg["site_files_imputed"].items():
        imp = pd.read_csv(base / rel)
        if list(imp.columns) != columns:
            raise ValueError(f"{rel}: columns differ from the held-out rows.")
        rows = (held["site_id"] == site).to_numpy()
        values = imp.iloc[held.loc[rows, "site_row"].to_numpy()].reset_index(drop=True)
        orig = held.loc[rows, columns].reset_index(drop=True)
        observed = orig.notna().to_numpy()
        if not (np.array_equal(values[columns[0]].to_numpy(), orig[columns[0]].to_numpy())
                and np.allclose(values.to_numpy(float)[observed], orig.to_numpy(float)[observed])):
            raise ValueError(f"{rel}: rows at site_row do not match the held-out rows of site {site}.")
        if values[columns[1:]].isna().any().any():
            raise ValueError(f"{rel}: imputed file still has missing predictor values.")
        out.loc[rows, columns] = values[columns].to_numpy()
    path = heldout_dir / "central_heldout_mlp_site_input.csv"
    out[meta + columns].to_csv(path, index=False)
    print(f"[{name}] Part 1b: site-imputed held-out values -> {path} "
          f"({int(held[columns[1:]].isna().sum().sum())} missing values filled)")
    return path


# ---------------------------------------------------------------------------
# Models (selection rules as in functions/*/load_models.py)
# ---------------------------------------------------------------------------

def _one(pattern, what):
    hits = [p for p in glob.glob(pattern) if "metrics" not in Path(p).name.lower()
            and "report" not in Path(p).name.lower() and Path(p).name.lower() != "best_round.json"]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {what} ({pattern}); found {len(hits)}.")
    return Path(hits[0])


def _read_int(path, keys):
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, int):
        return payload
    for k in keys:
        if payload.get(k) is not None:
            return int(payload[k])
    raise ValueError(f"No {keys} in {path}")


def _load_state_dict(path):
    """Weights of a PyTorch checkpoint as numpy arrays. Uses torch when installed;
    otherwise reads the checkpoint's zip/pickle format directly."""
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        to_np = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else v   # noqa: E731
    except ImportError:
        obj, to_np = _load_pt_without_torch(path), (lambda v: v)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    elif isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    clean = {}
    for k, v in obj.items():
        k = str(k)
        for prefix in ("module.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        clean[k] = np.asarray(to_np(v), dtype=np.float32)
    return clean


_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


def _load_pt_without_torch(path):
    zf = zipfile.ZipFile(path)
    pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    prefix = pkl[: -len("data.pkl")]
    cache = {}

    class Storage:
        def __init__(self, name):
            self.dtype = _DTYPES[name]

    def rebuild_tensor(storage, offset, size, stride, *args, **kwargs):
        if not size:
            return storage[offset].copy()
        return np.lib.stride_tricks.as_strided(
            storage[offset:], shape=tuple(size), strides=[s * storage.itemsize for s in stride]).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name.startswith("_rebuild_tensor"):
                return rebuild_tensor
            if module == "torch._utils" and name.startswith("_rebuild_parameter"):
                return lambda data, *a, **k: data
            if module == "torch" and name in _DTYPES:
                return Storage(name)
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            if module.startswith("torch"):
                return lambda *a, **k: None
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            if key not in cache:
                cache[key] = np.frombuffer(zf.read(f"{prefix}data/{key}"), dtype=storage_type.dtype)
            return cache[key]

    return Unpickler(zf.open(pkl)).load()


def load_model(family, run_dir):
    run_dir = Path(run_dir)
    if family == "xgb":
        import xgboost as xgb
        path = _one(str(run_dir / "*_BEST_round*.json"), "XGB BEST_round model")
        booster = xgb.Booster()
        booster.load_model(str(path))
        return {"family": family, "path": path, "booster": booster,
                "selection": f"best_round={_read_int(run_dir / 'best_round.json', ['best_round'])}, "
                             f"{booster.num_boosted_rounds()} trees"}
    if family == "mlp":
        epoch = _read_int(run_dir / "best_epoch.json", ["best_epoch", "epoch"])
        path = _one(str(run_dir / f"*epoch_{epoch}.pt"), f"MLP epoch {epoch} checkpoint")
        return {"family": family, "path": path, "weights": _load_state_dict(path), "selection": f"best_epoch={epoch}"}
    if family == "lr":
        it = _read_int(run_dir / "best_iteration.json", ["best_iteration", "iteration", "best_iter"])
        path = _one(str(run_dir / f"*iteration_{it}.pt"), f"LR iteration {it} checkpoint")
        return {"family": family, "path": path, "weights": _load_state_dict(path), "selection": f"best_iteration={it}"}
    raise ValueError(family)


def predict(model, X):
    X = np.asarray(X, dtype=np.float32)
    if model["family"] == "xgb":
        import xgboost as xgb
        if X.shape[1] != model["booster"].num_features():
            raise ValueError("Predictor count differs from the XGB model.")
        p = model["booster"].predict(xgb.DMatrix(X))
    else:
        w = model["weights"]
        if model["family"] == "lr":
            layers = [("linear.weight", "linear.bias")]
        else:  # MLP: Linear-ReLU-Dropout-Linear-ReLU-Dropout-Linear (functions/mlp/load_models.py)
            layers = [("net.0.weight", "net.0.bias"), ("net.3.weight", "net.3.bias"),
                      ("net.6.weight", "net.6.bias")]
        if X.shape[1] != w[layers[0][0]].shape[1]:
            raise ValueError("Predictor count differs from the model.")
        if not np.isfinite(X).all():
            raise ValueError("Missing predictor values: this model needs the imputed data it was trained on.")
        h = X
        for i, (wk, bk) in enumerate(layers):
            h = h @ w[wk].T + w[bk]
            if i < len(layers) - 1:
                h = np.maximum(h, 0.0)
        p = 1.0 / (1.0 + np.exp(-h[:, 0].astype(np.float64)))
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite predictions.")
    return p


# ---------------------------------------------------------------------------
# Metrics: the repo's own function, loaded from its file
# ---------------------------------------------------------------------------

def _repo_metric_function():
    spec = importlib.util.spec_from_file_location("fl_metrics", REPO_DIR / "functions" / "common" / "metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_binary_prob_metrics


def metrics_pooled_and_by_site(pred, site_order, n_boot):
    compute = _repo_metric_function()
    groups = [("pooled", "All", pred)] + [("site", s, pred[pred["site_id"] == s]) for s in site_order]
    rows = []
    for scope, site, g in groups:
        if len(g) == 0:
            continue
        m = compute(g["outcome"].to_numpy(), g["prob"].to_numpy(), n_boot=n_boot)
        rows.append({"scope": scope, "site_id": site, **m})
    out = pd.DataFrame(rows)
    sites = out[out["scope"] == "site"]
    pooled = out[out["scope"] == "pooled"].iloc[0]
    weighted = float((sites["n"] * sites["brier"]).sum() / sites["n"].sum())
    if abs(weighted - pooled["brier"]) > 1e-10:
        raise ValueError("Pooled Brier differs from the n-weighted site Brier.")
    return out


# ---------------------------------------------------------------------------
# One cohort
# ---------------------------------------------------------------------------

def run_cohort(name, cfg, project_root=PROJECT_ROOT, n_boot=N_BOOT):
    base = Path(project_root) / cfg["folder"]
    data_out = base / "heldout_seed1111"
    res_out = base / "reports" / "central_heldout_eval"
    data_out.mkdir(parents=True, exist_ok=True)
    res_out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    # Part 1: site splits and held-out sets
    heldout, counts = [], []
    for site, rel in cfg["site_files"].items():
        df = pd.read_csv(base / rel)
        outcome = df.columns[0]
        tr, va, te = split_indices(len(df))
        h = df.iloc[te]
        h.to_csv(data_out / f"site_{site}_heldout.csv", index=False)
        heldout.append(h.assign(site_id=site, site_row=te))
        expected = cfg.get("table1_heldout_n", {}).get(site)
        counts.append({"site_id": site, "n_site": len(df), "n_train": len(tr), "n_val": len(va),
                       "n_heldout": len(te), "heldout_events": int(h[outcome].sum()),
                       "table1_heldout_n": expected,
                       "matches_table1": None if expected is None else len(te) == expected})
    central_ho = pd.concat(heldout, ignore_index=True)
    columns = [c for c in central_ho.columns if c not in ("site_id", "site_row")]
    outcome = columns[0]
    central_ho[["site_id", "site_row"] + columns].to_csv(data_out / "central_heldout.csv", index=False)
    counts = pd.DataFrame(counts)
    counts.loc[len(counts)] = {"site_id": "Total", "n_site": counts["n_site"].sum(),
                               "n_train": counts["n_train"].sum(), "n_val": counts["n_val"].sum(),
                               "n_heldout": counts["n_heldout"].sum(),
                               "heldout_events": counts["heldout_events"].sum(),
                               "table1_heldout_n": None, "matches_table1": None}
    counts.to_csv(data_out / "heldout_counts.csv", index=False)
    print(f"\n[{name}] Part 1: held-out sets from the site files (seed {SEED})")
    print(counts.to_string(index=False))
    write_site_imputed_heldout(name, cfg, project_root, data_out)

    # Part 2: the centralised run's split and scaler, checked against its saved files
    from sklearn.preprocessing import StandardScaler
    central = pd.read_csv(base / cfg["central_data"])
    if list(central.columns) != columns:
        raise ValueError("central_data columns differ from the site files.")
    predictors = columns[1:]
    labels = partition_labels(len(central))
    positions = central_positions_of(central_ho, central, columns)
    central_ho["central_partition"] = labels[positions]
    seen = pd.crosstab(central_ho["site_id"], central_ho["central_partition"]).reindex(
        columns=["train", "val", "test"], fill_value=0)
    print(f"\n[{name}] Part 2: central run split of central_data (n={len(central)}): "
          f"{dict(pd.Series(labels).value_counts())}")
    print("  Table 1 held-out rows by their partition in the central run "
          "(train/val = seen by the central models):")
    print(seen.to_string())

    as32 = lambda df: df[predictors].to_numpy(np.float32)            # noqa: E731  platform works in float32
    test_idx = split_indices(len(central))[2]
    xgb_model = load_model("xgb", base / cfg["models"]["xgb"]) if "xgb" in cfg["models"] else None
    sources = {}   # data version -> (scaler, standardised held-out rows)
    for family, rel in cfg["models"].items():
        src = cfg.get("model_data", {}).get(family, "central_data")
        if src not in sources:
            data = central if src == "central_data" else central_from_partitions(base / src, central, columns)
            scaler = StandardScaler().fit(as32(data.iloc[np.flatnonzero(labels == "train")]))
            sources[src] = (scaler, standardise(as32(data.iloc[positions]), scaler.mean_, scaler.scale_), data)
            if src != "central_data":
                held = data.iloc[positions].assign(site_id=central_ho["site_id"].to_numpy())
                held[["site_id"] + columns].to_csv(data_out / f"central_heldout_{Path(src).parent.name}_input.csv", index=False)
                print(f"  {family}: data rebuilt from {Path(src).name} partitions "
                      f"({int(central[predictors].isna().sum().sum())} missing values in central_data, "
                      f"{int(data[predictors].isna().sum().sum())} in this version)")
        scaler, _, data = sources[src]
        try:
            saved = pd.read_csv(base / rel / "partitions" / "test_partition_scaled.csv")
        except (OSError, FileNotFoundError):
            print(f"  {family}: run saved no partitions; uses the {src if src != 'central_data' else 'central_data'} split and scaler")
            continue
        saved32 = saved[predictors].to_numpy(np.float32)
        ours = standardise(as32(data.iloc[test_idx]), scaler.mean_, scaler.scale_)
        same = np.mean((ours == saved32) | (np.isnan(ours) & np.isnan(saved32)))
        msg = f"  check vs {family} run's saved test_partition_scaled.csv: {same:.4%} of values identical"
        if family == "xgb":
            dp = np.abs(predict(xgb_model, ours) - predict(xgb_model, saved32)).max()
            msg += f"; XGB predictions differ by at most {dp:.1e}"
            if dp > 1e-6:
                raise ValueError("Rebuilt central scaling changes XGB predictions; it does not match the platform.")
        elif same < 1:
            raise ValueError(f"{family}: rebuilt standardisation does not match the run's saved file.")
        print(msg)

    # Part 3: score the centralised models
    y = central_ho[outcome].to_numpy().astype(int)
    site_order = list(cfg["site_files"])
    tables, preds = [], []
    for family, rel in cfg["models"].items():
        model = load_model(family, base / rel)
        prob = predict(model, sources[cfg.get("model_data", {}).get(family, "central_data")][1])
        print(f"\n[{name}] Part 3: {family.upper()} {model['path'].name} ({model['selection']})")
        pred = pd.DataFrame({"site_id": central_ho["site_id"], "site_row": central_ho["site_row"],
                             "central_partition": central_ho["central_partition"],
                             "outcome": y, "prob": prob})
        for rows, mask in (("table1_heldout", np.ones(len(pred), bool)),
                           ("unseen_by_central", (pred["central_partition"] == "test").to_numpy())):
            m = metrics_pooled_and_by_site(pred[mask], site_order, n_boot)
            m.insert(0, "cohort", name)
            m.insert(1, "model", family)
            m.insert(2, "rows", rows)
            m["model_file"] = str(model["path"])
            m["selection"] = model["selection"]
            tables.append(m)
        preds.append(pred.assign(cohort=name, model=family))

    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(res_out / f"central_heldout_metrics_{name}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(res_out / f"central_heldout_predictions_{name}.csv", index=False)
    show = ["model", "rows", "scope", "site_id", "n", "n_positive", "brier", "auc", "auprc",
            "auc_ci_lower", "auc_ci_upper"]
    print(f"\n[{name}] Part 3: metrics")
    print(metrics[show].round(4).to_string(index=False))
    print(f"\n[{name}] Held-out data: {data_out}\n[{name}] Results: {res_out}")
    return metrics


if __name__ == "__main__":
    if not PROJECT_ROOT.is_dir():
        sys.exit(f"Project folder not found: {PROJECT_ROOT}. Set FL_PROJECT_ROOT.")
    unknown = [c for c in COHORTS_TO_RUN if c not in COHORTS]
    if unknown:
        sys.exit(f"Unknown cohort(s) {unknown}; choose from {list(COHORTS)}.")
    if STEP not in ("all", "site_imputed"):
        sys.exit(f"FL_STEP must be 'all' or 'site_imputed', not {STEP!r}.")
    for cohort in COHORTS_TO_RUN:
        if STEP == "site_imputed":
            cfg = COHORTS[cohort]
            if "site_files_imputed" in cfg:
                write_site_imputed_heldout(cohort, cfg, PROJECT_ROOT, OUTPUT_ROOT / cfg["folder"] / "heldout_seed1111")
            else:
                print(f"[{cohort}] no site-imputed files; nothing to do.")
        else:
            run_cohort(cohort, COHORTS[cohort])
    print("\nDone.")
