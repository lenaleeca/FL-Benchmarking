"""
Pooled and site-level performance of the selected centralised models (XGBoost, MLP,
logistic regression) on the Table 1 held-out sets (all held-out patients of every site),
for Sepsis, AMI and Diabetes.

This script runs independently of the shared analysis executor
(functions/executor.py). Its results can be used to cross-check
the corresponding executor results under identical evaluation settings.

Input preparation:
    - build_central_heldout_inputs.py:
        Generates the held-out datasets.
    - package_central_models.py:
        Packages the selected centralised models, pooled training scalers
        and site-specific training scalers.
        
Standardisation (FL_SITE_SCALING, default "site")
    pooled rows  all held-out rows standardised with the pooled training mean/SD (the scaler
                 the centralised model was fitted with: central_selected_models/
                 scaler_params_<model>.json).
    site rows    each site's held-out rows standardised with that site's own training
                 mean/SD (site_scalers/site_<k>_scaler_<model>.json: the scaler the site
                 fitted in every FL run and in its local model). In a distributed setting a
                 site has no access to the pooled mean/SD, so every model is scored at site k
                 on the same site-standardised data. Diabetes MLP/LR also use each site's own
                 imputed values there (the data the FL sites used).
    Because pooled and site rows use different inputs, the pooled Brier score is not the
    n-weighted mean of the site Brier scores; the script reports the difference.
    FL_SITE_SCALING=pooled scores the site rows with the pooled scaler instead (one set of
    predictions; pooled Brier = n-weighted site Brier).

Folder layout (DATA_ROOT; default: the folder that contains this repository)
    <DATA_ROOT>/<Cohort>/heldout_seed1111/
        central_heldout.csv        all sites' held-out rows: site_id, site_row, outcome, predictors
                                   (site_row = row in the site file; other id columns are ignored)
        heldout_counts.csv         n per site (must match Table 1)
        central_heldout_mlp_central_input.csv   Diabetes only: same rows, centrally imputed
                                   values (the data the MLP and LR central models were trained on)
        central_heldout_mlp_site_input.csv      Diabetes only: same rows, each site's own
                                   imputed values (build_central_heldout_inputs.py, FL_STEP=site_imputed)
    <DATA_ROOT>/<Cohort>/central_selected_models/
        selected model files, best_round.json / best_epoch.json / best_iteration.json,
        scaler_params_<model>.json (pooled standardisation used in training), manifest.json
    <DATA_ROOT>/<Cohort>/site_scalers/
        site_<k>_scaler_<model>.json, manifest.json   (package_central_models.py)

What it does, for each cohort and model
    1  Checks the held-out counts against Table 1 and every model and scaler file against its
       manifest checksum.
    2  Standardises the held-out predictors as described above, with the platform's exact
       arithmetic (see standardise()), and scores them with the selected model.
    3  Reports Brier score, ROC AUC and AUPRC (the repo's compute_binary_prob_metrics, with
       bootstrap 95% CIs) on all Table 1 held-out rows: pooled, and by site.

Output (FL_SITE_SCALING=pooled adds "_pooled_scaler" to each file name)
    <DATA_ROOT>/<Cohort>/central_heldout_eval/central_heldout_metrics_<cohort>.csv
    <DATA_ROOT>/<Cohort>/central_heldout_eval/central_heldout_predictions_<cohort>.csv
    <DATA_ROOT>/central_heldout_metrics_all_cohorts.csv   (rows of cohorts not in FL_COHORTS
                                                           are kept from the previous run)

Settings (optional environment variables, e.g. in a PyCharm run configuration)
    FL_PROJECT_ROOT  DATA_ROOT, if the cohort folders are elsewhere
    FL_COHORTS       comma-separated, e.g. "sepsis"        (default: sepsis,ami,diabetes)
    FL_N_BOOT        bootstrap replicates for 95% CIs; 0 = none, fast        (default: 1000)
    FL_SITE_SCALING  "site" or "pooled": standardisation of the site rows     (default: site)
"""

import glob
import hashlib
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
DATA_ROOT = Path(os.environ.get("FL_PROJECT_ROOT", REPO_DIR.parent))
COHORTS_TO_RUN = [c.strip().lower() for c in
                  os.environ.get("FL_COHORTS", "sepsis,ami,diabetes").split(",") if c.strip()]
N_BOOT = int(os.environ.get("FL_N_BOOT", "1000"))
SITE_SCALING = os.environ.get("FL_SITE_SCALING", "site").strip().lower()
if SITE_SCALING not in ("site", "pooled"):
    sys.exit(f"FL_SITE_SCALING must be 'site' or 'pooled', not {SITE_SCALING!r}.")
SITE_SCALING_TEXT = {"site": "each site's own training mean/SD", "pooled": "the pooled training mean/SD"}
OUTPUT_SUFFIX = {"site": "", "pooled": "_pooled_scaler"}   # the two schemes never overwrite each other

COHORTS = {
    "sepsis": {"folder": "Sepsis", "sites": ["1", "2", "3", "4"],
               "table1_heldout_n": {"1": 1026, "2": 351, "3": 467, "4": 149}},
    "ami": {"folder": "AMI", "sites": ["1", "2", "3", "4", "5", "6"],
            "table1_heldout_n": {"1": 637, "2": 177, "3": 66, "4": 98, "5": 173, "6": 117}},
    "diabetes": {"folder": "Diabetes", "sites": ["A", "B", "C"],
                 "table1_heldout_n": {"A": 1203, "B": 934, "C": 695},
                 # MLP and LR were trained on imputed data: centrally imputed for the central
                 # model (_mlp_central_input.csv), site-imputed at the FL sites (_mlp_site_input.csv)
                 "imputed_input": ["mlp", "lr"]},
}
FAMILIES = ("xgb", "mlp", "lr")
META = ("site_id", "site_row", "central_partition", "central_row")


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


_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


def _load_pt_without_torch(path):
    """Read a PyTorch checkpoint (zip + pickle) into numpy arrays without torch."""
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


def _load_state_dict(path):
    """Weights of a PyTorch checkpoint as numpy arrays (torch if installed, otherwise direct)."""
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


def load_model(family, folder):
    """The selected model of one family in `folder`. If folder/manifest.json names the model file
    (models[family]["model_file"], written by package_central_models.py), that file is loaded;
    otherwise the FedEMR.ai run-folder layout (best_round.json, best_epoch.json,
    best_iteration.json) is used."""
    folder = Path(folder)
    manifest = folder / "manifest.json"
    entry = json.loads(manifest.read_text()).get("models", {}).get(family, {}) if manifest.exists() else {}
    if entry.get("model_file"):
        path = folder / entry["model_file"]
        if family == "xgb":
            import xgboost as xgb
            booster = xgb.Booster()
            booster.load_model(str(path))
            return {"family": family, "path": path, "booster": booster, "selection": entry["selection"]}
        return {"family": family, "path": path, "weights": _load_state_dict(path), "selection": entry["selection"]}
    if family == "xgb":
        import xgboost as xgb
        path = _one(str(folder / "*_BEST_round*.json"), "XGB BEST_round model")
        booster = xgb.Booster()
        booster.load_model(str(path))
        return {"family": family, "path": path, "booster": booster,
                "selection": f"best_round={_read_int(folder / 'best_round.json', ['best_round'])}, "
                             f"{booster.num_boosted_rounds()} trees"}
    if family == "mlp":
        epoch = _read_int(folder / "best_epoch.json", ["best_epoch", "epoch"])
        path = _one(str(folder / f"*epoch_{epoch}.pt"), f"MLP epoch {epoch} checkpoint")
        return {"family": family, "path": path, "weights": _load_state_dict(path), "selection": f"best_epoch={epoch}"}
    if family == "lr":
        it = _read_int(folder / "best_iteration.json", ["best_iteration", "iteration", "best_iter"])
        path = _one(str(folder / f"*iteration_{it}.pt"), f"LR iteration {it} checkpoint")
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
        layers = ([("linear.weight", "linear.bias")] if model["family"] == "lr" else
                  [("net.0.weight", "net.0.bias"), ("net.3.weight", "net.3.bias"), ("net.6.weight", "net.6.bias")])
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

def load_scaler(path):
    """(mean, scale, feature names) from scaler_params_<model>.json."""
    j = json.loads(Path(path).read_text())
    return (np.asarray(j["mean"], dtype=np.float64), np.asarray(j["scale"], dtype=np.float64),
            list(j["feature_names"]))


def check_manifest(folder):
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    listed = {f["file"]: f["md5"] for m in manifest["models"].values() for f in m["files"]}
    for name, digest in listed.items():
        if hashlib.md5((Path(folder) / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{folder}/{name} differs from the file recorded in manifest.json.")
    extra = [p.name for p in Path(folder).iterdir() if p.suffix in (".pt", ".pth", ".json")
             and p.name not in listed and not p.name.startswith(("scaler_params_", "manifest"))]
    if extra:
        raise ValueError(f"{folder} holds model files not in manifest.json: {extra}. Remove them.")
    return manifest


def load_site_scalers(folder, family, sites, features):
    """{site: (mean, scale)} from site_scalers/site_<k>_scaler_<family>.json, each checked
    against manifest.json and against the model's predictor list."""
    folder = Path(folder)
    if not (folder / "manifest.json").exists():
        raise FileNotFoundError(f"{folder}/manifest.json not found. Run package_central_models.py "
                                "(step site_scalers) or set FL_SITE_SCALING=pooled.")
    listed = json.loads((folder / "manifest.json").read_text())["scalers"]
    out = {}
    for s in sites:
        name = f"site_{s}_scaler_{family}.json"
        if name not in listed:
            raise FileNotFoundError(f"{folder}/manifest.json lists no {name}.")
        if hashlib.md5((folder / name).read_bytes()).hexdigest() != listed[name]["md5"]:
            raise ValueError(f"{folder}/{name} differs from the file recorded in manifest.json.")
        mean, scale, names = load_scaler(folder / name)
        if names != features:
            raise ValueError(f"{name}: predictor names differ from the centralised model's.")
        out[s] = (mean, scale)
    return out


def same_patients(data, frame, outcome, what):
    """`data` must hold the rows of `frame` in the same order, with the same outcome and the
    same values wherever `frame` is observed (it may fill in missing values)."""
    key = [c for c in ("site_row", "central_row") if c in frame.columns][0]
    cols = [c for c in frame.columns if c not in META]
    ok = (len(data) == len(frame) and set(cols) <= set(data.columns) and key in data.columns
          and (data[key].to_numpy() == frame[key].to_numpy()).all()
          and ("site_id" not in data.columns
               or (data["site_id"].fillna("").to_numpy() == frame["site_id"].fillna("").to_numpy()).all())
          and (data[outcome].to_numpy() == frame[outcome].to_numpy()).all())
    if ok:
        observed = frame[cols].notna().to_numpy()
        ok = np.allclose(data[cols].to_numpy(float)[observed], frame[cols].to_numpy(float)[observed])
    if not ok:
        raise ValueError(f"{what} does not hold the same patients, outcomes and observed values.")


# ---------------------------------------------------------------------------
# Metrics: the repo's own function, loaded from its file
# ---------------------------------------------------------------------------

def _repo_metric_function():
    spec = importlib.util.spec_from_file_location("fl_metrics", REPO_DIR / "functions" / "common" / "metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_binary_prob_metrics


def metrics_pooled_and_by_site(pooled_pred, site_pred, site_order, n_boot):
    """Pooled metrics from `pooled_pred`, site metrics from `site_pred` (the same frame when the
    site rows use the pooled scaler). Rows whose site is unknown or ambiguous form an
    "unassigned" group; if no row has a known site, only pooled is reported."""
    compute = _repo_metric_function()
    known = site_pred["site_id"].isin(site_order)
    groups = [("pooled", "All", pooled_pred)]
    if known.any():
        groups += [("site", s, site_pred[site_pred["site_id"] == s]) for s in site_order]
        if (~known).any():
            groups.append(("unassigned", "|".join(sorted(site_pred.loc[~known, "site_id"].fillna("NA").unique())),
                           site_pred[~known]))
    rows = []
    for scope, site, g in groups:
        if len(g):
            rows.append({"scope": scope, "site_id": site,
                         **compute(g["outcome"].to_numpy(), g["prob"].to_numpy(), n_boot=n_boot)})
    out = pd.DataFrame(rows)
    parts, pooled = out[out["scope"] != "pooled"], out[out["scope"] == "pooled"].iloc[0]
    if len(parts):
        weighted = float((parts["n"] * parts["brier"]).sum() / parts["n"].sum())
        out.loc[out["scope"] == "pooled", "site_weighted_brier"] = weighted
        if site_pred is pooled_pred and abs(weighted - pooled["brier"]) > 1e-10:
            raise ValueError("Pooled Brier differs from the n-weighted site Brier.")
    return out


# ---------------------------------------------------------------------------
# One cohort
# ---------------------------------------------------------------------------

def run_cohort(name, cfg, data_root=DATA_ROOT, n_boot=N_BOOT, site_scaling=SITE_SCALING):
    base = Path(data_root) / cfg["folder"]
    held_dir, model_dir = base / "heldout_seed1111", base / "central_selected_models"
    scaler_dir = base / "site_scalers"
    out_dir = base / "central_heldout_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    sites = cfg["sites"]
    imputed = cfg.get("imputed_input", [])

    # 1  Inputs and checks
    held = pd.read_csv(held_dir / "central_heldout.csv", dtype={"site_id": str})
    outcome = [c for c in held.columns if c not in META][0]
    n_by_site = held["site_id"].value_counts().reindex(sites).fillna(0).astype(int)
    counts = pd.read_csv(held_dir / "heldout_counts.csv", dtype={"site_id": str}).set_index("site_id")
    table1 = pd.Series(cfg["table1_heldout_n"])
    if not (n_by_site.equals(table1.reindex(sites)) and
            (counts.loc[sites, "n_heldout"].astype(int) == table1).all()):
        raise ValueError(f"{name}: held-out counts {n_by_site.to_dict()} differ from Table 1 {table1.to_dict()}.")
    manifest = check_manifest(model_dir)
    print(f"\n[{name}] held-out rows per site {n_by_site.to_dict()} (= Table 1), "
          f"{len(held)} in total; {len(manifest['models'])} model files match manifest.json")
    print(f"[{name}] pooled rows standardised with the pooled training mean/SD; "
          f"site rows with {SITE_SCALING_TEXT[site_scaling]}")

    # versions of the held-out predictor values: raw, centrally imputed, site-imputed
    def version(frame, file_name, suffix):
        data = pd.read_csv(held_dir / file_name.replace(".csv", suffix), dtype={"site_id": str})
        same_patients(data, frame, outcome, f"{name}: {file_name.replace('.csv', suffix)}")
        return data

    # 2-3  Score each model; metrics pooled and by site
    models = {f: load_model(f, model_dir) for f in FAMILIES}
    for f in FAMILIES:
        print(f"[{name}] {f.upper()}: {models[f]['path'].name} ({models[f]['selection']})")
    tables, preds = [], []

    def add(m, family, rows, pooled_input, site_input):
        m.insert(0, "cohort", name)
        m.insert(1, "model", family)
        m.insert(2, "rows", rows)
        m.insert(5, "scaling", np.where(m["scope"] == "pooled", "pooled training mean/SD",
                                        "site training mean/SD" if site_scaling == "site" else "pooled training mean/SD"))
        m.insert(6, "input_values", np.where(m["scope"] == "pooled", pooled_input, site_input))
        m["model_file"] = models[family]["path"].name
        m["selection"] = models[family]["selection"]
        tables.append(m)

    for family in FAMILIES:
        mean, scale, features = load_scaler(model_dir / f"scaler_params_{family}.json")
        if [c for c in held.columns if c not in META][1:] != features:
            raise ValueError(f"{name} {family}: predictor columns differ from the model's scaler_params.")
        base_pred = pd.DataFrame({"site_id": held["site_id"], "site_row": held["site_row"],
                                  "outcome": held[outcome].astype(int)})

        # pooled rows: pooled scaler (and centrally imputed values for diabetes MLP/LR)
        data = version(held, "central_heldout.csv", "_mlp_central_input.csv") if family in imputed else held
        pooled_input = "centrally imputed" if family in imputed else "as recorded"
        pooled_pred = base_pred.assign(
            prob=predict(models[family], standardise(data[features].to_numpy(np.float32), mean, scale)),
            scaling="pooled")

        # site rows: each site's own scaler (and its own imputed values)
        if site_scaling == "site":
            site_scalers = load_site_scalers(scaler_dir, family, sites, features)
            data = version(held, "central_heldout.csv", "_mlp_site_input.csv") if family in imputed else held
            site_input = "site-imputed" if family in imputed else "as recorded"
            prob = np.full(len(held), np.nan)
            for s in sites:
                rows = (held["site_id"] == s).to_numpy()
                s_mean, s_scale = site_scalers[s]
                prob[rows] = predict(models[family], standardise(data.loc[rows, features].to_numpy(np.float32),
                                                                 s_mean, s_scale))
            site_pred = base_pred.assign(prob=prob, scaling="site")
        else:
            site_pred, site_input = pooled_pred, pooled_input

        add(metrics_pooled_and_by_site(pooled_pred, site_pred, sites, n_boot), family, "table1_heldout",
            pooled_input, site_input)
        preds.append(pooled_pred.assign(cohort=name, model=family, rows="table1_heldout"))
        if site_pred is not pooled_pred:
            preds.append(site_pred.assign(cohort=name, model=family, rows="table1_heldout"))


    metrics = pd.concat(tables, ignore_index=True)
    suffix = OUTPUT_SUFFIX[site_scaling]
    metrics.to_csv(out_dir / f"central_heldout_metrics_{name}{suffix}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out_dir / f"central_heldout_predictions_{name}{suffix}.csv", index=False)
    show = ["model", "rows", "scope", "site_id", "scaling", "n", "n_positive", "brier", "auc", "auprc",
            "auc_ci_lower", "auc_ci_upper"]
    print(metrics[show].round(4).to_string(index=False))
    pooled = metrics[(metrics["rows"] == "table1_heldout") & (metrics["scope"] == "pooled")]
    print(f"[{name}] pooled Brier vs n-weighted site Brier"
          f"{' (differ because the site rows are site-standardised)' if site_scaling == 'site' else ''}:")
    for r in pooled.itertuples():
        print(f"  {r.model}: {r.brier:.4f} vs {r.site_weighted_brier:.4f}")
    print(f"[{name}] results: {out_dir}")
    return metrics


if __name__ == "__main__":
    if not all((DATA_ROOT / COHORTS[c]["folder"]).is_dir() for c in COHORTS_TO_RUN if c in COHORTS):
        sys.exit(f"Cohort folders not found under {DATA_ROOT}. Set FL_PROJECT_ROOT to the folder "
                 "containing Sepsis, AMI and Diabetes.")
    unknown = [c for c in COHORTS_TO_RUN if c not in COHORTS]
    if unknown:
        sys.exit(f"Unknown cohort(s) {unknown}; choose from {list(COHORTS)}.")
    print(f"Data folder: {DATA_ROOT}\nCohorts: {COHORTS_TO_RUN}\nBootstrap replicates: {N_BOOT}\n"
          f"Site rows standardised with {SITE_SCALING_TEXT[SITE_SCALING]}")
    all_metrics = pd.concat([run_cohort(c, COHORTS[c]) for c in COHORTS_TO_RUN], ignore_index=True)
    combined = DATA_ROOT / f"central_heldout_metrics_all_cohorts{OUTPUT_SUFFIX[SITE_SCALING]}.csv"
    if combined.exists():   # keep the other cohorts' rows from an earlier run of the same scheme
        earlier = pd.read_csv(combined, dtype={"site_id": str})
        keep = earlier[~earlier["cohort"].isin(COHORTS_TO_RUN)]
        expected = set(all_metrics.loc[all_metrics["scope"] == "site", "scaling"])
        if len(keep) and "scaling" in keep.columns and set(keep.loc[keep["scope"] == "site", "scaling"]) == expected:
            all_metrics = pd.concat([keep, all_metrics], ignore_index=True)
        elif len(keep):
            print(f"Not keeping {sorted(keep['cohort'].unique())} from {combined.name}: other site scaling.")
    order = {c: i for i, c in enumerate(COHORTS)}
    all_metrics = all_metrics.sort_values("cohort", key=lambda c: c.map(order), kind="stable")
    all_metrics.to_csv(combined, index=False)
    print(f"\nAll cohorts ({', '.join(all_metrics['cohort'].unique())}): {combined}\nDone.")
