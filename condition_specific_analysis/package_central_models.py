"""
Collect, for each cohort, what is needed to apply the selected centralised models to the
held-out data: the models with their pooled scaler, and each site's own scaler.

Step "central" -> <OUTPUT_ROOT>/<Cohort>/central_selected_models/ and
                  <OUTPUT_ROOT>/<Cohort>/central_leave_site_out_models/
    The centralised models (CENTRAL_MODELS below), trained on the combined site-level
    training partitions (each site's first 70%, FedEMR.ai split, seed 1111) and selected on the
    combined site-level validation partitions. The held-out partitions (Table 1) were not used.
    central_selected_models/
        <prefix>_xgb_central_<date>.json, <prefix>_tabnn_central_..._epoch_<e>_<date>.pt,
        <prefix>_lr_central_..._iteration_<i>_<date>.pt      the models, copied unchanged
        scaler_params_<model>.json   the standardisation of each model: mean and SD of the combined
                                     site-level training partitions (float32 data; Diabetes MLP/LR:
                                     the sites' imputed files)
        manifest.json                source, MD5, selection and checks of every model
    central_leave_site_out_models/
        <prefix>_xgb_central_leave_site_<k>_<date>.json   one XGBoost model per excluded site
        scaler_params_leave_site_<site>_xgb.json          mean and SD of the other sites' combined
                                                          training partitions
        manifest.json
    Checks (XGBoost; the step stops if one fails): the training outcome rate implied by the
    model's base_score equals that of the combined training partitions, and every split threshold
    on a binary predictor equals one of its two standardised values under the scaler. MLP and LR
    carry no such signature; their validation AUC with the scaler is recorded in the manifest.

Step "site_scalers" -> <OUTPUT_ROOT>/<Cohort>/site_scalers/
    site_<k>_scaler_<model>.json the StandardScaler site k fitted on its own training partition
                                 (seed 1111, first 70%), copied unchanged from the site's FL run
                                 (partitions/scaler_params.json). In a distributed setting this
                                 is the only standardisation a site can apply, so the held-out
                                 rows of site k are standardised with it for every model.
                                 Sepsis and AMI: one site file, so XGB, MLP and LR share the
                                 scaler. Diabetes: XGB used the non-imputed and MLP/LR the
                                 imputed site file, so the scalers differ.
    manifest.json                source and MD5 of each file, and the FL runs it was checked
                                 against: every run in SITE_SCALER_SOURCES (all FL algorithms and
                                 the local model) must hold an identical scaler for the site.
                                 Where the site file can be read, the scaler is also recomputed
                                 from the site's training partition and must match.

Step "fl_histagg" -> <OUTPUT_ROOT>/<Cohort>/fl_histagg_selected_model/
    server_xgb_hist_agg_GLOBAL_round_<r>.json   the global FL-HistAgg model at the common round r
                                 used in the primary FL analysis: the round with the highest mean
                                 validation AUC across contributing sites, selected with the repo's
                                 functions/common/get_common_best_round.py from each site's FedEMR.ai
                                 metrics file
    selection.json               round, mean and site validation AUC, number of trees, preprocessing
    manifest.json                source and MD5 of the copied model
    The model is applied to each site's held-out data standardised with that site's training mean/SD
    (site_scalers/site_<k>_scaler_xgb.json), as in FL training.

The original run folders are not changed. run_central_heldout_eval.py and
export_patient_predictions.py read these folders.

Settings (environment variables)
    FL_PROJECT_ROOT    project folder with the run folders (inputs; default: the folder containing this repository)
    FL_OUTPUT_ROOT     folder that receives <Cohort>/central_selected_models and
                       <Cohort>/site_scalers (default: the folder containing this repository,
                       which is where run_central_heldout_eval.py looks)
    FL_COHORTS         as in build_central_heldout_inputs.py
    FL_PACKAGE_STEPS   comma-separated: central, site_scalers, fl_histagg   (default: site_scalers)
"""

import glob
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("heldout_eval", HERE / "build_central_heldout_inputs.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

OUT_NAME = "central_selected_models"
LSO_OUT_NAME = "central_leave_site_out_models"
# Centralised models: folder in <Cohort>/federated_learning_result, file prefix, date tag.
CENTRAL_MODELS = {
    "sepsis": {"folder": "central_models_19112026", "prefix": "ASE", "tag": "19112026"},
    "ami": {"folder": "central_models_20112026", "prefix": "AMI", "tag": "20112026"},
    "diabetes": {"folder": "central_models_20112026", "prefix": "Diabetes", "tag": "20112026"},
}
SITE_OUT_NAME = "site_scalers"
FL_OUT_NAME = "fl_histagg_selected_model"
FLR = "federated_learning_result"

# FL runs that hold each site's scaler, per model family. The first is copied; the others
# must be identical. Site k is site-aa68-0k in federated runs and site_k/ in local runs.
SITE_SCALER_SOURCES = {
    "xgb": ["xgb_hist_agg", "xgb_tree_boosting", "xgb_local"],
    "mlp": ["mlp_fedavg", "mlp_fedprox", "mlp_fedavgm", "mlp_local"],
    "lr": ["lr_fedavg", "lr_fedprox", "lr_fedavgm"],
}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _one_file(folder, pattern):
    hits = sorted(glob.glob(str(Path(folder) / pattern)))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one file {pattern} in {folder}; found {[Path(h).name for h in hits]}.")
    return Path(hits[0])


def combined_partition(base, files, sites, part):
    """One partition (train, val or test) of each site file (FedEMR.ai split, seed 1111), stacked
    in site order."""
    frames = []
    for s in sites:
        df = pd.read_csv(base / files[s])
        frames.append(df.iloc[dict(zip(("train", "val", "test"), ev.split_indices(len(df))))[part]])
    return pd.concat(frames, ignore_index=True)


def training_scaler(train, description):
    """StandardScaler of the training rows (float32 data, fitted in float64: the same values as
    scikit-learn <= 1.7 on float32 input, for any scikit-learn version)."""
    X = train.iloc[:, 1:]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sc = StandardScaler().fit(X.to_numpy(np.float32).astype(np.float64))
    payload = {"feature_names": list(X.columns), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
               "var": sc.var_.tolist(), "dtype": str(sc.mean_.dtype), "n_features_in": int(sc.n_features_in_),
               "with_mean": True, "with_std": True, "fitted_on": description,
               "n_training_records": int(len(train))}
    return sc, payload


def xgb_checks(model_file, train, scaler):
    """The model must have been trained on `train` standardised with `scaler`."""
    import xgboost as xgb
    model = json.loads(Path(model_file).read_text())
    learner = model["learner"]
    base_score = float(learner["learner_model_param"]["base_score"])
    implied = 0.5 + np.log(base_score / (1 - base_score)) / 4      # XGBoost >= 2.0 intercept estimate
    observed = float(train.iloc[:, 0].mean())
    X = train.iloc[:, 1:]
    binary = [j for j, c in enumerate(X.columns) if set(pd.unique(X[c].dropna())) == {0, 1}]
    values = ev.standardise(np.array([[0.0], [1.0]], np.float32) * np.ones((1, X.shape[1]), np.float32),
                            scaler.mean_, scaler.scale_)
    hits = total = 0
    for tree in learner["gradient_booster"]["model"]["trees"]:
        for j, cond, left in zip(tree["split_indices"], tree["split_conditions"], tree["left_children"]):
            if left != -1 and j in binary:
                total += 1
                hits += bool(np.float32(cond) in (values[0, j], values[1, j]))
    booster = xgb.Booster()
    booster.load_model(str(model_file))
    checks = {"training_outcome_rate": round(observed, 6), "outcome_rate_implied_by_model": round(implied, 6),
              "binary_split_thresholds_matching_scaler": f"{hits}/{total}",
              "n_trees": int(booster.num_boosted_rounds())}
    if abs(implied - observed) > 1e-5 or hits != total:
        raise ValueError(f"{model_file.name}: not trained on these training records with this standardisation: {checks}")
    return checks


def validation_auc(family, model_file, val, scaler):
    from sklearn.metrics import roc_auc_score
    spec = importlib.util.spec_from_file_location("central_eval", HERE / "run_central_heldout_eval.py")
    rce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rce)
    model = ({"family": "xgb", "booster": __import__("xgboost").Booster(model_file=str(model_file))} if family == "xgb"
             else {"family": family, "weights": rce._load_state_dict(model_file)})
    p = rce.predict(model, rce.standardise(val.iloc[:, 1:].to_numpy(np.float32), scaler.mean_, scaler.scale_))
    return round(float(roc_auc_score(val.iloc[:, 0].astype(int), p)), 4)


def copy_checked(src, dst_dir, base):
    dst = Path(dst_dir) / Path(src).name
    shutil.copy2(src, dst)
    if md5(src) != md5(dst):
        raise IOError(f"Copy of {src} is not identical.")
    return {"file": dst.name, "source": str(Path(src).relative_to(base)), "md5": md5(dst)}


def package_cohort(name, cfg, project_root, output_root):
    base = Path(project_root) / cfg["folder"]
    spec = CENTRAL_MODELS[name]
    src_dir = base / FLR / spec["folder"]
    pre, tag = spec["prefix"], spec["tag"]
    out = Path(output_root) / cfg["folder"] / OUT_NAME
    lso_out = Path(output_root) / cfg["folder"] / LSO_OUT_NAME
    for d in (out, lso_out):
        if d.exists() and any(d.iterdir()):
            raise ValueError(f"{d} is not empty: move the old files to _to_delete first.")
        d.mkdir(parents=True, exist_ok=True)
    sites = list(cfg["site_files"])
    files = {"xgb": cfg["site_files"]}
    files["mlp"] = files["lr"] = cfg.get("site_files_imputed", cfg["site_files"])
    split = "FedEMR.ai split of each site file, seed 1111: training = first 70% of the permuted rows"
    sources = {"xgb": f"{pre}_xgb_central_{tag}.json",
               "mlp": f"{pre}_tabnn_central_round_*_epoch_*_{tag}.pt",
               "lr": f"{pre}_lr_central_round_*_iteration_*_{tag}.pt"}

    manifest = {"cohort": name, "source_folder": str(src_dir.relative_to(base)),
                "training_data": "combined site-level training partitions (" + split + ")",
                "validation_data": "combined site-level validation partitions (the next 15% of each site)",
                "heldout_data": "combined site-level held-out partitions (last 15% of each site; Table 1): not used",
                "models": {}}
    cache = {}
    for family, pattern in sources.items():
        src = _one_file(src_dir, pattern)
        key = tuple(files[family].values())
        if key not in cache:
            train = combined_partition(base, files[family], sites, "train")
            val = combined_partition(base, files[family], sites, "val")
            data = "imputed site files" if family in cfg.get("imputed_families", []) else "site files, values as recorded"
            cache[key] = (train, val, *training_scaler(train, f"combined site-level training partitions of all "
                                                              f"sites ({data}; {split})"))
        train, val, sc, payload = cache[key]
        entry = copy_checked(src, out, base)
        if family == "xgb":
            checks = xgb_checks(src, train, sc)
            selection = f"{checks['n_trees']} trees"
        else:
            import re
            num = re.search(r"(epoch|iteration)_(\d+)", src.name)
            selection = f"best {num.group(1)} = {num.group(2)}"
            checks = {"note": "no data signature in the weights; standardisation as for XGBoost"}
        checks["validation_auc_with_scaler"] = validation_auc(family, src, val, sc)
        (out / f"scaler_params_{family}.json").write_text(json.dumps(payload, indent=2))
        manifest["models"][family] = {"selection": selection, "model_file": entry["file"], "files": [entry],
                                      "scaler_params": f"scaler_params_{family}.json",
                                      "data_version": payload["fitted_on"], "n_training_records": len(train),
                                      "checks": checks}
        print(f"  {name} {family}: {entry['file']} ({selection}); checks {checks}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    lso = {"cohort": name, "source_folder": str(src_dir.relative_to(base)),
           "training_data": "combined training partitions of the other sites (" + split + ")",
           "models": {}}
    for k, s in enumerate(sites, start=1):
        others = [o for o in sites if o != s]
        src = _one_file(src_dir, f"{pre}_xgb_central_leave_site_{k}_{tag}.json")
        train = combined_partition(base, files["xgb"], others, "train")
        val = combined_partition(base, files["xgb"], others, "val")
        sc, payload = training_scaler(train, f"combined training partitions of sites {', '.join(others)} "
                                             f"(site {s} excluded; {split})")
        entry = copy_checked(src, lso_out, base)
        checks = xgb_checks(src, train, sc)
        checks["validation_auc_with_scaler"] = validation_auc("xgb", src, val, sc)
        scaler_name = f"scaler_params_leave_site_{s}_xgb.json"
        (lso_out / scaler_name).write_text(json.dumps(payload, indent=2))
        lso["models"][s] = {"excluded_site": s, "model_file": entry["file"], "files": [entry],
                            "scaler_params": scaler_name, "n_training_records": len(train), "checks": checks}
        print(f"  {name} leave-site-{s}-out: {entry['file']}; checks {checks}")
    (lso_out / "manifest.json").write_text(json.dumps(lso, indent=2))
    return out


# ---------------------------------------------------------------------------
# Site scalers
# ---------------------------------------------------------------------------

def _site_scaler_file(base, run, index):
    """partitions/scaler_params.json of site number `index` (1-based) in run folder `run`."""
    patterns = [base / FLR / run / f"site-aa68-{index:02d}_*" / "partitions" / "scaler_params.json",
                base / FLR / run / f"site_{index}" / "*" / "partitions" / "scaler_params.json"]
    hits = sorted({p for pat in patterns for p in glob.glob(str(pat))})
    if len(hits) > 1:
        raise FileNotFoundError(f"More than one scaler for site {index} in {run}: {hits}")
    return Path(hits[0]) if hits else None


def _same_scaler(a, b):
    return (a["feature_names"] == b["feature_names"]
            and np.array_equal(np.asarray(a["mean"], float), np.asarray(b["mean"], float), equal_nan=True)
            and np.array_equal(np.asarray(a["scale"], float), np.asarray(b["scale"], float), equal_nan=True))


def _recompute_check(site_file, payload):
    """Recompute the site scaler from the site's training partition (FedEMR.ai split, float32
    data, population SD, 1 for zero variance) and compare. None if the file cannot be read."""
    try:
        df = pd.read_csv(site_file)
    except OSError:
        return None
    if list(df.columns[1:]) != payload["feature_names"]:
        raise ValueError(f"{site_file}: predictors differ from the FL scaler's feature_names.")
    tr = ev.split_indices(len(df))[0]
    x = df.iloc[tr, 1:].to_numpy(np.float32).astype(np.float64)
    with np.errstate(all="ignore"):
        mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    fm, fs = np.asarray(payload["mean"], float), np.asarray(payload["scale"], float)
    ok = (np.allclose(mean, fm, rtol=1e-9, atol=1e-12, equal_nan=True)
          and np.allclose(sd, fs, rtol=1e-9, atol=1e-12, equal_nan=True))
    if not ok:
        raise ValueError(f"The FL scaler is not the training-partition mean/SD of {site_file}.")
    return True


def package_site_scalers(name, cfg, project_root, output_root, sources=SITE_SCALER_SOURCES):
    base = Path(project_root) / cfg["folder"]
    out = Path(output_root) / cfg["folder"] / SITE_OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"cohort": name,
                "description": "StandardScaler each site fitted on its own training partition "
                               "(seed 1111, first 70%), copied unchanged from its FL runs",
                "scalers": {}}
    for index, site in enumerate(cfg["site_files"], start=1):
        for family, runs in sources.items():
            found = {run: _site_scaler_file(base, run, index) for run in runs}
            missing = [r for r, p in found.items() if p is None]
            if found[runs[0]] is None:
                raise FileNotFoundError(f"{name} site {site}: no scaler_params.json in {runs[0]}.")
            ref = json.loads(found[runs[0]].read_text())
            checked = [runs[0]]
            for run, path in found.items():
                if path is None or run == runs[0]:
                    continue
                if not _same_scaler(ref, json.loads(path.read_text())):
                    raise ValueError(f"{name} site {site} {family}: the scaler in {run} differs from {runs[0]}.")
                checked.append(run)
            site_file = cfg.get("site_files_imputed", {}).get(site) if family in cfg.get("imputed_families", []) \
                else cfg["site_files"][site]
            recomputed = _recompute_check(base / site_file, ref) if site_file else None
            dst = out / f"site_{site}_scaler_{family}.json"
            shutil.copy2(found[runs[0]], dst)
            if md5(dst) != md5(found[runs[0]]):
                raise IOError(f"Copy of {found[runs[0]]} is not identical.")
            manifest["scalers"][dst.name] = {
                "site": site, "model": family, "fl_site": f"site-aa68-{index:02d}",
                "source": str(found[runs[0]].relative_to(base)), "md5": md5(dst),
                "identical_in": checked, "not_found_in": missing,
                "site_file": site_file,
                "recomputed_from_site_file": {True: "match", None: "site file not readable; not checked"}[recomputed]}
            print(f"  {name} site {site} {family}: {found[runs[0]].parent.parent.name} "
                  f"(identical in {len(checked)} runs; recompute: "
                  f"{manifest['scalers'][dst.name]['recomputed_from_site_file']})")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


# ---------------------------------------------------------------------------
# Selected FL-HistAgg model
# ---------------------------------------------------------------------------

def package_fl_histagg(name, cfg, project_root, output_root):
    import xgboost as xgb
    # the repo's round-selection rule, loaded from its file (functions/__init__ imports the full executor)
    spec = importlib.util.spec_from_file_location(
        "get_common_best_round", HERE.parent / "functions" / "common" / "get_common_best_round.py")
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    get_common_best_round = rule.get_common_best_round

    base = Path(project_root) / cfg["folder"]
    run = base / FLR / "xgb_hist_agg"
    site_dirs = {}
    for index, site in enumerate(cfg["site_files"], start=1):
        hits = sorted(glob.glob(str(run / f"site-aa68-{index:02d}_*")))
        if len(hits) != 1:
            raise FileNotFoundError(f"{name}: expected one FL-HistAgg folder for site {site} in {run}; found {hits}")
        site_dirs[site] = Path(hits[0])
    servers = sorted(glob.glob(str(run / "server_run_*")))
    if len(servers) != 1:
        raise FileNotFoundError(f"{name}: expected one server folder in {run}; found {servers}")
    server = Path(servers[0])

    best, summary, metric_files = get_common_best_round(site_dirs, verbose=False)
    src = server / f"server_xgb_hist_agg_GLOBAL_round_{best}.json"
    out = Path(output_root) / cfg["folder"] / FL_OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    stale = [p.name for p in out.glob("*GLOBAL_round_*.json") if p.name != src.name]
    if stale:
        raise ValueError(f"{out} holds other FL model files: {stale}. Move them away first.")
    dst = out / src.name
    shutil.copy2(src, dst)
    if md5(dst) != md5(src):
        raise IOError(f"Copy of {src} is not identical.")

    booster = xgb.Booster()
    booster.load_model(str(dst))
    site_auc = {}
    for site, f in metric_files.items():
        m = pd.read_csv(f)
        v = m[(m["round"] == best) & (m["dataset"].astype(str).str.lower() == "val")
              & (m["metric"].astype(str).str.lower() == "auc")]["value"]
        site_auc[site] = float(v.iloc[0])
    selection = {
        "cohort": name, "algorithm": "FL-HistAgg (FedEMR.ai xgb_hist_agg), primary FL analysis",
        "selection_rule": "common round with the highest mean validation AUC across contributing sites "
                          "(functions/common/get_common_best_round.py)",
        "best_round": int(best),
        "mean_validation_auc": float(summary.loc[summary["round"] == best, "mean_val_auc"].iloc[0]),
        "site_validation_auc": site_auc,
        "n_trees": int(booster.num_boosted_rounds()),
        "model_file": dst.name,
        "preprocessing": "each site's held-out data standardised with that site's training mean/SD "
                         "(site_scalers/site_<k>_scaler_xgb.json), as in FL training",
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    (out / "manifest.json").write_text(json.dumps(
        {"cohort": name, "files": [{"file": dst.name, "source": str(src.relative_to(base)), "md5": md5(dst)}],
         "site_runs": {s: str(Path(d).relative_to(base)) for s, d in site_dirs.items()}}, indent=2))
    print(f"  {name}: FL-HistAgg common round {best} (mean validation AUC {selection['mean_validation_auc']:.4f}, "
          f"{selection['n_trees']} trees) -> {dst}")
    return out


if __name__ == "__main__":
    root = Path(os.environ.get("FL_PROJECT_ROOT", HERE.parents[1]))
    output_root = Path(os.environ.get("FL_OUTPUT_ROOT", HERE.parents[1]))
    cohorts = [c.strip().lower() for c in os.environ.get("FL_COHORTS", "sepsis,ami,diabetes").split(",") if c.strip()]
    steps = [s.strip() for s in os.environ.get("FL_PACKAGE_STEPS", "site_scalers").split(",") if s.strip()]
    if not root.is_dir():
        sys.exit(f"Project folder not found: {root}. Set FL_PROJECT_ROOT.")
    if set(steps) - {"central", "site_scalers", "fl_histagg"}:
        sys.exit(f"FL_PACKAGE_STEPS: choose from central, site_scalers, fl_histagg (got {steps}).")
    print(f"Inputs: {root}\nOutputs: {output_root}\nSteps: {steps}")
    for c in cohorts:
        if "central" in steps:
            print(f"{c}: {package_cohort(c, ev.COHORTS[c], root, output_root)}")
        if "site_scalers" in steps:
            print(f"{c}: {package_site_scalers(c, ev.COHORTS[c], root, output_root)}")
        if "fl_histagg" in steps:
            print(f"{c}: {package_fl_histagg(c, ev.COHORTS[c], root, output_root)}")
