"""
Standardised held-out data, standardisation parameters, selected centralised models and their
metrics, for Sepsis, AMI and Diabetes. The metrics are computed from the saved standardised
files, so the files are exactly what the models were scored on.

For each cohort, in <DATA_ROOT>/<Cohort>/standardised_heldout/  (patient-level: keep local)
    pooled_heldout_standardised_<models>.csv
        all Table 1 held-out rows with site_id and site_row, outcome, and the predictors
        standardised with the POOLED training mean/SD (the scaler the centralised model was
        fitted with)
    site_<k>_heldout_standardised_<models>.csv
        site k's held-out rows standardised with SITE k's own training mean/SD (the scaler the
        site fitted in every FL run and in its local model)
    standardisation_parameters_<cohort>.csv
        one row per transformation and predictor: mean, SD, the data they were estimated from
    selected_models_<cohort>.csv      the selected centralised model of each algorithm
    metrics_<cohort>.csv              Brier, AUC, AUPRC (+ bootstrap 95% CIs)
    manifest.json                     every file with rows and MD5
    <models> names the models that use the file: xgb_mlp_lr when all three share the same input
    values and scalers (Sepsis, AMI); for Diabetes xgb (values as recorded, missing kept) and
    mlp_lr (imputed values).
And in <DATA_ROOT>: standardised_heldout_metrics_all_cohorts.csv,
    standardisation_parameters_all_cohorts.csv, selected_models_all_cohorts.csv

Standardisation: z = (x - mean) / SD, with the FedEMR.ai platform's arithmetic (standardise() in
run_central_heldout_eval.py). Mean and SD come from training rows only: population SD (ddof 0);
SD = 1 for a predictor that is constant in the training rows (scikit-learn); mean and SD are
missing for a predictor with no observed training value, and its values stay missing.

Metrics, per model
    evaluation = "pooled"          pooled standardised file, all rows
                 "pooled_by_site"  the same predictions, by site (pooled standardisation)
                 "site"            each site's standardised file (site standardisation)

Inputs: as run_central_heldout_eval.py (heldout_seed1111, central_selected_models,
site_scalers). Diabetes MLP/LR at site level need central_heldout_mlp_site_input.csv (each site's
own imputed values; build_central_heldout_inputs.py with FL_STEP=site_imputed); without it those
site files and metrics are skipped and listed as missing.

Settings: FL_PROJECT_ROOT, FL_COHORTS, FL_N_BOOT (as in run_central_heldout_eval.py).
"""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("central_eval", HERE / "run_central_heldout_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

OUT_NAME = "standardised_heldout"
FLOAT_FORMAT = "%.9g"          # 9 significant digits: every float32 value is read back exactly
SPLIT = "FedEMR.ai split, seed 1111: training = first 70% of the permuted rows"


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def n_train(n):
    n_test = int(round(n * 0.15))
    return n - n_test - int(round(n * 0.15))


def groups_of(families, pooled, site, inputs):
    """Families that share input values, pooled scaler and site scalers use one file."""
    def key(f):
        p_mean, p_scale, _ = pooled[f]
        s = site.get(f) or {}
        return (inputs[f], np.round(p_mean, 15).tobytes(), np.round(p_scale, 15).tobytes(),
                tuple((k, np.round(m, 15).tobytes(), np.round(sd, 15).tobytes()) for k, (m, sd) in sorted(s.items())))
    groups = {}
    for f in families:
        groups.setdefault(key(f), []).append(f)
    return ["_".join(g) for g in groups.values()]


def frame(meta, outcome_name, y, X, features):
    out = meta.reset_index(drop=True).copy()
    out[outcome_name] = np.asarray(y)
    return pd.concat([out, pd.DataFrame(X, columns=features)], axis=1)


def read_standardised(path, features):
    df = pd.read_csv(path, dtype={"site_id": str})
    return df, df[features].to_numpy(np.float64).astype(np.float32)


def run_cohort(name, cfg, data_root=ev.DATA_ROOT, n_boot=ev.N_BOOT):
    base = Path(data_root) / cfg["folder"]
    held_dir, model_dir, scaler_dir = base / "heldout_seed1111", base / "central_selected_models", base / "site_scalers"
    out = base / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    sites, imputed = cfg["sites"], cfg.get("imputed_input", [])

    # Inputs and checks
    held = pd.read_csv(held_dir / "central_heldout.csv", dtype={"site_id": str})
    outcome = [c for c in held.columns if c not in ev.META][0]
    counts = pd.read_csv(held_dir / "heldout_counts.csv", dtype={"site_id": str}).set_index("site_id")
    n_by_site = held["site_id"].value_counts().reindex(sites).fillna(0).astype(int)
    if not n_by_site.equals(pd.Series(cfg["table1_heldout_n"]).reindex(sites)):
        raise ValueError(f"{name}: held-out counts {n_by_site.to_dict()} differ from Table 1.")
    manifest = ev.check_manifest(model_dir)
    models = {f: ev.load_model(f, model_dir) for f in ev.FAMILIES}
    meta = held[["site_id", "site_row"]]

    pooled, site, inputs, pooled_input, site_input, missing = {}, {}, {}, {}, {}, []
    for f in ev.FAMILIES:
        pooled[f] = ev.load_scaler(model_dir / f"scaler_params_{f}.json")
        features = pooled[f][2]
        site[f] = ev.load_site_scalers(scaler_dir, f, sites, features)
        if f in imputed:
            inputs[f] = "imputed"
            data = pd.read_csv(held_dir / "central_heldout_mlp_central_input.csv", dtype={"site_id": str})
            ev.same_patients(data, held, outcome, f"{name}: central_heldout_mlp_central_input.csv")
            pooled_input[f] = data
            path = held_dir / "central_heldout_mlp_site_input.csv"
            if path.exists():
                data = pd.read_csv(path, dtype={"site_id": str})
                ev.same_patients(data, held, outcome, f"{name}: {path.name}")
                site_input[f] = data
            else:
                site_input[f] = None
                missing.append(f)
        else:
            inputs[f] = "as recorded"
            pooled_input[f] = site_input[f] = held

    groups = groups_of(ev.FAMILIES, pooled, site, inputs)
    files, params, preds_mem = {}, [], {}
    n_total = int(counts.loc[sites, "n_site"].sum())
    for g in groups:
        fams = g.split("_")
        f0 = fams[0]
        mean, scale, features = pooled[f0]
        scaler_json = json.loads((model_dir / f"scaler_params_{f0}.json").read_text())
        version = ("centrally imputed values" if inputs[f0] == "imputed" else "values as recorded")

        # pooled standardised file
        Xp = ev.standardise(pooled_input[f0][features].to_numpy(np.float32), mean, scale)
        p_path = out / f"pooled_heldout_standardised_{g}.csv"
        frame(meta, outcome, held[outcome], Xp, features).to_csv(p_path, index=False, float_format=FLOAT_FORMAT)
        files[p_path.name] = {"rows": len(Xp), "models": fams, "standardised_with": "pooled training mean/SD",
                              "input_values": version}
        params += [{"cohort": name, "transformation": "pooled", "site_id": "All", "models": g,
                    "predictor": p, "mean": m, "sd": s,
                    "estimated_from": (f"{scaler_json['fitted_on']}; n={scaler_json['n_training_records']}"
                                       if "fitted_on" in scaler_json and "n_training_records" in scaler_json else
                                       f"centralised run training partition of the pooled data "
                                       f"({'centrally imputed ' if inputs[f0] == 'imputed' else ''}central_data, "
                                       f"{SPLIT}; n={n_train(n_total)})"),
                    "parameter_file": f"central_selected_models/scaler_params_{f0}.json"}
                   for p, m, s in zip(features, mean, scale)]
        for f in fams:
            preds_mem[(f, "pooled")] = ev.predict(models[f], Xp)

        # site standardised files
        if site_input[f0] is None:
            continue
        s_version = "site-imputed values" if inputs[f0] == "imputed" else "values as recorded"
        for s in sites:
            rows = (held["site_id"] == s).to_numpy()
            s_mean, s_scale = site[f0][s]
            Xs = ev.standardise(site_input[f0].loc[rows, features].to_numpy(np.float32), s_mean, s_scale)
            s_path = out / f"site_{s}_heldout_standardised_{g}.csv"
            frame(meta[rows], outcome, held.loc[rows, outcome], Xs, features).to_csv(
                s_path, index=False, float_format=FLOAT_FORMAT)
            files[s_path.name] = {"rows": int(rows.sum()), "models": fams,
                                  "standardised_with": f"site {s} training mean/SD", "input_values": s_version}
            entry = json.loads((scaler_dir / "manifest.json").read_text())["scalers"][f"site_{s}_scaler_{f0}.json"]
            params += [{"cohort": name, "transformation": f"site {s}", "site_id": s, "models": g,
                        "predictor": p, "mean": m, "sd": sd,
                        "estimated_from": f"site {s} training partition of its own site file "
                                          f"({entry.get('site_file') or 'site file'}, {SPLIT}; "
                                          f"n={int(counts.loc[s, 'n_train'])}), as fitted in its FL runs",
                        "parameter_file": f"site_scalers/site_{s}_scaler_{f0}.json"}
                       for p, m, sd in zip(features, s_mean, s_scale)]
            for f in fams:
                preds_mem[(f, f"site {s}")] = ev.predict(models[f], Xs)

    # Metrics, computed from the saved files
    compute = ev._repo_metric_function()
    rows_out = []
    for g in groups:
        for f in g.split("_"):
            features = pooled[f][2]
            df, X = read_standardised(out / f"pooled_heldout_standardised_{g}.csv", features)
            p = ev.predict(models[f], X)
            if not np.array_equal(p, preds_mem[(f, "pooled")]):
                raise ValueError(f"{name} {f}: predictions from the saved pooled file differ from memory.")
            y = df[outcome].astype(int).to_numpy()
            rows_out.append({"evaluation": "pooled", "site_id": "All", "file": f"pooled_heldout_standardised_{g}.csv",
                             "model": f, **compute(y, p, n_boot=n_boot)})
            for s in sites:
                m = (df["site_id"] == s).to_numpy()
                rows_out.append({"evaluation": "pooled_by_site", "site_id": s,
                                 "file": f"pooled_heldout_standardised_{g}.csv", "model": f,
                                 **compute(y[m], p[m], n_boot=n_boot)})
            for s in sites:
                path = out / f"site_{s}_heldout_standardised_{g}.csv"
                if not path.exists() or path.name not in files:
                    continue
                df_s, X_s = read_standardised(path, features)
                p_s = ev.predict(models[f], X_s)
                if not np.array_equal(p_s, preds_mem[(f, f"site {s}")]):
                    raise ValueError(f"{name} {f}: predictions from {path.name} differ from memory.")
                rows_out.append({"evaluation": "site", "site_id": s, "file": path.name, "model": f,
                                 **compute(df_s[outcome].astype(int).to_numpy(), p_s, n_boot=n_boot)})
    metrics = pd.DataFrame(rows_out)
    metrics.insert(0, "cohort", name)
    metrics.insert(3, "standardisation", metrics["evaluation"].map(
        {"pooled": "pooled training mean/SD", "pooled_by_site": "pooled training mean/SD",
         "site": "site training mean/SD"}))
    metrics["model_file"] = metrics["model"].map(lambda f: models[f]["path"].name)
    order = {f: i for i, f in enumerate(ev.FAMILIES)}
    metrics = metrics.sort_values(["model", "evaluation"], key=lambda c: c.map(order) if c.name == "model"
                                  else c.map({"pooled": 0, "site": 1, "pooled_by_site": 2}), kind="stable")

    # Tables
    params = pd.DataFrame(params)
    sel = pd.DataFrame([{"cohort": name, "model": f, "file": models[f]["path"].name, "selection": models[f]["selection"],
                         "source_run": next(x["source"] for x in manifest["models"][f]["files"]
                                            if x["file"] == models[f]["path"].name),
                         "md5": md5(models[f]["path"]),
                         "folder": f"{cfg['folder']}/central_selected_models"} for f in ev.FAMILIES])
    metrics.to_csv(out / f"metrics_{name}.csv", index=False)
    params.to_csv(out / f"standardisation_parameters_{name}.csv", index=False)
    sel.to_csv(out / f"selected_models_{name}.csv", index=False)
    for fname in list(files):
        files[fname]["md5"] = md5(out / fname)
    (out / "manifest.json").write_text(json.dumps(
        {"cohort": name, "files": files,
         "missing": [f"site-level files for {f}: central_heldout_mlp_site_input.csv not found" for f in missing]},
        indent=2))

    show = ["model", "evaluation", "site_id", "n", "n_positive", "brier", "auc", "auprc", "auc_ci_lower", "auc_ci_upper"]
    print(f"\n[{name}] {len(files)} standardised files in {out}")
    print(f"[{name}] selected models: " + "; ".join(f"{r.model.upper()} {r.file} ({r.selection})" for r in sel.itertuples()))
    if missing:
        print(f"[{name}] NOT PRODUCED: site-level files for {missing} (need central_heldout_mlp_site_input.csv)")
    print(metrics[show].round(4).to_string(index=False))
    return metrics, params, sel


if __name__ == "__main__":
    unknown = [c for c in ev.COHORTS_TO_RUN if c not in ev.COHORTS]
    if unknown:
        sys.exit(f"Unknown cohort(s) {unknown}; choose from {list(ev.COHORTS)}.")
    print(f"Data folder: {ev.DATA_ROOT}\nCohorts: {ev.COHORTS_TO_RUN}\nBootstrap replicates: {ev.N_BOOT}")
    results = [run_cohort(c, ev.COHORTS[c]) for c in ev.COHORTS_TO_RUN]
    for i, stem in enumerate(("standardised_heldout_metrics", "standardisation_parameters", "selected_models")):
        path = ev.DATA_ROOT / f"{stem}_all_cohorts.csv"
        new = pd.concat([r[i] for r in results], ignore_index=True)
        if path.exists():   # keep cohorts not run this time
            old = pd.read_csv(path, dtype={"site_id": str})
            new = pd.concat([old[~old["cohort"].isin(ev.COHORTS_TO_RUN)], new], ignore_index=True)
        order = {c: j for j, c in enumerate(ev.COHORTS)}
        new.sort_values("cohort", key=lambda c: c.map(order), kind="stable").to_csv(path, index=False)
        print(f"{path}")
    print("Done.")
