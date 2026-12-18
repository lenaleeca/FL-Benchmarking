"""Local and centralised XGBoost refitted without standardisation, compared with the same models with
standardisation, both up to the selected round (Supplementary Table 27, Panel C).

Local: refit without standardisation versus refit with site standardisation (platform float32), r+1 trees of the
selected round; the refit with site standardisation reproduces the local models tree for tree up to the selected
round (Supplementary Note 2). Centralised: refit without standardisation versus the saved centralised model (pooled
standardisation), first 322, 97 and 459 trees in sepsis, AMI and diabetes. Aggregates only.

Inputs: <FL_OUTPUT_ROOT>/<Cohort>/... (saved models, scalers and held-out runs) and the raw site partitions of an FL
run with the same partitions, in FL_RUN_PARTITIONS_DIR/<Task>-FL/site-*/partitions/.
Output: <FL_OUTPUT_ROOT>/xgb_without_standardisation/panel_c_selected_round.csv
"""
import glob, json, os, re, numpy as np, pandas as pd, xgboost as xgb
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.environ.get("FL_OUTPUT_ROOT", os.path.dirname(REPO))
RUN_PARTITIONS = os.environ.get("FL_RUN_PARTITIONS_DIR", os.path.join(OUTPUT_ROOT, "run_partitions"))
OUT = f"{OUTPUT_ROOT}/xgb_without_standardisation"; os.makedirs(OUT, exist_ok=True)
SITES = {"Sepsis": ["1", "2", "3", "4"], "AMI": ["1", "2", "3", "4", "5", "6"], "Diabetes": ["A", "B", "C"]}
HE = {"Sepsis": "xgb_hist_agg_analysis_20261122_113654", "AMI": "xgb_hist_agg_analysis_20261122_114017", "Diabetes": "xgb_hist_agg_analysis_20261122_114510"}
P = {"Sepsis": dict(max_depth=4, eta=0.05, gamma=1, subsample=0.7, colsample_bytree=0.7, min_child_weight=3, reg_lambda=3, reg_alpha=2),
     "AMI": dict(max_depth=4, eta=0.1, gamma=0.4, subsample=0.8, colsample_bytree=0.8, min_child_weight=1.6, reg_lambda=1, reg_alpha=2),
     "Diabetes": dict(max_depth=6, eta=0.01, gamma=1.5, subsample=0.6, colsample_bytree=0.6, min_child_weight=20, reg_lambda=0.5, reg_alpha=0.02)}
def fstd(X, j):
    X = (X.astype(np.float64) - np.asarray(j["mean"], np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(j["scale"], np.float64)).astype(np.float32)
b = lambda p, y: float(np.mean((p.astype(np.float64) - y) ** 2))
rows = []
for task, sites in SITES.items():
    prm = dict(P[task], objective="binary:logistic", tree_method="hist", nthread=2, seed=1111)
    pdir = f"{RUN_PARTITIONS}/{task}-FL"
    he = f"{OUTPUT_ROOT}/{task}/xgb_hist_agg_analysis/{HE[task]}/heldout_eval"
    parts = {}
    for k, s in enumerate(sites, start=1):
        run = [d for d in os.listdir(pdir) if d.startswith(f"site-3d57-0{k}_")][0]
        parts[s] = {sp: pd.read_csv(f"{pdir}/{run}/partitions/{sp}_partition_raw.csv").drop(columns="row_id") for sp in ("train", "test")}
    jp = json.load(open(f"{OUTPUT_ROOT}/{task}/central_selected_models/scaler_params_xgb.json"))
    tr = pd.concat([parts[s]["train"] for s in sites], ignore_index=True)
    saved = xgb.Booster(); saved.load_model(glob.glob(f"{OUTPUT_ROOT}/{task}/central_selected_models/*_xgb_central_*.json")[0])
    m = saved.num_boosted_rounds() - 1
    craw = xgb.train(prm, xgb.DMatrix(tr.iloc[:, 1:].to_numpy(np.float32), label=tr.iloc[:, 0].to_numpy()), m)
    for s in sites:
        X = parts[s]["train"].iloc[:, 1:].to_numpy(np.float32); y = parts[s]["train"].iloc[:, 0].to_numpy()
        Xt = parts[s]["test"].iloc[:, 1:].to_numpy(np.float32); yt = parts[s]["test"].iloc[:, 0].to_numpy()
        j = json.load(open(f"{OUTPUT_ROOT}/{task}/site_scalers/site_{s}_scaler_xgb.json"))
        r = int(re.search(r"round_(\d+)_pred", glob.glob(f"{he}/site_{s}_local_primary_heldout_round_*_predictions.csv")[0]).group(1))
        n = r + 1
        lstd = xgb.train(prm, xgb.DMatrix(fstd(X, j), label=y), n); lraw = xgb.train(prm, xgb.DMatrix(X, label=y), n)
        pl_s, pl_r = lstd.predict(xgb.DMatrix(fstd(Xt, j))), lraw.predict(xgb.DMatrix(Xt))
        pc_s = saved.predict(xgb.DMatrix(fstd(Xt, jp)), iteration_range=(0, m)); pc_r = craw.predict(xgb.DMatrix(Xt))
        rows.append({"task": task, "site": f"Site {s}", "local_trees": n, "central_trees": m,
                     "local_brier_diff": b(pl_r, yt) - b(pl_s, yt), "local_median_abs": float(np.median(np.abs(pl_r - pl_s))),
                     "local_max_abs": float(np.abs(pl_r - pl_s).max()),
                     "central_brier_diff": b(pc_r, yt) - b(pc_s, yt), "central_median_abs": float(np.median(np.abs(pc_r - pc_s))),
                     "central_max_abs": float(np.abs(pc_r - pc_s).max())})
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/panel_c_selected_round.csv", index=False)
pd.set_option("display.width", 250); print(df.to_string(float_format=lambda v: "%.2e" % v))
