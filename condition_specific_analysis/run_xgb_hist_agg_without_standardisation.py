"""FL-HistAgg without standardisation (site-contributing setting): round selection, held-out predictions, local model
fidelity with paired bootstrap CIs, and checks with local and centralised XGBoost refitted without standardisation
(Supplementary Table 27, Panels A and B).

  python run_xgb_hist_agg_without_standardisation.py TASK     (Sepsis, AMI or Diabetes)

Round selection: as in the primary analysis, the single common round with the highest mean validation AUC across
sites; the global model at round r is the first r+1 trees of the final global model.
Paired bootstrap: as in combined_analysis/paired_contrasts_calibration_combined.py (Supplementary Tables 2, 13 and
19): within each site, 1,000 replicates stratified by outcome, numpy default_rng(1111) per site, 2.5th and 97.5th
percentiles.
Refits: local and centralised XGBoost refitted with xgboost.train (2.0.3) on raw (unstandardised) predictors, same
partitions, hyperparameters (Supplementary Table 29), seed and 500 rounds; held-out predictions compared with the
saved local predictions and with the saved centralised model scored with pooled standardisation.

Inputs: FL_NOSTD_RUNS_DIR (the FL-HistAgg runs without standardisation and their controls), FL_RUN_PARTITIONS_DIR
(raw site partitions, <Task>-FL/site-*/partitions/) and <FL_OUTPUT_ROOT>/<Cohort>/... (saved models and scalers).
Outputs in <FL_OUTPUT_ROOT>/xgb_without_standardisation/: aggregates, except
<task>_histagg_nostd_heldout_predictions.csv (outcome and predicted risk only; keep with the data).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

TASK = sys.argv[1]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.environ.get("FL_OUTPUT_ROOT", os.path.dirname(REPO))
OUT = f"{OUTPUT_ROOT}/xgb_without_standardisation"; os.makedirs(OUT, exist_ok=True)
RUNS = os.environ.get("FL_NOSTD_RUNS_DIR", f"{OUT}/runs")
RUN_PARTITIONS = os.environ.get("FL_RUN_PARTITIONS_DIR", os.path.join(OUTPUT_ROOT, "run_partitions"))
SITES = {"Sepsis": ["1", "2", "3", "4"], "AMI": ["1", "2", "3", "4", "5", "6"], "Diabetes": ["A", "B", "C"]}[TASK]
PREFIX = {"Sepsis": "sepsis", "AMI": "ami", "Diabetes": "diabetes"}[TASK]
HE_RUN = {"Sepsis": "xgb_hist_agg_analysis_20261122_113654", "AMI": "xgb_hist_agg_analysis_20261122_114017",
          "Diabetes": "xgb_hist_agg_analysis_20261122_114510"}[TASK]
PAR = {"Sepsis": dict(max_depth=4, eta=0.05, gamma=1, subsample=0.7, colsample_bytree=0.7, min_child_weight=3, reg_lambda=3, reg_alpha=2),
       "AMI": dict(max_depth=4, eta=0.1, gamma=0.4, subsample=0.8, colsample_bytree=0.8, min_child_weight=1.6, reg_lambda=1, reg_alpha=2),
       "Diabetes": dict(max_depth=6, eta=0.01, gamma=1.5, subsample=0.6, colsample_bytree=0.6, min_child_weight=20, reg_lambda=0.5, reg_alpha=0.02)}[TASK]
PARAMS = dict(PAR, objective="binary:logistic", eval_metric="auc", tree_method="hist", nthread=2, seed=1111)
B, SEED, M = 1000, 1111, 0.01

# ---------------------------------------------------------------- data (raw partitions, as fed to every strategy)
pdir = f"{RUN_PARTITIONS}/{TASK}-FL"
raw = {}
for k, s in enumerate(SITES, start=1):
    run = [d for d in os.listdir(pdir) if d.startswith(f"site-3d57-0{k}_")][0]
    raw[s] = {sp: pd.read_csv(f"{pdir}/{run}/partitions/{sp}_partition_raw.csv").drop(columns="row_id")
              for sp in ("train", "val", "test")}

def xy(df):
    return df.iloc[:, 1:].to_numpy(np.float32), df.iloc[:, 0].to_numpy(int)

def site_std(s):
    """The job's in-code standardisation (components/data.py): StandardScaler fitted on the site's float32 training rows."""
    X = {sp: xy(raw[s][sp])[0] for sp in ("train", "val", "test")}
    sc = StandardScaler(); out = {"train": sc.fit_transform(X["train"])}
    for sp in ("val", "test"):
        out[sp] = sc.transform(X[sp])
    return out

def fedemr_std(X, j):
    """(X - mean) / scale as the platform does it (each step in float64, rounded to float32); j = scaler json."""
    X = (X.astype(np.float64) - np.asarray(j["mean"], np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(j["scale"], np.float64)).astype(np.float32)

def merged(X, Z):
    """Predictors in which float32 standardisation mapped distinct raw training values to the same value."""
    out = 0
    for k in range(X.shape[1]):
        a, b = X[:, k], Z[:, k]; ok = ~np.isnan(a)
        out += int(len(np.unique(a[ok])) > len(np.unique(b[ok])))
    return out

def load(path):
    b = xgb.Booster(); b.load_model(path); return b

def pred(b, X, r):
    return b.predict(xgb.DMatrix(X), iteration_range=(0, r + 1)).astype(np.float64)

def auc_curve(b, X, y, n):
    d = xgb.DMatrix(X)
    return np.array([roc_auc_score(y, b.predict(d, iteration_range=(0, r + 1))) for r in range(n)])

def common_round(curves):
    mean = np.mean(np.vstack(curves), axis=0)
    r = int(np.argmax(mean))  # first round with the highest mean (pandas idxmax in get_common_best_round.py)
    return r, float(mean[r])

def gmodel(tag):
    return load(glob.glob(f"{RUNS}/{tag}/server_results/*/server_xgb_hist_agg_GLOBAL.json")[0])

# ---------------------------------------------------------------- FL-HistAgg without standardisation
fl = gmodel(TASK)
assert fl.num_boosted_rounds() == 500
curves = [auc_curve(fl, xy(raw[s]["val"])[0], xy(raw[s]["val"])[1], 500) for s in SITES]
r_fl, mean_auc = common_round(curves)
sel = {"task": TASK, "fl_nostd_round": r_fl, "fl_nostd_mean_val_auc": mean_auc,
       **{f"fl_nostd_val_auc_site_{s}": float(c[r_fl]) for s, c in zip(SITES, curves)}}

# ---------------------------------------------------------------- control: same job with its site standardisation on
ctl = gmodel(f"{TASK}_std_control")
std = {s: site_std(s) for s in SITES}
ccurves = [auc_curve(ctl, std[s]["val"], xy(raw[s]["val"])[1], 500) for s in SITES]
r_ctl, ctl_auc = common_round(ccurves)
fsel = json.load(open(f"{OUTPUT_ROOT}/{TASK}/fl_histagg_selected_model/selection.json"))
fed = load(f"{OUTPUT_ROOT}/{TASK}/fl_histagg_selected_model/{fsel['model_file']}")
r_fed = fsel["best_round"]
sel.update(control_round=r_ctl, fedemr_round=r_fed, control_mean_val_auc=ctl_auc)

# ---------------------------------------------------------------- saved predictions (compact file, same record order)
cp = pd.read_csv(f"{OUTPUT_ROOT}/compact_predictions/{PREFIX}_compact_predictions.csv")
central = load(glob.glob(f"{OUTPUT_ROOT}/{TASK}/central_selected_models/*_xgb_central_*.json")[0])
he = f"{OUTPUT_ROOT}/{TASK}/xgb_hist_agg_analysis/{HE_RUN}/heldout_eval"

def strat_indices(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty((B, len(y)), dtype=np.int64)
    for r in range(B):
        out[r] = np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])
    return out

def pct(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

def classify(lo, hi, m=M):
    if lo > m: return "favours FL"
    if hi < -m: return "favours centralised"
    if lo >= -m and hi <= m: return "negligible"
    return "inconclusive"

# ---------------------------------------------------------------- centralised refit on raw pooled records
Xtr = np.vstack([xy(raw[s]["train"])[0] for s in SITES]); ytr = np.concatenate([xy(raw[s]["train"])[1] for s in SITES])
Xva = np.vstack([xy(raw[s]["val"])[0] for s in SITES]); yva = np.concatenate([xy(raw[s]["val"])[1] for s in SITES])
c_raw = xgb.train(PARAMS, xgb.DMatrix(Xtr, label=ytr), 500)
c_curve = auc_curve(c_raw, Xva, yva, 500)
r_c = int(np.argmax(c_curve))
r_c_orig = central.num_boosted_rounds() - 1
sel.update(central_raw_round=r_c, central_original_round=r_c_orig)

rows, inv, ctlrows, preds = [], [], [], []
for s, cur in zip(SITES, curves):
    g = cp[cp["site"] == f"Site {s}"].reset_index(drop=True)
    Xte, yte = xy(raw[s]["test"])
    assert len(g) == len(yte) and (g["outcome"].to_numpy(int) == yte).all(), (TASK, s, "record order")
    p_nostd = pred(fl, Xte, r_fl)
    preds.append(pd.DataFrame({"site": f"Site {s}", "outcome": yte, "p_fl_histagg_nostd": p_nostd}))
    P = {"local": g["p_local"].to_numpy(float), "fl_std": g["p_fl_wn"].to_numpy(float),
         "c_pool": g["p_c_pool_wn"].to_numpy(float), "c_site": g["p_c_site_wn"].to_numpy(float), "fl_nostd": p_nostd}
    rng = np.random.default_rng(SEED); idx = strat_indices(yte, rng); yb = yte[idx].astype(float)
    br = {k: float(np.mean((v - yte) ** 2)) for k, v in P.items()}
    bb = {k: ((v[idx] - yb) ** 2).mean(1) for k, v in P.items()}
    d = {k: br[k] - br["local"] for k in P}; db = {k: bb[k] - bb["local"] for k in P}
    con, conb = abs(d["c_pool"]) - abs(d["fl_nostd"]), np.abs(db["c_pool"]) - np.abs(db["fl_nostd"])
    con_std, conb_std = abs(d["c_pool"]) - abs(d["fl_std"]), np.abs(db["c_pool"]) - np.abs(db["fl_std"])
    row = {"task": TASK, "site": f"Site {s}", "n": len(yte), "events": int(yte.sum()), "fl_nostd_round": r_fl,
           **{f"brier_{k}": v for k, v in br.items()},
           **{f"auc_{k}": float(roc_auc_score(yte, v)) for k, v in P.items()}}
    for k in ("fl_nostd", "fl_std", "c_pool", "c_site"):
        lo, hi = pct(db[k]); row.update({f"d_{k}": d[k], f"d_{k}_lo": lo, f"d_{k}_hi": hi})
    lo, hi = pct(conb); row.update(contrast_cpool_vs_fl_nostd=con, contrast_lo=lo, contrast_hi=hi, classification_ci=classify(lo, hi))
    lo, hi = pct(conb_std); row.update(contrast_cpool_vs_fl_std=con_std, contrast_std_lo=lo, contrast_std_hi=hi)
    nd = bb["fl_nostd"] - bb["fl_std"]; lo, hi = pct(nd)
    row.update(fl_nostd_minus_fl_std=br["fl_nostd"] - br["fl_std"], fl_nostd_minus_fl_std_lo=lo, fl_nostd_minus_fl_std_hi=hi)
    # agreement of FL-HistAgg and centralised XGBoost, both without standardisation, at the FL-HistAgg round
    pc_same = pred(c_raw, Xte, r_fl)
    row.update(agree_maxabs=float(np.abs(p_nostd - pc_same).max()), agree_meanabs=float(np.abs(p_nostd - pc_same).mean()),
               agree_brier_diff=float(np.mean((p_nostd - yte) ** 2) - np.mean((pc_same - yte) ** 2)))
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    cb = ((pc_same[idx] - yb) ** 2).mean(1) - bb["fl_nostd"]; lo, hi = pct(cb)
    row.update(agree_median_abs=float(np.median(np.abs(p_nostd - pc_same))), agree_logit_corr=float(np.corrcoef(lg(p_nostd), lg(pc_same))[0, 1]),
               brier_c_raw_same_round=float(np.mean((pc_same - yte) ** 2)), c_minus_fl_same_round=float(np.mean((pc_same - yte) ** 2) - br["fl_nostd"]),
               c_minus_fl_same_round_lo=lo, c_minus_fl_same_round_hi=hi)
    rows.append(row)

    # invariance: local refit on raw predictors vs saved local predictions
    Xtr_s, ytr_s = xy(raw[s]["train"]); Xva_s, yva_s = xy(raw[s]["val"])
    l_raw = xgb.train(PARAMS, xgb.DMatrix(Xtr_s, label=ytr_s), 500)
    r_l = int(np.argmax(auc_curve(l_raw, Xva_s, yva_s, 500)))
    f = glob.glob(f"{he}/site_{s}_local_primary_heldout_round_*_predictions.csv")[0]
    r_l_orig = int(re.search(r"round_(\d+)_predictions", f).group(1))
    p_l = pred(l_raw, Xte, r_l_orig)
    p_c = pred(c_raw, Xte, r_c_orig)
    js = json.load(open(f"{OUTPUT_ROOT}/{TASK}/site_scalers/site_{s}_scaler_xgb.json"))
    jp = json.load(open(f"{OUTPUT_ROOT}/{TASK}/central_selected_models/scaler_params_xgb.json"))
    inv.append({"task": TASK, "site": f"Site {s}", "n_predictors": Xtr_s.shape[1],
                "predictors_merged_site_std": merged(Xtr_s, fedemr_std(Xtr_s, js)),
                "predictors_merged_pooled_std": merged(Xtr, fedemr_std(Xtr, jp)),
                "local_median_abs_pred_diff": float(np.median(np.abs(p_l - P["local"]))),
                "central_median_abs_pred_diff": float(np.median(np.abs(p_c - P["c_pool"]))),
                "local_round_raw": r_l, "local_round_original": r_l_orig,
                "local_maxabs_pred_diff": float(np.abs(p_l - P["local"]).max()),
                "local_brier_diff": float(np.mean((p_l - yte) ** 2) - br["local"]),
                "central_round_raw": r_c, "central_round_original": r_c_orig,
                "central_maxabs_pred_diff_vs_pooled_std": float(np.abs(p_c - P["c_pool"]).max()),
                "central_brier_diff": float(np.mean((p_c - yte) ** 2) - br["c_pool"])})

    # control: re-run with site standardisation vs FedEMR FL-HistAgg (selected model), FedEMR round
    p_ctl = pred(ctl, std[s]["test"], r_fed)
    p_fed = pred(fed, std[s]["test"], r_fed)
    ctlrows.append({"task": TASK, "site": f"Site {s}", "control_round": r_ctl, "fedemr_round": r_fed,
                    "fedemr_model_vs_saved_pred_maxabs": float(np.abs(p_fed - P["fl_std"]).max()),
                    "control_vs_fedemr_pred_maxabs": float(np.abs(p_ctl - p_fed).max()),
                    "control_vs_fedemr_brier_diff": float(np.mean((p_ctl - yte) ** 2) - np.mean((p_fed - yte) ** 2)),
                    "control_at_control_round_brier_diff": float(np.mean((pred(ctl, std[s]["test"], r_ctl) - yte) ** 2) - np.mean((p_fed - yte) ** 2))})

pd.DataFrame(rows).to_csv(f"{OUT}/{PREFIX}_fidelity.csv", index=False)
pd.DataFrame(inv).to_csv(f"{OUT}/{PREFIX}_invariance_checks.csv", index=False)
pd.DataFrame(ctlrows).to_csv(f"{OUT}/{PREFIX}_control_checks.csv", index=False)
pd.DataFrame([sel]).to_csv(f"{OUT}/{PREFIX}_round_selection.csv", index=False)
pd.concat(preds).to_csv(f"{OUT}/{PREFIX}_histagg_nostd_heldout_predictions.csv", index=False, float_format="%.8f")
pd.set_option("display.width", 250)
print(pd.DataFrame([sel]).T.to_string())
print(pd.DataFrame(rows)[["site", "brier_local", "brier_fl_std", "brier_fl_nostd", "d_fl_nostd", "d_fl_nostd_lo", "d_fl_nostd_hi",
      "d_fl_std", "d_c_pool", "contrast_cpool_vs_fl_nostd", "contrast_lo", "contrast_hi", "classification_ci", "agree_maxabs", "agree_meanabs"]].round(4).to_string())
print(pd.DataFrame(inv).round(8).to_string())
print(pd.DataFrame(ctlrows).round(6).to_string())
