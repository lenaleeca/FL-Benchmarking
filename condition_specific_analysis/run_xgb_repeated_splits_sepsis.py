"""
Repeated-split sensitivity analysis, sepsis (ASE), XGBoost: Local vs Centralised vs FL-HistAgg.
Five analyses = split seeds 1111 (primary analysis), 1112, 1113, 1234, 9999 (Supplementary Tables 17 and 18).

Rules (as in the manuscript and Supplementary Tables 2 to 5 and 13 to 16):
  Local        site model at the round with the highest site validation AUC; held-out AUC/Brier from the run log.
  FL-HistAgg   one common round = highest mean validation AUC across the 4 sites; held-out AUC/Brier per site
               at that round from each site's run log.
  Centralised  model at the round with the highest pooled validation AUC (saved BEST_round model), scored on
               each site's held-out partition:
                 primary     standardised with that site's training mean/SD (site standardisation)
                 sensitivity standardised with the pooled training mean/SD (pooled standardisation)
               plus the pooled held-out result (pooled standardisation) from the run log.
Within-network fidelity = shared - local (Brier primary, AUC secondary).
Relative fidelity contrast = |centralised - local| - |FL - local| (Brier) ; > 0.01 favours FL,
  < -0.01 favours centralised, otherwise no meaningful difference. For AUC, |.| contrasts are computed the same way.
Across the five analyses: mean, min, max, and t-based 95% CI of the mean (df = 4).
"""
import glob, json, os, sys
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss

SEEDS = [1111, 1112, 1113, 1234, 9999]
SITES = ["Site1", "Site2", "Site3", "Site4"]
# Folder layout (pass the root folder as the first argument, or set FL_REPEATED_SPLITS_DIR):
#   <root>/Outputs/<SiteN>/Local/Random-<seed>/...        <root>/Outputs/<SiteN>/FL-HistAgg/Random-<seed>/...
#   <root>/Outputs/Centralised/Random-<seed>/...            <root>/Pooled/Random-<seed>/pooled_raw_rowmap.csv
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FL_REPEATED_SPLITS_DIR", os.getcwd())
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "Analysis")
os.makedirs(OUT, exist_ok=True)
MET = "*_xgb_hist_agg_metrics.csv"
EPS = 0.01


def log_table(path):
    df = pd.read_csv(path)
    df = df[df.dataset.isin(["train", "val", "test"])]
    return df.pivot_table(index="round", columns=["dataset", "metric"], values="value")


def central_dir(seed):
    return f"{ROOT}/Outputs/Centralised/Random-{seed}/"


def xy(path):
    P = pd.read_csv(path)
    return P.iloc[:, 1].to_numpy(), P.iloc[:, 2:].to_numpy(np.float32), P["row_id"].to_numpy()


rows = []          # long format: seed, site, strategy, metric, value
meta = []
for seed in SEEDS:
    # ---- Local
    for s in SITES:
        m = log_table(glob.glob(f"{ROOT}/Outputs/{s}/Local/Random-{seed}/{MET}")[0])
        r = int(m[("val", "auc")].idxmax())
        for met in ("auc", "brier"):
            rows.append((seed, s, "Local", met, float(m.loc[r, ("test", met)])))
        meta.append((seed, s, "Local", "selected_round", r))
        meta.append((seed, s, "Local", "n_test", int(m.loc[r, ("test", "n")])))
    # ---- FL-HistAgg (common round)
    fl = {s: log_table(glob.glob(f"{ROOT}/Outputs/{s}/FL-HistAgg/Random-{seed}/{MET}")[0]) for s in SITES}
    mean_val = sum(fl[s][("val", "auc")] for s in SITES) / len(SITES)
    rc = int(mean_val.idxmax())
    for s in SITES:
        for met in ("auc", "brier"):
            rows.append((seed, s, "FL-HistAgg", met, float(fl[s].loc[rc, ("test", met)])))
    meta.append((seed, "All", "FL-HistAgg", "selected_round", rc))
    # ---- Centralised
    d = central_dir(seed)
    mc = log_table(glob.glob(d + "site-3d57-00_xgb_hist_agg_metrics.csv")[0])
    rcen = int(mc[("val", "auc")].idxmax())
    meta.append((seed, "Pooled", "Centralised", "selected_round", rcen))
    for met in ("auc", "brier"):
        rows.append((seed, "Pooled", "Centralised (pooled held-out)", met, float(mc.loc[rcen, ("test", met)])))
    bst = xgb.Booster(); bst.load_model(d + "site-3d57-00_xgb_hist_agg_BEST_round.json")
    # check: saved model reproduces the logged pooled held-out metrics
    yP, XP, ridP = xy(d + "partitions/test_partition_scaled.csv")
    pP = bst.predict(xgb.DMatrix(XP))
    assert abs(roc_auc_score(yP, pP) - mc.loc[rcen, ("test", "auc")]) < 1e-9
    assert abs(brier_score_loss(yP, pP) - mc.loc[rcen, ("test", "brier")]) < 1e-9
    rowmap = pd.read_csv(f"{ROOT}/Pooled/Random-{seed}/pooled_raw_rowmap.csv").set_index("pooled_row")
    site_of = rowmap.loc[ridP, "site"].to_numpy()
    assert (rowmap.loc[ridP, "partition"] == "test").all()
    for s in SITES:
        # primary: site standardisation (site's held-out partition scaled with the site's training mean/SD)
        y, X, _ = xy(f"{ROOT}/Outputs/{s}/Local/Random-{seed}/partitions/test_partition_scaled.csv")
        p = bst.predict(xgb.DMatrix(X))
        rows.append((seed, s, "Centralised (site std)", "auc", float(roc_auc_score(y, p))))
        rows.append((seed, s, "Centralised (site std)", "brier", float(brier_score_loss(y, p))))
        # sensitivity: pooled standardisation (same patients, pooled training mean/SD)
        k = site_of == s
        assert k.sum() == len(y) and abs(yP[k].mean() - y.mean()) < 1e-12
        rows.append((seed, s, "Centralised (pooled std)", "auc", float(roc_auc_score(yP[k], pP[k]))))
        rows.append((seed, s, "Centralised (pooled std)", "brier", float(brier_score_loss(yP[k], pP[k]))))

long = pd.DataFrame(rows, columns=["seed", "site", "strategy", "metric", "value"])
meta = pd.DataFrame(meta, columns=["seed", "site", "strategy", "item", "value"])
long.to_csv(f"{OUT}/results_long.csv", index=False)
meta.to_csv(f"{OUT}/selected_rounds.csv", index=False)

# ---------- differences and contrasts per seed/site
wide = long[long.site.isin(SITES)].pivot_table(index=["seed", "site", "metric"], columns="strategy", values="value").reset_index()
diff_rows = []
for design, cen in (("Primary: site standardisation", "Centralised (site std)"),
                    ("Sensitivity: pooled standardisation", "Centralised (pooled std)")):
    for _, w in wide.iterrows():
        fl_d = w["FL-HistAgg"] - w["Local"]
        ce_d = w[cen] - w["Local"]
        contrast = abs(ce_d) - abs(fl_d)
        verdict = "Favours FL" if contrast > EPS else ("Favours centralised" if contrast < -EPS else "No meaningful difference")
        diff_rows.append((design, w["seed"], w["site"], w["metric"], fl_d, ce_d, w["FL-HistAgg"] - w[cen], contrast, verdict))
diffs = pd.DataFrame(diff_rows, columns=["design", "seed", "site", "metric", "FL_minus_local", "Cen_minus_local",
                                         "FL_minus_cen", "contrast", "verdict"])
diffs.to_csv(f"{OUT}/differences_by_seed.csv", index=False)


def summ(x):
    x = np.asarray(x, float); n = len(x); mu = x.mean(); sd = x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return pd.Series({"mean": mu, "sd": sd, "min": x.min(), "max": x.max(), "ci_low": mu - h, "ci_high": mu + h, "n": n})


perf_summary = long.groupby(["strategy", "site", "metric"]).value.apply(summ).unstack().reset_index()
perf_summary.to_csv(f"{OUT}/performance_summary.csv", index=False)
diff_summary = []
for (design, site, metric), g in diffs.groupby(["design", "site", "metric"]):
    for col in ("FL_minus_local", "Cen_minus_local", "FL_minus_cen", "contrast"):
        s = summ(g[col]); s["design"], s["site"], s["metric"], s["quantity"] = design, site, metric, col
        diff_summary.append(s)
    counts = g.verdict.value_counts()
    diff_summary.append(pd.Series({"design": design, "site": site, "metric": metric, "quantity": "verdict_counts",
                                   "favours_FL": int(counts.get("Favours FL", 0)),
                                   "no_difference": int(counts.get("No meaningful difference", 0)),
                                   "favours_centralised": int(counts.get("Favours centralised", 0)),
                                   "FL_within_0.01": int((g.FL_minus_local.abs() <= EPS).sum()),
                                   "Cen_within_0.01": int((g.Cen_minus_local.abs() <= EPS).sum())}))
diff_summary = pd.DataFrame(diff_summary)
diff_summary.to_csv(f"{OUT}/differences_summary.csv", index=False)
print("written to", OUT)
