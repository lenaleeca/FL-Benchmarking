"""
FL-TreeShare (FL XGBoost, tree sharing): round selection, held-out performance and local model fidelity
(FL-TreeShare rows of Supplementary Tables 4, 5, 9, 10, 11 and 12; Supplementary Table 26).

  python run_xgb_tree_boosting_heldout_eval.py TASK   (Sepsis, AMI or Diabetes)

Reads the FedEMR.ai FL-TreeShare run of the task (site metrics, partitions and the global model of round 498 at
each site) from FL_TREESHARE_RUNS_DIR/<Task>-FL/site-*/.
Checks (each written to the checks file):
  * the global model of round 498 is identical at every site, has K(r+1) distinct trees and base_score 0.5;
  * each site's training, validation and held-out partitions equal those of the FL-HistAgg run (records and order),
    and the held-out partition equals heldout_seed1111;
  * held-out Brier score and AUC recomputed from the global model equal those logged by the sites.
Rounds: the common round (highest mean validation AUC across sites, rounds 0 to 498) and the round selected
separately at each site; the global model at round r is the first K(r+1) trees.
Held-out evaluation: each site's held-out partition standardised with the site's training mean and SD, AUC, AUPRC
and Brier score with 95% CIs (as functions/common/metrics.py), and the Brier-score difference from the local
XGBoost model with paired 95% CIs from the same 1,000 stratified bootstrap replicates as Supplementary Tables 2, 19
and 24 (numpy default_rng(1111) per site), classified against the +/-0.01 margin.

Inputs: FL_TREESHARE_RUNS_DIR (the FL-TreeShare runs), FL_PROJECT_ROOT (<Task>/federated_learning_result/xgb_hist_agg,
for the partition check) and FL_OUTPUT_ROOT (<Task>/heldout_seed1111, <Task>/site_scalers and
compact_predictions/<task>_compact_predictions.csv from combined_analysis/build_compact_predictions_combined.py).
Outputs in <FL_OUTPUT_ROOT>/xgb_tree_boosting/: <task>_treeshare_metrics.csv and <task>_treeshare_checks.csv
(aggregate) and heldout_predictions/<task>_treeshare_heldout_predictions.csv (patient-level: outcome and
predicted risk only; keep with the data). Point FL_TREESHARE_DIR of
combined_analysis/plot_risk_calibration_by_site_combined.py to that folder to add an FL-TreeShare column.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

TASK = sys.argv[1]
REPO = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("FL_OUTPUT_ROOT", REPO.parent))   # folder with Sepsis, AMI, Diabetes
PROJECT_ROOT = Path(os.environ.get("FL_PROJECT_ROOT", REPO.parent))
RUN = Path(os.environ.get("FL_TREESHARE_RUNS_DIR", OUTPUT_ROOT / "treeshare_runs")) / f"{TASK}-FL"
OUT = OUTPUT_ROOT / "xgb_tree_boosting"
OUT.mkdir(parents=True, exist_ok=True)
CFG = {"Sepsis": (["1", "2", "3", "4"], "sepsis"),
       "AMI": (["1", "2", "3", "4", "5", "6"], "ami"),
       "Diabetes": (["A", "B", "C"], "diabetes")}
labels, prefix = CFG[TASK]
K = len(labels)
sites = sorted(glob.glob(str(RUN / "site-*")))
assert len(sites) == K, sites
checks = []

def chk(name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name, detail)

# ---- global model
G = []
for d in sites:
    b = xgb.Booster(); b.load_model(glob.glob(f"{d}/*LOCAL_round_498.json")[0]); G.append(b)
dumps = [g.get_dump(dump_format="json") for g in G]
chk("global model of round 498 identical at all sites", all(x == dumps[0] for x in dumps))
chk("trees in round-498 model = K x 499, all distinct", len(dumps[0]) == K * 499 and len(set(dumps[0])) == K * 499, f"{len(dumps[0])} trees, {len(set(dumps[0]))} distinct")
bs = json.loads(G[0].save_config())["learner"]["learner_model_param"]["base_score"]
chk("base_score 0.5", abs(float(bs) - 0.5) < 1e-9, bs)
g498 = G[0]

# ---- partitions
hist = sorted(glob.glob(str(PROJECT_ROOT / TASK / "federated_learning_result" / "xgb_hist_agg" / "site-aa68-0*")))
for d, lab, h in zip(sites, labels, hist):
    ok = True
    for p in ("train", "val", "test"):
        a = pd.read_csv(f"{d}/partitions/{p}_partition_raw.csv"); b = pd.read_csv(f"{h}/partitions/{p}_partition_raw.csv")
        ok &= a.shape == b.shape and np.array_equal(a.row_id, b.row_id) and np.allclose(a.drop(columns="row_id").to_numpy(float), b.drop(columns="row_id").to_numpy(float), equal_nan=True)
    te = pd.read_csv(f"{d}/partitions/test_partition_raw.csv").drop(columns="row_id")
    ho = pd.read_csv(OUTPUT_ROOT / TASK / "heldout_seed1111" / f"site_{lab}_heldout.csv")
    ok2 = te.shape == ho.shape and np.allclose(te[ho.columns].to_numpy(float), ho.to_numpy(float), equal_nan=True)
    chk(f"Site {lab}: train/val/held-out identical to FL-HistAgg partitions (records and order); held-out = heldout_seed1111", ok and ok2, f"n test {len(te)}")

# ---- rounds and logged metrics
V, T = {}, {}
for d, lab in zip(sites, labels):
    m = pd.read_csv(glob.glob(f"{d}/*_metrics.csv")[0]); m = m[m["round"].astype(str).str.fullmatch(r"\d+")].copy(); m["round"] = m["round"].astype(int)
    V[lab] = m[(m.dataset == "val") & (m.metric == "auc")].set_index("round").value.sort_index()
    T[lab] = m[m.dataset == "test"].pivot_table(index="round", columns="metric", values="value")
V = pd.DataFrame(V); common = int(V.mean(1).idxmax()); site_round = {lab: int(V[lab].idxmax()) for lab in labels}

# ---- held-out metrics from the global model, in record order
def standardise(X, mean, scale):
    X = (X.astype(np.float64) - np.asarray(mean, dtype=np.float64)).astype(np.float32)
    return (X.astype(np.float64) / np.asarray(scale, dtype=np.float64)).astype(np.float32)
cp = pd.read_csv(OUTPUT_ROOT / "compact_predictions" / f"{prefix}_compact_predictions.csv", dtype={"site": str})
rows, preds = [], []
for d, lab in zip(sites, labels):
    raw = pd.read_csv(OUTPUT_ROOT / TASK / "heldout_seed1111" / f"site_{lab}_heldout.csv")
    j = json.loads((OUTPUT_ROOT / TASK / "site_scalers" / f"site_{lab}_scaler_xgb.json").read_text())
    X = xgb.DMatrix(standardise(raw[j["feature_names"]].to_numpy(np.float32), j["mean"], j["scale"]))
    y = raw[raw.columns[0]].to_numpy(int)
    c = cp[cp.site == f"Site {lab}"]; assert np.array_equal(c.outcome.to_numpy(int), y)
    pc = g498.predict(X, iteration_range=(0, K * (common + 1))).astype(float)
    ps = g498.predict(X, iteration_range=(0, K * (site_round[lab] + 1))).astype(float)
    rng = np.random.default_rng(1111); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    idx = np.stack([np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)]) for _ in range(1000)])
    out = {"site": f"Site {lab}", "n": len(y), "common_round": common, "site_round": site_round[lab]}
    for key, p in (("", pc), ("site_round_", ps)):
        out[key + "auc"] = roc_auc_score(y, p); out[key + "auprc"] = average_precision_score(y, p); out[key + "brier"] = float(np.mean((p - y) ** 2))
        A = [roc_auc_score(y[i], p[i]) for i in idx]; AP = [average_precision_score(y[i], p[i]) for i in idx]; Bb = ((p[idx] - y[idx]) ** 2).mean(1)
        out.update({key + "auc_lo": np.percentile(A, 2.5), key + "auc_hi": np.percentile(A, 97.5), key + "auprc_lo": np.percentile(AP, 2.5),
                    key + "auprc_hi": np.percentile(AP, 97.5), key + "brier_lo": np.percentile(Bb, 2.5), key + "brier_hi": np.percentile(Bb, 97.5)})
        loc = c.p_local.to_numpy(); db = Bb - ((loc[idx] - y[idx]) ** 2).mean(1); lo, hi = np.percentile(db, [2.5, 97.5])
        out[key + "minus_local"] = out[key + "brier"] - float(np.mean((loc - y) ** 2)); out[key + "minus_local_lo"] = lo; out[key + "minus_local_hi"] = hi
        out[key + "class"] = "worse than local" if lo > 0.01 else "better than local" if hi < -0.01 else "within margin" if (lo >= -0.01 and hi <= 0.01) else "inconclusive"
    lg = T[lab].loc[common]
    out["logged_minus_recomputed_brier"] = float(lg["brier"] - out["brier"]); out["logged_minus_recomputed_auc"] = float(lg["auc"] - out["auc"])
    out["min_p"], out["max_p"] = float(pc.min()), float(pc.max())
    rows.append(out)
    preds.append(pd.DataFrame({"record_id": c.record_id.to_numpy(), "site": f"Site {lab}", "outcome": y,
                               "prob_xgb_fl_treeshare": pc, "prob_xgb_fl_treeshare_site_round": ps}))
R = pd.DataFrame(rows)
HP_DIR = OUT / "heldout_predictions"
HP_DIR.mkdir(exist_ok=True)
pd.concat(preds, ignore_index=True).to_csv(HP_DIR / f"{prefix}_treeshare_heldout_predictions.csv", index=False, float_format="%.8f")
chk("held-out Brier and AUC recomputed on heldout_seed1111 equal those logged by the sites", R.logged_minus_recomputed_brier.abs().max() < 1e-6 and R.logged_minus_recomputed_auc.abs().max() < 1e-9)
R.to_csv(OUT / f"{prefix}_treeshare_metrics.csv", index=False)
pd.DataFrame(checks).to_csv(OUT / f"{prefix}_treeshare_checks.csv", index=False)

pd.set_option("display.width", 250)
print(f"\ncommon round {common}")
print(R[["site", "site_round", "brier", "auc", "minus_local", "minus_local_lo", "minus_local_hi", "class"]].round(4).to_string())
print(f"Outputs in {OUT}")
