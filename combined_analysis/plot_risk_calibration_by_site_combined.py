"""Predicted risk and calibration on each site's held-out evaluation partition, by learning strategy (Supplementary
Figures 3 to 5).

Columns (every model received the site's held-out partition standardised with that site's training mean and SD,
i.e. site standardisation, except the last column):
    Local XGBoost           the site's own model, selected on the site's validation data
    FL XGBoost HistAgg      global model at the common selected round
    FL MLP FedAvg           global model at the common selected round
    FL LR FedAvg            global model at the common selected round
    Centralised XGBoost     single model selected on the pooled validation data
    Centralised XGBoost     the same model with pooled standardisation
An optional column for FL-TreeShare is added when FL_TREESHARE_DIR holds <cohort>_treeshare_heldout_predictions.csv
(columns record_id, site, outcome, prob_xgb_fl_treeshare).
Rows: sites.

Each panel: calibration plot (observed proportion against mean predicted risk in about ten groups of equal size by
predicted risk, tied predictions kept together, with Wilson 95% CIs) above a histogram of predicted risk (bins of
0.02; outcome present above the axis, absent below; percentage of the site's held-out records on a square-root
scale). Shared settings and functions: functions/common/risk_calibration_plotting.py.

Inputs (made by export_xgb_heldout_predictions.py and export_fedavg_heldout_predictions.py)
    <FL_OUTPUT_ROOT>/<Cohort>/patient_predictions/<cohort>_xgb_heldout_predictions.csv
    <FL_OUTPUT_ROOT>/<Cohort>/patient_predictions/<cohort>_fedavg_heldout_predictions.csv
Checks: same records and outcomes in both files; held-out n equals Table 1.

Outputs (aggregate only) in <FL_OUTPUT_ROOT>/risk_calibration_figures/
    risk_calibration_<cohort>.png / .pdf
    risk_calibration_panel_summary.csv   n, outcomes, Brier score, AUC, predicted-risk range per panel
    risk_calibration_bins.csv            points of the calibration plots
    risk_histogram_bins.csv              bars of the histograms (counts; check small cells before sharing)

Settings (environment variables)
    FL_OUTPUT_ROOT, FL_COHORTS  as in condition_specific_analysis/run_xgb_hist_agg_all_cohorts.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functions.common import risk_calibration_plotting as P  # noqa: E402
import os  # noqa: E402
TREESHARE_DIR = os.environ.get("FL_TREESHARE_DIR", "").strip()

TASK_TITLES = {"sepsis": "Sepsis identification", "ami": "AMI prediction", "diabetes": "Diabetes detection"}
STRATEGIES = [
    ("prob_xgb_local", "Local XGBoost", "xgb"),
    ("prob_xgb_fl_histagg", "FL XGBoost HistAgg", "xgb"),
    ("prob_mlp_fl_fedavg", "FL MLP FedAvg", "fedavg"),
    ("prob_lr_fl_fedavg", "FL LR FedAvg", "fedavg"),
    ("prob_xgb_centralised_site_standardisation", "Centralised XGBoost,\nsite standardisation", "xgb"),
    ("prob_c_pool", "Centralised XGBoost,\npooled standardisation", "central"),
]
if TREESHARE_DIR:
    STRATEGIES.insert(2, ("prob_xgb_fl_treeshare", "FL XGBoost TreeShare", "treeshare"))


def fmt_risk(v):
    """Predicted-risk range label: extreme values shown as bounds, not in scientific notation."""
    if v == 0.0 or v == 1.0:
        return f"{v:.0f}"
    if v < 0.0001:
        return "<0.0001"
    if v < 0.01:
        return f"{v:.4f}"
    if v <= 0.99:
        return f"{v:.2f}"
    if v < 0.999:
        return f"{v:.3f}"
    return ">0.999"


def load_cohort(cohort):
    folder = P.OUTPUT_ROOT / P.COHORTS[cohort]["folder"] / "patient_predictions"
    xgb = pd.read_csv(folder / f"{cohort}_xgb_heldout_predictions.csv", dtype={"site": str})
    fed = pd.read_csv(folder / f"{cohort}_fedavg_heldout_predictions.csv", dtype={"site": str})
    if not (np.array_equal(xgb["record_id"].to_numpy(), fed["record_id"].to_numpy())
            and np.array_equal(xgb["site"].to_numpy(), fed["site"].to_numpy())
            and np.array_equal(xgb["outcome"].to_numpy(), fed["outcome"].to_numpy())):
        raise ValueError(f"{cohort}: the XGBoost and FedAvg files do not hold the same records and outcomes.")
    both = pd.concat([xgb, fed[["prob_mlp_fl_fedavg", "prob_lr_fl_fedavg"]]], axis=1)
    cen = pd.read_csv(folder / f"{cohort}_centralised_xgboost_heldout_predictions.csv", dtype={"site": str})
    if not (np.array_equal(xgb["record_id"].to_numpy(), cen["record_id"].to_numpy())
            and np.array_equal(xgb["outcome"].to_numpy(), cen["outcome"].to_numpy())
            and np.allclose(xgb["prob_xgb_centralised_site_standardisation"], cen["predicted_probability_site_standardised"], atol=2e-7)):
        raise ValueError(f"{cohort}: the centralised prediction file does not match the XGBoost file.")
    both["prob_c_pool"] = cen["predicted_probability_pooled_standardised"].to_numpy()
    if TREESHARE_DIR:
        ts = pd.read_csv(Path(TREESHARE_DIR) / f"{cohort}_treeshare_heldout_predictions.csv", dtype={"site": str})
        if not (np.array_equal(xgb["record_id"].to_numpy(), ts["record_id"].to_numpy())
                and np.array_equal(xgb["outcome"].to_numpy(), ts["outcome"].to_numpy())):
            raise ValueError(f"{cohort}: the TreeShare file does not hold the same records and outcomes.")
        both["prob_xgb_fl_treeshare"] = ts["prob_xgb_fl_treeshare"].to_numpy()
    data = {}
    for s in P.COHORTS[cohort]["sites"]:
        d = both[both["site"] == f"Site {s}"]
        n = P.COHORTS[cohort]["heldout_n"][s]
        if len(d) != n:
            raise ValueError(f"{cohort} site {s}: n={len(d)}, Table 1 says {n}.")
        y = d["outcome"].to_numpy(int)
        data[s] = {col: (y, d[col].to_numpy(float)) for col, _, _ in STRATEGIES}
    return data


def plot_cohort(cohort, data):
    sites = list(P.COHORTS[cohort]["sites"])
    nrow, ncol = len(sites), len(STRATEGIES)
    fig = plt.figure(figsize=(2.55 * ncol + 0.9, 2.55 * nrow + 1.6))
    outer = GridSpec(nrow, ncol, figure=fig, left=0.12, right=0.99, top=1 - 1.2 / fig.get_figheight(),
                     bottom=0.62 / fig.get_figheight(), wspace=0.28, hspace=0.32)
    summary, cal_all, hist_all = [], [], []
    for i, s in enumerate(sites):
        for j, (key, label, _) in enumerate(STRATEGIES):
            y, p = data[s][key]
            inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i, j], height_ratios=[2.6, 1], hspace=0.08)
            ax = fig.add_subplot(inner[0])
            axh = fig.add_subplot(inner[1], sharex=ax)
            cal = P.calibration_bins(y, p)
            hist = P.histogram_bins(y, p)
            b = P.brier(y, p)
            auc = float(roc_auc_score(y, p))
            # calibration
            ax.plot([0, 1], [0, 1], color=P.C_GRID, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.vlines(cal.mean_predicted, cal.ci_lower, cal.ci_upper, color=P.C_INK_2, lw=0.7, zorder=2)
            ax.plot(cal.mean_predicted, cal.observed, color=P.C_INK, lw=1.1, marker="o", ms=3.2,
                    mfc=P.C_INK, mec="white", mew=0.5, zorder=3)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelbottom=False)
            ax.grid(color=P.C_GRID, lw=0.4, alpha=0.6)
            P.style_axis(ax)
            rng = (f"All risks {fmt_risk(p.min())}" if p.min() == p.max()
                   else f"Risk {fmt_risk(p.min())} to {fmt_risk(p.max())}")
            # statistics in the lower-right corner, or upper-left if the calibration curve runs there
            lower_right = int(((cal.mean_predicted > 0.5) & (cal.ci_lower < 0.38)).sum())
            upper_left = int(((cal.mean_predicted < 0.5) & (cal.ci_upper > 0.62)).sum())
            pos = (0.02, 0.97, "left", "top") if lower_right > upper_left else (0.98, 0.03, "right", "bottom")
            ax.text(pos[0], pos[1], f"Brier {b:.3f}\nAUC {auc:.3f}\n{rng}",
                    transform=ax.transAxes, ha=pos[2], va=pos[3], fontsize=6.3, color=P.C_INK_2,
                    linespacing=1.25)
            if j == 0:
                ax.set_ylabel("Observed proportion", fontsize=7, color=P.C_INK_2, labelpad=2)
            if i == 0:
                ax.set_title(label, fontsize=8.5, color=P.C_INK, pad=6, linespacing=1.15)
            # histogram (percentage of the site's records)
            pct = 100.0 / len(y)
            x = hist.bin_lower.to_numpy() + P.HIST_BIN / 2
            axh.bar(x, hist.n_outcome_present * pct, width=P.HIST_BIN * 0.92, color=P.C_PRESENT, lw=0)
            axh.bar(x, -hist.n_outcome_absent * pct, width=P.HIST_BIN * 0.92, color=P.C_ABSENT, lw=0)
            top = max(1.0, float((hist.n_outcome_present * pct).max()), float((hist.n_outcome_absent * pct).max()))
            axh.set_yscale("function", functions=(lambda v: np.sign(v) * np.sqrt(np.abs(v)),
                                                  lambda v: np.sign(v) * v ** 2))
            axh.set_ylim(-top * 1.1, top * 1.1)
            axh.axhline(0, color=P.C_INK_2, lw=0.5)
            t = int(round(top))
            axh.set_yticks([-t, t])
            axh.set_yticklabels([f"{t}%", f"{t}%"])
            P.style_axis(axh)
            if i == nrow - 1:
                axh.set_xlabel("Predicted risk", fontsize=7, color=P.C_INK_2, labelpad=2)
            else:
                axh.tick_params(labelbottom=False)
            if j == 0:
                fig.text(0.012, ax.get_position().y0 + 0.01,
                         f"Site {s}\nn = {len(y):,}\n{int(y.sum())} outcomes",
                         ha="left", va="bottom", fontsize=7.5, color=P.C_INK, linespacing=1.3)
            summary.append({"cohort": cohort, "site": s, "strategy": label.replace("\n", " "), "n": len(y), "outcomes": int(y.sum()),
                            "brier": b, "auc": auc, "min_predicted": float(p.min()),
                            "max_predicted": float(p.max()), "n_distinct_predictions": int(len(np.unique(p))),
                            "share_predicted_below_0.02": float(np.mean(p < 0.02))})
            cal_all.append(cal.assign(cohort=cohort, site=s, strategy=label.replace("\n", " ")))
            hist_all.append(hist.assign(cohort=cohort, site=s, strategy=label.replace("\n", " ")))
    handles = [Line2D([0], [0], color=P.C_INK, lw=1.1, marker="o", ms=3.2, mfc=P.C_INK, mec="white",
                      label="Observed proportion by group of predicted risk (95% CI)"),
               Line2D([0], [0], color=P.C_GRID, lw=1.0, ls=(0, (4, 3)), label="Perfect calibration"),
               Patch(color=P.C_PRESENT, label="Outcome present (above axis)"),
               Patch(color=P.C_ABSENT, label="Outcome absent (below axis); histogram: % of the site's held-out "
                                             "records, square-root scale")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.555, 0.0), handlelength=2.2, columnspacing=1.6, labelcolor=P.C_INK_2)
    h = fig.get_figheight()
    fig.text(0.12, 1 - 0.22 / h, f"{TASK_TITLES[cohort]}: predicted risk and calibration on each site's "
             "held-out evaluation partition", ha="left", va="top", fontsize=10, color=P.C_INK)
    fig.text(0.12, 1 - 0.52 / h, "Each site's held-out partition was standardised with that site's training mean "
             "and SD (site standardisation),\nexcept in the last column, where the centralised model received the pooled "
             "training mean and SD (pooled standardisation). FL models: global model at the common selected "
             "communication round.", ha="left", va="top", fontsize=7.5, color=P.C_INK_2)
    return fig, summary, cal_all, hist_all


def main():
    P.OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, cal_all, hist_all = [], [], []
    for cohort in P.COHORTS_TO_RUN:
        data = load_cohort(cohort)
        fig, s, c, h = plot_cohort(cohort, data)
        for ext in ("png", "pdf"):
            fig.savefig(P.OUT_DIR / f"risk_calibration_{cohort}.{ext}", dpi=220)
        plt.close(fig)
        print(f"{cohort}: risk_calibration_{cohort}.png/.pdf")
        summary += s
        cal_all += c
        hist_all += h
    pd.DataFrame(summary).to_csv(P.OUT_DIR / "risk_calibration_panel_summary.csv", index=False)
    pd.concat(cal_all).to_csv(P.OUT_DIR / "risk_calibration_bins.csv", index=False)
    pd.concat(hist_all).to_csv(P.OUT_DIR / "risk_histogram_bins.csv", index=False)
    print(f"Figures and tables in {P.OUT_DIR}")


if __name__ == "__main__":
    main()
