"""
Patient-level held-out predictions of FL MLP FedAvg and FL LR FedAvg (primary FL analysis), one file
per clinical task, on the same records as <cohort>_xgb_heldout_predictions.csv.
It reads existing outputs and changes nothing else.

Model: the server GLOBAL model at the common communication round, selected as in the primary FL
analysis (highest mean validation AUC across participating development sites;
functions/common/get_common_best_round.py). Rounds (Supplementary Table 10):
    MLP FedAvg  sepsis 312, AMI 267, diabetes 132
    LR FedAvg   sepsis 448, AMI 29,  diabetes 187
Input at each site: partitions/test_partition_scaled.csv of the site's FL run (the site's
held-out partition, standardised with the site's training mean and SD), as in the analysis
(functions/mlp/prepare_input.py: row_id dropped, first column = outcome, rest = predictors).

The model files are read without PyTorch (numpy only), so the script also runs where torch is not
installed. The forward pass is the one in functions/mlp/load_models.py (Linear-ReLU-Linear-ReLU-Linear,
dropout off at inference) and functions/lr/load_models.py (Linear), followed by a sigmoid.

Checks: the round equals Supplementary Table 10; held-out n equals Table 1; row order and outcomes equal the
linkage key and the XGBoost prediction file; AUC and Brier score at each site equal Supplementary Tables 4 and 5
(to 3 decimals).

Output: <FL_OUTPUT_ROOT>/<Cohort>/patient_predictions/<cohort>_fedavg_heldout_predictions.csv
    cohort, site, record_id, outcome,
    prob_mlp_fl_fedavg   FL MLP FedAvg, global model at the common selected round
    prob_lr_fl_fedavg    FL LR FedAvg, global model at the common selected round
Patient-level data: keep on this computer.

Settings (environment variables, as in run_xgb_hist_agg_all_cohorts.py)
    FL_PROJECT_ROOT, FL_OUTPUT_ROOT, FL_COHORTS
"""

import collections
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_xgb_hist_agg_all_cohorts as D  # noqa: E402
from functions.common.get_common_best_round import get_common_best_round  # noqa: E402

LABELS = {"sepsis": "Sepsis", "ami": "AMI", "diabetes": "Diabetes"}
# folder, file tag, output column
FAMILIES = {"mlp": ("mlp_fedavg", "tabnn", "prob_mlp_fl_fedavg"),
            "lr": ("lr_fedavg", "glm", "prob_lr_fl_fedavg")}
ROUND_REPORTED = {"sepsis": {"mlp": 312, "lr": 448}, "ami": {"mlp": 267, "lr": 29},
                   "diabetes": {"mlp": 132, "lr": 187}}
# FL FedAvg rows of Supplementary Tables 4 (AUC) and 5 (Brier score).
REPORTED = {
    "sepsis": {"mlp": {"1": (0.964, 0.053), "2": (0.965, 0.061), "3": (0.963, 0.066), "4": (0.956, 0.099)},
               "lr": {"1": (0.969, 0.055), "2": (0.970, 0.057), "3": (0.970, 0.072), "4": (0.973, 0.145)}},
    "ami": {"mlp": {"1": (0.919, 0.113), "2": (0.828, 0.218), "3": (0.742, 0.367), "4": (0.856, 0.146),
                    "5": (0.813, 0.294), "6": (0.898, 0.175)},
            "lr": {"1": (0.868, 0.168), "2": (0.781, 0.198), "3": (0.761, 0.271), "4": (0.795, 0.184),
                   "5": (0.840, 0.208), "6": (0.843, 0.190)}},
    "diabetes": {"mlp": {"A": (0.920, 0.093), "B": (0.901, 0.092), "C": (0.905, 0.106)},
                 "lr": {"A": (0.896, 0.118), "B": (0.891, 0.096), "C": (0.887, 0.121)}},
}

# ---------------------------------------------------------------- PyTorch state dict without torch
_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


class _StorageType:
    def __init__(self, name):
        self.name = name


def load_state_dict(path):
    """Read a torch.save()d state dict (zip format) into numpy arrays."""
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n == "data.pkl" or n.endswith("/data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    storages = {}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                def rebuild(storage, offset, size, stride, *rest):
                    if len(size) == 0:
                        return storage[offset]
                    item = storage.itemsize
                    return np.lib.stride_tricks.as_strided(
                        storage[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)).copy()
                return rebuild
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *rest: data
            if module == "torch" and name.endswith("Storage"):
                return _StorageType(name)
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"Unexpected object in {path}: {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _location, _numel = pid
            if key not in storages:
                storages[key] = np.frombuffer(z.read(f"{prefix}data/{key}"), dtype=_DTYPES[storage_type.name])
            return storages[key]

    obj = Unpickler(io.BytesIO(z.read(pkl))).load()
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    elif isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    clean = {}
    for k, v in obj.items():
        for p in ("module.", "model."):
            if k.startswith(p):
                k = k[len(p):]
        clean[k] = np.asarray(v, dtype=np.float32)
    return clean


def predict(family, sd, x):
    """Forward pass in float32, as in functions/mlp and functions/lr (eval mode)."""
    x = x.astype(np.float32)
    if family == "mlp":
        h = np.maximum(x @ sd["net.0.weight"].T + sd["net.0.bias"], 0)
        h = np.maximum(h @ sd["net.3.weight"].T + sd["net.3.bias"], 0)
        z = h @ sd["net.6.weight"].T + sd["net.6.bias"]
    else:
        z = x @ sd["linear.weight"].T + sd["linear.bias"]
    z = z.reshape(-1).astype(np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def auc(y, p):
    """Mann-Whitney AUC with ties counted as one half."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ps = p[order]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def one(pattern):
    hits = sorted(Path(p) for p in pattern.parent.glob(pattern.name) if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one folder for {pattern}, found {len(hits)}.")
    return hits[0]


def export(name):
    cfg = D.COHORTS[name]
    base = D.PROJECT_ROOT / cfg["folder"] / "federated_learning_result"
    pp = D.OUTPUT_ROOT / cfg["folder"] / "patient_predictions"
    key = pd.read_csv(pp / "linkage_key_DO_NOT_SHARE.csv")
    xgb = pd.read_csv(pp / f"{name}_xgb_heldout_predictions.csv", dtype={"site": str})
    out = xgb[["cohort", "site", "record_id", "outcome"]].copy()
    for family, (folder, tag, col) in FAMILIES.items():
        site_dirs = {s: one(base / folder / f"site-aa68-{k:02d}_{tag}_fedavg_*") for s, k in cfg["sites"].items()}
        rnd, _, _ = get_common_best_round(site_dirs, verbose=False)
        if rnd != ROUND_REPORTED[name][family]:
            raise ValueError(f"{name} {family}: common round {rnd}, Supplementary Table 10 says {ROUND_REPORTED[name][family]}.")
        server = one(base / folder / f"server_run_{tag}_fedavg_*")
        sd = load_state_dict(server / f"server_{tag}_fedavg_GLOBAL_round_{rnd}.pt")
        probs = []
        for s in cfg["sites"]:
            files = sorted(site_dirs[s].rglob("test_partition_scaled.csv"))
            if len(files) != 1:
                raise FileNotFoundError(f"{site_dirs[s]}: expected one test_partition_scaled.csv.")
            t = pd.read_csv(files[0])
            k = key[key["site"] == f"Site {s}"]
            ref = xgb[xgb["site"] == f"Site {s}"]
            if len(t) != cfg["heldout_n"][s]:
                raise ValueError(f"{name} site {s}: n={len(t)}, Table 1 says {cfg['heldout_n'][s]}.")
            if not np.array_equal(t["row_id"].to_numpy(), k["site_row"].to_numpy()):
                raise ValueError(f"{name} {family} site {s}: records differ from the linkage key.")
            d = t.drop(columns=["row_id"])
            y = d.iloc[:, 0].to_numpy(int)
            if not np.array_equal(y, ref["outcome"].to_numpy(int)):
                raise ValueError(f"{name} {family} site {s}: outcomes differ from the XGBoost file.")
            p = predict(family, sd, d.iloc[:, 1:].to_numpy(dtype="float32"))
            a, b = auc(y, p), float(np.mean((p - y) ** 2))
            pa, pb = REPORTED[name][family][s]
            if abs(round(a, 3) - pa) > 0.0011 or abs(round(b, 3) - pb) > 0.0011:
                raise ValueError(f"{name} {family} site {s}: AUC {a:.4f}, Brier {b:.4f}; "
                                 f"Supplementary Tables 4 and 5 give {pa}, {pb}.")
            print(f"  {name} {family} round {rnd} site {s}: n={len(y)} AUC {a:.3f} Brier {b:.3f} "
                  f"(Supplementary Tables 4 and 5: {pa:.3f}, {pb:.3f})")
            probs.append(p)
        out[col] = np.concatenate(probs)
    path = pp / f"{name}_fedavg_heldout_predictions.csv"
    out.to_csv(path, index=False, float_format="%.9g")
    print(f"{name}: {len(out)} records -> {path}")
    return out


def main():
    for name in D.COHORTS_TO_RUN:
        export(name)


if __name__ == "__main__":
    main()
