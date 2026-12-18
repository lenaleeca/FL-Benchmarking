"""Held-out predictions of the local and federated MLP and logistic regression models, for
combined_analysis/mlp_lr_fidelity_calibration_combined.py.

For each task, model class (MLP, LR) and site, predictions of:
  local      the site's own model, at its best epoch (MLP, best_epoch.json) or iteration (LR, best_iteration.json)
  fedavg, fedavgm, fedprox
             the FL global model at the common round with the highest mean validation AUC across sites
             (functions/common/get_common_best_round.py, as in the primary FL analysis; checked against
             Supplementary Table 10)
Input at each site: the site's held-out partition, standardised (and imputed) with the site's training statistics,
from partitions/test_partition_scaled.csv of the FL run (as in functions/executor.py, which evaluates the local
model on the FL run's held-out file). The script checks that the held-out files of all FL runs of a class are
identical, that the records and outcomes equal patient_predictions/<task>_xgb_heldout_predictions.csv, and that
the held-out Brier scores equal Supplementary Table 5 to 3 decimals. Models are read without PyTorch (numpy), with
the forward pass of functions/mlp and functions/lr (eval mode).

Settings: FL_PROJECT_ROOT (run folders in <FL_PROJECT_ROOT>/<Task>/federated_learning_result) and FL_OUTPUT_ROOT.
Output (patient-level; keep with the data): <FL_OUTPUT_ROOT>/mlp_lr_fidelity/predictions/<task>_mlp_lr_heldout_predictions.csv
"""
import collections
import io
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from functions.common.get_common_best_round import get_common_best_round  # noqa: E402

DATA = Path(os.environ.get("FL_OUTPUT_ROOT", REPO.parent))   # folder with Sepsis, AMI, Diabetes
PROJECT_ROOT = Path(os.environ.get("FL_PROJECT_ROOT", REPO.parent))  # run folders in <Task>/federated_learning_result
OUT = DATA / "mlp_lr_fidelity" / "predictions"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = {
    "sepsis": {"label": "Sepsis", "sites": {"1": 1, "2": 2, "3": 3, "4": 4}},
    "ami": {"label": "AMI", "sites": {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}},
    "diabetes": {"label": "Diabetes", "sites": {"A": 1, "B": 2, "C": 3}},
}
FAMILIES = {"mlp": ("tabnn", "best_epoch.json", "epoch"), "lr": ("glm", "best_iteration.json", "iteration")}
ALGS = ["fedavg", "fedavgm", "fedprox"]
ROUNDS_REPORTED = {"sepsis": {"mlp": {"fedavg": 312, "fedavgm": 190, "fedprox": 19}, "lr": {"fedavg": 448, "fedavgm": 4, "fedprox": 323}},
              "ami": {"mlp": {"fedavg": 267, "fedavgm": 80, "fedprox": 343}, "lr": {"fedavg": 29, "fedavgm": 9, "fedprox": 90}},
              "diabetes": {"mlp": {"fedavg": 132, "fedavgm": 55, "fedprox": 139}, "lr": {"fedavg": 187, "fedavgm": 1, "fedprox": 131}}}
BRIER_REPORTED = json.loads('{"Sepsis|MLP|local": {"1": 0.057, "2": 0.088, "3": 0.05, "4": 0.102}, "Sepsis|MLP|FedAvg": {"1": 0.053, "2": 0.061, "3": 0.066, "4": 0.099}, "Sepsis|MLP|FedAvgM": {"1": 0.051, "2": 0.065, "3": 0.055, "4": 0.113}, "Sepsis|MLP|FedProx": {"1": 0.054, "2": 0.055, "3": 0.047, "4": 0.096}, "Sepsis|LR|local": {"1": 0.054, "2": 0.066, "3": 0.056, "4": 0.104}, "Sepsis|LR|FedAvg": {"1": 0.055, "2": 0.057, "3": 0.072, "4": 0.145}, "Sepsis|LR|FedAvgM": {"1": 0.056, "2": 0.061, "3": 0.07, "4": 0.153}, "Sepsis|LR|FedProx": {"1": 0.055, "2": 0.057, "3": 0.059, "4": 0.108}, "AMI|MLP|local": {"1": 0.105, "2": 0.158, "3": 0.146, "4": 0.137, "5": 0.143, "6": 0.159}, "AMI|MLP|FedAvg": {"1": 0.113, "2": 0.218, "3": 0.367, "4": 0.146, "5": 0.294, "6": 0.175}, "AMI|MLP|FedAvgM": {"1": 0.105, "2": 0.232, "3": 0.371, "4": 0.146, "5": 0.304, "6": 0.185}, "AMI|MLP|FedProx": {"1": 0.11, "2": 0.227, "3": 0.359, "4": 0.147, "5": 0.294, "6": 0.177}, "AMI|LR|local": {"1": 0.163, "2": 0.204, "3": 0.138, "4": 0.139, "5": 0.181, "6": 0.189}, "AMI|LR|FedAvg": {"1": 0.168, "2": 0.198, "3": 0.271, "4": 0.184, "5": 0.208, "6": 0.19}, "AMI|LR|FedAvgM": {"1": 0.163, "2": 0.197, "3": 0.295, "4": 0.171, "5": 0.196, "6": 0.171}, "AMI|LR|FedProx": {"1": 0.169, "2": 0.198, "3": 0.273, "4": 0.185, "5": 0.208, "6": 0.191}, "Diabetes|MLP|local": {"A": 0.092, "B": 0.087, "C": 0.104}, "Diabetes|MLP|FedAvg": {"A": 0.093, "B": 0.092, "C": 0.106}, "Diabetes|MLP|FedAvgM": {"A": 0.092, "B": 0.094, "C": 0.107}, "Diabetes|MLP|FedProx": {"A": 0.093, "B": 0.092, "C": 0.106}, "Diabetes|LR|local": {"A": 0.104, "B": 0.102, "C": 0.119}, "Diabetes|LR|FedAvg": {"A": 0.118, "B": 0.096, "C": 0.121}, "Diabetes|LR|FedAvgM": {"A": 0.117, "B": 0.1, "C": 0.118}, "Diabetes|LR|FedProx": {"A": 0.118, "B": 0.095, "C": 0.122}}')
ALG_LABEL = {"local": "local", "fedavg": "FedAvg", "fedavgm": "FedAvgM", "fedprox": "FedProx"}

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64,
           "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8,
           "BoolStorage": np.bool_}


class _StorageType:
    def __init__(self, name):
        self.name = name


def load_state_dict(path):
    """torch.save()d state dict (zip format) -> numpy arrays (as export_fedavg_heldout_predictions.py)."""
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
                    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                                           strides=tuple(s * item for s in stride)).copy()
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
    x = x.astype(np.float32)
    if family == "mlp":
        h = np.maximum(x @ sd["net.0.weight"].T + sd["net.0.bias"], 0)
        h = np.maximum(h @ sd["net.3.weight"].T + sd["net.3.bias"], 0)
        z = h @ sd["net.6.weight"].T + sd["net.6.bias"]
    else:
        z = x @ sd["linear.weight"].T + sd["linear.bias"]
    z = z.reshape(-1).astype(np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def one(pattern):
    hits = sorted(p for p in pattern.parent.glob(pattern.name) if p.exists())
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one match for {pattern}, found {len(hits)}: {hits}")
    return hits[0]


def read_int(path, keys):
    v = json.loads(Path(path).read_text())
    if isinstance(v, dict):
        for k in keys:
            if k in v:
                return int(v[k])
        raise ValueError(f"{path}: none of {keys}")
    return int(v)


log = []
for task, cfg in TASKS.items():
    base = PROJECT_ROOT / cfg["label"] / "federated_learning_result"
    xgbp = pd.read_csv(DATA / cfg["label"] / "patient_predictions" / f"{task}_xgb_heldout_predictions.csv", dtype={"site": str})
    out = xgbp[["cohort", "site", "record_id", "outcome"]].copy()
    for family, (tag, best_file, unit) in FAMILIES.items():
        heldout = {}  # site -> (row_id, y, X) from the FedAvg run, checked against the other runs
        cols = {}
        for alg in ALGS:
            site_dirs = {s: one(base / f"{family}_{alg}" / f"site-aa68-{k:02d}_{tag}_{alg}_*") for s, k in cfg["sites"].items()}
            rnd, _, _ = get_common_best_round(site_dirs, verbose=False)
            if rnd != ROUNDS_REPORTED[task][family][alg]:
                raise ValueError(f"{task} {family} {alg}: common round {rnd}, Supplementary Table 10 gives {ROUNDS_REPORTED[task][family][alg]}")
            server = one(base / f"{family}_{alg}" / f"server_run_{tag}_{alg}_*")
            sd = load_state_dict(one(server / f"server_{tag}_{alg}_GLOBAL_round_{rnd}.pt"))
            probs = []
            for s in cfg["sites"]:
                t = pd.read_csv(one(site_dirs[s] / "**" / "test_partition_scaled.csv") if False else
                                sorted(site_dirs[s].rglob("test_partition_scaled.csv"))[0])
                rid, y, X = t["row_id"].to_numpy(), t.iloc[:, 1].to_numpy(int), t.iloc[:, 2:].to_numpy(np.float32)
                if s not in heldout:
                    heldout[s] = (rid, y, X)
                    ref = xgbp[xgbp.site == f"Site {s}"]
                    if not np.array_equal(y, ref.outcome.to_numpy(int)):
                        raise ValueError(f"{task} {family} site {s}: outcomes differ from the XGBoost prediction file")
                else:
                    r0, y0, X0 = heldout[s]
                    if not (np.array_equal(rid, r0) and np.array_equal(y, y0) and np.allclose(X, X0, equal_nan=True)):
                        raise ValueError(f"{task} {family} {alg} site {s}: held-out file differs from the FedAvg run")
                p = predict(family, sd, X)
                b = float(np.mean((p - y) ** 2))
                pub = BRIER_REPORTED[f"{cfg['label']}|{family.upper()}|{ALG_LABEL[alg]}"][s]
                ok = abs(round(b, 3) - pub) <= 0.0011
                log.append({"task": task, "family": family, "model": alg, "site": s, "round": rnd, "n": len(y),
                            "brier": b, "brier_reported": pub, "matches": ok})
                if not ok:
                    raise ValueError(f"{task} {family} {alg} site {s}: Brier {b:.4f}, Supplementary Table 5 gives {pub}")
                probs.append(p)
            cols[alg] = np.concatenate(probs)
        # local models
        probs = []
        for i, (s, k) in enumerate(cfg["sites"].items(), start=1):
            ldir = one(base / f"{family}_local" / f"site_{i}" / f"site-aa68-*_{tag}_fedavg_*")
            best = read_int(ldir / best_file, ["best_epoch", "epoch"] if family == "mlp" else
                            ["best_iteration", "iteration", "best_iter", "selected_iteration"])
            model = one(ldir / f"*{unit}_{best}.pt")
            sd = load_state_dict(model)
            rid, y, X = heldout[s]
            p = predict(family, sd, X)
            b = float(np.mean((p - y) ** 2))
            pub = BRIER_REPORTED[f"{cfg['label']}|{family.upper()}|local"][s]
            ok = abs(round(b, 3) - pub) <= 0.0011
            log.append({"task": task, "family": family, "model": "local", "site": s, "round": f"{unit} {best}", "n": len(y),
                        "brier": b, "brier_reported": pub, "matches": ok})
            if not ok:
                raise ValueError(f"{task} {family} local site {s}: Brier {b:.4f}, Supplementary Table 5 gives {pub} ({model.name})")
            probs.append(p)
        cols["local"] = np.concatenate(probs)
        for m in ("local", *ALGS):
            out[f"p_{family}_{m}"] = cols[m]
    out.to_csv(OUT / f"{task}_mlp_lr_heldout_predictions.csv", index=False, float_format="%.9g")
    print(f"{task}: {len(out)} records")
L = pd.DataFrame(log)
L.to_csv(OUT / "export_checks.csv", index=False)
print(L.to_string())
print("all Brier scores equal Supplementary Table 5 (3 dp):", bool(L.matches.all()))
