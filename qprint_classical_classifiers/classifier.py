"""One Jupyter cell: Random Forest, Extra Trees, Gradient Boosting, RBF-SVM, and DistilBERT.
Same 10 telemetry inputs / train-validation-test protocol as latest corrected Qwen,
Llama and Phi-4 notebooks. Positive label 1 = simulated quantum inference.
Requires numpy, pandas, scikit-learn, torch, transformers, tqdm for all models.
"""
from pathlib import Path
import json
import random
import copy
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
import joblib

# ----- EDIT ONLY THESE SETTINGS -----
TRAIN_DIR = Path("./train")
TEST_DIR = Path("./test")
OUT_DIR = Path("telemetry_four_model_results")
PREPARE_ONLY = False       # True: data audit and split only, no models
STRICT_IMAGE_DISJOINT = False
SEED = 42
VAL_FRACTION = 0.20
MODELS = ["random_forest", "extra_trees", "gradient_boosting", "svm_rbf", "distilbert"]
DISTILBERT_ID = "distilbert/distilbert-base-uncased"
DISTILBERT_EPOCHS = 3
DISTILBERT_BATCH_SIZE = 8
DISTILBERT_LR = 2e-5
DISTILBERT_MAX_LENGTH = 256
DISTILBERT_WEIGHT_DECAY = 0.01
# -----------------------------------

FEATURES = [
    "execution_time_sec", "cpu_usage_pct", "cpu_clock_mhz",
    "ram_usage_pct", "memory_footprint_mb", "cpu_energy_kwh",
    "ram_energy_kwh", "total_energy_kwh", "cpu_temp_c", "cpu_cores_used",
]
TARGET = "quantum_computing"
assert TARGET not in FEATURES and len(FEATURES) == 10
ALL_MODELS = ("random_forest", "extra_trees", "gradient_boosting", "svm_rbf", "distilbert")


def normalize_target(v):
    value = str(v).strip().lower()
    if value in ("true", "1", "1.0"):
        return 1
    if value in ("false", "0", "0.0"):
        return 0
    raise ValueError(f"Invalid {TARGET} label: {v!r}")


def read_folder(root, tag):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing {tag} directory: {root}")
    paths = sorted(root.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSVs under {root}")
    frames = []
    for p in paths:
        columns = set(pd.read_csv(p, nrows=0).columns)
        required = set(FEATURES) | {TARGET}
        if not required.issubset(columns):
            if TARGET not in columns and not (columns & set(FEATURES)):
                print(f"[{tag}] Skipping unrelated CSV: {p}")
                continue
            raise ValueError(f"{p} missing columns {sorted(required - columns)}")
        df = pd.read_csv(p, low_memory=False)
        if df.empty:
            continue
        if df[TARGET].isna().any():
            raise ValueError(f"Missing target labels: {p}")
        df = df.copy()
        df["target"] = df[TARGET].map(normalize_target).astype(int)
        for col in FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["source_file"] = str(p.resolve())
        rel = p.relative_to(root).parts
        df["device_folder"] = rel[0] if len(rel) > 1 else "root"
        df["dataset_name"] = (df["dataset"].fillna("unknown").astype(str).str.strip()
                              if "dataset" in df.columns else "unknown")
        if "model_type" not in df:
            df["model_type"] = "unknown"
        if "sample_index" not in df:
            df["sample_index"] = np.nan
        frames.append(df)
        print(f"[{tag}] {p}: {len(df)} records")
    if not frames:
        raise ValueError(f"No usable CSV files in {root}")
    df = pd.concat(frames, ignore_index=True, sort=False)
    count = len(df)
    # Exactly match the latest Qwen/Llama/Phi duplicate removal logic.
    df = df.drop_duplicates(subset=[c for c in df.columns
                                    if c not in ("source_file", "device_folder")]).reset_index(drop=True)
    print(f"[{tag}] total={len(df)}, duplicates removed={count-len(df)}")
    return df


def audit(train, test):
    if set(train.target) != {0, 1}:
        raise ValueError("Training folder must contain both classical=0 and quantum=1")
    signature_cols = FEATURES + ["target"]
    s1 = set(pd.util.hash_pandas_object(train[signature_cols], index=False).tolist())
    s2 = set(pd.util.hash_pandas_object(test[signature_cols], index=False).tolist())
    if s1 & s2:
        raise ValueError(f"Train/test feature+label record overlap: {len(s1 & s2)}")
    def image_ids(df):
        valid = df.dropna(subset=["sample_index"])
        return set(zip(valid.dataset_name, valid.model_type, valid.sample_index))
    overlap = image_ids(train) & image_ids(test)
    if overlap and STRICT_IMAGE_DISJOINT:
        raise ValueError(f"{len(overlap)} dataset/model/sample IDs in both train and test")
    if overlap:
        print(f"WARNING: {len(overlap)} image IDs recur in train/test; evaluation is not image-disjoint")
    device_overlap = set(train.device_folder) & set(test.device_folder)
    if device_overlap:
        print("WARNING: train/test device folder names overlap:", sorted(device_overlap))
    print("TRAIN labels:", train.target.value_counts().sort_index().to_dict())
    print("TEST labels:", test.target.value_counts().sort_index().to_dict())


def group_train_validation(df):
    if not (0 < VAL_FRACTION < 0.5):
        raise ValueError("VAL_FRACTION must be between 0 and 0.5")
    data = df.copy()
    data["_grp"] = [f"{r.dataset_name}|{r.model_type}|{r.sample_index}"
                    if pd.notna(r.sample_index) else f"row:{i}"
                    for i, r in data.iterrows()]
    groups = data.groupby("_grp", sort=True).target.agg(["nunique", "first"]).reset_index()
    if (groups["nunique"] != 1).any():
        raise ValueError("Conflicting labels among same-image validation groups")
    if groups["first"].value_counts().min() < 3:
        raise ValueError("Not enough independent groups for stratified split")
    train_groups, val_groups = train_test_split(
        groups._grp, test_size=VAL_FRACTION, random_state=SEED, stratify=groups["first"]
    )
    tr = data[data._grp.isin(set(train_groups))].drop(columns="_grp").reset_index(drop=True)
    va = data[data._grp.isin(set(val_groups))].drop(columns="_grp").reset_index(drop=True)
    if set(tr.target) != {0, 1} or set(va.target) != {0, 1}:
        raise ValueError("Train and validation must both contain two classes")
    return tr, va


class TelemetryFormatter:
    """Same median/IQR clipping and text formatting as the current LLM notebooks."""
    def fit(self, tr):
        a = tr[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medians = a.median(axis=0).fillna(0.0)
        iqr = (a.quantile(.75) - a.quantile(.25)).fillna(0.0)
        self.scales = iqr.where(iqr > 1e-15, 1.0)
        return self

    def numerical(self, df):
        a = df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        z = (a.fillna(self.medians) - self.medians) / self.scales
        return z.clip(lower=-100, upper=100).to_numpy(dtype=np.float32)

    def text(self, row):
        parts = []
        for f in FEATURES:
            v = row[f]
            if pd.isna(v) or not np.isfinite(float(v)):
                vstr = "missing"
            else:
                z = float(np.clip((float(v)-self.medians[f])/self.scales[f], -100, 100))
                vstr = f"{z:+.3f}"
            parts.append(f"{f}={vstr}")
        return ("Classify resource telemetry as classical inference (0) or quantum-circuit "
                "simulation (1). Each number is standardized using training-only "
                "median/IQR. Return the class.\n" + "; ".join(parts))

    def save(self, path):
        Path(path).write_text(json.dumps({
            "features": FEATURES,
            "medians": {f: float(self.medians[f]) for f in FEATURES},
            "iqr_scales": {f: float(self.scales[f]) for f in FEATURES},
        }, indent=2), encoding="utf-8")


def choose_threshold(y, probs):
    candidates = np.unique(np.r_[0.5, np.linspace(0.05, 0.95, 91)])
    return max((float(balanced_accuracy_score(y, np.asarray(probs) >= t)),
                -abs(float(t) - .5), float(t)) for t in candidates)[2]


def report(y, probabilities, threshold, dataset, model):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    prediction = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "model": model, "dataset": dataset, "n_test": len(y), "threshold": threshold,
        "balanced_accuracy_pct": 100 * balanced_accuracy_score(y, prediction) if len(set(y)) == 2 else np.nan,
        "accuracy_pct": 100 * accuracy_score(y, prediction),
        "macro_precision_pct": 100 * precision_score(y, prediction, labels=[0, 1], average="macro", zero_division=0),
        "macro_recall_pct": 100 * recall_score(y, prediction, labels=[0, 1], average="macro", zero_division=0),
        "macro_f1_pct": 100 * f1_score(y, prediction, average="macro", zero_division=0),
        "mcc": float(matthews_corrcoef(y, prediction)),
        "kappa": float(cohen_kappa_score(y, prediction, labels=[0, 1])),
        "precision_quantum_pct": 100 * precision_score(y, prediction, zero_division=0),
        "recall_quantum_pct": 100 * recall_score(y, prediction, zero_division=0),
        "auroc_pct": 100 * roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def distilbert_run(tr, va, test, formatter, out):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
    from tqdm.auto import tqdm

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DistilBERT device:", device)
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_ID)

    class TextRecords(Dataset):
        def __init__(self, frame):
            self.labels = frame.target.astype(int).tolist()
            self.tokens = [tokenizer(formatter.text(row), truncation=True,
                                     max_length=DISTILBERT_MAX_LENGTH)
                           for _, row in frame.iterrows()]
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, index):
            return {**self.tokens[index], "labels": self.labels[index]}

    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    tr_loader = DataLoader(TextRecords(tr), batch_size=DISTILBERT_BATCH_SIZE,
                           shuffle=True, collate_fn=collator)
    va_loader = DataLoader(TextRecords(va), batch_size=DISTILBERT_BATCH_SIZE,
                           shuffle=False, collate_fn=collator)
    te_loader = DataLoader(TextRecords(test), batch_size=DISTILBERT_BATCH_SIZE,
                           shuffle=False, collate_fn=collator)
    model = AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT_ID, num_labels=2,
        id2label={0: "classical", 1: "quantum_simulation"},
        label2id={"classical": 0, "quantum_simulation": 1},
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=DISTILBERT_LR,
                                  weight_decay=DISTILBERT_WEIGHT_DECAY)

    @torch.no_grad()
    def probabilities(loader):
        model.eval()
        scores = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
        return np.asarray(scores, dtype=float)

    best_balanced = -1.0
    best_state = None
    training_rows = []
    for epoch in range(1, DISTILBERT_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for batch in tqdm(tr_loader, desc=f"DistilBERT epoch {epoch}/{DISTILBERT_EPOCHS}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out_model = model(**batch)
            out_model.loss.backward()
            optimizer.step()
            count = int(batch["labels"].shape[0])
            loss_sum += float(out_model.loss.detach()) * count
            n += count
        validation_probs = probabilities(va_loader)
        validation_preds = (validation_probs >= 0.5).astype(int)
        val_score = float(balanced_accuracy_score(va.target.to_numpy(), validation_preds))
        training_rows.append({"epoch": epoch, "train_loss": loss_sum / max(n, 1),
                              "validation_balanced_accuracy_at_0.5": val_score})
        print(f"DistilBERT epoch={epoch}, train_loss={loss_sum/max(n,1):.4f}, val_bal_acc={val_score:.4f}")
        if val_score > best_balanced:
            best_balanced = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise ValueError("DISTILBERT_EPOCHS must be >= 1")
    model.load_state_dict(best_state)
    model.to(device)
    directory = out / "distilbert_best"
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    pd.DataFrame(training_rows).to_csv(out / "distilbert_training_history.csv", index=False)
    # Validation alone chooses decision threshold; test untouched until now.
    validation_probs = probabilities(va_loader)
    threshold = choose_threshold(va.target.to_numpy(), validation_probs)
    test_probs = probabilities(te_loader)
    print(f"DistilBERT validation-selected threshold: {threshold:.2f}")
    return test_probs, threshold, validation_probs


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = list(MODELS)
    if not selected or any(m not in ALL_MODELS for m in selected):
        raise ValueError(f"MODELS must be chosen from {ALL_MODELS}")
    train = read_folder(TRAIN_DIR, "TRAIN")
    test = read_folder(TEST_DIR, "TEST")
    audit(train, test)
    tr, va = group_train_validation(train)
    fmt = TelemetryFormatter().fit(tr)
    fmt.save(OUT_DIR / "train_feature_scaler.json")
    for name, df in (("train", tr), ("validation", va), ("test", test)):
        df.to_csv(OUT_DIR / f"{name}_loaded.csv", index=False)
        print(f"{name}: {len(df)} rows; labels={df.target.value_counts().to_dict()}")
    if PREPARE_ONLY:
        print("PREPARE_ONLY=True: no model training was performed")
        return

    x_tr = fmt.numerical(tr)
    x_va = fmt.numerical(va)
    x_test = fmt.numerical(test)
    y_tr = tr.target.to_numpy(dtype=int)
    y_va = va.target.to_numpy(dtype=int)
    results = []
    diagnostics = []
    for model_name in selected:
        print("\n" + "=" * 55 + f"\nTraining {model_name}\n" + "=" * 55)
        if model_name == "random_forest":
            clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=1,
                                         n_jobs=-1, random_state=SEED, class_weight="balanced")
        elif model_name == "extra_trees":
            clf = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=1,
                                       n_jobs=-1, random_state=SEED, class_weight="balanced")
        elif model_name == "gradient_boosting":
            clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                              max_depth=3, random_state=SEED)
        elif model_name == "svm_rbf":
            clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                      probability=True, random_state=SEED)
        elif model_name == "distilbert":
            test_probs, threshold, val_probs = distilbert_run(tr, va, test, fmt, OUT_DIR)
        if model_name != "distilbert":
            clf.fit(x_tr, y_tr)
            joblib.dump({"model": clf, "features": FEATURES,
                         "medians": fmt.medians.to_dict(),
                         "scales": fmt.scales.to_dict(), "seed": SEED},
                        OUT_DIR / f"{model_name}_model.joblib")
            val_probs = clf.predict_proba(x_va)[:, list(clf.classes_).index(1)]
            threshold = choose_threshold(y_va, val_probs)
            test_probs = clf.predict_proba(x_test)[:, list(clf.classes_).index(1)]
        print(f"{model_name} validation-selected threshold: {threshold:.2f}")
        diagnostics.append(report(y_va, val_probs, threshold, "VALIDATION", model_name))
        predicted = (test_probs >= threshold).astype(int)
        pred_table = test[["source_file", "device_folder", "dataset_name", "model_type",
                           "sample_index", "target"]].copy()
        pred_table = pred_table.rename(columns={"dataset_name": "dataset", "target": "true_label"})
        pred_table["quantum_probability"] = test_probs
        pred_table["prediction"] = predicted
        pred_table.to_csv(OUT_DIR / f"{model_name}_predictions.csv", index=False)
        for name, indices in test.groupby("dataset_name", sort=True).indices.items():
            idx = np.asarray(indices, dtype=int)
            results.append(report(test.target.to_numpy()[idx], test_probs[idx],
                                  threshold, str(name), model_name))
        results.append(report(test.target.to_numpy(), test_probs, threshold, "ALL", model_name))
        pd.DataFrame(results).to_csv(OUT_DIR / "model_metrics.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(OUT_DIR / "validation_diagnostics.csv", index=False)
        print(f"{model_name} ALL test accuracy = {results[-1]['accuracy_pct']:.2f}%")

    (OUT_DIR / "run_config.json").write_text(json.dumps({
        "models": selected, "features": FEATURES, "target": TARGET,
        "train_dir": str(TRAIN_DIR), "test_dir": str(TEST_DIR),
        "seed": SEED, "val_fraction": VAL_FRACTION,
        "distilbert_model": DISTILBERT_ID, "distilbert_epochs": DISTILBERT_EPOCHS,
        "training_rows": len(tr), "validation_rows": len(va), "test_rows": len(test),
    }, indent=2), encoding="utf-8")
    print("\nHELD-OUT TEST RESULTS:")
    print(pd.DataFrame(results).to_string(index=False))
    print("Saved results to:", OUT_DIR.resolve())


# Execute the complete workflow by running this single notebook cell.
main()
