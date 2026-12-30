"""تدريب وتقييم موديل توقع عطل الماكينة على بيانات AI4I 2020.

    python train.py

بيطبع المقاييس ويحفظ results.json + reports/figures.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA = Path("ai4i2020.csv")
SENSORS = ["Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
SEED = 42


def load():
    df = pd.read_csv(DATA)
    df = df.rename(columns={
        "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp",
        "Rotational speed [rpm]": "rpm",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "failure",
        "Type": "type",
    })
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["rpm"] * 2 * np.pi / 60.0
    df["strain"] = df["tool_wear"] * df["torque"]
    for letter in ("L", "M", "H"):
        df[f"type_{letter}"] = (df["type"] == letter).astype(int)
    return df


FEATURES = ["air_temp", "process_temp", "rpm", "torque", "tool_wear",
            "temp_diff", "power", "strain", "type_L", "type_M", "type_H"]


def build_model():
    return HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=300,
        l2_regularization=1.0, class_weight="balanced", random_state=SEED)


def recall_at_precision(y_true, scores, target=0.80):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision[:-1] >= target
    return float(recall[:-1][ok].max()) if ok.any() else 0.0


def main():
    df = load()
    X, y = df[FEATURES], df["failure"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)

    cv_scores = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, val_idx in skf.split(X_tr, y_tr):
        m = build_model().fit(X_tr.iloc[train_idx], y_tr.iloc[train_idx])
        p = m.predict_proba(X_tr.iloc[val_idx])[:, 1]
        cv_scores.append(average_precision_score(y_tr.iloc[val_idx], p))

    model = build_model().fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    ap = average_precision_score(y_te, proba)
    auc = roc_auc_score(y_te, proba)
    rec = recall_at_precision(y_te, proba, 0.80)
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

    imp = permutation_importance(model, X_te, y_te, n_repeats=10,
                                 random_state=SEED, scoring="average_precision")
    order = np.argsort(imp.importances_mean)[::-1]

    results = {
        "rows": int(len(df)),
        "failures": int(y.sum()),
        "failure_rate": round(float(y.mean()), 4),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "test_failures": int(y_te.sum()),
        "cv_average_precision_mean": round(float(np.mean(cv_scores)), 3),
        "cv_average_precision_std": round(float(np.std(cv_scores)), 3),
        "test_average_precision": round(float(ap), 3),
        "test_roc_auc": round(float(auc), 3),
        "recall_at_80pct_precision": round(rec, 3),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "top_features": [{"feature": FEATURES[i], "importance": round(float(imp.importances_mean[i]), 4)}
                         for i in order[:6]],
    }
    Path("results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # artifacts the dashboard needs: the fitted model and a slice of held-out rows
    joblib.dump({"model": model, "features": FEATURES, "seed": SEED}, "model.joblib")
    held = X_te.copy()
    held["failure"] = y_te.values
    held["proba"] = proba
    held.head(500).to_csv("held_out_sample.csv", index=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
