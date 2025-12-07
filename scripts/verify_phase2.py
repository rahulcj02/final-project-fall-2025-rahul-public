import numpy as np, pandas as pd, yaml, joblib
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score
from student_project.student_project import load_data, preprocess_data

df = load_data(prefer_full=True)
dfp = preprocess_data(df)
assert "at_risk" in dfp.columns, "Target 'at_risk' missing"
y = dfp["at_risk"].astype(int)
X = dfp.drop(columns=["at_risk"])

assert X.select_dtypes(include=["object"]).empty, "Object dtypes remain after preprocessing"

mn, mx = float(X.min().min()), float(X.max().max())
assert mn >= -1e-9 and mx <= 1 + 1e-9, f"Features not scaled to [0,1]: min={mn}, max={mx}"

for g in ("G1", "G2", "G3"):
    assert not any(col.startswith(g) for col in X.columns), f"Leakage: found {g} in features"

artifacts = [
    "results/cv_metrics.csv",
    "models/gb_best.joblib",
    "results/gb_best_params.yaml",
    "results/threshold.yaml",
    "results/ablation.csv",
    "results/demo_predictions.csv",
]
for p in artifacts:
    assert Path(p).exists(), f"Missing artifact: {p}"

cv = pd.read_csv("results/cv_metrics.csv")
for c in ["precision", "recall", "f1", "auc", "acc", "model"]:
    assert c in cv.columns, f"cv_metrics.csv missing column: {c}"
assert (cv["model"] == "GradientBoosting").any(), "CV table missing GradientBoosting row"
assert (cv["f1"].between(0, 1)).all(), "F1 out of [0,1]"
assert (cv["auc"].isna() | cv["auc"].between(0, 1)).all(), "AUC out of [0,1]"

params = yaml.safe_load(open("results/gb_best_params.yaml"))
allowed = {
    "n_estimators",
    "learning_rate",
    "max_depth",
    "subsample",
    "max_features",
    "select__k",
    "gb__n_estimators",
    "gb__learning_rate",
    "gb__max_depth",
    "gb__subsample",
    "gb__max_features",
}
unexpected = set(params) - allowed
assert not unexpected, f"Unexpected param keys: {unexpected}"

thr = yaml.safe_load(open("results/threshold.yaml"))
best_thr = float(thr["best_threshold"])
assert 0.0 < best_thr < 1.0, "Bad threshold"

clf = joblib.load("models/gb_best.joblib")
proba = clf.predict_proba(X)[:, 1]
pred = (proba >= best_thr).astype(int)
f1 = f1_score(y, pred)
auc = roc_auc_score(y, proba)
print(f"[sanity] F1={f1:.3f} AUC={auc:.3f} thr={best_thr:.3f}")

abl = pd.read_csv("results/ablation.csv")
assert {"ablation", "f1"}.issubset(abl.columns), "ablation.csv missing columns"
assert (abl["ablation"] == "plain_all").any(), "ablation.csv missing 'plain_all' row"

print("ALL CHECKS PASSED")
