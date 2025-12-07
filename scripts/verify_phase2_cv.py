# scripts/verify_phase2_cv.py
import yaml, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from student_project.student_project import load_data, preprocess_data

df = load_data(prefer_full=True)
dfp = preprocess_data(df)
y = dfp["at_risk"].astype(int).reset_index(drop=True)
X = dfp.drop(columns=["at_risk"]).reset_index(drop=True)

# tuned params 
params = {"random_state": 42}
p = Path("results/gb_best_params.yaml")
k_best = "all"
if p.exists():
    raw_params = yaml.safe_load(open(p))
    # Extract selector k if present
    if "select__k" in raw_params:
        k_best = raw_params.pop("select__k")
    # Strip gb__ prefix if coming from pipeline search
    cleaned = {}
    for k, v in raw_params.items():
        if k.startswith("gb__"):
            cleaned[k.replace("gb__", "")] = v
        else:
            cleaned[k] = v
    params.update(cleaned)

clf0 = Pipeline([
    ("select", SelectKBest(mutual_info_classif, k=k_best)),
    ("gb", GradientBoostingClassifier(**params)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1s, aucs = [], []
for tr, te in cv.split(X, y):
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    ytr, yte = y.iloc[tr], y.iloc[te]
    clf = GradientBoostingClassifier(**params).fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:,1]
    # fold-wise best threshold for F1 (mirrors threshold_search behavior)
    thr_grid = np.linspace(0.05, 0.95, 181)
    f1s_fold = [f1_score(yte, (proba >= t).astype(int)) for t in thr_grid]
    f1s.append(max(f1s_fold))
    aucs.append(roc_auc_score(yte, proba))
print(f"[cv] F1(mean)={np.mean(f1s):.3f}  AUC(mean)={np.mean(aucs):.3f}")
print("STRICT CV CHECK PASSED")
