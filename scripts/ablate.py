# scripts/ablate.py
import re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from student_project.student_project import load_data, preprocess_data

BLOCKS = {
    "all": None,
    "no_family": r"^(Fedu|Medu|guardian|famrel|famsize|Pstatus)$",
    "no_alcohol": r"^(Dalc|Walc)$",
    "no_extracurr": r"^(activities|schoolsup|famsup|paid|internet|romantic)$",
}

def run_cv(X, y, model, seed=42, k=5):
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    scores = []
    for tr, te in cv.split(X, y):
        model.fit(X.iloc[tr], y.iloc[tr])
        yp = model.predict(X.iloc[te])
        scores.append(f1_score(y.iloc[te], yp))
    return float(np.mean(scores))

def main():
    df = load_data(prefer_full=True)
    dfp = preprocess_data(df)
    y = dfp["at_risk"].astype(int)
    X = dfp.drop(columns=["at_risk"])

    base = GradientBoostingClassifier(random_state=42)

    rows = []
    # 1) plain
    f1_plain = run_cv(X, y, base)
    rows.append({"ablation":"plain_all", "f1": f1_plain})

    # 2) drop blocks
    for name, pat in BLOCKS.items():
        if name == "all": continue
        cols_keep = [c for c in X.columns if not re.match(pat, c.split("_")[0])]
        f1 = run_cv(X[cols_keep], y, base)
        rows.append({"ablation":f"drop_{name}", "f1": f1})

    # 3) permutation importance → top-k (k in {10, 20, 40})
    base.fit(X, y)
    pi = permutation_importance(base, X, y, n_repeats=5, random_state=42)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    for k in [10, 20, 40]:
        use = imp.head(min(k, len(imp))).index.tolist()
        f1 = run_cv(X[use], y, base)
        rows.append({"ablation":f"top_{k}", "f1": f1})

    res = pd.DataFrame(rows).sort_values("f1", ascending=False)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/ablation.csv", index=False)
    print(res.to_string(index=False))

if __name__ == "__main__":
    main()
