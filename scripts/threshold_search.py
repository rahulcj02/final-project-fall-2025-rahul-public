# scripts/threshold_search.py
import numpy as np, pandas as pd, joblib, yaml
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from student_project.student_project import load_data, preprocess_data

def main():
    seed, k = 42, 5
    df = load_data(prefer_full=True)
    dfp = preprocess_data(df)
    y = dfp["at_risk"].astype(int).reset_index(drop=True)
    X = dfp.drop(columns=["at_risk"]).reset_index(drop=True)

    model = joblib.load("models/gb_best.joblib")

    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    probs, labels = [], []
    for tr, te in cv.split(X, y):
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[te])[:,1]
        probs.append(p); labels.append(y.iloc[te].values)
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)

    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [(t, f1_score(labels, (probs>=t).astype(int))) for t in thresholds]
    best_t, best_f1 = max(scores, key=lambda z: z[1])

    Path("results").mkdir(exist_ok=True)
    with open("results/threshold.yaml","w") as f:
        yaml.safe_dump({"best_threshold": float(best_t), "cv_f1": float(best_f1)}, f)
    print(f"Best threshold={best_t:.3f} | CV F1={best_f1:.3f}")

if __name__ == "__main__":
    main()
