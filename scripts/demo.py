# scripts/demo.py
import yaml, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from student_project.student_project import load_data, preprocess_data

def main():
    df = load_data(prefer_full=True)
    dfp = preprocess_data(df)
    y = dfp["at_risk"].astype(int)
    X = dfp.drop(columns=["at_risk"])

    model_path = Path("models/gb_best.joblib")
    if model_path.exists():
        clf = joblib.load(model_path)
    else:
        clf = GradientBoostingClassifier(random_state=42).fit(X, y)
        model_path.parent.mkdir(exist_ok=True)
        joblib.dump(clf, model_path)

    thr_path = Path("results/threshold.yaml")
    thr = 0.5
    if thr_path.exists():
        thr = float(yaml.safe_load(open(thr_path))["best_threshold"])

    probs = clf.predict_proba(X)[:,1]
    preds = (probs >= thr).astype(int)

    out = pd.DataFrame({"prob_at_risk": probs, "pred_at_risk": preds, "true": y})
    out_path = Path("results/demo_predictions.csv")
    out.to_csv(out_path, index=False)
    print(f"Saved predictions → {out_path.resolve()}")
    print(f"Threshold used: {thr:.3f}")

if __name__ == "__main__":
    main()
