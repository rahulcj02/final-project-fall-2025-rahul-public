# scripts/tune_gb.py
import yaml, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import make_scorer, f1_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from student_project.student_project import load_data, preprocess_data

def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    seed, k = int(cfg["seed"]), int(cfg["cv_splits"])

    df = load_data(prefer_full=True)
    dfp = preprocess_data(df)
    y = dfp["at_risk"].astype(int)
    X = dfp.drop(columns=["at_risk"])

    pipe = Pipeline([
        ("select", SelectKBest(mutual_info_classif)),
        ("gb", GradientBoostingClassifier(random_state=seed)),
    ])
    param_dist = {
        "select__k": [20, 30, 40, 60, "all"],
        "gb__n_estimators": [100, 200, 300, 500],
        "gb__learning_rate": np.linspace(0.02, 0.2, 10),
        "gb__max_depth": [2,3,4,5],
        "gb__subsample": [0.7, 0.8, 0.9, 1.0],
        "gb__max_features": ["sqrt", "log2", None]
    }
    scorer = make_scorer(f1_score, average="binary")
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    search = RandomizedSearchCV(
        pipe, param_distributions=param_dist, n_iter=30, scoring=scorer,
        cv=cv, random_state=seed, n_jobs=1, verbose=1
    )
    search.fit(X, y)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, "models/gb_best.joblib")

    # Make best_params YAML-safe (convert numpy types to builtins)
    def to_builtin(x):
        import numpy as np
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, dict):
            return {k: to_builtin(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [to_builtin(v) for v in x]
        return x

    best_params_builtin = to_builtin(search.best_params_)

    Path("results").mkdir(exist_ok=True)
    with open("results/gb_best_params.yaml", "w") as f:
        yaml.safe_dump(best_params_builtin, f)

    print("Best F1:", search.best_score_)
    print("Saved model -> models/gb_best.joblib")
    print("Saved params -> results/gb_best_params.yaml")

if __name__ == "__main__":
    main()
