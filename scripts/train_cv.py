# scripts/train_cv.py
import os, json, yaml, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_recall_fscore_support
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.base import clone

from student_project.student_project import load_data, preprocess_data, RandomForest

def evaluate_model(clf, X, y, cv):
    rows = []
    for tr, te in cv.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        clf.fit(Xtr, ytr)
        yp = clf.predict(Xte)
        if hasattr(clf, "predict_proba"):
            ps = clf.predict_proba(Xte)[:,1]
        elif hasattr(clf, "decision_function"):
            df = clf.decision_function(Xte)
            ps = (df - df.min()) / (df.max() - df.min() + 1e-9)
        else:
            ps = yp.astype(float)
        p, r, f1, _ = precision_recall_fscore_support(yte, yp, average="binary", zero_division=0)
        auc = roc_auc_score(yte, ps) if len(np.unique(yte)) > 1 else np.nan
        acc = accuracy_score(yte, yp)
        rows.append(dict(precision=p, recall=r, f1=f1, auc=auc, acc=acc))
    return pd.DataFrame(rows).mean().to_dict()

def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    seed, k = int(cfg["seed"]), int(cfg["cv_splits"])
    out_csv = Path("results/cv_metrics.csv")

    df = load_data(prefer_full=True)
    dfp = preprocess_data(df)
    y = dfp["at_risk"].astype(int)
    X = dfp.drop(columns=["at_risk"])

    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    gb = GradientBoostingClassifier(random_state=seed)
    gb_fs = Pipeline([
        ("select", SelectKBest(mutual_info_classif, k=30)),
        ("gb", GradientBoostingClassifier(random_state=seed)),
    ])

    class GB_RF_Fusion:
        def __init__(self, alpha=0.6, seed=42):
            self.alpha = alpha
            self.gb = GradientBoostingClassifier(random_state=seed)
            self.rf = RandomForest(n_estimators=50, max_depth=6, sample_size=None, random_state=seed)
            self._fitted = False

        def fit(self, X, y):
            X_np = np.asarray(X, dtype=float)
            y_np = np.asarray(y, dtype=int)
            self.gb.fit(X, y)
            self.rf.fit(X_np, y_np)
            self._fitted = True
            return self

        def predict_proba(self, X):
            if not self._fitted:
                raise RuntimeError("Fusion model not fit")
            p_gb = self.gb.predict_proba(X)[:,1]
            p_rf = self.rf.predict_proba(np.asarray(X, dtype=float))[:,1]
            p = self.alpha * p_gb + (1 - self.alpha) * p_rf
            return np.stack([1 - p, p], axis=1)

        def predict(self, X):
            return (self.predict_proba(X)[:,1] >= 0.5).astype(int)

    models = {
        "Dummy(stratified)": DummyClassifier(strategy="stratified", random_state=seed),
        "LogReg": LogisticRegression(max_iter=2000, n_jobs=None, random_state=seed),
        "GradientBoosting": gb,
        "GB+FeatSel": gb_fs,
        "GB+RF Fusion": GB_RF_Fusion(alpha=0.6, seed=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
        "SVC(RBF)": SVC(probability=True, random_state=seed),
        "KNN(k=15)": KNeighborsClassifier(n_neighbors=15),
        "GaussianNB": GaussianNB(),
    }

    # Stacking: GB+FeatSel + scratch RF as base learners, LogisticRegression as meta
    class StackingGBRF:
        def __init__(self, seed=42, n_splits=5):
            self.seed = seed
            self.n_splits = n_splits
            self.base_defs = [
                ("gb_fs", gb_fs),
                ("rf", RandomForest(n_estimators=50, max_depth=6, random_state=seed)),
            ]
            self.base_models = []
            self.meta = LogisticRegression(max_iter=2000, random_state=seed)
            self._fitted = False

        def fit(self, X, y):
            cv_inner = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            oof_preds = []
            # Build OOF predictions for each base learner
            for name, base in self.base_defs:
                oof = np.zeros(len(y))
                for tr, te in cv_inner.split(X, y):
                    if name == "rf":
                        m = RandomForest(n_estimators=50, max_depth=6, random_state=self.seed)
                    else:
                        m = clone(base)
                    m.fit(X.iloc[tr], y.iloc[tr])
                    proba = m.predict_proba(X.iloc[te])[:, 1]
                    oof[te] = proba
                oof_preds.append(oof)
                
                if name == "rf":
                    fitted = RandomForest(n_estimators=50, max_depth=6, random_state=self.seed).fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
                else:
                    fitted = clone(base).fit(X, y)
                self.base_models.append(fitted)

            meta_X = np.vstack(oof_preds).T  
            self.meta.fit(meta_X, y)
            self._fitted = True
            return self

        def predict_proba(self, X):
            if not self._fitted:
                raise RuntimeError("Stacking model not fit")
            base_probas = []
            for (name, _), fitted in zip(self.base_defs, self.base_models):
                if name == "rf":
                    proba = fitted.predict_proba(np.asarray(X, dtype=float))[:, 1]
                else:
                    proba = fitted.predict_proba(X)[:, 1]
                base_probas.append(proba)
            meta_X = np.vstack(base_probas).T
            p1 = self.meta.predict_proba(meta_X)[:, 1]
            return np.stack([1 - p1, p1], axis=1)

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    models["Stacking(GB+RF)"] = StackingGBRF(seed=seed, n_splits=k)

    rows = []
    for name, clf in models.items():
        m = evaluate_model(clf, X, y, cv)
        m["model"] = name
        rows.append(m)

    res = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print("\n=== CV Results (mean over folds) ===")
    print(res.to_string(index=False))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv.resolve()}")

if __name__ == "__main__":
    main()
