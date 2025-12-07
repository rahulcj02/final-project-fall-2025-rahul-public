# student_project/student_project.py
"""
Student starter (broken by design) for CS5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter
# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None, prefer_full=False):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    root = Path(__file__).resolve().parents[1]
    candidates = []
    if path is not None:
        p = Path(path)
        candidates.append((root / p) if not p.is_absolute() else p)
    candidates.extend([
        root / "student-mat-mini.csv",
        root / "datasets" / "student-mat-mini.csv",
        root / ("student-mat.csv" if prefer_full else "student-mat-mini.csv"),
        root / "datasets" / ("student-mat.csv" if prefer_full else "student-mat-mini.csv"),
        root / "datasets" / "student-mat.csv",
        root / "student-mat.csv",
    ])

    last_err = None
    for p in candidates:
        try:
            if not p.exists():
                continue
            df = pd.read_csv(p, sep=None, engine="python")
            if {"G1", "G2", "G3"}.issubset(df.columns):
                return df
        except Exception as e:
            last_err = e
            continue

    raise FileNotFoundError(
        f"Could not load dataset from expected paths. Last error: {last_err}"
    )


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    num = df.select_dtypes(include=[np.number])
    return num.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    from sklearn.preprocessing import MinMaxScaler  
    df = df.copy()

    if "G3" not in df.columns:
        raise ValueError("G3 not found in dataset")

    # Target
    df["at_risk"] = (df["G3"] < 10).astype(int)

    # Drop grade columns from features to prevent leakage
    drop_cols = [c for c in ["G1", "G2", "G3"] if c in df.columns]
    feature_df = df.drop(columns=drop_cols, errors="ignore")

    # Separate target
    y = feature_df["at_risk"].astype(int)
    X = feature_df.drop(columns=["at_risk"])

    # Identify dtypes
    cat_cols = list(X.select_dtypes(include=["object"]).columns)
    num_cols = list(X.select_dtypes(include=[np.number]).columns)

    # Impute numeric with median
    if num_cols:
        for c in num_cols:
            X[c] = X[c].fillna(X[c].median())

    # Impute categoricals with mode, then one-hot encode
    if cat_cols:
        for c in cat_cols:
            mode_val = X[c].mode(dropna=True)
            fill = mode_val.iloc[0] if not mode_val.empty else "unknown"
            X[c] = X[c].fillna(fill)
        X = pd.get_dummies(X, columns=cat_cols, drop_first=False)

    # Ensure no object columns remain
    if not X.select_dtypes(include=["object"]).empty:
        raise TypeError("Categorical columns not fully encoded to numeric.")

    # Scale all feature columns to [0,1]
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X.values),
        columns=list(X.columns),
        index=X.index,
    )

    # Reattach target (as int)
    X_scaled["at_risk"] = y.values
    return X_scaled


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import FunctionTransformer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    preprocessor = FunctionTransformer(lambda z: z)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])

    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline requires X_train and y_train.")
    return model.fit(X_train, y_train)


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        def gini(labels):
            if len(labels) == 0:
                return 0.0
            counts = np.bincount(labels, minlength=2) / len(labels)
            return 1.0 - np.sum(counts ** 2)

        def majority(labels):
            cnt = Counter(labels)
            if cnt.get(0, 0) == cnt.get(1, 0):
                return 0
            return 1 if cnt.get(1, 0) > cnt.get(0, 0) else 0

        def best_split(x, t):
            n, d = x.shape
            base = gini(t)
            best_gain, best_j, best_thr = 0.0, None, None
            for j in range(d):
                vals = np.unique(x[:, j])
                if len(vals) <= 1:
                    continue
                thrs = (vals[:-1] + vals[1:]) / 2.0
                for thr in thrs:
                    left = x[:, j] <= thr
                    right = ~left
                    if not left.any() or not right.any():
                        continue
                    g = (left.sum()/n) * gini(t[left]) + (right.sum()/n) * gini(t[right])
                    gain = base - g
                    if gain > best_gain:
                        best_gain, best_j, best_thr = gain, j, float(thr)
            return best_j, best_thr, best_gain

        def build(x, t, depth):
            # stopping conditions
            if len(t) == 0:
                return {"leaf": True, "value": 0}
            if self.max_depth is not None and depth >= self.max_depth:
                return {"leaf": True, "value": majority(t)}
            if gini(t) == 0.0:
                return {"leaf": True, "value": int(t[0])}

            j, thr, gain = best_split(x, t)
            if j is None or gain <= 1e-12:
                return {"leaf": True, "value": majority(t)}
            left_idx = x[:, j] <= thr
            right_idx = ~left_idx
            left = build(x[left_idx], t[left_idx], depth + 1)
            right = build(x[right_idx], t[right_idx], depth + 1)
            return {"leaf": False, "feature": j, "threshold": thr, "left": left, "right": right}

        self.tree = build(X, y, depth=0)
        return self

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise RuntimeError("DecisionTree not fit")
        X = np.asarray(X, dtype=float)

        def pred_one(node, row):
            while not node["leaf"]:
                j = node["feature"]
                thr = node["threshold"]
                node = node["left"] if row[j] <= thr else node["right"]
            return int(node["value"])

        return np.array([pred_one(self.tree, r) for r in X], dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        n = len(X)
        m = self.sample_size if (self.sample_size is not None and self.sample_size > 0) else n

        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for i in range(self.n_estimators):
            idx = rng.choice(n, size=m, replace=True)
            Xt, yt = X[idx], y[idx]
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(Xt, yt)
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        if not self.trees:
            raise RuntimeError("RandomForest not fit")
        X = np.asarray(X, dtype=float)
        preds = np.stack([t.predict(X) for t in self.trees], axis=1)  
        # majority vote; tie → 0
        votes0 = (preds == 0).sum(axis=1)
        votes1 = preds.shape[1] - votes0
        return (votes1 > votes0).astype(int)

    def predict_proba(self, X):
        """
        Return class probabilities averaged across trees.
        Needed for ensembling/fusion in Phase 2.
        """
        if not self.trees:
            raise RuntimeError("RandomForest not fit")
        X = np.asarray(X, dtype=float)
        votes = np.stack([t.predict(X) for t in self.trees], axis=1)  
        p1 = votes.mean(axis=1)
        p0 = 1.0 - p1
        return np.stack([p0, p1], axis=1)
    
    def predict_proba(self, X):
        if not self.trees:
            raise RuntimeError("RandomForest not fit")
        X = np.asarray(X, dtype=float)
        votes = np.stack([t.predict(X) for t in self.trees], axis=1)
        p1 = votes.mean(axis=1)
        p0 = 1.0 - p1
        return np.stack([p0, p1], axis=1)
