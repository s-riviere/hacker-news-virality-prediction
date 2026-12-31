import pandas as pd
import joblib
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from src.hopsworks_io.push_features import connect_hopsworks


def load_features_from_hopsworks(fg_name: str = "hn_story_features", fg_version: int = 1) -> pd.DataFrame:
    """Read historical features from Hopsworks Feature Store."""
    project = connect_hopsworks()
    fs = project.get_feature_store()
    fg = fs.get_feature_group(name=fg_name, version=fg_version)
    df = fg.read()
    df.columns = [c.lower() for c in df.columns]
    return df


def train_baseline(
    fg_name: str = "hn_story_features",
    fg_version: int = 1,
    model_output_path: str = "artifacts/baseline_logreg.joblib",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, float]:
    df = load_features_from_hopsworks(fg_name=fg_name, fg_version=fg_version).copy()

    # Enforce strict chronological order before splitting
    df = df.sort_values("created_at_i").reset_index(drop=True)

    target_col = "target_viral"
    drop_cols = {"object_id", "created_at_i", "title", "domain", "points", "num_comments", target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train = df.iloc[:train_end][feature_cols]
    y_train = df.iloc[:train_end][target_col].astype(int)

    X_val = df.iloc[train_end:val_end][feature_cols]
    y_val = df.iloc[train_end:val_end][target_col].astype(int)

    X_test = df.iloc[val_end:][feature_cols]
    y_test = df.iloc[val_end:][target_col].astype(int)

    clf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    test_probs = clf.predict_proba(X_test)[:, 1]

    # Tune threshold on validation set to maximize F1 before touching test
    best_threshold = 0.5
    best_val_f1 = -1.0
    for th in np.linspace(0.1, 0.9, 81):
        score = f1_score(y_val, (val_probs >= th).astype(int), zero_division=0)
        if score > best_val_f1:
            best_val_f1 = score
            best_threshold = float(th)

    test_preds = (test_probs >= best_threshold).astype(int)
    metrics = {
        "val_pr_auc": float(average_precision_score(y_val, val_probs)),
        "test_pr_auc": float(average_precision_score(y_test, test_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
        "test_f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "best_threshold": best_threshold,
    }

    out_path = Path(model_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": clf, "features": feature_cols, "metrics": metrics}, out_path)

    print("Baseline metrics:", {k: round(v, 4) for k, v in metrics.items()})
    return metrics


if __name__ == "__main__":
    train_baseline()
