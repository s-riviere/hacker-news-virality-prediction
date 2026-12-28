import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def _tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.1, 0.9, 81):
        score = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_th = float(th)
    return best_th, best_f1


def _measure_latency_ms(pipeline: Pipeline, X: pd.DataFrame, repeats: int = 5) -> float:
    # Measure batch scoring latency in milliseconds for comparison
    start = time.perf_counter()
    for _ in range(repeats):
        _ = pipeline.predict_proba(X)[:, 1]
    elapsed_ms = ((time.perf_counter() - start) / repeats) * 1000.0
    return float(elapsed_ms)


def train_and_compare(
    input_path: str = "data/processed/hn_features.parquet",
    output_dir: str = "artifacts/models",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, dict[str, float]]:
    df = pd.read_parquet(Path(input_path)).copy()
    df = df.sort_values("created_at_i").reset_index(drop=True)

    target_col = "target_viral"
    drop_cols = {"object_id", "created_at_i", "title", "domain", "points", "num_comments", target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train = df.iloc[:train_end][feature_cols]
    y_train = df.iloc[:train_end][target_col].astype(int).to_numpy()

    X_val = df.iloc[train_end:val_end][feature_cols]
    y_val = df.iloc[train_end:val_end][target_col].astype(int).to_numpy()

    X_test = df.iloc[val_end:][feature_cols]
    y_test = df.iloc[val_end:][target_col].astype(int).to_numpy()

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    candidates: dict[str, Pipeline] = {
        "xgboost": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="aucpr",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        alpha=1e-3,
                        batch_size=256,
                        max_iter=30,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_val_pr = -1.0

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        val_probs = pipeline.predict_proba(X_val)[:, 1]
        test_probs = pipeline.predict_proba(X_test)[:, 1]

        best_th, best_val_f1 = _tune_threshold(y_val, val_probs)
        test_preds = (test_probs >= best_th).astype(int)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        test_pr_auc = float(average_precision_score(y_test, test_probs))

        metrics = {
            "val_pr_auc": val_pr_auc,
            "val_f1": best_val_f1,
            "test_pr_auc": test_pr_auc,
            "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
            "test_f1": float(f1_score(y_test, test_preds, zero_division=0)),
            "best_threshold": best_th,
            "test_batch_latency_ms": _measure_latency_ms(pipeline, X_test),
        }
        results[name] = metrics

        joblib.dump(
            {"pipeline": pipeline, "features": feature_cols, "metrics": metrics},
            out_dir / f"{name}.joblib",
        )

        # Select winner on validation PR-AUC before inspecting final choice
        if val_pr_auc > best_val_pr:
            best_val_pr = val_pr_auc
            best_name = name

    summary = {"best_model": best_name, "models": results}
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Best model (by val_pr_auc): {best_name}")
    for name, m in results.items():
        print(name, {k: round(v, 4) for k, v in m.items()})
    return results


if __name__ == "__main__":
    train_and_compare()
