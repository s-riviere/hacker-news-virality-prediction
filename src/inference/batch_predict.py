import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.hopsworks_io.push_features import connect_hopsworks


def _resolve_model_artifact(models_dir: Path, explicit_path: str | None = None) -> tuple[str, Path]:
    if explicit_path:
        path = Path(explicit_path)
        return path.stem, path

    comparison_path = models_dir / "comparison.json"
    if comparison_path.exists():
        summary = json.loads(comparison_path.read_text(encoding="utf-8"))
        best_name = summary.get("best_model")
        if best_name:
            for candidate_name in (f"{best_name}.joblib", "model.joblib"):
                candidate = models_dir / candidate_name
                if candidate.exists():
                    return str(best_name), candidate

    for fallback_name in ("xgboost", "mlp"):
        candidate = models_dir / f"{fallback_name}.joblib"
        if candidate.exists():
            return fallback_name, candidate

    baseline_path = Path("artifacts/baseline_logreg.joblib")
    if baseline_path.exists():
        return "baseline_logreg", baseline_path

    raise FileNotFoundError("No trained model artifact found.")


def download_model_bundle_from_registry(
    model_name: str = "hn_virality_model",
    model_version: int | None = None,
    download_dir: str = "artifacts/registry_bundle",
) -> tuple[str, Path, Path | None]:
    """Download model bundle and optional TF-IDF vectorizer from Hopsworks Model Registry."""
    project = connect_hopsworks()
    mr = project.get_model_registry()

    if model_version is None:
        versions = mr.get_models(name=model_name)
        if not versions:
            raise ValueError(f"No models found in registry for {model_name}.")
        model_obj = max(versions, key=lambda m: int(m.version))
    else:
        model_obj = mr.get_model(name=model_name, version=model_version)

    local_dir = Path(model_obj.download(download_dir))
    vectorizer_path = local_dir / "tfidf_vectorizer.joblib"
    vectorizer_file = vectorizer_path if vectorizer_path.exists() else None

    joblib_files = sorted(local_dir.glob("*.joblib"))
    model_files = [p for p in joblib_files if p.name != "tfidf_vectorizer.joblib"]
    if not model_files:
        raise FileNotFoundError(f"No model .joblib artifact found in {local_dir}.")

    return str(model_obj.version), model_files[0], vectorizer_file


def score_dataframe_with_bundle(
    df: pd.DataFrame,
    artifact_path: Path,
    model_name: str,
    model_version: str = "local",
    override_threshold: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """Score a feature-aligned DataFrame and return a ranked predictions DataFrame."""
    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    feature_cols: list[str] = bundle["features"]
    threshold = (
        float(override_threshold)
        if override_threshold is not None
        else float(bundle.get("metrics", {}).get("best_threshold", 0.5))
    )

    # Align features so inference never crashes if a column is missing
    X_infer = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col in df.columns:
            X_infer[col] = df[col]
        else:
            X_infer[col] = np.nan

    probs = pipeline.predict_proba(X_infer)[:, 1]
    preds = (probs >= threshold).astype(int)

    keep_cols = [
        c
        for c in ("object_id", "created_at_i", "title", "domain", "url", "points", "num_comments", "target_viral")
        if c in df.columns
    ]
    ranked = df[keep_cols].copy()
    ranked["model_name"] = model_name
    ranked["model_version"] = str(model_version)
    ranked["viral_probability"] = probs
    ranked["predicted_viral"] = preds
    ranked = ranked.sort_values("viral_probability", ascending=False).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    return ranked, threshold


def run_batch_inference(
    input_path: str = "data/processed/hn_features.parquet",
    models_dir: str = "artifacts/models",
    output_dir: str = "artifacts/predictions",
    model_path: str | None = None,
    lookback_hours: int = 24,
    max_rows: int = 500,
) -> Path:
    df = pd.read_parquet(Path(input_path)).copy()
    df = df.sort_values("created_at_i").reset_index(drop=True)

    # Filter to the most recent time window when timestamps are available
    if "created_at_i" in df.columns and len(df) > 0:
        max_ts = int(df["created_at_i"].max())
        cutoff_ts = max_ts - lookback_hours * 3600
        recent_df = df[df["created_at_i"] >= cutoff_ts].copy()
        if recent_df.empty:
            recent_df = df.tail(max_rows).copy()
        elif len(recent_df) > max_rows:
            recent_df = recent_df.tail(max_rows).copy()
    else:
        recent_df = df.tail(max_rows).copy()

    model_name, artifact_path = _resolve_model_artifact(Path(models_dir), model_path)
    ranked, threshold = score_dataframe_with_bundle(
        df=recent_df,
        artifact_path=artifact_path,
        model_name=model_name,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_out = out_dir / "latest_predictions.parquet"
    csv_out = out_dir / "latest_predictions.csv"
    summary_out = out_dir / "latest_summary.json"

    ranked.to_parquet(parquet_out, index=False)
    ranked.to_csv(csv_out, index=False)

    summary = {
        "model_name": model_name,
        "artifact_path": str(artifact_path),
        "threshold": threshold,
        "rows_scored": int(len(ranked)),
        "predicted_viral_count": int(ranked["predicted_viral"].sum()),
        "top_story": ranked.iloc[0]["title"] if len(ranked) > 0 and "title" in ranked.columns else None,
        "top_probability": float(ranked.iloc[0]["viral_probability"]) if len(ranked) > 0 else None,
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Scored {len(ranked)} rows using {model_name} (threshold={threshold:.2f}).")
    print(f"Saved ranking to {parquet_out} and {csv_out}.")
    return parquet_out


if __name__ == "__main__":
    run_batch_inference()
