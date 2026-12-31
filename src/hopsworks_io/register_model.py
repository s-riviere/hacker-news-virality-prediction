import json
import shutil
import tempfile
from pathlib import Path
from src.hopsworks_io.push_features import connect_hopsworks


def register_best_model(
    models_dir: str = "artifacts/models",
    comparison_path: str = "artifacts/models/comparison.json",
    model_name: str = "hn_virality_model",
    model_key: str | None = None,
):
    """Register the best trained model, TF-IDF vectorizer, and metrics in Hopsworks."""
    comp_file = Path(comparison_path)
    if not comp_file.exists():
        raise FileNotFoundError(f"Comparison file not found: {comp_file}")

    data = json.loads(comp_file.read_text(encoding="utf-8"))
    models_map = data.get("models", data)
    best_name = model_key or data.get("best_model")
    if not best_name or best_name not in models_map:
        raise ValueError(f"Unable to resolve best model key from {comp_file}.")

    model_file = Path(models_dir) / f"{best_name}.joblib"
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    vectorizer_file = Path(models_dir) / "tfidf_vectorizer.joblib"
    if not vectorizer_file.exists():
        raise FileNotFoundError(f"TF-IDF vectorizer not found: {vectorizer_file}")

    raw_metrics = models_map[best_name]
    metrics = {
        k: float(v)
        for k, v in raw_metrics.items()
        if isinstance(v, (int, float))
    }

    project = connect_hopsworks()
    mr = project.get_model_registry()

    with tempfile.TemporaryDirectory() as tmp_dir:
        bundle_dir = Path(tmp_dir) / "model_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_file, bundle_dir / model_file.name)
        shutil.copy2(vectorizer_file, bundle_dir / vectorizer_file.name)

        model = mr.python.create_model(
            name=model_name,
            metrics=metrics,
            description=f"Hacker News virality classifier ({best_name}) with persisted TF-IDF",
        )
        model.save(str(bundle_dir), keep_original_files=True)

    print(
        f"Registered {model_name} (v{model.version}, winner={best_name}) "
        f"with metrics: {metrics}"
    )
    return model


if __name__ == "__main__":
    register_best_model()
