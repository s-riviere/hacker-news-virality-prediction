import json
from pathlib import Path
from hopsworks_io.push_features import connect_hopsworks


def register_best_model(
    model_path: str = "artifacts/models/xgboost.joblib",
    comparison_path: str = "artifacts/models/comparison.json",
    model_name: str = "hn_virality_model",
    model_key: str | None = None,
):
    """Register the best trained model and its metrics in Hopsworks Model Registry."""
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    metrics = {}
    comp_file = Path(comparison_path)
    if comp_file.exists():
        data = json.loads(comp_file.read_text(encoding="utf-8"))
        # Pick metrics for the specified model key if nested, otherwise use flat dict
        raw_metrics = data.get(model_key, data) if model_key else data
        metrics = {
            k: float(v)
            for k, v in raw_metrics.items()
            if isinstance(v, (int, float))
        }

    project = connect_hopsworks()
    mr = project.get_model_registry()

    model = mr.python.create_model(
        name=model_name,
        metrics=metrics,
        description="Best Hacker News virality classifier (static 90-day dataset)",
    )
    model.save(str(model_file))
    print(f"Registered {model_name} (v{model.version}) from {model_file} with metrics: {metrics}")
    return model


if __name__ == "__main__":
    # Adapt model_path (and model_key if comparison.json is nested per model)
    register_best_model(
        model_path="artifacts/models/xgboost.joblib",
        comparison_path="artifacts/models/comparison.json",
    )
