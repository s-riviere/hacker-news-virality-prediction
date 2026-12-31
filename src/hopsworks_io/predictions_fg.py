from datetime import datetime, timezone
import pandas as pd
from src.hopsworks_io.push_features import upsert_dataframe

PREDICTIONS_FG_NAME = "hn_predictions"
PREDICTIONS_FG_VERSION = 1
PREDICTIONS_PRIMARY_KEY = ["object_id"]
PREDICTIONS_EVENT_TIME = "created_at_i"


def push_predictions(
    predictions_df: pd.DataFrame,
    model_name: str,
    model_version: int | str,
    threshold: float,
    fg_name: str = PREDICTIONS_FG_NAME,
    fg_version: int = PREDICTIONS_FG_VERSION,
    batch_size: int = 5000,
):
    """Prepare and upsert batch virality predictions into Hopsworks."""
    if predictions_df.empty:
        print("No predictions to push.")
        return None

    df = predictions_df.copy()
    df["model_name"] = str(model_name)
    df["model_version"] = str(model_version)
    df["threshold"] = float(threshold)
    df["predicted_at_i"] = int(datetime.now(timezone.utc).timestamp())

    if "url" not in df.columns:
        df["url"] = ""
    df["url"] = df["url"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    df["domain"] = df["domain"].fillna("none").astype(str)

    expected_cols = [
        "object_id",
        "created_at_i",
        "predicted_at_i",
        "title",
        "domain",
        "url",
        "model_name",
        "model_version",
        "viral_probability",
        "predicted_viral",
        "threshold",
        "rank",
    ]
    keep_cols = [c for c in expected_cols if c in df.columns]

    return upsert_dataframe(
        df=df[keep_cols],
        fg_name=fg_name,
        fg_version=fg_version,
        primary_key=PREDICTIONS_PRIMARY_KEY,
        event_time=PREDICTIONS_EVENT_TIME,
        description="Daily Hacker News virality predictions keyed by object_id",
        batch_size=batch_size,
    )
