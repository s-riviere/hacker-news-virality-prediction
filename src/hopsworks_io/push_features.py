import os
import pandas as pd
import hopsworks
from dotenv import load_dotenv

load_dotenv()


def connect_hopsworks():
    """Authenticate and return the Hopsworks project handle."""
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST") or None

    if not api_key or not project_name:
        raise ValueError("Missing HOPSWORKS_API_KEY or HOPSWORKS_PROJECT.")

    return hopsworks.login(
        host=host,
        project=project_name,
        api_key_value=api_key,
        engine="python",
    )


def push_feature_group(
    features_path: str = "data/processed/hn_features.parquet",
    fg_name: str = "hn_story_features",
    fg_version: int = 1,
    primary_key: list[str] | None = None,
    event_time: str = "created_at_i",
    batch_size: int = 5000,
):
    """Load processed HN features and insert them into Hopsworks in batches."""
    if primary_key is None:
        primary_key = ["object_id"]

    df = pd.read_parquet(features_path).copy()

    # Ensure primary key and event_time have valid types and no nulls/duplicates
    df[event_time] = df[event_time].astype("int64")
    df["object_id"] = df["object_id"].astype(str)
    df = df.drop_duplicates(subset=primary_key).dropna(subset=primary_key + [event_time])

    # Lowercase column names to satisfy Hopsworks naming conventions
    df.columns = [col.lower() for col in df.columns]

    project = connect_hopsworks()
    fs = project.get_feature_store()

    fg = fs.get_or_create_feature_group(
        name=fg_name,
        version=fg_version,
        primary_key=primary_key,
        event_time=event_time,
        online_enabled=False,
        description="Static 90-day Hacker News story features built at submission time",
    )

    total_rows = len(df)
    for start in range(0, total_rows, batch_size):
        batch = df.iloc[start : start + batch_size]
        fg.insert(batch, write_options={"wait_for_job": True})
        print(
            f"Inserted batch {start}-{start + len(batch)} / {total_rows} "
            f"into {fg_name} (v{fg_version})."
        )

    return fg


def upsert_dataframe(
    df: pd.DataFrame,
    fg_name: str,
    fg_version: int = 1,
    primary_key: list[str] | None = None,
    event_time: str = "created_at_i",
    description: str = "",
    batch_size: int = 5000,
    online_enabled: bool = False,
):
    """Normalize types, deduplicate, and upsert a DataFrame into a Hopsworks Feature Group."""
    if primary_key is None:
        primary_key = ["object_id"]

    if df.empty:
        return None

    clean_df = df.copy()
    clean_df.columns = [col.lower() for col in clean_df.columns]
    clean_df["object_id"] = clean_df["object_id"].astype(str)
    clean_df[event_time] = clean_df[event_time].astype("int64")
    clean_df = clean_df.drop_duplicates(subset=primary_key).dropna(
        subset=primary_key + [event_time]
    )

    project = connect_hopsworks()
    fs = project.get_feature_store()

    fg = fs.get_or_create_feature_group(
        name=fg_name,
        version=fg_version,
        primary_key=primary_key,
        event_time=event_time,
        online_enabled=online_enabled,
        description=description,
    )

    total_rows = len(clean_df)
    for start in range(0, total_rows, batch_size):
        batch = clean_df.iloc[start : start + batch_size]
        fg.insert(batch, write_options={"wait_for_job": True})
        print(
            f"Upserted batch {start}-{start + len(batch)} / {total_rows} "
            f"into {fg_name} (v{fg_version})."
        )

    return fg



if __name__ == "__main__":
    push_feature_group()
