from datetime import datetime, timedelta, timezone
import os
import time
import joblib
import pandas as pd
import requests
from src.features.feature_pipeline import (
    MATURITY_HOURS,
    apply_domain_prior_lookup,
    build_domain_prior_lookup,
    extract_base_features,
    transform_tfidf,
)
from src.hopsworks_io.predictions_fg import push_predictions
from src.hopsworks_io.push_features import connect_hopsworks, upsert_dataframe
from src.inference.batch_predict import (
    download_model_bundle_from_registry,
    score_dataframe_with_bundle,
)
from src.ingestion.backfill import fetch_window

ALGOLIA_ITEM_URL = "https://hn.algolia.com/api/v1/items/{object_id}"
TARGET_THRESHOLD = int(os.getenv("TARGET_THRESHOLD", "100"))
MODEL_NAME = os.getenv("MODEL_NAME", "hn_virality_model")


def _fetch_recent_stories(maturity_hours: int) -> pd.DataFrame:
    """Fetch stories created within the last maturity_hours window from Algolia."""
    now = datetime.now(timezone.utc)
    start_ts = int((now - timedelta(hours=maturity_hours)).timestamp())
    end_ts = int(now.timestamp())
    rows = fetch_window(start_ts=start_ts, end_ts=end_ts)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset=["object_id"])
    df["object_id"] = df["object_id"].astype(str)
    return df


def _fetch_item_scores(object_ids: list[str], pause_s: float = 0.1) -> dict[str, dict]:
    """Re-fetch current points and comment counts for mature stories."""
    results: dict[str, dict] = {}
    for oid in object_ids:
        resp = requests.get(ALGOLIA_ITEM_URL.format(object_id=oid), timeout=20)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        payload = resp.json()
        results[str(oid)] = {
            "points": payload.get("points") or 0,
            "num_comments": payload.get("children_count") or len(payload.get("children", [])),
        }
        time.sleep(pause_s)
    return results


def run_daily_job(
    maturity_hours: int = MATURITY_HOURS,
    fg_features_name: str = "hn_story_features",
    fg_features_version: int = 1,
    fg_predictions_name: str = "hn_predictions",
    fg_predictions_version: int = 1,
) -> None:
    """Run daily ingestion, scoring of recent stories, and ground-truth upsert for mature ones."""
    now_ts = int(datetime.now(timezone.utc).timestamp())
    cutoff_ts = now_ts - maturity_hours * 3600

    project = connect_hopsworks()
    fs = project.get_feature_store()

    history_fg = fs.get_feature_group(name=fg_features_name, version=fg_features_version)
    history_df = history_fg.read()
    history_df.columns = [c.lower() for c in history_df.columns]
    history_df["object_id"] = history_df["object_id"].astype(str)

    # 1. Score unseen recent stories (< MATURITY_HOURS)
    recent_raw = _fetch_recent_stories(maturity_hours=maturity_hours)
    if not recent_raw.empty:
        try:
            preds_fg = fs.get_feature_group(name=fg_predictions_name, version=fg_predictions_version)
            existing_preds = preds_fg.read()[["object_id"]]
            seen_ids = set(existing_preds["object_id"].astype(str))
        except Exception:
            seen_ids = set()

        new_stories = recent_raw[~recent_raw["object_id"].isin(seen_ids)].copy()
        if not new_stories.empty:
            model_version, model_file, vectorizer_file = download_model_bundle_from_registry(
                model_name=MODEL_NAME
            )
            bundle = joblib.load(model_file)
            threshold = float(bundle.get("metrics", {}).get("best_threshold", 0.5))

            base_df = extract_base_features(new_stories)
            prior_lookup = build_domain_prior_lookup(history_df)
            feat_df = apply_domain_prior_lookup(base_df, prior_lookup)

            if vectorizer_file is not None:
                vectorizer = joblib.load(vectorizer_file)
                tfidf_df = transform_tfidf(feat_df["title"], vectorizer)
                feat_df = pd.concat([feat_df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)

            ranked, used_threshold = score_dataframe_with_bundle(
                df=feat_df,
                artifact_path=model_file,
                model_name=MODEL_NAME,
                model_version=model_version,
                override_threshold=threshold,
            )
            push_predictions(
                predictions_df=ranked,
                model_name=MODEL_NAME,
                model_version=model_version,
                threshold=used_threshold,
                fg_name=fg_predictions_name,
                fg_version=fg_predictions_version,
            )
            print(f"Scored and pushed {len(ranked)} new stories.")
        else:
            print("No unseen recent stories to score.")
    else:
        print("No recent stories fetched from Algolia.")

    # 2. Refresh ground truth for mature stories (>= MATURITY_HOURS)
    try:
        preds_fg = fs.get_feature_group(name=fg_predictions_name, version=fg_predictions_version)
        preds_df = preds_fg.read()
        preds_df.columns = [c.lower() for c in preds_df.columns]
        preds_df["object_id"] = preds_df["object_id"].astype(str)
    except Exception:
        preds_df = pd.DataFrame()

    if not preds_df.empty:
        mature_preds = preds_df[preds_df["created_at_i"] <= cutoff_ts].copy()
        already_labeled = set(history_df["object_id"].astype(str))
        to_label = mature_preds[~mature_preds["object_id"].isin(already_labeled)].copy()

        if not to_label.empty:
            ids = to_label["object_id"].tolist()
            scores_map = _fetch_item_scores(ids)
            if scores_map:
                base_mature = extract_base_features(to_label)
                prior_lookup = build_domain_prior_lookup(history_df)
                feat_mature = apply_domain_prior_lookup(base_mature, prior_lookup)

                feat_mature["points"] = feat_mature["object_id"].map(
                    lambda oid: scores_map.get(oid, {}).get("points", 0)
                )
                feat_mature["num_comments"] = feat_mature["object_id"].map(
                    lambda oid: scores_map.get(oid, {}).get("num_comments", 0)
                )
                feat_mature["target_viral"] = (feat_mature["points"] >= TARGET_THRESHOLD).astype(int)

                # Align columns with existing hn_story_features schema
                aligned_cols = [c for c in history_df.columns if c in feat_mature.columns]
                upsert_dataframe(
                    df=feat_mature[aligned_cols],
                    fg_name=fg_features_name,
                    fg_version=fg_features_version,
                    primary_key=["object_id"],
                    event_time="created_at_i",
                    description="Hacker News story features updated daily with mature ground truth",
                )
                print(f"Upserted ground truth for {len(feat_mature)} mature stories.")
        else:
            print("No mature unlabeled stories to refresh.")


if __name__ == "__main__":
    run_daily_job()
