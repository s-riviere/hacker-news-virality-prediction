import os
from dotenv import load_dotenv
import hopsworks
import pandas as pd
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="HN Virality Monitor",
    layout="wide",
)


@st.cache_resource
def _get_feature_store():
    """Connect to Hopsworks in read-only mode using Space secrets or env vars."""
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST") or None

    if not api_key or not project_name:
        raise RuntimeError("Missing HOPSWORKS_API_KEY or HOPSWORKS_PROJECT.")

    project = hopsworks.login(
        host=host,
        project=project_name,
        api_key_value=api_key,
        engine="python",
    )
    return project.get_feature_store()


@st.cache_data(ttl=3600)
def load_predictions(fg_name: str = "hn_predictions", fg_version: int = 1) -> pd.DataFrame:
    """Load cached daily predictions from Hopsworks."""
    fs = _get_feature_store()
    fg = fs.get_feature_group(name=fg_name, version=fg_version)
    df = fg.read()
    df.columns = [c.lower() for c in df.columns]
    df["object_id"] = df["object_id"].astype(str)
    return df


@st.cache_data(ttl=3600)
def load_story_features(fg_name: str = "hn_story_features", fg_version: int = 1) -> pd.DataFrame:
    """Load cached mature story features and ground-truth labels from Hopsworks."""
    fs = _get_feature_store()
    fg = fs.get_feature_group(name=fg_name, version=fg_version)
    df = fg.read()
    df.columns = [c.lower() for c in df.columns]
    df["object_id"] = df["object_id"].astype(str)
    return df


st.title("Hacker News Virality Monitor (v2)")

try:
    preds_df = load_predictions()
    features_df = load_story_features()
except Exception as exc:
    st.error(f"Failed to load data from Hopsworks: {exc}")
    st.stop()

tab_rankings, tab_eval = st.tabs(["Daily Rankings", "Predictions vs Actuals"])

with tab_rankings:
    if preds_df.empty:
        st.info("No predictions available yet.")
    else:
        ranked = preds_df.sort_values(
            by=["viral_probability", "created_at_i"],
            ascending=[False, False],
        ).reset_index(drop=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Stories Scored", len(ranked))
        col2.metric("Predicted Viral", int(ranked["predicted_viral"].fillna(0).sum()))
        col3.metric("Max Probability", f"{ranked['viral_probability'].max():.2%}")

        min_prob = st.slider("Minimum viral probability", 0.0, 1.0, 0.0, 0.05)
        filtered = ranked[ranked["viral_probability"] >= min_prob].copy()
        filtered["hn_url"] = filtered["object_id"].map(
            lambda oid: f"https://news.ycombinator.com/item?id={oid}"
        )

        display_cols = [
            c
            for c in ("rank", "title", "domain", "viral_probability", "predicted_viral", "model_version", "hn_url")
            if c in filtered.columns
        ]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            column_config={"hn_url": st.column_config.LinkColumn("HN Thread")},
        )

with tab_eval:
    if preds_df.empty or features_df.empty:
        st.info("Not enough data yet to compare predictions against actuals.")
    else:
        label_cols = [c for c in ("object_id", "points", "num_comments", "target_viral") if c in features_df.columns]
        merged = preds_df.merge(
            features_df[label_cols].drop_duplicates(subset=["object_id"]),
            on="object_id",
            how="inner",
        )

        if merged.empty:
            st.info("No mature stories matched between predictions and feature store yet.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Evaluated Stories", len(merged))
            c2.metric("Actual Viral Rate", f"{merged['target_viral'].mean():.2%}")
            c3.metric("Avg Predicted Prob", f"{merged['viral_probability'].mean():.2%}")

            eval_cols = [
                c
                for c in ("object_id", "title", "domain", "viral_probability", "predicted_viral", "points", "target_viral")
                if c in merged.columns
            ]
            st.dataframe(merged[eval_cols], use_container_width=True)
