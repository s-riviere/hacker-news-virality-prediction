import os
from pathlib import Path
from urllib.parse import urlparse
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Configurable maturity window (defaults to 24h)
MATURITY_HOURS = int(os.getenv("MATURITY_HOURS", "24"))


def extract_domain(url: str | None) -> str:
    """Normalize hostname from URL to avoid splitting subdomains into noise."""
    if not url or not isinstance(url, str):
        return "none"
    netloc = urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc or "none"


def extract_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute submission-time temporal, domain, and title features."""
    out = df.copy()

    if "points" in out.columns:
        out["points"] = out["points"].fillna(0)
    if "num_comments" in out.columns:
        out["num_comments"] = out["num_comments"].fillna(0)

    out["title"] = out["title"].fillna("")
    if "url" in out.columns:
        out["domain"] = out["url"].map(extract_domain)
    elif "domain" not in out.columns:
        out["domain"] = "none"

    created_dt = pd.to_datetime(out["created_at_i"], unit="s", utc=True)
    out["hour_of_day"] = created_dt.dt.hour
    out["day_of_week"] = created_dt.dt.dayofweek
    out["title_len"] = out["title"].str.len()
    out["title_word_count"] = out["title"].str.split().str.len()
    out["is_show_hn"] = out["title"].str.startswith("Show HN", na=False).astype(int)
    out["is_ask_hn"] = out["title"].str.startswith("Ask HN", na=False).astype(int)
    out["is_tell_hn"] = out["title"].str.startswith("Tell HN", na=False).astype(int)

    return out


def compute_causal_domain_stats(df: pd.DataFrame, target_col: str = "target_viral") -> pd.DataFrame:
    """Compute strictly causal historical domain stats for training datasets.

    The input DataFrame must be sorted chronologically by created_at_i before calling.
    """
    out = df.sort_values("created_at_i").reset_index(drop=True).copy()
    domain_group = out.groupby("domain")[target_col]
    out["domain_prior_count"] = domain_group.cumcount()
    prior_sum = domain_group.cumsum() - out[target_col]
    out["domain_prior_viral_rate"] = np.where(
        out["domain_prior_count"] > 0,
        prior_sum / out["domain_prior_count"],
        0.0,
    )
    return out


def build_domain_prior_lookup(history_df: pd.DataFrame, target_col: str = "target_viral") -> pd.DataFrame:
    """Aggregate historical Hopsworks data into a domain prior lookup table for inference."""
    stats = (
        history_df.groupby("domain", as_index=False)[target_col]
        .agg(domain_prior_count="count", domain_prior_sum="sum")
    )
    stats["domain_prior_viral_rate"] = np.where(
        stats["domain_prior_count"] > 0,
        stats["domain_prior_sum"] / stats["domain_prior_count"],
        0.0,
    )
    return stats[["domain", "domain_prior_count", "domain_prior_viral_rate"]]


def apply_domain_prior_lookup(df: pd.DataFrame, lookup_df: pd.DataFrame) -> pd.DataFrame:
    """Attach historical domain priors to newly ingested stories during inference."""
    out = df.copy()
    # Drop existing prior columns if present to avoid merge suffixes
    cols_to_drop = [c for c in ("domain_prior_count", "domain_prior_viral_rate") if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    out = out.merge(lookup_df, on="domain", how="left")
    out["domain_prior_count"] = out["domain_prior_count"].fillna(0).astype(int)
    out["domain_prior_viral_rate"] = out["domain_prior_viral_rate"].fillna(0.0).astype(float)
    return out


def fit_transform_tfidf(
    train_titles: pd.Series,
    all_titles: pd.Series,
    max_features: int = 64,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Fit TF-IDF strictly on training titles and transform the full series."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    vectorizer.fit(train_titles.fillna(""))
    tfidf_df = transform_tfidf(all_titles, vectorizer)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(vectorizer, out_path)

    return tfidf_df, vectorizer


def transform_tfidf(titles: pd.Series, vectorizer: TfidfVectorizer) -> pd.DataFrame:
    """Transform story titles using a persisted TfidfVectorizer."""
    matrix = vectorizer.transform(titles.fillna("")).toarray()
    cols = [f"tfidf_{i}" for i in range(matrix.shape[1])]
    return pd.DataFrame(matrix, columns=cols, index=titles.index)


def filter_mature_stories(
    df: pd.DataFrame,
    reference_ts: int | None = None,
    maturity_hours: int = MATURITY_HOURS,
) -> pd.DataFrame:
    """Keep only stories old enough to have mature scores."""
    if df.empty:
        return df.copy()
    ref_ts = int(reference_ts) if reference_ts is not None else int(df["created_at_i"].max())
    cutoff_ts = ref_ts - maturity_hours * 3600
    return df[df["created_at_i"] <= cutoff_ts].copy()
