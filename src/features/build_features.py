from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_domain(url: str | None) -> str:
    if not url or not isinstance(url, str):
        return "none"
    # Normalize hostnames to avoid splitting subdomains into noise
    netloc = urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc or "none"


def build_features(
    input_path: str = "data/raw/hn_90d.parquet",
    output_path: str = "data/processed/hn_features.parquet",
    target_threshold: int = 100,
    tfidf_max_features: int = 64,
) -> Path:
    df = pd.read_parquet(input_path).copy()

    # Keep only stories old enough to have mature scores
    max_ts = int(df["created_at_i"].max())
    df = df[df["created_at_i"] <= max_ts - 86400].copy()
    df = df.sort_values("created_at_i").reset_index(drop=True)

    df["points"] = df["points"].fillna(0)
    df["num_comments"] = df["num_comments"].fillna(0)
    df["title"] = df["title"].fillna("")
    df["domain"] = df["url"].map(extract_domain)

    # Target definition chosen for V1
    df["target_viral"] = (df["points"] >= target_threshold).astype(int)

    # Submission-time temporal and title features
    created_dt = pd.to_datetime(df["created_at_i"], unit="s", utc=True)
    df["hour_of_day"] = created_dt.dt.hour
    df["day_of_week"] = created_dt.dt.dayofweek
    df["title_len"] = df["title"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["is_show_hn"] = df["title"].str.startswith("Show HN", na=False).astype(int)
    df["is_ask_hn"] = df["title"].str.startswith("Ask HN", na=False).astype(int)
    df["is_tell_hn"] = df["title"].str.startswith("Tell HN", na=False).astype(int)

    # Strictly causal domain statistics (shifted to prevent leakage from current row)
    domain_group = df.groupby("domain")["target_viral"]
    df["domain_prior_count"] = domain_group.cumcount()
    prior_sum = domain_group.cumsum() - df["target_viral"]
    df["domain_prior_viral_rate"] = np.where(
        df["domain_prior_count"] > 0,
        prior_sum / df["domain_prior_count"],
        0.0,
    )

    # Compact TF-IDF features (fit on first 70% chronologically as a V1 guard; refine in training)
    train_cutoff = int(len(df) * 0.7)
    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    vectorizer.fit(df.loc[: train_cutoff - 1, "title"])
    tfidf_matrix = vectorizer.transform(df["title"]).toarray()
    tfidf_cols = [f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])]
    tfidf_df = pd.DataFrame(tfidf_matrix, columns=tfidf_cols, index=df.index)

    keep_cols = [
        "object_id",
        "created_at_i",
        "title",
        "domain",
        "points",
        "num_comments",
        "target_viral",
        "hour_of_day",
        "day_of_week",
        "title_len",
        "title_word_count",
        "is_show_hn",
        "is_ask_hn",
        "is_tell_hn",
        "domain_prior_count",
        "domain_prior_viral_rate",
    ]
    out_df = pd.concat([df[keep_cols], tfidf_df], axis=1)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"Saved {len(out_df)} rows with {out_df.shape[1]} columns to {out_path}")
    return out_path


if __name__ == "__main__":
    build_features()
