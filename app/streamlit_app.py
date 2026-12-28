import json
from pathlib import Path
import pandas as pd
import streamlit as st

PREDICTIONS_PATH = Path("artifacts/predictions/latest_predictions.parquet")
SUMMARY_PATH = Path("artifacts/predictions/latest_summary.json")


def load_data() -> tuple[pd.DataFrame, dict]:
    if not PREDICTIONS_PATH.exists():
        return pd.DataFrame(), {}
    df = pd.read_parquet(PREDICTIONS_PATH).copy()
    summary = {}
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return df, summary


def main() -> None:
    st.set_page_config(page_title="HN Virality Predictor", layout="wide")
    st.title("Hacker News Story Virality Prediction")

    df, summary = load_data()
    if df.empty:
        st.warning("Aucune prédiction trouvée. Lance d'abord `python src/inference/batch_predict.py`.")
        return

    # KPI summary row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Modèle actif", summary.get("model_name", "—"))
    col2.metric("Posts scorés", summary.get("rows_scored", len(df)))
    col3.metric("Prédits viraux", summary.get("predicted_viral_count", 0))
    col4.metric("Seuil", f"{summary.get('threshold', 0.5):.2f}")

    # Ranking table
    st.subheader("Top stories prédites")
    top_n = st.slider("Nombre d'articles affichés", min_value=5, max_value=min(100, len(df)), value=min(25, len(df)))
    display_cols = [
        c
        for c in ("rank", "title", "domain", "viral_probability", "predicted_viral", "points", "target_viral")
        if c in df.columns
    ]
    st.dataframe(
        df[display_cols].head(top_n),
        use_container_width=True,
        hide_index=True,
    )

    # Past predictions vs realized outcomes (when ground truth is present)
    if "target_viral" in df.columns and "predicted_viral" in df.columns:
        st.subheader("Comparaison prédictions vs réalité")
        eval_df = df.dropna(subset=["target_viral"]).copy()
        if not eval_df.empty:
            confusion = pd.crosstab(
                eval_df["target_viral"].astype(int),
                eval_df["predicted_viral"].astype(int),
                rownames=["Réel (target_viral)"],
                colnames=["Prédit (predicted_viral)"],
            )
            st.write("Matrice de confusion sur le lot courant :")
            st.dataframe(confusion)


if __name__ == "__main__":
    main()
