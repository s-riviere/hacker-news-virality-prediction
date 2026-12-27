# Hacker News Story Virality Prediction

**Abril Farré Garcia | Sébastien Rivière | Izan Torrero Salas**

## 1. Problem Description

Thousands of links and discussions are posted to Hacker News every day, but only a small subset gets enough upvotes to reach the front page. In this project, we aim to build an automated ML pipeline that ingests newly submitted Hacker News posts and predicts whether they will gain traction using information available at submission time, such as the title, domain, and posting time. The system will also monitor prediction accuracy over time by comparing past forecasts against realized upvote counts after a fixed evaluation window.

## 2. Tools

* **Feature Store and Model Registry:** Hopsworks
* **Automation and Scheduling:** GitHub Actions (cron jobs for periodic data ingestion and batch inference)
* **Data Processing and Modeling:** Python, Pandas, Scikit-Learn, XGBoost, and PyTorch or Hugging Face Transformers for lightweight CPU text representations
* **User Interface and Hosting:** Gradio or Streamlit on Hugging Face Spaces

## 3. Data

We will use the public Hacker News Search API maintained by Algolia (`https://hn.algolia.com/api/v1/search_by_date`), which returns structured JSON data without requiring an API key:
* **Historical dataset:** We will run a backfill script to collect several months of past submissions (tens of thousands of posts), retaining metadata such as submission timestamp, title, target URL, domain name, author, and final point count.
* **Ongoing updates:** A scheduled script will fetch newly posted stories periodically to run inference, and re-fetch older posts after a set delay (e.g., 24 hours) to record their realized scores for ongoing evaluation.

## 4. Methodology and Algorithm

We will structure the project around three separate pipelines: feature, training, and batch inference.

* **Feature pipeline:** Based on exploratory analysis, we will define an appropriate traction threshold and engineer temporal features (hour of the day, day of the week), title characteristics (length, structural tags like `Show HN` or `Ask HN`), historical domain statistics, and lightweight text features such as TF-IDF or compact pre-trained embeddings. Processed features will be stored in Hopsworks Feature Groups.
* **Training pipeline:** We will split the dataset chronologically to avoid data leakage and address class imbalance, as most posts receive very few points. We will compare several model families such as a Logistic Regression baseline, XGBoost, and an MLP evaluating them on classification metrics like F1-score, ROC-AUC, and PR-AUC alongside inference latency before registering the best model in Hopsworks.
* **Batch inference and dashboard:** A GitHub Actions workflow will run regularly to score recent submissions and update a web interface ranking the top predicted stories of the day alongside a comparison between past predictions and actual outcomes.
