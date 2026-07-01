# Predictive Analytics for Social Media Engagement: Identifying Viral Content Patterns

A federated and cross-market study on the YouTube Trending Video corpus (US, GB, CA), predicting virality from pre-publication and early-access signals using classical ML, federated learning, and stacked ensembles.

**Authors:** Hanzlah Hassan (23i-0085), Saim Ali Abbasi (23i-2065), Adam Afridi (23i-0055), Shahmir Asif (22i-0556) — Dept. of AI, FAST-NUCES

## Overview

A video is labeled **viral** if its peak view count lands in the top 10% within its country × category group. Using 34,050 deduplicated videos from the DataSnaek YouTube Trending dataset (late 2017–mid 2018, US/GB/CA), this project runs a six-stage pipeline: feature engineering → target definition → model training with imbalance handling → federated cross-country training → stacked ensembling → evaluation — going well beyond the standard SMOTE + tree-ensemble approach used in prior work on this dataset.

Six controlled experiments probe questions prior studies skip:
1. **Leakage check** — remove all first-day engagement metrics and re-run the full model suite
2. **NLP features** — TF-IDF vectors (400-dim) from titles, tags, descriptions
3. **Cross-country transfer** — 3×3 grid training/testing across US, GB, CA
4. **Temporal validation** — chronological split vs. random split, to detect concept drift
5. **Federated learning** — FedAvg and FedProx (μ=0.1, μ=1.0) with each country as an independent node
6. **Stacking ensemble** — Logistic Regression + Random Forest + XGBoost → logistic meta-learner

## Key Results

| Setup | F1 | ROC-AUC |
|---|---|---|
| XGBoost, early-access features only, no rebalancing | **0.771** | **0.971** |
| Same, but first-day engagement metrics removed (leakage check) | 0.453 | — |
| FedProx (μ=0.1), federated across US/GB/CA | — | 0.930 |
| Stacking ensemble (LR + RF + XGBoost → meta-learner) | 0.765 | — |
| Temporal (chronological) split vs. random split | −0.010 F1 drop | — |

Removing first-day engagement signals causes F1 to collapse from 0.771 to 0.453 — most of the apparent predictive power in prior studies comes from signals only available *after* a video is already trending, not from pre-publication features. FedProx preserves competitive performance (ROC-AUC 0.930) while keeping each country's data local. Performance drifts only modestly (F1 −0.010) under a strict chronological split, indicating patterns shift gradually but detectably over the 7-month window.

## Repository Structure

````
.
├── src/                    # Pipeline code — feature engineering, models, imbalance handling,
│                            # federated training (FedAvg/FedProx), stacking ensemble, evaluation
├── dashboard/               # Interactive results dashboard
├── figures/                  # Plots — EDA, correlation structure, temporal patterns, results
├── eda_summary.json           # Exploratory data analysis output
├── results_summary.csv         # Full experiment results across all 6 novelties
├── requirements.txt
└── README.md
````

## Dataset

[DataSnaek YouTube Trending Video dataset](https://www.kaggle.com/datasets/datasnaek/youtube-new) (Kaggle), filtered to US/GB/CA, late 2017–mid 2018. Deduplicated to one row per video (34,050 total: 24,427 CA, 6,351 US, 3,272 GB), using earliest trending date for static attributes and peak values for engagement metrics. Not included in this repo — see `src/` for the data loading/preprocessing scripts, or download directly from Kaggle.

## Setup

````bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
````

## Usage

````bash
# Run the full pipeline (feature engineering → training → evaluation)
python src/main.py

# Individual experiments (adjust to your actual script names in src/)
python src/train_baseline.py           # Model grid × imbalance strategies
python src/train_leakage_check.py       # Novelty: remove first-day engagement features
python src/train_nlp_features.py         # Novelty: TF-IDF title/tag/description features
python src/train_cross_country.py         # Novelty: 3x3 country transfer grid
python src/train_temporal_split.py         # Novelty: chronological vs. random split
python src/train_federated.py               # Novelty: FedAvg / FedProx across countries
python src/train_stacking.py                 # Novelty: stacked ensemble meta-learner

# Dashboard
cd dashboard && <run command>
````

## Methodology Summary

- **Target:** top 10% of max_views within each country × category_id group (10.06% overall positive rate)
- **Feature sets:** base (temporal, title/tag/description stats, toggles, category/country one-hot, `channel_prior`), preview (+ log-scaled first-day engagement), nlp (+ TF-IDF), full (preview + nlp)
- **Models:** Logistic Regression, Decision Tree (depth 12), Bernoulli Naive Bayes, Random Forest (300 trees), XGBoost (400 rounds, depth 6, lr 0.08, subsample 0.85)
- **Imbalance handling** (RF/XGBoost only): none, SMOTE (within-fold), random undersampling, class-weighting
- **Federated learning:** FedAvg + FedProx (μ=0.1, μ=1.0), logistic regression, 10 communication rounds × 50 local epochs, lr 0.05, per-node class weighting
- **Evaluation:** 80/20 stratified split (seed 42) for standard experiments; chronological 75/25 split for the temporal novelty; 5-fold CV for hyperparameter tuning. Primary metrics: F1, PR-AUC (given 10% base rate); also accuracy, precision, recall, ROC-AUC, and a custom cost-weighted score (5x penalty on missed detections vs. false alarms)

## Limitations

- Country coverage skews heavily toward Canada (24,427 of 34,050 videos) — cross-country comparisons should be read with that imbalance in mind
- Single-language (English) dataset; findings may not generalize to non-English markets
- FedProx/FedAvg simulated with 3 nodes (one per country), not a true distributed deployment
- `channel_prior` feature construction avoids future leakage by design but depends on sufficient per-channel history, which is sparse for new channels
