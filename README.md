# Airline Twitter Sentiment Analysis Using Machine Learning

## Overview

This project builds a supervised NLP pipeline to classify tweets about six major U.S. airlines as **negative**, **neutral**, or **positive**. The aim is to help airlines monitor brand perception, detect service issues early, and allocate customer support more effectively.

* **Dataset:** [Twitter US Airline Sentiment (Kaggle)](https://www.kaggle.com/crowdflower/twitter-airline-sentiment)
* **Total tweets:** 14,640
* **Classes:** negative (9,178), neutral (3,099), positive (2,363)

---

## Problem Statement

Airlines receive large volumes of public feedback on Twitter. Manual review is slow and inconsistent. We therefore train and evaluate machine learning models that can **automatically classify tweet sentiment in near real time**.

---

## Data & Preprocessing

* **Source columns used:** `tweet_id`, `airline_sentiment`, `airline`, `retweet_count`, `text`, `tweet_created`
* **Dropped (mostly missing/auxiliary):** `negativereason_confidence`, `airline_sentiment_gold`, `negativereason_gold`, `tweet_coord`, `tweet_location`, `user_timezone`
* **Text cleaning:** lowercasing, URL removal, @mentions/#hashtags removal, digit & punctuation stripping, whitespace normalization
* **Vectorization:** **TF-IDF** with English stopwords, `max_features=5000`
* **Split:** Stratified train/test = 70/30

---

## Models & Training

We evaluate two standard text classifiers:

1. **Multinomial Naive Bayes**
2. **Logistic Regression** (multinomial, `lbfgs`, tuned via GridSearchCV)

Both are trained on the TF-IDF features. Evaluation uses **accuracy**, **precision/recall/F1 (per class & macro)**, **confusion matrices**, **multiclass ROC (OvR)**, **RMSE** on argmax labels, and **McNemar’s test** for paired comparison.

---

## Results

### Multinomial Naive Bayes

* **Accuracy:** \~**71.5%**
* **Profile:** Very high **recall for negative** tweets (≈99%), but under-detects **neutral** (≈21% recall) and **positive** (≈33% recall).
* **Interpretation:** Strong at surfacing complaints, biased toward the majority class.

### Logistic Regression (best tuned)

* **Accuracy:** \~**75.7–76.3%** (depending on run; pipeline ≈75.7%)
* **Macro F1:** \~**0.67**
* **RMSE (argmax):** \~**0.627** (better than NB’s \~0.767)
* **Profile:** Balanced performance across **negative (≈87% recall)**, **neutral (≈53%)**, and **positive (≈61%)**.

### Statistical Significance

* **McNemar’s test:** χ² ≈ **40.85**, **p < 0.001** → Logistic Regression’s improvements over Naive Bayes are **statistically significant**.

**Takeaway:**
**Logistic Regression** offers the best trade-off across all three classes and is recommended for deployment. **Naive Bayes** remains useful when the sole priority is to maximize recall of negative feedback.

---

## Key Insights

* Class imbalance (negative >> neutral > positive) strongly influences baseline results.
* TF-IDF + linear models work well for short, noisy texts like tweets.
* Even modest hyperparameter tuning materially improves balanced performance.
* Choosing a model depends on business costs: if **missing complaints is costly**, consider NB or adjust LR’s decision thresholds; if **overall balance** matters, deploy LR.

---

## How to Reproduce (condensed)

```bash
# 1) Install
pip install pandas numpy scikit-learn matplotlib seaborn joblib

# 2) Load + clean + vectorize (as in notebook/scripts)
# - read Tweets.csv
# - drop mostly-missing columns
# - clean text
# - TF-IDF(max_features=5000)

# 3) Train
# - Fit MultinomialNB and LogisticRegression (multinomial, lbfgs)
# - Optionally GridSearchCV for LR (C in {0.1, 1, 10})

# 4) Evaluate
# - classification_report, confusion_matrix, macro F1, accuracy
# - multiclass ROC (OvR), RMSE (argmax), McNemar’s test

# 5) Save artifacts (examples)
python - << 'PY'
import joblib
joblib.dump(best_lr, "logistic_sentiment_model.pkl")
joblib.dump(nb_model, "naive_bayes_sentiment_model.pkl")
PY
```

---

## Artifacts

* **Models:**

  * `logistic_sentiment_model.pkl` (recommended)
  * `naive_bayes_sentiment_model.pkl`
* **Optional data store:** `sentiment_db.db` with raw table `sentiment_raw`
* *(Tip: save the entire pipeline—TF-IDF + LR—as one object for simpler inference.)*

---

## Limitations & Future Work

* **Temporal scope:** Tweets are from **Feb 2015** only; language and brand dynamics evolve.
* **Imbalance:** Consider **class weighting**, **threshold tuning**, or **focal loss** (for neural models).
* **Features:** Explore **n-grams**, domain lexicons, and **emoji/emoji-aware** features.
* **Models:** Try **Linear SVM**, **calibrated LR**, or **transformers** (e.g., DistilBERT) for further gains.
* **Explainability:** Add **LIME/SHAP** to surface drivers of predictions for analysts.

---

## References

* Kaggle: *Twitter US Airline Sentiment* (originally CrowdFlower/Figure Eight)
* Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR, 2011

---

**Conclusion:**
A clean TF-IDF + **Logistic Regression** pipeline delivers robust, statistically superior sentiment classification over Naive Bayes for airline tweets, striking a practical balance across negative, neutral, and positive classes suitable for real-time reputation monitoring.
