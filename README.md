# Predicting Bad Customer Reviews: Olist E-Commerce

Can we flag orders that are likely to receive a bad review (1-3 stars) so the
support team could contact those customers first?

**Data:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle).
**Code:** `olist_bad_review.py` (one script, prints every number used below).

**Result in one paragraph:** the models rank bad-review orders better than
chance but not by a wide margin (ROC-AUC about 0.64 for all four models).
That is enough to prioritise: contacting the riskiest 20% of orders reaches
37.9% of all bad reviews (1.9x better than random). It is not enough to
predict individual reviews reliably.

---

## Data

The dataset has 9 tables. The model uses 5 of them: orders, order items,
order payments, order reviews and customers. Products, sellers and
geolocation are not used (they could add product and distance features, see
*Next steps*).

**Preparation**
- Tables with several rows per order (items, payments) were aggregated to one
  row per order **before** merging, so no order is duplicated.
- Orders with several reviews keep only the latest review.
- Only delivered orders with complete delivery timestamps are kept
  (canceled, unavailable and not yet delivered orders are removed).
- **Target:** `review_score <= 3` (bad review).
- **Split:** chronological. The first 80% of orders (by purchase time) are
  used for training and the last 20% for testing.

| | Orders | Share of bad reviews |
|---|---|---|
| Train | 76,657 | 22.2% |
| Test | 19,165 | 16.6% |

**Features (12 before encoding)**

| Group | Features |
|---|---|
| Order | `price`, `freight_value`, `n_items`, `n_sellers` |
| Payment | `payment_value`, `payment_installments`, `n_payments`, `payment_type` (type of the largest payment) |
| Customer | `customer_state` |
| Timing | `time_before_delivery` (purchase to carrier), `time_during_delivery` (carrier to customer), `days_vs_promised` (actual minus promised delivery date, positive = late) |

**Excluded:** review score, review text and dates, IDs and raw timestamps
(they leak the target or identify the order).

All timing features are known only after the order is delivered. The model is
therefore a post-delivery prioritisation tool, not an early warning system.

---

## Models

Logistic regression uses standardised features (scaler fitted on the training
set only). XGBoost uses raw features, so SHAP values stay in days and BRL.
All metrics are computed on the test set.

| Model | ROC-AUC | 95% CI | PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.637 | 0.626-0.649 | 0.323 |
| Logistic Regression (`class_weight='balanced'`) | 0.642 | 0.631-0.653 | 0.321 |
| XGBoost | 0.640 | 0.629-0.652 | 0.352 |
| XGBoost (`scale_pos_weight`) | 0.637 | 0.625-0.649 | 0.345 |

CI = 95% bootstrap interval (1000 resamples of test orders, treated as
independent). PR-AUC of a random model equals the share of bad reviews in the
test set, 0.166, so the models reach roughly twice the random level.

### How to read ROC-AUC

ROC-AUC is the probability that a randomly chosen bad-review order gets a
higher risk score than a randomly chosen good-review order. A random model
gives 0.5, a perfect one gives 1.0. At about 0.64 the model orders such a pair
correctly in roughly 64% of cases: better than chance, but weak as a
stand-alone classifier.

Why the value is modest:

- **The features describe logistics and payments only.** Product quality,
  customer expectations and review text are not in the data, yet they drive
  many 1-3 star reviews.
- **A more complex model did not help.** The four models lie within 0.005
  ROC-AUC of each other. A paired bootstrap on the same resamples gives
  XGBoost minus logistic regression = -0.005 (95% CI -0.015 to +0.003). The
  interval contains 0, so there is no evidence that either is better. The
  limit comes from the features, not from the algorithm.
- **No single feature is strong.** The best single feature, `n_items`, reaches
  ROC-AUC 0.554; the three timing features reach 0.543 to 0.550. Combined, the
  model reaches about 0.64, so the signal is spread over many weak features.
  Single-feature AUC only measures a monotonic ranking, so non-linear effects
  are understated.
- **Timing correlates more than it ranks.** Correlation with the target is
  0.26 for `time_during_delivery` and 0.23 for `days_vs_promised`, higher than
  their single-feature AUC suggests. A possible reason is that the effect is
  concentrated in a minority of very late orders, which influences
  correlation more than ranking. This was not tested directly; the SHAP plot
  below is consistent with it.
- **The evaluation is strict.** A chronological split (train on the past, test
  on later orders) imitates real use. A random split usually gives a more
  optimistic number. The share of bad reviews also fell from 22.2% in
  training to 16.6% in the test period, so the setting is not stationary.
- **The target is noisy.** "1-3 stars" mixes many different reasons for dissatisfaction.

**Why accuracy is not used.** Always predicting "good" gives 83.4% accuracy.
XGBoost at the default 0.5 threshold reaches only 79.2% accuracy (precision
0.36 and recall 0.32 for bad reviews), which is *lower* than the trivial
baseline even though the model is useful for ranking.

---

## What drives bad reviews (SHAP)

![SHAP summary](shap_summary.png)

Features are ranked by mean absolute SHAP value; red points are high feature
values and SHAP values are in log-odds of a bad review. Delivery lateness
(`days_vs_promised`) is the strongest driver by a wide margin: late deliveries
push the predicted risk up strongly (up to about +3.7), while early or on-time
ones lower it by much less (down to about -1.5). It is followed by
`time_during_delivery`, `n_items` and `time_before_delivery`: longer transit,
more items in the order and a slower hand-over to the carrier all raise the risk.

The long right tail of `days_vs_promised` (a minority of very late orders with
large effects, most orders close to zero) is consistent with its low
single-feature AUC despite the top SHAP rank. SHAP describes what the model
uses, not what causes bad reviews.

Correlation with the target (all modelling data): `time_during_delivery` 0.261,
`days_vs_promised` 0.234, `time_before_delivery` 0.138, `n_items` 0.111,
`n_sellers` 0.111, `freight_value` 0.080.

---

## Business use: contact the riskiest orders first

The rule is a ranking, not a probability threshold: score all orders and flag
the top X% with the highest predicted risk (XGBoost with `scale_pos_weight`).
Nothing is tuned on the test set. The test set contains 3,179 bad reviews.

| Flagged share | Orders flagged | Bad reviews caught | Precision | Lift vs random |
|---|---|---|---|---|
| Top 10% | 1,916 | 800 (25.2%) | 41.8% | 2.52x |
| Top 20% | 3,833 | 1,206 (37.9%) | 31.5% | 1.90x |
| Top 30% | 5,750 | 1,516 (47.7%) | 26.4% | 1.59x |

Lift = share of bad reviews caught divided by the share of orders flagged
(random selection gives 1.0x). Precision is the share of flagged orders that
really received a bad review; the baseline is 16.6%.

Trade-off: even in the top 10%, 58% of flagged orders do not get a bad review,
so any outreach has to be cheap for this to pay off.

---

## Limitations

- **Modest signal.** ROC-AUC is about 0.64 (95% CI 0.63 to 0.65); the model is a
  prioritisation tool, not a precise predictor.
- **Information arrives late.** The strongest features are known only after
  delivery, so the model cannot prevent the delay itself.
- **Time drift.** The bad-review share dropped from 22.2% (train) to 16.6%
  (test). `scale_pos_weight` was computed on the training share, so predicted
  probabilities are not calibrated and are used only for ranking.
- **Evaluation.** One chronological split with bootstrap intervals that treat
  orders as independent; no cross-validation or hyperparameter tuning.
- **No text.** Review comments were not used; they would be a separate NLP task.

## Next steps

- Add distance between customer and seller (geolocation + sellers tables) and
  product features (weight, volume, category).
- Build a second model that uses only information available at dispatch time
  to see how much can be predicted before delivery.
- Time-based cross-validation and hyperparameter tuning.

---

## How to run

```bash
pip install -r requirements.txt
# download the CSV files from Kaggle into ./data
python olist_bad_review.py
```

In Google Colab set the folder first, for example
`OLIST_DATA_DIR=/content/drive/MyDrive`.

**Stack:** Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib.
