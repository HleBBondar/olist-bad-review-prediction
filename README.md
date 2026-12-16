[README.md](https://github.com/user-attachments/files/33925078/README.3.md)[Upl# Predicting Bad Customer Reviews: Olist E-Commerce

A machine learning project that predicts which delivered orders will receive a bad review (1-3 stars), and shows how that prediction could be used to prioritise customer service.

# Predicting Bad Customer Reviews: Olist E-Commerce

A machine learning project that predicts which delivered orders will receive a bad review (1–3 stars), and shows how that prediction could be used to prioritise customer service.

## Goal
Predict whether an order will end up with a bad review so that a company could contact the riskiest customers *before* a negative review is posted (apology, coupon, faster support).

## Dataset
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle): 9 relational tables with orders, items, payments, reviews, customers, sellers, products and geolocation. Download the CSV files from Kaggle; they are not included in this repository.

## Approach

### Data preparation
- **One row per order.** Tables with several rows per order (`order_items`) were aggregated *before* merging (number of items `n_count`, total price, total freight, number of distinct sellers `n_sellers`, number of categories `n_categories`). Merging them raw would duplicate orders and let the same review count several times.
- Merged orders, items, products, payments, reviews, customers and geolocation on their keys, keeping one row per `order_id`.
- Removed `canceled` and `unavailable` orders and rows with missing values in the modeling features.
- **Target:** review score <= 3 is `1` (bad), 4–5 is `0` (good). Bad reviews make up 22.2% of the training set (75,583 rows) and 16.5% of the test set (3,125 of 18,896 orders).
- **Features:** price, freight value, `n_count`, `n_sellers`, `n_categories`, payment details (`payment_sequential`, `payment_installments`, `payment_value`, one-hot `payment_type`), one-hot `customer_state`, and three delivery-time features built from order timestamps:
  - `time_before_delivery`: purchase until the carrier picks the order up
  - `time_during_delivery`: carrier pick-up until the customer receives it
  - `delivery_days`: actual delivery date minus the date promised to the customer (negative means early)
- **Excluded to avoid leakage or noise:** review score, review dates and review text, raw IDs and raw timestamps.
- **Chronological split:** orders sorted by purchase time, first 80% for training (75,583 rows) and last 20% for testing (18,896 rows), with `shuffle=False`, so the model never learns from orders that happened after the ones it is tested on. Scaling for logistic regression was fitted on the training set only.

### Models

All models were evaluated on the same chronological test set (18,896 orders, 3,125 bad reviews):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression (`class_weight='balanced'`) | 0.6425 | 0.3215 |
| XGBoost (`scale_pos_weight`) | 0.6406 | 0.3494 |

PR-AUC baseline (positive class share on the test set) is 0.1654.
The 95% bootstrap confidence intervals for XGBoost (1,000 resamples) are:
- **ROC-AUC:** 0.6406 (95% CI: [0.6294, 0.6520])
- **PR-AUC:** 0.3494 (95% CI: [0.3306, 0.3675])

### How to read ROC-AUC ≈ 0.64

ROC-AUC is the probability that a randomly chosen bad-review order receives a higher risk score than a randomly chosen good-review order. A random model gives 0.5 and a perfect one gives 1.0. At ~0.64 the model orders such a pair correctly in roughly 64% of cases: better than chance, but weak as a stand-alone classifier.

Why the value is modest:
- **The features cover logistics and payments only.** Product quality, customer expectations and review text are not in the data, yet they drive many 1–3 star reviews.
- **A ceiling set by the data, not by the algorithm.** Balanced Logistic Regression (0.6425 ROC-AUC) and XGBoost (0.6406 ROC-AUC) land within ~0.002 of each other, so a non-linear tree model did not break through the data ceiling on ROC-AUC (though it improved PR-AUC from 0.3215 to 0.3494).
- **Signal is spread across multiple features rather than one single column.** Using `delivery_days` alone gives ROC-AUC 0.5435, so combining delivery delays, transit time, item count and order/payment attributes adds ~0.097 ROC-AUC.
- **The evaluation is strict.** A chronological split (`shuffle=False`) imitates real use on future orders and avoids time leakage.
- **The target is noisy.** Grouping 1–3 stars into a single class combines different degrees and causes of dissatisfaction.

Why the model is still useful: AUC measures ranking across all thresholds, while a prioritisation workflow needs only the top of the ranking. Flagging the riskiest 20% of orders by rank captures 38.1% of bad reviews (1.91x better than random). Because this is a ranking rule ("the riskiest 20%"), no probability threshold has to be tuned on the test set.

Accuracy (~80–81%) is not used as a primary metric because class imbalance (83.5% positive reviews on the test set) makes accuracy misleading.

## What drives bad reviews (SHAP)

![SHAP summary](shap_summary.png)

In the XGBoost SHAP summary plot, the strongest drivers are delivery and order complexity:
1. `delivery_days`: arriving later than the estimated delivery date pushes risk up strongly.
2. `time_during_delivery`: longer transit time in delivery increases predicted risk.
3. `n_count`: orders with more items show higher positive SHAP values when elevated.
4. `time_before_delivery`: slower hand-over to the carrier also pushes predictions toward a bad review, alongside `n_sellers`.

Price, freight, payment attributes and customer state have smaller or more concentrated effects. SHAP shows what the model relies on, not causal proof of customer dissatisfaction.

## Business use: targeting the riskiest 20% of orders
Orders on the test set were ranked by predicted bad-review probability and the top 20% riskiest orders were flagged:

- Flagging the **top 20% riskiest orders** captures **38.1%** of all bad reviews in the test set.
- Random selection of 20% of orders would capture 20%, giving a **1.91x lift** over random.

This does not make the model a standalone classifier, but it helps a support team focus outreach on a ranked slice where bad reviews are nearly twice as concentrated as random sampling.

## Limitations
- **Timing of the prediction.** Delivery features (`delivery_days`, `time_during_delivery`, `time_before_delivery`) reflect post-purchase / delivery timelines, so the model fits post-delivery or late-stage outreach rather than pre-shipment intervention.
- **Modest signal.** XGBoost achieves ROC-AUC 0.6406 (95% CI: [0.6294, 0.6520]) and PR-AUC 0.3494 (95% CI: [0.3306, 0.3675] vs. 0.1654 baseline); it is a prioritisation aid, not a precise predictor. Review text was not used and would require a separate NLP approach.
- **Self-selected reviews.** Only orders with submitted reviews are present, so results apply to reviewed orders rather than the entire customer base.
- **Evaluation.** Single chronological train/test split with 1,000-sample bootstrap confidence intervals; no cross-validation or hyperparameter tuning yet.

## Stack
Python, pandas, NumPy, scikit-learn, XGBoost, SHAP
