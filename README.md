# Fraud Detection for E-Commerce and Credit-Card Transactions

Detecting fraudulent transactions across two imbalanced real-world datasets by combining `O(log n)` IP-to-country geolocation, temporal and device-velocity features, and a unified scikit-learn / XGBoost / MLP training pipeline evaluated with **PR-AUC** as the primary metric.

---

## Datasets

| File | Description | Rows | Fraud Rate |
|---|---|---|---|
| `data/Fraud_Data.csv` | E-commerce transactions (`user_id`, `signup_time`, `purchase_time`, `purchase_value`, `device_id`, `source`, `browser`, `sex`, `age`, `ip_address`, `class`) | 151,112 | 9.36% (14,151) |
| `data/creditcard.csv` | Bank / credit-card transactions (`Time`, `V1`–`V28` PCA, `Amount`, `Class`) | 284,807 | 0.17% (492) |
| `data/IpAddress_to_Country.csv` | Numeric IPv4 range (`lower_bound_ip_address`, `upper_bound_ip_address`) → `country` | 138,846 ranges | — |

### How to Get the Data

`data/` is git-ignored. Download the three raw CSVs via Kaggle CLI or manually:

```bash
pip install kaggle
# Place ~/.kaggle/kaggle.json (https://www.kaggle.com/settings -> API)
python scripts/download_data.py
```

Manual links: [`mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`creditcard.csv`) and [`vbinh002/fraud-ecommerce`](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce) (`Fraud_Data.csv`, `IpAddress_to_Country.csv`).

---

## Installation & Quickstart

```bash
git clone https://github.com/Leoul39/e-commerce-Fraud-Detection.git
cd e-commerce-Fraud-Detection

python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

```bash
# Run unit tests (uses synthetic data — no CSVs required)
pytest tests/ -v

# Train & evaluate all 5 models (requires transformed CSVs in data/)
python scripts/model.py --dataset fraud_data --model all --no-mlflow
python scripts/model.py --dataset creditdata --model all --no-mlflow

# Leakage-free raw pipeline with 5-fold CV & OOF threshold tuning
python scripts/model.py --dataset fraud_data --model XGBoost --raw --cv 5 --tune-threshold --no-mlflow
python scripts/model.py --dataset creditdata --model XGBoost --raw --cv 5 --tune-threshold --no-mlflow

# Generate Phase 2 diagnostic plots (PR/ROC curves, confusion matrices, overfitting check, feature importance)
python scripts/evaluate_plots.py --dataset fraud_data --raw
python scripts/evaluate_plots.py --dataset creditdata --raw

# Export joblib pipelines & launch the Streamlit app
python scripts/inference.py --train --dataset fraud_data
python scripts/inference.py --train --dataset creditdata
streamlit run app.py
```

### Deploy Free on Streamlit Community Cloud

1. Push this repo (including `models/*.joblib` and `app.py`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select `Leoul39/e-commerce-Fraud-Detection`, branch `main`, main file `app.py`.
3. Click **Deploy** — no `data/` CSVs are required in the cloud because `app.py` loads the compressed `models/*.joblib` artifacts (`0.26 MB` total).

---

## Project Structure

```
e-commerce-Fraud-Detection/
├── scripts/
│   ├── model.py            # Unified train_and_evaluate(), compute_metrics(), CLI
│   ├── utils.py            # Fast IP lookup (searchsorted), feature_engineering(), logging
│   └── download_data.py    # Kaggle CLI download helper
├── notebooks/
│   ├── EDA.ipynb           # Exploratory analysis & visualization (see note at top)
│   └── model.ipynb         # Early training notebook (see note at top)
├── tests/
│   ├── test_utils.py       # Unit tests for IP lookup, logger, feature engineering
│   └── test_model.py       # Unit tests for metrics, splits, train_and_evaluate()
├── .github/workflows/
│   └── unittests.yml       # GitHub Actions CI running pytest tests/ -v
├── requirements.txt
└── .gitignore
```

---

## Methods

- **IP-to-Country Geolocation (`scripts/utils.py`):** Converts IPv4 strings or numeric IPs to 32-bit integers and resolves countries via `np.searchsorted` (`O(n_fraud · log n_ip)` instead of the original `O(n_fraud · n_ip)` full-table scan).
- **Feature Engineering (`Fraud_Data`):** `time_since_signup`, calendar parts (`hour`, `dayofweek`, `month`, `day`), device-level `transaction_frequency`, `total_purchase_value`, `transaction_velocity`, and one-hot encoding for `sex`, `browser`, `source`, `country`.
- **Imbalance Handling & Scaling:** `class_weight="balanced"` for linear/tree models, `scale_pos_weight` (`~9.68` on `fraud_data`, `~578` on `creditdata`) for XGBoost, and `StandardScaler` fit **only on `X_train`** for `LogisticRegression` and `MLP`.
- **Primary Metric — PR-AUC:** Accuracy is misleading on rare-event fraud (predicting all-0 on `creditcard` gives 99.83% accuracy with 0% recall). PR-AUC summarizes precision/recall across all thresholds.

---

## Results

Generated with `python scripts/model.py --dataset <name> --model all --no-mlflow` (`--split-strategy stratified`):

### `fraud_data` (Stratified 70/30 — 45,334 test rows)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.6703 | 0.8448 | 0.6271 | 0.6405 | 0.6337 | 0.9307 |
| DecisionTree | 0.6941 | 0.8415 | 0.5353 | 0.7128 | 0.6114 | 0.9152 |
| RandomForest | 0.7158 | 0.8446 | 0.5258 | **0.7180** | 0.6071 | 0.9130 |
| **XGBoost** | **0.7190** | 0.8448 | 0.5440 | 0.7121 | 0.6168 | 0.9171 |
| MLP | 0.7080 | **0.8455** | **0.9643** | 0.5352 | **0.6884** | **0.9546** |

### `creditdata` (Stratified 80/20 — 56,746 test rows, deduplicated 283,726 total)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.6705 | 0.9655 | 0.0563 | **0.8737** | 0.1057 | 0.9753 |
| DecisionTree | 0.5035 | 0.8886 | 0.2320 | 0.7789 | 0.3575 | 0.9953 |
| RandomForest | 0.7822 | **0.9746** | 0.7766 | 0.7684 | 0.7725 | 0.9992 |
| **XGBoost** | **0.8310** | 0.9718 | 0.9250 | 0.7789 | **0.8457** | **0.9995** |
| MLP | 0.8038 | 0.9478 | **0.9296** | 0.6947 | 0.7952 | 0.9994 |

---

## Limitations & Next Steps

- Offline batch evaluation only (no real-time serving API).
- Device-level velocity features in `feature_engineering()` are aggregated before splitting; a production pipeline should compute rolling windows strictly up to each transaction's timestamp.
- Default `0.5` probability threshold is used; tuning the decision threshold on a validation fold can trade precision for recall per business cost.

## License

MIT — see [LICENSE](LICENSE).
