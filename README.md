# Customer Churn Prediction

**Live demo:** https://customer-churn-prediction-pr0ject.streamlit.app/

Predicts whether a telecom customer is likely to leave, from account details, services and billing. The model is served in a Streamlit app.

- **Task:** binary classification on imbalanced data (26.5% of customers churned)
- **Dataset:** [Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers

## Results

Final model: a soft-voting ensemble (Gradient Boosting, Logistic Regression, AdaBoost), evaluated on a held-out test set of 2,110 customers.

| Metric | Default threshold (0.50) | Tuned threshold (0.36) |
|---|---|---|
| Recall (churn) | 0.570 | **0.772** |
| Precision (churn) | 0.672 | 0.544 |
| F1 (churn) | 0.617 | **0.638** |
| Accuracy | 0.812 | 0.767 |

**ROC-AUC: 0.862 | PR-AUC: 0.689**

Lowering the threshold finds 77% of the customers who leave instead of 57%. The cost is more false alarms: about 54% of flagged customers actually churn. That trade makes sense when losing a customer costs more than contacting one.

## What drives churn in this data

| Group | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| First 12 months with the company | 47.4% |
| More than 48 months | 9.5% |
| Pays by electronic check | 45.3% |
| Fiber optic internet | 41.9% |

These are associations in the data, not proof of cause.

## Methodology

1. **Cleaning:** `TotalCharges` is stored as text; 11 customers with zero tenure had no value and were removed.
2. **Split:** stratified 70/30 train/test split, done before fitting any preprocessing.
3. **Preprocessing:** one-hot encoding and scaling inside a pipeline, to avoid data leakage.
4. **Imbalance:** compared three setups with 5-fold cross-validation: no handling, class weights, and SMOTE.
5. **Models compared:** Logistic Regression, Random Forest, XGBoost, Gradient Boosting, AdaBoost and a voting ensemble, ranked by PR-AUC.
6. **Threshold:** chosen on out-of-fold training predictions, so the test set was not used to pick it.

## Project Structure

```
customer-churn-prediction/
├── app.py                         # Streamlit app
├── model/
│   ├── __init__.py
│   ├── predict.py                 # loads the saved pipeline and predicts
│   ├── preprocess.py              # builds the raw input row from the form
│   └── churn_model.joblib         # created by the notebook (pipeline + threshold)
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── customer-churn-prediction.ipynb  # EDA + modeling (run all cells to create the model)
├── requirements.txt               # app runtime (Streamlit Cloud uses this)
├── requirements-dev.txt           # + notebook libraries
├── README.md
└── .gitignore
```

## Setup

Tested on **Python 3.10** (3.11 and 3.12 should also work with these pins, but were not tested).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements-dev.txt   # notebook + app (use requirements.txt for the app only)
jupyter notebook
```

The pinned versions in `requirements.txt` were checked together with `pip install --dry-run` (no dependency conflicts). Key compatibility notes:

| Library | Version | Note |
|---|---|---|
| numpy | 1.26.4 | pandas 2.2 / xgboost 2.1 / scipy 1.13 compatible |
| scikit-learn | 1.5.2 | must match imbalanced-learn |
| imbalanced-learn | 0.12.4 | supports scikit-learn 1.5.x (newer sklearn needs a newer imblearn) |
| xgboost | 2.1.1 | works with sklearn 1.5 API |

## Run the App

The trained model is already in `model/churn_model.joblib`, so you can start the app directly:

```bash
streamlit run app.py
```

To retrain it, open `customer-churn-prediction.ipynb` and **Run All**.
