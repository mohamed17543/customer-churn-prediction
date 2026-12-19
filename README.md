# Customer Churn Prediction

**Live demo:** https://customer-churn-prediction-pr0ject.streamlit.app/

Predict whether a customer will stop using a service (telecom / banking) from usage patterns, account information, and support interactions.

- **Task:** Binary classification (Churn = 1 / Stay = 0) on **imbalanced data**
- **Difficulty:** Medium
- **Team size:** 2-3
- **Datasets:** [Telco Customer Churn (IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) or [Bank Customer Churn](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction)

## Project Structure

```
project_root/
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

1. Open `customer-churn-prediction.ipynb` and **Run All** (creates `model/churn_model.joblib`).
2. Start Streamlit:

```bash
streamlit run app.py
```

## Methodology

1. **EDA** - churn rate, distributions, correlation, missing values (e.g. `TotalCharges` is text in Telco and needs `pd.to_numeric(errors="coerce")`).
2. **Preprocessing** - drop ID columns, encode categoricals (One-Hot), scale numerics, **stratified** train/test split.
3. **Handling imbalance** (use one or compare both):
   - **SMOTE** - applied on the *training set only*, inside an `imblearn.pipeline.Pipeline` to avoid data leakage.
   - **Class weighting** - `class_weight="balanced"` (sklearn) or `scale_pos_weight` (XGBoost).
4. **Models** - Logistic Regression (baseline), Random Forest, XGBoost.
5. **Evaluation** - Accuracy is misleading on imbalanced data; use **Recall, Precision, F1, ROC-AUC, PR-AUC** and the confusion matrix. Tune the decision threshold to favor recall on the churn class.
6. **Interpretation** - feature importance to identify churn drivers (contract type, tenure, monthly charges, support calls...).

## Minimal Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df.pop("Churn") == "Yes").astype(int)
X = df.drop(columns=["customerID"])

num = X.select_dtypes("number").columns
cat = X.select_dtypes("object").columns
pre = ColumnTransformer([("num", StandardScaler(), num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

pipe = Pipeline([("pre", pre),
                 ("smote", SMOTE(random_state=42)),
                 ("clf", RandomForestClassifier(n_estimators=300, random_state=42))])

Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
pipe.fit(Xtr, ytr)
print(classification_report(yte, pipe.predict(Xte)))
print("ROC-AUC:", roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]))
```

## Team Split (suggested)

- Member 1: EDA, cleaning, visualization
- Member 2: preprocessing, imbalance handling (SMOTE / weights), modeling
- Member 3: evaluation, threshold tuning, report / presentation
