"""Turn the values typed in the app into the raw one-row DataFrame the saved pipeline expects.

The pipeline itself (scaling + one-hot encoding) is inside model/churn_model.joblib,
so here we only build the raw columns, exactly like the notebook's `X_train_raw`.
"""
import pandas as pd

YES_NO = ["Yes", "No"]
ADDON = ["Yes", "No", "No internet service"]

# categorical choices (same values as the Telco dataset)
CHOICES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": YES_NO,
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ADDON,
    "OnlineBackup": ADDON,
    "DeviceProtection": ADDON,
    "TechSupport": ADDON,
    "StreamingTV": ADDON,
    "StreamingMovies": ADDON,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]


def build_input_frame(inputs: dict, feature_columns: list) -> pd.DataFrame:
    """Validate `inputs`, apply the dataset's dependency rules and return a 1-row DataFrame."""
    data = dict(inputs)

    # dependency rules that exist in the original data
    if data.get("PhoneService") == "No":
        data["MultipleLines"] = "No phone service"
    if data.get("InternetService") == "No":
        for col in INTERNET_ADDONS:
            data[col] = "No internet service"

    # TotalCharges is optional: estimate it from tenure * monthly charges
    if data.get("TotalCharges") in (None, ""):
        data["TotalCharges"] = float(data["tenure"]) * float(data["MonthlyCharges"])

    missing = [c for c in feature_columns if c not in data]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    for col, allowed in CHOICES.items():
        if data[col] not in allowed:
            raise ValueError(f"Invalid value {data[col]!r} for {col}; expected one of {allowed}")

    frame = pd.DataFrame([data])[feature_columns]
    frame[NUMERIC] = frame[NUMERIC].astype(float)
    return frame
