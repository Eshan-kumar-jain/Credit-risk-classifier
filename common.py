"""
Shared schema and preprocessing.

Both the API and the Streamlit UI import from here so that a change to the
input contract can never drift between the two services.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

MODEL_PATH = Path(__file__).parent / "credit_model.pkl"

# Sentinel used in the source data to mark pensioners / not currently employed.
# It is a real value the model was trained on, not a missing-value placeholder.
NOT_EMPLOYED_SENTINEL = 365243

# Category levels, taken directly from the training data. The LabelEncoders
# saved with the model only recognise these exact strings.
CATEGORIES = {
    "GENDER": ["F", "M"],
    "Car_Owner": ["N", "Y"],
    "Propert_Owner": ["N", "Y"],
    "Type_Income": [
        "Commercial associate",
        "Pensioner",
        "State servant",
        "Working",
    ],
    "EDUCATION": [
        "Academic degree",
        "Higher education",
        "Incomplete higher",
        "Lower secondary",
        "Secondary / secondary special",
    ],
    "Marital_status": [
        "Civil marriage",
        "Married",
        "Separated",
        "Single / not married",
        "Widow",
    ],
    "Housing_type": [
        "Co-op apartment",
        "House / apartment",
        "Municipal apartment",
        "Office apartment",
        "Rented apartment",
        "With parents",
    ],
}

# Observed ranges in training data, used for form bounds and range warnings.
BOUNDS = {
    "age_years": (21, 68),
    "employed_years": (0, 41),
    "Annual_income": (33_750, 1_575_000),
    "CHILDREN": (0, 14),
    "Family_Members": (1, 15),
}


def load_artifacts(path=MODEL_PATH):
    """Load the model plus everything needed to reproduce training-time preprocessing."""
    artifacts = joblib.load(path)
    missing = {"model", "scaler", "encoders", "feature_names"} - set(artifacts)
    if missing:
        raise ValueError(f"credit_model.pkl is missing keys: {sorted(missing)}")
    return artifacts


def to_model_row(payload: dict) -> dict:
    """
    Convert human-friendly inputs into the raw column values the model expects.

    The training data stores two fields in a form no one would type by hand:
      Birthday_count  negative days since birth
      Employed_days   negative days employed, or the 365243 sentinel
    The UI collects years; this is where the translation happens, in one place.
    """
    row = {
        "GENDER": payload["GENDER"],
        "Car_Owner": payload["Car_Owner"],
        "Propert_Owner": payload["Propert_Owner"],
        "CHILDREN": int(payload["CHILDREN"]),
        "Annual_income": float(payload["Annual_income"]),
        "Type_Income": payload["Type_Income"],
        "EDUCATION": payload["EDUCATION"],
        "Marital_status": payload["Marital_status"],
        "Housing_type": payload["Housing_type"],
        "Birthday_count": -int(round(payload["age_years"] * 365.25)),
        "Mobile_phone": 1,  # constant across the entire training set
        "Work_Phone": int(payload["Work_Phone"]),
        "Phone": int(payload["Phone"]),
        "EMAIL_ID": int(payload["EMAIL_ID"]),
        "Family_Members": int(payload["Family_Members"]),
    }

    if payload.get("currently_employed", True):
        row["Employed_days"] = -int(round(payload["employed_years"] * 365.25))
    else:
        row["Employed_days"] = NOT_EMPLOYED_SENTINEL

    return row


def preprocess(row: dict, artifacts: dict) -> np.ndarray:
    """
    Apply the exact training-time transformations: encode, order, scale.

    Column ORDER is as load-bearing as the values themselves. StandardScaler
    works on positions, not names, so a reordered frame produces confident
    nonsense rather than an error.
    """
    encoders = artifacts["encoders"]
    feature_names = artifacts["feature_names"]

    df = pd.DataFrame([row])

    for col, encoder in encoders.items():
        value = df.at[0, col]
        if value not in list(encoder.classes_):
            raise ValueError(
                f"{col}: '{value}' was not seen during training. "
                f"Expected one of {list(encoder.classes_)}"
            )
        df[col] = encoder.transform(df[col])

    df = df[feature_names]  # reorder to match training
    return artifacts["scaler"].transform(df)


def predict(payload: dict, artifacts: dict, threshold: float = 0.5) -> dict:
    """
    Score one application.

    Returns the probability alongside the verdict. The threshold is exposed
    because the right cutoff is a business decision about the relative cost of
    a missed rejection versus a false alarm, not a property of the model.
    """
    row = to_model_row(payload)
    X = preprocess(row, artifacts)

    model = artifacts["model"]
    probability = float(model.predict_proba(X)[0, 1])
    rejected = probability >= threshold

    # Confidence is distance from the cutoff, not the raw probability: a score
    # of 0.48 against a 0.50 threshold is a coin flip regardless of how the
    # number reads on its own.
    margin = abs(probability - threshold)
    if margin >= 0.30:
        confidence = "high"
    elif margin >= 0.12:
        confidence = "moderate"
    else:
        confidence = "low"

    return {
        "prediction": int(rejected),
        "verdict": "Likely rejected" if rejected else "Likely approved",
        "rejection_probability": round(probability, 4),
        "threshold": threshold,
        "confidence": confidence,
    }


def range_warnings(payload: dict) -> list:
    """Flag inputs outside the range the model was trained on."""
    warnings = []
    checks = [
        ("age_years", "Age"),
        ("Annual_income", "Annual income"),
        ("CHILDREN", "Children"),
        ("Family_Members", "Family members"),
    ]
    for key, label in checks:
        lo, hi = BOUNDS[key]
        value = payload.get(key)
        if value is not None and not (lo <= value <= hi):
            warnings.append(
                f"{label} of {value:,.0f} falls outside the training range "
                f"({lo:,.0f}\u2013{hi:,.0f}). The prediction is an extrapolation."
            )
    return warnings
