"""Train and evaluate a time-ordered Random Forest classifier."""
import json
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import FEATURES, HISTORICAL_DATA, MODEL_DIR, MODEL_PATH
from src.preprocessing import clean_sensor_frame

def train():
    if not HISTORICAL_DATA.exists():
        raise FileNotFoundError("Generate data first: python -m src.sensor_generator")
    df = pd.read_csv(HISTORICAL_DATA).sort_values("timestamp")
    df = clean_sensor_frame(df)
    y = pd.to_numeric(pd.read_csv(HISTORICAL_DATA)["failure_within_24h"], errors="raise").astype(int)
    # Chronological split prevents training on later rows and testing on earlier rows.
    split = int(len(df) * 0.8)
    X_train, X_test = df[FEATURES].iloc[:split], df[FEATURES].iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    if y_train.nunique() < 2:
        raise ValueError("Training labels contain only one class; regenerate a larger dataset.")
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), FEATURES)
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    try:
        auc = float(roc_auc_score(y_test, probabilities))
    except ValueError:
        auc = None
    metrics = {
        "test_rows": int(len(y_test)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "roc_auc": auc,
        "note": "Synthetic demonstration dataset; metrics are not evidence of real-world performance."
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(model, MODEL_PATH)
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
