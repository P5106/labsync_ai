"""Train the PredictLab AI Random Forest model from dataset.csv."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"
FEATURES = [
    "temperature", "cpu_usage", "ram_usage", "disk_usage", "disk_health",
    "system_errors", "crash_count", "uptime_hours", "age_years"
]
TARGET = "failure"

def main():
    df = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(f"dataset.csv is missing required columns: {missing}")
    df = df[FEATURES + [TARGET]].dropna()
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    if y.nunique() < 2:
        raise ValueError("Training data must contain both failure classes (0 and 1).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced",
        min_samples_leaf=1
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "test_rows": int(len(y_test)),
        "training_rows": int(len(y_train)),
        "features": FEATURES,
    }
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Model trained and saved to model.pkl")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
