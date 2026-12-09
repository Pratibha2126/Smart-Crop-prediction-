from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "backend" / "data"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "crop_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
DATA_PATH = ROOT / "backend" / "data" / "illustrative_crop_training_data.csv"

# Illustrative feature centres/ranges for a software demo only.
# Replace with a trustworthy labelled dataset before making real recommendations.
PROFILES = {
    "rice":       [80, 45, 40, 25, 82, 6.2, 210],
    "maize":      [75, 48, 20, 23, 65, 6.3, 85],
    "chickpea":   [40, 65, 80, 20, 18, 7.0, 65],
    "kidneybeans":[20, 65, 20, 20, 22, 5.8, 105],
    "pigeonpeas": [20, 65, 20, 28, 48, 6.0, 150],
    "mothbeans":  [20, 45, 20, 29, 53, 6.8, 55],
    "mungbean":   [20, 45, 20, 28, 85, 6.8, 50],
    "blackgram":  [40, 60, 20, 30, 65, 7.0, 65],
    "lentil":     [20, 65, 20, 24, 64, 6.9, 45],
    "pomegranate":[20, 10, 40, 22, 90, 6.5, 110],
    "banana":     [100, 80, 50, 27, 80, 6.0, 105],
    "mango":      [20, 25, 30, 31, 50, 5.8, 95],
    "grapes":     [20, 125, 200, 24, 82, 6.0, 70],
    "watermelon": [100, 10, 50, 26, 85, 6.5, 50],
    "muskmelon":  [100, 20, 50, 28, 90, 6.4, 30],
    "apple":      [20, 125, 200, 22, 92, 6.0, 110],
    "orange":     [20, 10, 10, 24, 90, 7.0, 110],
    "papaya":     [50, 50, 50, 33, 90, 6.5, 145],
    "coconut":    [20, 20, 30, 27, 95, 5.8, 180],
    "cotton":     [120, 45, 20, 25, 75, 6.5, 80],
    "jute":       [80, 45, 40, 25, 80, 6.5, 175],
    "coffee":     [100, 20, 30, 25, 60, 6.0, 160],
}
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

def create_demo_dataset(seed=42, samples_per_crop=100):
    rng = np.random.default_rng(seed)
    rows = []
    for crop, centre in PROFILES.items():
        centre = np.array(centre, dtype=float)
        scales = np.array([18, 18, 20, 3.0, 9.0, 0.45, 28.0])
        values = rng.normal(centre, scales, size=(samples_per_crop, len(FEATURES)))
        values[:, 0:3] = np.clip(values[:, 0:3], 0, 140)
        values[:, 3] = np.clip(values[:, 3], 8, 45)
        values[:, 4] = np.clip(values[:, 4], 10, 100)
        values[:, 5] = np.clip(values[:, 5], 3.5, 9.5)
        values[:, 6] = np.clip(values[:, 6], 20, 300)
        for row in values:
            rows.append(dict(zip(FEATURES, row), label=crop))
    df = pd.DataFrame(rows)
    df.to_csv(DATA_PATH, index=False)
    return df

def main():
    df = create_demo_dataset()
    X, y = df[FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    }
    results = {}
    best_name, best_model, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision_weighted": round(float(precision_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
        }
        results[name] = metrics
        if metrics["f1_weighted"] > best_f1:
            best_name, best_model, best_f1 = name, model, metrics["f1_weighted"]
    best_model.fit(X, y)
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name,
                 "training_data_notice": "Synthetic illustrative data; demo only."}, MODEL_PATH)
    best_pred = best_model.predict(X_test)
    matrix = confusion_matrix(y_test, best_pred, labels=sorted(y.unique())).tolist()
    output = {
        "notice": "Metrics are from synthetic illustrative data and are not evidence of real-world agronomic accuracy.",
        "selected_model": best_name,
        "comparison": results,
        "confusion_matrix_labels": sorted(y.unique()),
        "confusion_matrix": matrix,
        "classification_report": classification_report(y_test, best_pred, output_dict=True, zero_division=0),
        "dataset_rows": int(len(df)),
        "crop_classes": int(y.nunique())
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Demo model saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")
    print(f"Selected model: {best_name}")
    print("WARNING: synthetic demo dataset only; replace before real-world use.")

if __name__ == "__main__":
    main()
