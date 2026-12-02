
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "pytracebugs"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "loc",
    "v(g)",
    "branchCount",
    "lOCode",
    "lOComment",
    "lOBlank",
]


def load_dataset(filename):
    data = pd.read_csv(DATA_DIR / filename)

    X = data[FEATURES]
    y = data["label"]

    return X, y


def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),
    }


def main():
    print("Loading Python datasets...")

    X_train, y_train = load_dataset("processed_train.csv")
    X_valid, y_valid = load_dataset("processed_valid.csv")
    X_test, y_test = load_dataset("processed_test.csv")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=42
            )),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    results = []
    trained_models = {}

    print("\nTraining and comparing models...")

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics = evaluate(model, X_valid, y_valid)

        results.append({
            "model": name,
            **metrics,
        })

        trained_models[name] = model

        print(f"Validation F1-score: {metrics['f1_score']:.4f}")

    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values(
        "f1_score", ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / "pytracebugs_model_comparison.csv",
        index=False,
    )

    best_name = comparison.iloc[0]["model"]
    best_model = trained_models[best_name]

    print(f"\nSelected model: {best_name}")

    print("\nEvaluating selected model on test data...")

    test_metrics = evaluate(best_model, X_test, y_test)

    print("\nFinal test results:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    predictions = best_model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    model_bundle = {
        "model": best_model,
        "features": FEATURES,
        "model_name": best_name,
        "label_meaning": {
            0: "Post-fix code",
            1: "Pre-fix code",
        },
        "purpose": "Experimental Python pre-fix/post-fix classification",
        "test_metrics": test_metrics,
    }

    joblib.dump(
        model_bundle,
        MODEL_DIR / "pytracebugs_model.pkl",
    )

    print("\nModel saved: models/pytracebugs_model.pkl")
    print("Comparison saved: reports/pytracebugs_model_comparison.csv")
    print("\nPython model training completed successfully.")


if __name__ == "__main__":
    main()
