
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

# Project directories
DATA_PATH = "data/pc1.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Features shared with the Python code analyzer
FEATURES = [
    "loc",
    "v(g)",
    "branchCount",
    "lOCode",
    "lOComment",
    "lOBlank"
]

# Load dataset
df = pd.read_csv(DATA_PATH)

# Prepare input and target
X = df[FEATURES].copy()
y = df["defects"].astype(int)

# Handle missing values
X = X.fillna(X.median())

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define machine learning algorithms
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
}

best_model = None
best_score = -1
best_name = ""

results = []

# Train and evaluate models
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    score = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    results.append({
        "Model": name,
        "F1 Score": score
    })

    print("F1 Score:", round(score, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if score > best_score:
        best_score = score
        best_model = model
        best_name = name

# Save the best trained model
model_path = os.path.join(
    MODEL_DIR,
    "bugsense_model.pkl"
)

joblib.dump(
    {
        "model": best_model,
        "features": FEATURES,
        "model_name": best_name
    },
    model_path
)

# Save model comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(REPORT_DIR, "model_comparison.csv"),
    index=False
)

# Final output
print("\n================================")
print("       BUGSENSE AI")
print("   MODEL TRAINING COMPLETE")
print("================================")

print("Best Model:", best_name)
print("Best F1 Score:", round(best_score, 4))
print("Saved Model:", model_path)

print("\nModel Comparison:")
print(results_df.to_string(index=False))
