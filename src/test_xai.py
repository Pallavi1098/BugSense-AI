
import joblib
from src.analyzer import analyze_code
from src.xai_explainer import explain_prediction

sample_code = """
def calculate_total(price, quantity):
    total = price * quantity
    if total > 1000:
        total = total * 0.9
    return total
"""

# Extract code metrics
metrics = analyze_code(sample_code)

print("\nExtracted Metrics:")
print(metrics)

# Test both models
models = {
    "nasa": "models/bugsense_model.pkl",
    "pytracebugs": "models/pytracebugs_model.pkl"
}

for model_type, path in models.items():
    print(f"\n{'=' * 45}")
    print(f"Testing {model_type.upper()} XAI")
    print("=" * 45)

    bundle = joblib.load(path)
    model = bundle["model"]
    features = bundle["features"]

    explanation = explain_prediction(
        model,
        features,
        metrics,
        model_type
    )

    print(explanation.to_string(index=False))
