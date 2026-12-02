
import numpy as np
import pandas as pd
import shap


def explain_prediction(model, features, feature_values, model_type):
    """
    Explain a single prediction using SHAP.

    Contributions explain movement toward class 1.
    PyTraceBugs class 1 means pre-fix-like, not confirmed defective.
    """

    values = pd.DataFrame(
        [[float(feature_values[name]) for name in features]],
        columns=features
    )

    if model_type == "nasa":
        explainer = shap.TreeExplainer(model)
        explanation = explainer(values)

        class_index = list(model.classes_).index(1)
        contributions = explanation.values[0, :, class_index]

        base_value = explanation.base_values
        if np.ndim(base_value) > 1:
            base_value = base_value[0, class_index]

    elif model_type == "pytracebugs":
        scaler = model.named_steps["scaler"]
        classifier = model.named_steps["classifier"]

        scaled_values = scaler.transform(values)
        scaled_values = pd.DataFrame(
            scaled_values,
            columns=features
        )

        explainer = shap.LinearExplainer(
            classifier,
            np.zeros((1, len(features)))
        )

        explanation = explainer(scaled_values)
        contributions = explanation.values[0]

        base_value = explanation.base_values
        if np.ndim(base_value) > 0:
            base_value = np.asarray(base_value).flatten()[0]

    else:
        raise ValueError("Unsupported model type.")

    results = pd.DataFrame({
        "Feature": features,
        "Value": values.iloc[0].values,
        "SHAP Contribution": contributions
    })

    results["Impact"] = np.where(
        results["SHAP Contribution"] > 0,
        "Supports class 1",
        np.where(
            results["SHAP Contribution"] < 0,
            "Opposes class 1",
            "No measurable impact"
        )
    )

    results["Absolute Impact"] = (
        results["SHAP Contribution"].abs()
    )

    results = results.sort_values(
        "Absolute Impact",
        ascending=False
    ).reset_index(drop=True)

    return results
