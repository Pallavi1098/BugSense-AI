
import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.xai_explainer import explain_prediction
from src.analyzer import analyze_code
from src.code_review import review_code


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BugSense AI | Code Risk Analyzer",
    page_icon="🐞",
    layout="wide"
)


# =========================================================
# 2. PROFESSIONAL CSS DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application background */

.stApp {
    background: #101827;
    color: #EAF0F8;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main headings */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #F8FAFC !important;
    font-weight: 650 !important;
}

.stApp p,
.stApp li {
    color: #DCE6F2;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #172235 !important;
    border-right: 1px solid #334155;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] strong,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #F1F5F9 !important;
    -webkit-text-fill-color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: #475569 !important;
}

/* Model selection dropdown */

.stSelectbox div[data-baseweb="select"] > div {
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
}

.stSelectbox div[data-baseweb="select"] *,
.stSelectbox div[data-baseweb="select"] span {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
}

/* Dropdown options */

div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
[role="listbox"],
[role="option"] {
    background: #F8FAFC !important;
    color: #172033 !important;
}

[role="option"] * {
    color: #172033 !important;
}

/* Source code editor */

.stTextArea label {
    color: #F1F5F9 !important;
}

.stTextArea textarea {
    background: #F8FAFC !important;
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    caret-color: #172033 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    font-family: Consolas, monospace !important;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: #1E2B40 !important;
    border: 1px solid #40516A !important;
    border-radius: 14px !important;
    padding: 18px !important;
    min-height: 110px;
}

/* Metric labels and values */

div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    opacity: 1 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #C7D4E5 !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    min-height: 2.8rem;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #1D4ED8 !important;
    border-color: #60A5FA !important;
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 12px !important;
}

div[data-testid="stAlert"] p {
    color: inherit;
}

/* Progress bar */

.stProgress > div > div {
    background: #2563EB !important;
}

/* Data tables */

div[data-testid="stDataFrame"] {
    border: 1px solid #40516A;
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: #334155 !important;
}

/* Captions */

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #B8C7D9 !important;
}

/* Links */

.stApp a {
    color: #93C5FD !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. MODEL AND REPORT PATHS
# =========================================================

NASA_MODEL_PATH = "models/bugsense_model.pkl"
PYTHON_MODEL_PATH = "models/pytracebugs_model.pkl"

NASA_REPORT_PATH = "reports/model_comparison.csv"
PYTHON_REPORT_PATH = "reports/pytracebugs_model_comparison.csv"


# =========================================================
# 4. LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_model(path):

    if not os.path.exists(path):
        return None

    return joblib.load(path)


# =========================================================
# 5. APPLICATION HEADER
# =========================================================

st.title("🐞 BugSense AI")

st.subheader(
    "Intelligent Code Defect Prediction & Risk Analysis"
)

st.markdown(
    "Analyze Python source code using software metrics "
    "and machine learning models to understand potential code risks."
)

st.info(
    "Research prototype: Model predictions are estimates. "
    "They do not confirm bugs or guarantee error-free code."
)


# =========================================================
# 6. SIDEBAR AND MODEL SELECTION
# =========================================================

with st.sidebar:

    st.header("About BugSense AI")

    selected_model = st.selectbox(
        "Select Analysis Model",
        [
            "NASA PC1 - Defect Prediction",
            "PyTraceBugs - Python Classification"
        ]
    )

    st.divider()

    st.caption(
        "Choose a model to analyze the submitted Python code."
    )


# =========================================================
# 7. SELECT MODEL AND DATASET
# =========================================================

if selected_model == "NASA PC1 - Defect Prediction":

    bundle = load_model(NASA_MODEL_PATH)

    report_path = NASA_REPORT_PATH
    dataset_name = "NASA PROMISE PC1"
    prediction_type = "Defect-risk estimation"

    is_python_model = False

else:

    bundle = load_model(PYTHON_MODEL_PATH)

    report_path = PYTHON_REPORT_PATH
    dataset_name = "PyTraceBugs"
    prediction_type = "Pre-fix / post-fix classification"

    is_python_model = True


if bundle is None:

    st.error(
        f"Model file not found: {selected_model}. "
        "Please train the selected model first."
    )

    st.stop()


model = bundle["model"]
features = bundle["features"]


# =========================================================
# 8. SIDEBAR MODEL INFORMATION
# =========================================================

with st.sidebar:

    st.subheader("Selected Model")

    st.write("**Algorithm:**", bundle["model_name"])
    st.write("**Dataset:**", dataset_name)
    st.write("**Analyzer:** Python AST")
    st.write("**Purpose:**", prediction_type)

    st.divider()

    st.caption(
        "Academic research prototype. "
        "Results should be reviewed by a developer."
    )


# =========================================================
# 9. SOURCE CODE INPUT
# =========================================================

st.header("1. Source Code Analysis")

default_code = '''def calculate_average(numbers):
    if not numbers:
        return 0

    total = 0

    for number in numbers:
        total += number

    return total / len(numbers)
'''

source_code = st.text_area(
    "Enter or paste Python source code:",
    value=default_code,
    height=280
)

analyze_button = st.button(
    "🔍 Analyze Code",
    type="primary",
    width="stretch"
)


# =========================================================
# 10. CODE ANALYSIS AND PREDICTION
# =========================================================

if analyze_button:

    if not source_code.strip():

        st.warning(
            "Please enter Python source code before analysis."
        )

    else:

        try:

            # Extract software metrics

            metrics = analyze_code(source_code)

            input_data = pd.DataFrame(
                [[metrics[name] for name in features]],
                columns=features
            )

            # Generate prediction

            prediction = int(model.predict(input_data)[0])

            probabilities = model.predict_proba(input_data)[0]

            classes = list(model.classes_)

            positive_probability = float(
                probabilities[classes.index(1)]
            ) * 100

            prediction_confidence = float(
                probabilities[classes.index(prediction)]
            ) * 100


            # =================================================
            # 11. PREDICTION RESULTS
            # =================================================

            st.divider()

            st.header("2. Prediction Results")

            col1, col2, col3 = st.columns(3)


            if is_python_model:

                prediction_label = (
                    "Pre-fix-like"
                    if prediction == 1
                    else "Post-fix-like"
                )

                with col1:

                    st.metric(
                        "Predicted Classification",
                        prediction_label
                    )

                with col2:

                    st.metric(
                        "Pre-fix Classification Probability",
                        f"{positive_probability:.1f}%"
                    )

                with col3:

                    st.metric(
                        "Classification Confidence",
                        f"{prediction_confidence:.1f}%"
                    )

                st.subheader("Classification Indicator")

                st.progress(
                    min(max(positive_probability / 100, 0), 1)
                )

                st.warning(
                    "This experimental model identifies patterns "
                    "associated with pre-fix and post-fix examples. "
                    "It does not confirm whether submitted code "
                    "contains a bug."
                )


            else:

                prediction_label = (
                    "Higher Risk"
                    if prediction == 1
                    else "Lower Risk"
                )

                with col1:

                    st.metric(
                        "Estimated Defect Probability",
                        f"{positive_probability:.1f}%"
                    )

                with col2:

                    st.metric(
                        "Model Classification",
                        prediction_label
                    )

                with col3:

                    st.metric(
                        "Cyclomatic Complexity",
                        metrics["v(g)"]
                    )

                st.subheader("Defect Risk Indicator")

                st.progress(
                    min(max(positive_probability / 100, 0), 1)
                )

                if prediction == 1:

                    st.warning(
                        "The model classifies this code as higher risk. "
                        "Review its complexity and logic carefully."
                    )

                else:

                    st.success(
                        "The model classifies this code as lower risk. "
                        "This does not guarantee that the code is bug-free."
                    )


            # =================================================
            # 12. EXTRACTED SOFTWARE METRICS
            # =================================================

            st.divider()

            st.header("3. Extracted Software Metrics")

            metrics_df = pd.DataFrame(
                list(metrics.items()),
                columns=["Metric", "Extracted Value"]
            )

            metric_cols = st.columns(3)

            for index, (_, row) in enumerate(
                metrics_df.iterrows()
            ):

                with metric_cols[index % 3]:

                    st.metric(
                        str(row["Metric"]),
                        str(row["Extracted Value"])
                    )


            # =================================================
            # 13. MODEL FEATURE ANALYSIS
            # =================================================

            st.divider()

            st.header("4. Model Feature Analysis")

            importance_values = None
            importance_label = None

            if hasattr(model, "feature_importances_"):

                importance_values = model.feature_importances_

                importance_label = "Random Forest Feature Importance"

            elif hasattr(model, "coef_"):

                importance_values = abs(model.coef_[0])

                importance_label = "Logistic Regression Coefficient Magnitudes"


            if importance_values is not None:

                importance_df = pd.DataFrame({
                    "Feature": features,
                    "Importance": importance_values
                }).sort_values(
                    "Importance",
                    ascending=True
                )

                fig, ax = plt.subplots(figsize=(9, 4))

                ax.barh(
                    importance_df["Feature"],
                    importance_df["Importance"]
                )

                ax.set_xlabel("Relative Importance")
                ax.set_title(importance_label)

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.caption(
                    "This chart describes the model's overall use "
                    "of the selected features. It does not explain "
                    "an individual prediction or prove causation."
                )

            else:

                st.info(
                    "Feature importance is not available for this model."
                )


            # =================================================
            # 14. EXPLAINABLE AI (XAI) - SHAP ANALYSIS
            # =================================================

            st.divider()

            st.header("5. Explainable AI (XAI)")

            st.markdown(
                "Understand which software metrics influenced "
                "the selected model's individual prediction."
            )

            try:

                model_type = (
                    "pytracebugs" if is_python_model else "nasa"
                )

                xai_df = explain_prediction(
                    model,
                    features,
                    metrics,
                    model_type
                )

                st.subheader("Individual Prediction Explanation")

                if is_python_model:
                    st.info(
                        "Contributions show how each feature moves "
                        "the model output toward or away from the "
                        "pre-fix-like class. This is not a verified "
                        "defect-risk explanation."
                    )
                else:
                    st.info(
                        "Contributions show how each feature moves "
                        "the model output toward or away from the "
                        "higher-risk class."
                    )

                # SHAP contribution chart

                st.subheader("Feature Contribution Analysis")

                chart_df = xai_df.sort_values(
                    "SHAP Contribution",
                    ascending=True
                )

                fig, ax = plt.subplots(figsize=(10, 5))

                bar_colors = [
                    "#E76F51" if value > 0 else "#2A9D8F"
                    for value in chart_df["SHAP Contribution"]
                ]

                ax.barh(
                    chart_df["Feature"],
                    chart_df["SHAP Contribution"],
                    color=bar_colors
                )

                ax.axvline(
                    0,
                    color="gray",
                    linewidth=1
                )

                ax.set_xlabel("SHAP Contribution")
                ax.set_ylabel("Software Metric")
                ax.set_title(
                    "How Each Feature Influences Class 1"
                )

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.caption(
                    "Positive values support class 1; negative "
                    "values oppose class 1. Contribution magnitudes "
                    "should not be compared directly across models."
                )

                # Detailed explanation table

                st.subheader("Detailed Feature Explanations")

                st.dataframe(
                    xai_df[
                        [
                            "Feature",
                            "Value",
                            "SHAP Contribution",
                            "Impact"
                        ]
                    ].round(5),
                    width="stretch",
                    hide_index=True
                )

                # Important contributing features

                st.subheader("Key Factors to Review")

                positive_factors = xai_df[
                    xai_df["SHAP Contribution"] > 0
                ].head(3)

                negative_factors = xai_df[
                    xai_df["SHAP Contribution"] < 0
                ].head(3)

                if not positive_factors.empty:

                    st.markdown(
                        "**Features supporting class 1:**"
                    )

                    for _, row in positive_factors.iterrows():
                        st.write(
                            f"• **{row['Feature']}** "
                            f"(contribution: "
                            f"{row['SHAP Contribution']:.5f})"
                        )

                if not negative_factors.empty:

                    st.markdown(
                        "**Features opposing class 1:**"
                    )

                    for _, row in negative_factors.iterrows():
                        st.write(
                            f"• **{row['Feature']}** "
                            f"(contribution: "
                            f"{row['SHAP Contribution']:.5f})"
                        )

                # Actionable review suggestions

                st.subheader("Suggested Code Review Actions")

                suggestions = {
                    "loc": "Review whether the function or module can be divided into smaller, manageable units.",
                    "v(g)": "Inspect complex control flow and consider simplifying conditional paths.",
                    "branchCount": "Review branching conditions and check whether all logical paths are handled.",
                    "lOCode": "Inspect executable statements for unnecessary repetition or overly long logic.",
                    "lOComment": "Consider adding meaningful comments where complex logic needs clarification.",
                    "lOBlank": "Review code formatting and maintain consistent spacing for readability."
                }

                reviewed_features = set()

                for _, row in positive_factors.iterrows():

                    feature = row["Feature"]

                    if feature not in reviewed_features:
                        st.write(
                            f"• **{feature}:** "
                            f"{suggestions.get(feature, 'Review this metric in the context of the code.')}"
                        )

                        reviewed_features.add(feature)

                if positive_factors.empty:
                    st.success(
                        "No features currently contribute positively "
                        "toward class 1 in this explanation."
                    )

                st.caption(
                    "SHAP describes model behavior, not causation. "
                    "These suggestions are inspection prompts, "
                    "not automatic bug fixes."
                )

            except Exception as xai_error:

                st.warning(
                    f"XAI explanation could not be generated: {xai_error}"
                )

            # =================================================
            # 15. AI CODE REVIEW ASSISTANT
            # =================================================

            st.divider()

            st.header("6. AI Code Review Assistant")

            st.markdown(
                "The submitted source code is also checked for selected "
                "security risks, common coding problems, and readability "
                "concerns. No separate code submission is required."
            )

            st.info(
                "This module uses rule-based static analysis. It does not "
                "use a connected generative AI model and cannot guarantee "
                "that code is secure or free of bugs."
            )

            review_result = None

            try:
                review_result = review_code(source_code)

                st.subheader("Code Review Results")

                score_col, issues_col = st.columns(2)

                with score_col:
                    st.metric(
                        "Indicative Quality Score",
                        f'{review_result["score"]}/100'
                    )

                with issues_col:
                    st.metric(
                        "Potential Issues Found",
                        review_result["total_issues"]
                    )

                st.progress(
                    min(max(review_result["score"] / 100, 0), 1)
                )

                st.write(review_result["summary"])

                if review_result["findings"]:
                    st.subheader("Detected Issues")

                    severity_icons = {
                        "Critical": "🔴",
                        "High": "🟠",
                        "Medium": "🟡",
                        "Low": "🔵"
                    }

                    for finding in review_result["findings"]:
                        severity_icon = severity_icons.get(
                            finding["severity"], "⚪"
                        )

                        with st.expander(
                            f'{severity_icon} {finding["severity"]}: '
                            f'{finding["title"]} — Line {finding["line"]}'
                        ):
                            st.markdown("**Why this may be an issue**")
                            st.write(finding["explanation"])

                            st.markdown("**Suggested improvement**")
                            st.write(finding["suggestion"])

                    review_df = pd.DataFrame(review_result["findings"])

                    st.download_button(
                        "⬇ Download Code Review Report",
                        data=review_df.to_csv(index=False),
                        file_name="bugsense_code_review_report.csv",
                        mime="text/csv",
                        width="stretch",
                        key="download_code_review_report"
                    )

                else:
                    st.success(
                        "No issues were detected by the configured review rules."
                    )

            except Exception as review_error:
                st.warning(
                    f"Code review could not be completed: {review_error}"
                )

            # =================================================
            # 16. DOWNLOAD ANALYSIS REPORT
            # =================================================

            report_df = metrics_df.copy()

            report_df.loc[len(report_df)] = [
                "Selected Dataset",
                dataset_name
            ]

            report_df.loc[len(report_df)] = [
                "Selected Model",
                bundle["model_name"]
            ]

            report_df.loc[len(report_df)] = [
                "Prediction",
                prediction_label
            ]

            report_df.loc[len(report_df)] = [
                "Class 1 Probability",
                f"{positive_probability:.2f}%"
            ]

            report_df.loc[len(report_df)] = [
                "Prediction Confidence",
                f"{prediction_confidence:.2f}%"
            ]

            report_df.loc[len(report_df)] = [
                "Prediction Type",
                prediction_type
            ]

            if review_result is not None:
                report_df.loc[len(report_df)] = [
                    "Code Review Quality Score",
                    f'{review_result["score"]}/100'
                ]

                report_df.loc[len(report_df)] = [
                    "Potential Code Review Issues",
                    review_result["total_issues"]
                ]

            st.divider()

            st.download_button(
                "⬇ Download Analysis Report",
                data=report_df.to_csv(index=False),
                file_name="bugsense_analysis_report.csv",
                mime="text/csv",
                width="stretch"
            )


        except ValueError as error:

            st.error(f"Input error: {error}")

        except Exception as error:

            st.error(f"Analysis failed: {error}")




# =========================================================
# 17. MODEL PERFORMANCE COMPARISON
# =========================================================

st.divider()

st.header("7. Model Performance Comparison")

if os.path.exists(report_path):

    comparison = pd.read_csv(report_path)

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Model comparison report is not available."
    )


# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.caption(
    "BugSense AI | Machine Learning-Based Code Analysis"
)

st.caption(
    "NASA PROMISE PC1 and PyTraceBugs | "
    "Experimental research prototype | Human review recommended."
)
