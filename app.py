
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="CyberGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_PATH = Path(__file__).resolve().parent
MODEL_PATH = BASE_PATH / "models" / "cyber_attack_model_v3.pkl"

# =====================================================
# LABEL NORMALIZATION
# =====================================================

def normalize_label(value):
    label = str(value).strip()
    lower = label.casefold()

    if lower == "benign":
        return "BENIGN"

    if lower == "ftp-patator":
        return "FTP-Patator"

    if lower == "ssh-patator":
        return "SSH-Patator"

    if lower == "portscan":
        return "PortScan"

    if "brute force" in lower:
        return "Web Attack - Brute Force"

    if "xss" in lower:
        return "Web Attack - XSS"

    return "EXCLUDED"


# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #0d1624;
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.metric-card {
    background: #223148;
    padding: 20px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🛡️ CyberGuard AI")
st.caption("Intelligent Network Traffic Attack Detection System")
st.divider()

if not MODEL_PATH.is_file():
    st.error(
        "Model file not found. Make sure the model is located here: "
        f"{MODEL_PATH}"
    )
    st.info(
        "Expected location: create a 'models' folder beside app.py "
        "and put 'cyber_attack_model_v3.pkl' inside it."
    )
    st.stop()

try:
    model = load_model()

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

st.success("AI Model V3 loaded successfully")


# =====================================================
# MODEL V3 BASELINE EVALUATION
# =====================================================

st.subheader("Model V3 Test Performance (Held-out Test Split)")

baseline_col1, baseline_col2, baseline_col3, baseline_col4 = st.columns(4)

baseline_col1.metric("Accuracy", "0.9622")
baseline_col2.metric("Weighted Precision", "0.9664")
baseline_col3.metric("Weighted Recall", "0.9622")
baseline_col4.metric("Weighted F1-Score", "0.9632")

st.metric("Macro F1-Score", "0.8736")

st.caption(
    "These metrics were obtained from the held-out test split during "
    "Model V3 training (4,020 test records). They are the baseline "
    "evaluation results for this model."
)

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

st.sidebar.info(
    "Upload network traffic CSV files to detect suspicious activity."
)

st.sidebar.markdown("**Supported Classes:**")

st.sidebar.write("- BENIGN")
st.sidebar.write("- FTP-Patator")
st.sidebar.write("- SSH-Patator")
st.sidebar.write("- PortScan")
st.sidebar.write("- Web Attack - Brute Force")
st.sidebar.write("- Web Attack - XSS")

st.sidebar.caption(
    "Other attack types are not supported by the current model."
)


# =====================================================
# UPLOAD
# =====================================================

st.header("Network Traffic Analysis")

uploaded_file = st.file_uploader(
    "Upload a network traffic CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    st.write(f"**Uploaded file:** {uploaded_file.name}")

    if st.button("🔍 Analyze Network Traffic", type="primary"):

        required_features = list(model.feature_names_in_)
        model_classes = list(model.classes_)

        prediction_counts = Counter()
        unsupported_labels = Counter()
        actual_label_counts = Counter()

        result_parts = []

        total_rows = 0
        evaluation_rows = 0

        y_true_all = []
        y_pred_all = []

        progress = st.progress(0)
        status = st.empty()

        try:

            uploaded_file.seek(0)

            reader = pd.read_csv(
                uploaded_file,
                chunksize=10000,
                low_memory=False,
                encoding="utf-8",
                encoding_errors="replace"
            )

            for chunk in reader:

                chunk.columns = chunk.columns.str.strip()

                # =========================================
                # CHECK REQUIRED FEATURES
                # =========================================

                missing = [
                    col for col in required_features
                    if col not in chunk.columns
                ]

                if missing:
                    st.error(
                        f"Missing required features: {missing[:15]}"
                    )
                    st.stop()

                # =========================================
                # ACTUAL LABELS
                # =========================================

                actual = None
                normalized_actual = None

                if "Label" in chunk.columns:

                    actual = (
                        chunk["Label"]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                        .reset_index(drop=True)
                    )

                    normalized_actual = actual.apply(normalize_label)

                    actual_label_counts.update(
                        actual[actual != ""].tolist()
                    )

                # =========================================
                # PREPARE FEATURES
                # =========================================

                X = chunk[required_features].copy()

                for col in required_features:

                    X[col] = pd.to_numeric(
                        X[col],
                        errors="coerce"
                    )

                X = X.replace(
                    [float("inf"), float("-inf")],
                    float("nan")
                ).fillna(0)

                # =========================================
                # PREDICTION
                # =========================================

                predictions = model.predict(X)

                prediction_counts.update(predictions)

                total_rows += len(chunk)

                # =========================================
                # EVALUATION
                # =========================================

                if normalized_actual is not None:

                    valid_mask = normalized_actual.isin(model_classes)

                    unsupported_mask = (
                        (~valid_mask) & (actual != "")
                    )

                    unsupported_labels.update(
                        actual[unsupported_mask].tolist()
                    )

                    valid_actual = normalized_actual[valid_mask]

                    valid_predictions = predictions[
                        valid_mask.to_numpy()
                    ]

                    y_true_all.extend(
                        valid_actual.tolist()
                    )

                    y_pred_all.extend(
                        valid_predictions.tolist()
                    )

                    evaluation_rows += len(valid_actual)

                # =========================================
                # SAVE ALL PREDICTIONS
                # =========================================

                result = pd.DataFrame({
                    "Predicted Attack": predictions
                })

                if actual is not None:

                    result.insert(
                        0,
                        "Actual Label",
                        actual
                    )

                result_parts.append(result)

                status.write(
                    f"Analyzed {total_rows:,} records..."
                )

                progress.progress(
                    min(
                        total_rows / max(total_rows + 10000, 1),
                        0.99
                    )
                )

            progress.progress(100)

            status.success("Analysis completed successfully!")

            # =================================================
            # RESULTS
            # =================================================

            st.divider()
            st.header("Analysis Results")

            # =========================================
            # ACTUAL DATASET DISTRIBUTION
            # =========================================

            if actual_label_counts:

                st.subheader("Actual Dataset Distribution")

                actual_distribution = pd.DataFrame(
                    actual_label_counts.items(),
                    columns=[
                        "Actual Attack Type",
                        "Records"
                    ]
                ).sort_values(
                    "Records",
                    ascending=False
                )

                st.dataframe(
                    actual_distribution,
                    use_container_width=True,
                    hide_index=True
                )

            # =========================================
            # ANALYSIS METRICS
            # =========================================

            benign_count = prediction_counts.get("BENIGN", 0)

            attack_count = total_rows - benign_count

            attack_percentage = (
                attack_count / total_rows * 100
                if total_rows else 0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Records",
                f"{total_rows:,}"
            )

            col2.metric(
                "Detected Attacks",
                f"{attack_count:,}"
            )

            col3.metric(
                "Benign Traffic",
                f"{benign_count:,}"
            )

            col4.metric(
                "Attack Percentage",
                f"{attack_percentage:.2f}%"
            )

            # =========================================
            # ATTACK CHART
            # =========================================

            st.subheader("Detected Attack Types")

            chart_data = pd.DataFrame(
                prediction_counts.items(),
                columns=[
                    "Attack Type",
                    "Records"
                ]
            ).sort_values(
                "Records",
                ascending=False
            )

            st.bar_chart(
                chart_data.set_index("Attack Type")
            )

            # =========================================
            # PREDICTION DISTRIBUTION
            # =========================================

            st.subheader("Prediction Distribution")

            st.dataframe(
                chart_data,
                use_container_width=True,
                hide_index=True
            )

            # =================================================
            # MODEL EVALUATION
            # =================================================

            if y_true_all:

                st.divider()

                st.header(
                    "Evaluation on Uploaded Labeled CSV"
                )

                accuracy = accuracy_score(
                    y_true_all,
                    y_pred_all
                )

                precision = precision_score(
                    y_true_all,
                    y_pred_all,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_true_all,
                    y_pred_all,
                    average="weighted",
                    zero_division=0
                )

                f1 = f1_score(
                    y_true_all,
                    y_pred_all,
                    average="weighted",
                    zero_division=0
                )

                macro_f1 = f1_score(
                    y_true_all,
                    y_pred_all,
                    average="macro",
                    zero_division=0
                )

                m1, m2, m3, m4 = st.columns(4)

                m1.metric(
                    "Accuracy",
                    f"{accuracy:.4f}"
                )

                m2.metric(
                    "Precision",
                    f"{precision:.4f}"
                )

                m3.metric(
                    "Recall",
                    f"{recall:.4f}"
                )

                m4.metric(
                    "Weighted F1-Score",
                    f"{f1:.4f}"
                )

                st.metric(
                    "Macro F1-Score",
                    f"{macro_f1:.4f}"
                )

                st.caption(
                    f"Evaluation based on {evaluation_rows:,} records "
                    "with supported actual labels."
                )

                st.info(
                    "These metrics describe only the uploaded labeled CSV. "
                    "They may differ from the held-out Model V3 test results "
                    "above, and should not be presented as the model's general "
                    "performance unless this file is a separate independent test set."
                )

                # =========================================
                # CLASSIFICATION REPORT
                # =========================================

                st.subheader("Classification Report")

                report = classification_report(
                    y_true_all,
                    y_pred_all,
                    labels=model_classes,
                    zero_division=0,
                    output_dict=True
                )

                st.dataframe(
                    pd.DataFrame(report).transpose(),
                    use_container_width=True
                )

                # =========================================
                # CONFUSION MATRIX
                # =========================================

                st.subheader("Confusion Matrix")

                matrix = confusion_matrix(
                    y_true_all,
                    y_pred_all,
                    labels=model_classes
                )

                st.dataframe(
                    pd.DataFrame(
                        matrix,
                        index=model_classes,
                        columns=model_classes
                    ),
                    use_container_width=True
                )

            else:

                st.info(
                    "No supported actual labels were found. "
                    "Predictions are available, but evaluation metrics "
                    "cannot be calculated."
                )

            # =================================================
            # UNSUPPORTED LABELS
            # =================================================

            if unsupported_labels:

                unsupported_count = sum(
                    unsupported_labels.values()
                )

                st.warning(
                    f"{unsupported_count:,} records have actual labels "
                    "that are not supported by this model. "
                    "They were excluded from evaluation metrics."
                )

                unsupported_df = pd.DataFrame(
                    unsupported_labels.items(),
                    columns=[
                        "Unsupported Label",
                        "Records"
                    ]
                )

                with st.expander("View unsupported labels"):

                    st.dataframe(
                        unsupported_df,
                        use_container_width=True,
                        hide_index=True
                    )

            # =================================================
            # DOWNLOAD ALL RESULTS
            # =================================================

            st.divider()

            st.subheader("Prediction Details")

            all_results = pd.concat(
                result_parts,
                ignore_index=True
            )

            st.dataframe(
                all_results.head(500),
                use_container_width=True
            )

            st.caption(
                "Showing the first 500 records in the preview. "
                "The download contains all analyzed records."
            )

            csv_output = all_results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="⬇️ Download All Prediction Results",
                data=csv_output,
                file_name="cyberguard_all_results.csv",
                mime="text/csv"
            )

            st.caption(
                "CyberGuard AI predicts traffic classes using the trained "
                "machine learning model. Unsupported attack types may be "
                "assigned to one of the model's supported classes."
            )

        except Exception as e:

            st.error(
                f"An error occurred during analysis: {e}"
            )
