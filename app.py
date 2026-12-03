
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from copilot.assistant import answer_question

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "transactions.csv"
MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.pkl"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FraudLens | Fraud Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stMetric"] {
    background-color: #172337;
    border: 1px solid #293B55;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #AAB8CC;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #F8FAFC;
}

section[data-testid="stSidebar"] h1 {
    color: #FFFFFF;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

div[data-testid="stForm"] {
    background-color: #172337;
    border: 1px solid #293B55;
    border-radius: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
saved = load_model()

model = saved["model"]
scaler = saved["scaler"]
features = saved["features"]
metrics = saved.get("metrics", {})


# ==========================================
# DATA VALIDATION
# ==========================================

if "Class" not in df.columns or "Amount" not in df.columns:
    st.error("Dataset must contain Class and Amount columns.")
    st.stop()

if not all(feature in df.columns for feature in features):
    st.error("Some model features are missing from the dataset.")
    st.stop()

df["Class"] = df["Class"].astype(int)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🔍 FraudLens")

    st.caption("FRAUD INTELLIGENCE PLATFORM")

    st.divider()

    st.subheader("NAVIGATION")

    page = st.radio(
        "Go to",
        [
            "Overview",
            "Transaction Analysis",
            "Model Insights",
            "Manual Testing",
            "FraudLens Copilot",
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("SYSTEM STATUS")

    st.success("Dataset Connected")
    st.success("ML Model Loaded")

    st.caption("Version 2.0 | FraudLens")

    st.divider()

    st.caption("Powered by Python and Machine Learning")


# ==========================================
# COMMON PREDICTION FUNCTION
# ==========================================

def predict_transaction(transaction):

    input_data = transaction[features]

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    return prediction, probability


def show_prediction(prediction, probability):

    st.subheader("Prediction Results")

    if probability < 0.30:
        risk = "LOW RISK"
        st.success("LOW RISK — Low estimated fraud probability.")

    elif probability < 0.70:
        risk = "MEDIUM RISK"
        st.warning("MEDIUM RISK — Further review may be appropriate.")

    else:
        risk = "HIGH RISK"
        st.error("HIGH RISK — High estimated fraud probability.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Model Prediction",
                  "Fraudulent" if prediction == 1 else "Genuine")

    with col2:
        st.metric("Fraud Probability", f"{probability * 100:.2f}%")

    st.progress(float(probability))

    st.caption(
        f"Risk category: {risk}. "
        "Risk bands are illustrative and based on estimated probability."
    )


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.title("🔍 FraudLens")

    st.subheader(
        "AI-Powered Credit Card Fraud Detection & Transaction Intelligence"
    )

    st.write(
        "Monitor transaction activity, identify suspicious patterns "
        "and understand fraud detection performance."
    )

    st.divider()

    # Key statistics

    total = len(df)

    fraud = int((df["Class"] == 1).sum())

    genuine = int((df["Class"] == 0).sum())

    fraud_rate = (fraud / total) * 100 if total else 0

    st.subheader("Platform Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{total:,}")

    c2.metric("Genuine Transactions", f"{genuine:,}")

    c3.metric("Fraudulent Transactions", f"{fraud:,}")

    c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    st.divider()

    # Transaction analytics

    st.subheader("Transaction Analytics")

    left, right = st.columns(2)

    with left:

        counts = df["Class"].value_counts()

        chart_data = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraudulent"],
            "Count": [
                counts.get(0, 0),
                counts.get(1, 0)
            ]
        })

        fig = px.pie(
            chart_data,
            names="Transaction Type",
            values="Count",
            title="Genuine vs Fraudulent Transactions",
            hole=0.5,
            color="Transaction Type",
            color_discrete_map={
                "Genuine": "#16A34A",
                "Fraudulent": "#EF4444"
            }
        )

        fig.update_layout(
            paper_bgcolor="#172337",
            plot_bgcolor="#172337",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        sample = df.sample(
            min(10000, len(df)),
            random_state=42
        ).copy()

        sample["Transaction Type"] = sample["Class"].map({
            0: "Genuine",
            1: "Fraudulent"
        })

        fig = px.histogram(
            sample,
            x="Amount",
            color="Transaction Type",
            nbins=40,
            barmode="overlay",
            opacity=0.75,
            title="Transaction Amount Distribution",
            color_discrete_map={
                "Genuine": "#16A34A",
                "Fraudulent": "#EF4444"
            }
        )

        fig.update_layout(
            paper_bgcolor="#172337",
            plot_bgcolor="#172337",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # Representative records

    st.subheader("Representative Transaction Records")

    genuine_records = df[df["Class"] == 0].sample(
        min(5, genuine),
        random_state=42
    )

    fraud_records = df[df["Class"] == 1].sample(
        min(5, fraud),
        random_state=42
    )

    representative = pd.concat([
        genuine_records,
        fraud_records
    ])

    representative["Transaction Type"] = representative["Class"].map({
        0: "Genuine",
        1: "Fraudulent"
    })

    representative.insert(
        0,
        "Transaction ID",
        representative.index
    )

    display_records = representative[
        ["Transaction ID", "Amount", "Transaction Type"]
    ].sort_values("Transaction ID")

    st.dataframe(
        display_records,
        width="stretch",
        hide_index=True
    )

    st.info(
        "Dataset note: This dataset contains an equal number of "
        "genuine and fraudulent records. Real-world fraud datasets "
        "are often highly imbalanced."
    )


# ==========================================
# PAGE 2: TRANSACTION ANALYSIS
# ==========================================

elif page == "Transaction Analysis":

    st.title("Transaction Analysis")

    st.write(
        "Select a transaction and examine the machine learning model's prediction."
    )

    st.divider()

    transaction_id = st.slider(
        "Select Transaction Index",
        min_value=0,
        max_value=len(df) - 1,
        value=0
    )

    transaction = df.iloc[[transaction_id]]

    prediction, probability = predict_transaction(transaction)

    actual = int(transaction["Class"].iloc[0])

    amount = float(transaction["Amount"].iloc[0])

    st.divider()

    # Transaction information

    c1, c2, c3 = st.columns(3)

    c1.metric("Transaction ID", f"#{transaction_id}")

    c2.metric("Transaction Amount", f"{amount:,.2f}")

    c3.metric("Fraud Probability", f"{probability * 100:.2f}%")

    st.divider()

    # Actual versus predicted

    st.subheader("Prediction Comparison")

    left, right = st.columns(2)

    with left:

        st.write("**Actual Transaction Class**")

        if actual == 1:
            st.error("Actual Label: Fraudulent")
        else:
            st.success("Actual Label: Genuine")

    with right:

        st.write("**Model Prediction**")

        if prediction == 1:
            st.error("Predicted: Fraudulent")
        else:
            st.success("Predicted: Genuine")

    show_prediction(prediction, probability)

    if prediction == actual:
        st.success(
            "The model prediction matches the actual dataset label."
        )
    else:
        st.warning(
            "The model prediction does not match the actual dataset label."
        )

    with st.expander("View transaction feature values"):

        st.dataframe(
            transaction[features],
            width="stretch"
        )

    st.caption(
        "Predictions are model estimates, not confirmed fraud findings."
    )



# ==========================================
# PAGE 3: MODEL INSIGHTS
# ==========================================

elif page == "Model Insights":

    st.title("Machine Learning Model Insights")

    st.write(
        "Technical information and evaluation results "
        "from the trained fraud detection model."
    )

    st.divider()

    if not metrics:

        st.warning(
            "Evaluation metrics were not found. "
            "Run train_model.py again to save them."
        )

    else:

        # ==========================================
        # MODEL PERFORMANCE
        # ==========================================

        st.subheader("Model Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        c2.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        c3.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        c4, c5, c6 = st.columns(3)

        c4.metric(
            "F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

        c5.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.4f}"
        )

        c6.metric(
            "Input Features",
            len(features)
        )

        st.divider()

        # ==========================================
        # CONFUSION MATRIX
        # ==========================================

        st.subheader("Confusion Matrix")

        cm = metrics["confusion_matrix"]

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted Genuine", "Predicted Fraud"],
                y=["Actual Genuine", "Actual Fraud"],
                text=cm,
                texttemplate="%{text:,}",
                colorscale="Blues",
                showscale=True,
                hovertemplate=(
                    "Actual: %{y}<br>"
                    "Predicted: %{x}<br>"
                    "Transactions: %{z:,}"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title="Actual vs Predicted Transactions",
            paper_bgcolor="#172337",
            plot_bgcolor="#172337",
            font_color="white",
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class",
            height=500
        )

        fig.update_yaxes(autorange="reversed")

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Top-left: True Negatives (TN) | "
            "Top-right: False Positives (FP) | "
            "Bottom-left: False Negatives (FN) | "
            "Bottom-right: True Positives (TP)."
        )

        st.divider()

        # ==========================================
        # CLASSIFICATION REPORT
        # ==========================================

        st.subheader("Detailed Classification Report")

        report = metrics.get("classification_report", {})

        report_rows = []

        for label in ["0", "1", "macro avg", "weighted avg"]:

            if label in report:

                report_rows.append({
                    "Class": (
                        "Genuine" if label == "0"
                        else "Fraudulent" if label == "1"
                        else label.title()
                    ),
                    "Precision": report[label]["precision"],
                    "Recall": report[label]["recall"],
                    "F1 Score": report[label]["f1-score"],
                    "Support": report[label]["support"]
                })

        if report_rows:

            report_df = pd.DataFrame(report_rows)

            st.dataframe(
                report_df,
                hide_index=True,
                width="stretch"
            )

        st.divider()

        # ==========================================
        # MODEL CONFIGURATION
        # ==========================================

        st.subheader("Model Configuration")

        c1, c2 = st.columns(2)

        with c1:

            st.write("**Algorithm:** Logistic Regression")

            st.write("**Feature Scaling:** StandardScaler")

            st.write(f"**Input Features:** {len(features)}")

        with c2:

            st.write(
                "**Training Samples:**",
                f"{metrics['training_samples']:,}"
            )

            st.write(
                "**Testing Samples:**",
                f"{metrics['testing_samples']:,}"
            )

            st.write("**Training Split:** 80%")

            st.write("**Testing Split:** 20%")

        st.divider()

        # ==========================================
        # TECHNOLOGY STACK
        # ==========================================

        st.subheader("Technology Stack")

        st.write(
            "Python · Pandas · NumPy · Scikit-learn · "
            "Streamlit · Plotly · Joblib"
        )

        st.info(
            "Evaluation metrics are calculated on the held-out test set "
            "and loaded from the saved training results."
        )


# ==========================================

# ==========================================
# PAGE 4: MANUAL TRANSACTION TESTING
# ==========================================


# ==========================================
# PAGE 4: MANUAL TRANSACTION TESTING
# ==========================================

elif page == "Manual Testing":

    st.title("Manual Transaction Testing")

    st.write(
        "Test transactions using simple mode or advanced "
        "feature-level testing."
    )

    # Select testing mode
    testing_mode = st.radio(
        "Choose Testing Mode",
        ["Simple Testing", "Advanced Testing"],
        horizontal=True
    )

    st.divider()


    # ==========================================
    # MODE 1: SIMPLE TESTING
    # ==========================================

    if testing_mode == "Simple Testing":

        st.subheader("Simple Transaction Testing")

        st.info(
            "Select a transaction using its ID or load a random "
            "sample. FraudLens automatically processes the "
            "required model features."
        )

        # Load a random transaction
        if st.button(
            "📥 Load Random Sample Transaction",
            use_container_width=True
        ):

            sample_transaction = df.sample(n=1).iloc[0]

            st.session_state["simple_transaction_id"] = int(
                sample_transaction["id"]
            )

            st.rerun()

        # Transaction ID selection
        selected_id = st.number_input(
            "Enter or select Transaction ID",
            min_value=int(df["id"].min()),
            max_value=int(df["id"].max()),
            value=int(df["id"].min()),
            step=1,
            key="simple_transaction_id"
        )

        st.caption(
            "The model features are retrieved automatically. "
            "You do not need to enter V1–V28."
        )

        # Find selected transaction
        matching_rows = df[df["id"] == selected_id]

        # Display transaction amount before analysis
        if not matching_rows.empty:

            transaction = matching_rows.iloc[0]

            st.divider()
            st.subheader("Selected Transaction Details")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Transaction ID",
                    int(transaction["id"])
                )

            with col2:
                st.metric(
                    "Transaction Amount",
                    f"{transaction['Amount']:,.2f}"
                )

        else:
            st.warning(
                "Transaction ID not found. Please select "
                "a valid transaction from the dataset."
            )

        # Analyze transaction
        if st.button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True,
            key="simple_analyze"
        ):

            if matching_rows.empty:

                st.error(
                    "Unable to analyze. Please enter a valid "
                    "transaction ID from the dataset."
                )

            else:

                transaction = matching_rows.iloc[0]

                transaction_input = pd.DataFrame(
                    [
                        [
                            transaction[feature]
                            for feature in features
                        ]
                    ],
                    columns=features
                )

                prediction, probability = predict_transaction(
                    transaction_input
                )

                st.divider()
                st.subheader("Transaction Analysis Result")

                show_prediction(prediction, probability)

                # Actual dataset label
                actual_class = int(transaction["Class"])

                actual_label = (
                    "Fraudulent"
                    if actual_class == 1
                    else "Genuine"
                )

                # Model prediction label
                predicted_label = (
                    "Fraudulent"
                    if int(prediction) == 1
                    else "Genuine"
                )

                st.divider()
                st.subheader("Prediction Comparison")

                st.write(
                    f"**Actual Dataset Label:** {actual_label}"
                )

                st.write(
                    f"**Model Prediction:** {predicted_label}"
                )

                # Compare actual and predicted labels
                if int(prediction) == actual_class:

                    st.success(
                        "Correct Prediction! The model prediction "
                        "matches the actual dataset label."
                    )

                else:

                    st.warning(
                        "Incorrect Prediction. The model prediction "
                        "differs from the actual dataset label."
                    )

                st.info(
                    "The actual label is displayed for demonstration "
                    "because this is a labelled dataset. In real-world "
                    "deployment, the actual outcome may not be "
                    "immediately available."
                )

   
    # ==========================================
    # MODE 2: ADVANCED TESTING
    # ==========================================

    elif testing_mode == "Advanced Testing":

        st.subheader("Advanced Transaction Testing")

        st.warning(
            "This mode is intended for developers and testers "
            "familiar with anonymized PCA features V1–V28."
        )

        st.write(
            "Enter values manually or load a sample transaction "
            "from the dataset."
        )

        # Load Sample Transaction
        if st.button(
            "📥 Load Sample Transaction",
            use_container_width=True,
            key="advanced_load_sample"
        ):

            sample_transaction = df.sample(n=1).iloc[0]

            for feature in features:

                if feature == "Amount":
                    widget_key = "manual_amount"
                else:
                    widget_key = f"manual_{feature}"

                st.session_state[widget_key] = float(
                    sample_transaction[feature]
                )

            st.session_state["advanced_sample_loaded"] = True

            st.rerun()

        # Display confirmation
        if st.session_state.get("advanced_sample_loaded", False):

            st.success(
                "Sample transaction loaded successfully! "
                "All feature values have been populated."
            )

            del st.session_state["advanced_sample_loaded"]

        input_values = {}

        with st.form("manual_transaction_form"):

            st.markdown("**Transaction Amount**")

            if "Amount" in features:

                input_values["Amount"] = st.number_input(
                    "Amount",
                    min_value=0.0,
                    value=0.0,
                    step=1.0,
                    format="%.2f",
                    key="manual_amount"
                )

            st.divider()

            st.markdown("**Anonymized Transaction Features**")

            other_features = [
                feature for feature in features
                if feature != "Amount"
            ]

            feature_columns = st.columns(3)

            for i, feature in enumerate(other_features):

                with feature_columns[i % 3]:

                    input_values[feature] = st.number_input(
                        feature,
                        min_value=-1000000.0,
                        max_value=1000000.0,
                        value=0.0,
                        step=0.01,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )

            st.divider()

            submitted = st.form_submit_button(
                "Analyze Transaction",
                width="stretch"
            )

        if submitted:

            manual_transaction = pd.DataFrame(
                [
                    [
                        input_values[feature]
                        for feature in features
                    ]
                ],
                columns=features
            )

            prediction, probability = predict_transaction(
                manual_transaction
            )

            st.divider()

            st.subheader("Manual Transaction Result")

            show_prediction(prediction, probability)

            st.caption(
                "This is a model estimate based on the supplied "
                "feature values. It is not confirmation of actual fraud."
            )

            with st.expander("View submitted feature values"):

                st.dataframe(
                    manual_transaction,
                    width="stretch"
                )



# ============================================================
# PAGE 5: FRAUDLENS AI COPILOT
# ============================================================

elif page == "FraudLens Copilot":

    st.title("🤖 FraudLens AI Copilot")
    st.write(
        "Your intelligent fraud investigation and analytics assistant."
    )

    st.info(
        "Ask about transactions, fraud probability, dataset statistics "
        "or model performance."
    )

    # Example questions
    st.markdown("### 💡 Try asking")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔍 Investigate transaction 250", use_container_width=True):
            st.session_state.selected_prompt = "Investigate transaction 250"

        if st.button("📊 What is the model accuracy?", use_container_width=True):
            st.session_state.selected_prompt = "What is the model accuracy?"

        if st.button("🚨 How many fraudulent transactions are there?", use_container_width=True):
            st.session_state.selected_prompt = "How many fraudulent transactions are in the dataset?"

    with col2:
        if st.button("🧠 Why was a transaction flagged?", use_container_width=True):
            st.session_state.selected_prompt = "Why was transaction 250 flagged?"

        if st.button("📈 What is the fraud detection rate?", use_container_width=True):
            st.session_state.selected_prompt = "What is the fraud rate?"

        if st.button("💰 What is the average transaction amount?", use_container_width=True):
            st.session_state.selected_prompt = "What is the average transaction amount?"

    # Initialize chat history
    if "copilot_messages" not in st.session_state:
        st.session_state.copilot_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm FraudLens Copilot. 👋\n\n"
                    "I can help you investigate transactions and understand "
                    "your fraud detection analytics.\n\n"
                    "Try asking: **How many fraudulent transactions are in "
                    "the dataset?**"
                ),
            }
        ]

    # Display previous messages
    for message in st.session_state.copilot_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    
    # Chat input
    user_question = st.chat_input(
        "Ask FraudLens Copilot a question..."
    )

    # Use selected example question
    if "selected_prompt" in st.session_state:
        user_question = st.session_state.selected_prompt
        del st.session_state.selected_prompt


    if user_question:

        st.session_state.copilot_messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing your question..."):

                try:
                    result = answer_question(
                        user_question,
                        df,
                        saved,
                    )

                    if isinstance(result, tuple):
                        response, fig = result
                    else:
                        response = result
                        fig = None

                except Exception as error:
                    response = (
                        "I encountered an issue while processing your "
                        f"question: {error}"
                    )
                    fig = None

                st.markdown(response)

                # Display chart when available
                if fig is not None:
                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

        # Save assistant response
        st.session_state.copilot_messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

    if st.button("Clear Chat"):
        st.session_state.copilot_messages = []
        st.rerun()

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "FraudLens | AI-Powered Fraud Detection | "
    "Built using Python, Scikit-learn and Streamlit"
)

