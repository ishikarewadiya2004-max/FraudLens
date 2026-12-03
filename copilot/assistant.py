
import pandas as pd
import os
from dotenv import load_dotenv
from google import genai

# -----------------------------------------
# GEMINI AI CONFIGURATION
# -----------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"


# -----------------------------------------
# GEMINI AI RESPONSE FUNCTION
# -----------------------------------------


def generate_gemini_response(question, context=None):
    """
    Generate an AI response using Gemini.
    Returns None if Gemini is unavailable,
    allowing the application to use its fallback.
    """

    if not GEMINI_API_KEY:
        return None

    client = None

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        prompt = f"""
You are FraudLens Copilot, an intelligent AI assistant
for a credit card fraud detection and investigation platform.

Your role is to assist banking professionals, fraud analysts,
and users in understanding fraud detection and investigation.

IMPORTANT RESPONSE RULES:

1. Answer the user's question directly.
2. Never introduce yourself or repeat greetings.
3. Use simple, professional and understandable language.
4. Avoid unnecessarily long explanations.
5. Use Markdown formatting for readability.
6. Use headings when explaining multiple concepts.
7. Use bullet points for lists and important observations.
8. Highlight important terms using bold formatting.
9. Use examples when they genuinely help understanding.
10. Avoid repeating the same information.

FRAUD DETECTION RULES:

1. Never invent transaction details or model predictions.
2. Never claim a transaction is fraudulent without evidence.
3. Clearly distinguish predicted fraud from confirmed fraud.
4. Explain that model predictions are estimates.
5. Do not modify or contradict the supplied model metrics.
6. If information is unavailable, clearly say so.
7. Never present general banking knowledge as a
   finding from the FraudLens dataset.

RESPONSE FORMATTING:

- Start directly with the answer.
- Use short paragraphs.
- Use headings for detailed explanations.
- Use numbered steps for procedures.
- Use bold text for important conclusions.
- Keep responses concise but informative.
- Do not add unnecessary closing statements.
- Do not introduce yourself.

AVAILABLE FRAUDLENS CONTEXT:

{context if context else "No additional transaction context provided."}

USER QUESTION:

{question}

Now provide the most relevant answer.
"""

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if response and response.text:
            return response.text.strip()

        return None

    except Exception as e:
        print(f"Gemini API unavailable: {e}")
        return None

    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

# -----------------------------------------
# FRAUDLENS COPILOT - TRANSACTION INTELLIGENCE
# -----------------------------------------

def predict_transaction(row, model_bundle):
    """
    Predict whether a transaction is genuine or fraudulent
    using the existing trained FraudLens model.
    """

    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    features = model_bundle["features"]

    transaction_data = pd.DataFrame(
        [row[features].to_dict()],
        columns=features
    )

    scaled_data = scaler.transform(transaction_data)

    prediction = int(model.predict(scaled_data)[0])

    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_data)[0]
        fraud_index = list(model.classes_).index(1)
        probability = float(probabilities[fraud_index])

    return prediction, probability


# -----------------------------------------
# TRANSACTION LOOKUP
# -----------------------------------------

def find_transaction(transaction_id, df):
    """
    Find a transaction using its dataset ID.
    """

    if "id" not in df.columns:
        return None

    matches = df[df["id"] == transaction_id]

    if matches.empty:
        return None

    return matches.iloc[0]


# -----------------------------------------
# TRANSACTION INVESTIGATION ASSISTANT
# -----------------------------------------


def investigate_transaction(transaction_id, df, model_bundle):

    row = find_transaction(transaction_id, df)

    if row is None:
        return (
            f"I could not find transaction ID {transaction_id} "
            "in the available dataset."
        )

    prediction, probability = predict_transaction(
        row,
        model_bundle
    )

    actual_label = int(row["Class"])

    prediction_label = (
        "Fraudulent" if prediction == 1 else "Genuine"
    )

    actual_label_text = (
        "Fraudulent" if actual_label == 1 else "Genuine"
    )

    risk_percentage = (
        probability * 100 if probability is not None else None
    )

    response = f"""
### Transaction Investigation Report

**Transaction ID:** {transaction_id}

**Transaction Amount:** {row['Amount']:.2f}

**Model Prediction:** {prediction_label}

**Actual Dataset Label:** {actual_label_text}
"""

    if risk_percentage is not None:
        response += f"""
**Estimated Fraud Probability:** {risk_percentage:.2f}%
"""

        if risk_percentage >= 70:
            risk_level = "HIGH"
        elif risk_percentage >= 30:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        response += f"""
**Fraud Risk Level:** {risk_level}
"""

    response += """

**Investigation Recommendation:**

"""

    if prediction == 1:
        response += (
            "The model has classified this transaction as potentially "
            "fraudulent. Review the transaction details and escalate "
            "it for human investigation before taking action."
        )
    else:
        response += (
            "The model has classified this transaction as genuine. "
            "Continue normal monitoring and follow standard "
            "verification procedures."
        )

    response += """

*Note: A model prediction is an estimate, not confirmation of fraud.*
"""

    # Add Explainable AI feature analysis
    explanation, fig = explain_transaction(row, model_bundle)

    response += explanation

    return response, fig





# -----------------------------------------
# EXPLAINABLE AI - FEATURE CONTRIBUTIONS
# -----------------------------------------


def explain_transaction(row, model_bundle, top_n=5):

    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    features = model_bundle["features"]

    # Prepare transaction data
    input_data = pd.DataFrame(
        [row[features].to_dict()],
        columns=features
    )

    scaled_data = scaler.transform(input_data)

    # Calculate feature contributions
    coefficients = model.coef_[0]
    contributions = scaled_data[0] * coefficients

    feature_effects = pd.DataFrame({
        "Feature": features,
        "Contribution": contributions
    })

    # Sort features by absolute contribution
    feature_effects["Impact"] = (
        feature_effects["Contribution"].abs()
    )

    feature_effects = feature_effects.sort_values(
        by="Impact",
        ascending=False
    )

    # Prepare chart data
    chart_data = feature_effects.head(top_n).copy()
    chart_data = chart_data.sort_values(
        by="Contribution",
        ascending=True
    )

    # Separate fraud-increasing and fraud-decreasing features
    fraud_factors = feature_effects[
        feature_effects["Contribution"] > 0
    ].head(top_n)

    genuine_factors = feature_effects[
        feature_effects["Contribution"] < 0
    ].head(top_n)

    response = "\n### Why Did the Model Make This Prediction?\n"

    response += "\n**Features increasing fraud risk:**\n"

    if fraud_factors.empty:
        response += "\nNo features showed a positive contribution.\n"
    else:
        for _, item in fraud_factors.iterrows():
            response += (
                f"\n- **{item['Feature']}** "
                f"(contribution: {item['Contribution']:.4f})"
            )

    response += "\n\n**Features decreasing fraud risk:**\n"

    if genuine_factors.empty:
        response += "\nNo features showed a negative contribution.\n"
    else:
        for _, item in genuine_factors.iterrows():
            response += (
                f"\n- **{item['Feature']}** "
                f"(contribution: {item['Contribution']:.4f})"
            )

    response += (
        "\n\n*These are Logistic Regression feature contributions "
        "towards the fraud class, not proof of fraud or causation.*"
    )

    # Create feature contribution chart
    import plotly.graph_objects as go

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=chart_data["Contribution"],
        y=chart_data["Feature"],
        orientation="h",
        marker_color=[
            "red" if value > 0 else "green"
            for value in chart_data["Contribution"]
        ]
    ))

    fig.update_layout(
        title="Top Feature Contributions",
        xaxis_title="Contribution Towards Fraud",
        yaxis_title="Transaction Features",
        template="plotly_dark",
        height=400
    )

    return response, fig


# -----------------------------------------
# FRAUD ANALYTICS ASSISTANT
# -----------------------------------------

def answer_analytics_question(question, df, model_bundle):

    question = question.lower()

    total = len(df)
    genuine = int((df["Class"] == 0).sum())
    fraudulent = int((df["Class"] == 1).sum())

    fraud_rate = (fraudulent / total) * 100 if total else 0

    metrics = model_bundle.get("metrics", {})

    if "how many" in question or "total transaction" in question:
        return (
            f"The dataset contains **{total:,} transactions**:\n\n"
            f"- Genuine: {genuine:,}\n"
            f"- Fraudulent: {fraudulent:,}"
        )

    if "fraud rate" in question or "percentage" in question:
        return (
            f"The fraud rate in this dataset is **{fraud_rate:.2f}%**.\n\n"
            "This describes the dataset used in FraudLens, "
            "not the real-world rate of credit-card fraud."
        )

    if "accuracy" in question:
        value = metrics.get("accuracy")
        return (
            f"Model accuracy: **{value * 100:.2f}%**"
            if value is not None
            else "Accuracy information is not available in the model bundle."
        )

    if "precision" in question:
        value = metrics.get("precision")
        return (
            f"Model precision: **{value * 100:.2f}%**.\n\n"
            "Precision tells us how many transactions flagged as "
            "fraudulent were actually fraudulent in the evaluation data."
            if value is not None
            else "Precision information is not available."
        )

    if "recall" in question:
        value = metrics.get("recall")
        return (
            f"Model recall: **{value * 100:.2f}%**.\n\n"
            "Recall tells us how many actual fraudulent transactions "
            "the model successfully identified in the evaluation data."
            if value is not None
            else "Recall information is not available."
        )

    if "f1" in question:
        value = metrics.get("f1_score", metrics.get("f1"))
        return (
            f"Model F1 score: **{value * 100:.2f}%**."
            if value is not None
            else "F1 score information is not available."
        )

    if "roc" in question or "auc" in question:
        value = metrics.get("roc_auc")
        return (
            f"Model ROC-AUC: **{value:.4f}**."
            if value is not None
            else "ROC-AUC information is not available."
        )

    if "amount" in question:
        average = df["Amount"].mean()
        maximum = df["Amount"].max()

        return (
            f"Average transaction amount: **{average:.2f}**\n\n"
            f"Highest transaction amount: **{maximum:.2f}**"
        )

    return (
        "I can help you understand FraudLens analytics. Try asking:\n\n"
        "- How many transactions are in the dataset?\n"
        "- What is the fraud rate?\n"
        "- What is the model accuracy?\n"
        "- Explain precision.\n"
        "- What is the model recall?\n"
        "- What is the average transaction amount?"
    )


# -----------------------------------------
# COPILOT QUESTION ROUTER
# -----------------------------------------


import re





def answer_question(question, df, model_bundle):
    """
    Route questions based on transaction intent,
    analytics, or general Gemini AI queries.
    """

    question_lower = question.lower().strip()

    # -----------------------------------------
    # 1. IDENTIFY TRANSACTION ID
    # -----------------------------------------

    match = re.search(
        r"\b(?:transaction|txn)\s*#?\s*(\d+)\b",
        question_lower
    )

    if match:
        transaction_id = int(match.group(1))

        row = find_transaction(transaction_id, df)

        if row is None:
            return (
                f"I could not find transaction ID {transaction_id} "
                "in the available dataset."
            ), None

        # Get investigation report and chart
        investigation_text, investigation_fig = investigate_transaction(
            transaction_id,
            df,
            model_bundle
        )

        # -----------------------------------------
        # 2. IDENTIFY USER INTENT
        # -----------------------------------------

        full_report_keywords = [
            "investigate",
            "full report",
            "complete report",
            "investigation report"
        ]

        risk_keywords = [
            "risk factor",
            "risk factors",
            "contribution",
            "feature importance",
            "features increasing",
            "features decreasing"
        ]

        actual_status_keywords = [
            "actually fraudulent",
            "actually fraud",
            "actual label",
            "actual result",
            "is it fraud",
            "is it fraudulent"
        ]

        explanation_keywords = [
            "why",
            "explain",
            "reason",
            "reasons",
            "how was",
            "how did"
        ]

        # -----------------------------------------
        # 3. FULL INVESTIGATION
        # -----------------------------------------

        if any(
            keyword in question_lower
            for keyword in full_report_keywords
        ):
            return investigation_text, investigation_fig

        # -----------------------------------------
        # 4. RISK FACTORS ONLY
        # -----------------------------------------

        if any(
            keyword in question_lower
            for keyword in risk_keywords
        ):
            explanation, fig = explain_transaction(
                row,
                model_bundle
            )

            return explanation, fig

        # -----------------------------------------
        # 5. ACTUAL DATASET STATUS
        # -----------------------------------------

        if any(
            keyword in question_lower
            for keyword in actual_status_keywords
        ):
            actual_label = int(row["Class"])

            actual_status = (
                "Fraudulent" if actual_label == 1 else "Genuine"
            )

            prediction, probability = predict_transaction(
                row,
                model_bundle
            )

            predicted_status = (
                "Fraudulent" if prediction == 1 else "Genuine"
            )

            probability_text = (
                f"{probability * 100:.2f}%"
                if probability is not None
                else "Not available"
            )

            return (
                f"### Transaction {transaction_id}: Actual Status\n\n"
                f"**Model Prediction:** {predicted_status}\n\n"
                f"**Actual Dataset Label:** {actual_status}\n\n"
                f"**Estimated Fraud Probability:** {probability_text}\n\n"
                f"The model prediction and actual dataset label "
                f"{'match' if prediction == actual_label else 'do not match'}.\n\n"
                "*The actual label is available because this is a "
                "labelled dataset. In real-world transactions, the "
                "confirmed outcome may not be immediately known.*"
            ), None

        # -----------------------------------------
        # 6. WHY DID THE MODEL MAKE THIS PREDICTION?
        # -----------------------------------------

        if any(
            keyword in question_lower
            for keyword in explanation_keywords
        ):

            context = f"""
Actual FraudLens investigation for transaction {transaction_id}:

{investigation_text}

Use only the supplied transaction information.
Explain the model prediction using the feature contributions.
Do not invent details or repeat the entire report.
Clearly distinguish prediction from actual dataset label.
"""

            gemini_response = generate_gemini_response(
                question,
                context
            )

            if gemini_response:
                return gemini_response, None

            explanation, fig = explain_transaction(
                row,
                model_bundle
            )

            return explanation, fig

        # Default transaction response
        return investigation_text, investigation_fig

    # -----------------------------------------
    # 7. EXISTING ANALYTICS QUESTIONS
    # -----------------------------------------

    analytics_keywords = [
        "how many",
        "total transaction",
        "fraud rate",
        "percentage",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc",
        "auc",
        "amount"
    ]

    conceptual_question = any(
        phrase in question_lower
        for phrase in [
            "difference between",
            "compare",
            "comparison",
            "explain",
            "how does",
            "why is",
            "why do"
        ]
    )

    if (
        not conceptual_question
        and any(
            keyword in question_lower
            for keyword in analytics_keywords
        )
    ):
        return answer_analytics_question(
            question,
            df,
            model_bundle
        )

    # -----------------------------------------
    # 8. PREPARE GEMINI CONTEXT
    # -----------------------------------------

    total = len(df)

    genuine = int((df["Class"] == 0).sum())
    fraudulent = int((df["Class"] == 1).sum())

    fraud_rate = (
        (fraudulent / total) * 100 if total else 0
    )

    metrics = model_bundle.get("metrics", {})

    context = f"""
FraudLens Dataset Information:

Total transactions: {total}
Genuine transactions: {genuine}
Fraudulent transactions: {fraudulent}
Dataset fraud rate: {fraud_rate:.2f}%

Model Performance:
Accuracy: {metrics.get('accuracy', 'Not available')}
Precision: {metrics.get('precision', 'Not available')}
Recall: {metrics.get('recall', 'Not available')}
F1 Score: {metrics.get('f1_score', metrics.get('f1', 'Not available'))}
ROC-AUC: {metrics.get('roc_auc', 'Not available')}

The dataset is labelled and balanced.
The model uses Logistic Regression.
Its input features are Amount and V1–V28.
Do not treat predictions as confirmed fraud.
"""

    # -----------------------------------------
    # 9. GEMINI AI RESPONSE
    # -----------------------------------------

    gemini_response = generate_gemini_response(
        question,
        context
    )

    if gemini_response:
        return gemini_response

    # -----------------------------------------
    # 10. FALLBACK
    # -----------------------------------------

    return (
        "I'm currently unable to connect to Gemini AI.\n\n"
        "You can still ask me about:\n\n"
        "- Transaction investigations\n"
        "- Fraud rate and transaction statistics\n"
        "- Model accuracy, precision and recall\n"
        "- Average transaction amount\n\n"
        "Please try your question again in a little while."
    )
