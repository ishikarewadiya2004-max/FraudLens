# FraudLens – AI-Powered Credit Card Fraud Detection & Investigation Platform

FraudLens is a machine learning-powered fraud detection and investigation platform designed to identify potentially fraudulent credit card transactions, analyze transaction patterns, and provide meaningful insights through an interactive banking analytics dashboard.

It combines Machine Learning, Python, Streamlit, and Google's Gemini AI to make fraud analysis more accessible, explainable, and interactive.

## Project Overview

Credit card fraud is a major challenge for financial institutions. Identifying suspicious transactions accurately and quickly is essential to reducing financial losses and improving transaction security.

FraudLens addresses this problem using a Logistic Regression classification model trained to distinguish between genuine and fraudulent transactions. It also provides an interactive dashboard and an AI-powered assistant to help users investigate transactions and understand model predictions.

## Key Features

### 1. Fraud Detection Dashboard
- Overview of transaction data.
- Genuine versus fraudulent transaction statistics.
- Interactive visualizations and analytical summaries.

### 2. Transaction Analysis
- Explore individual transaction records.
- Analyze transaction amounts and patterns.
- Examine genuine and fraudulent transaction distributions.

### 3. Model Insights
- View machine learning model evaluation metrics.
- Understand model performance through analytical summaries.

### 4. Manual Transaction Testing
- Test transactions using transaction IDs.
- Enter transaction features manually.
- Generate fraud predictions and estimated fraud probabilities.
- Compare predictions with actual dataset labels when available.

### 5. FraudLens AI Copilot
- Powered by Google's Gemini API.
- Answer questions about fraud detection and machine learning.
- Investigate individual transactions.
- Explain model predictions and important risk factors.
- Provide analytical insights through natural-language questions.


## Application Screenshots

### 1. Dashboard Overview
![FraudLens Overview](screenshots/overview.webp)

### 2. Transaction Records
![Overview Transaction Records](screenshots/overview-transaction-records.webp)

### 3. Transaction Analysis
![Transaction Analysis](screenshots/transaction-analysis.webp)

### 4. Transaction Analysis Results
![Transaction Analysis Results](screenshots/transaction-analysis-result.webp)

### 5. Model Insights
![Model Insights](screenshots/model-insights.webp)

### 6. Confusion Matrix
![Confusion Matrix](screenshots/confusion-matrix.webp)

### 7. Manual Transaction Testing
![Manual Testing](screenshots/manual-testing.webp)

### 8. Manual Testing Results
![Manual Testing Results](screenshots/manual-testing-result.webp)

### 9. Advanced Testing
![Advanced Testing](screenshots/advanced-testing.webp)

### 10. Advanced Testing Features
![Advanced Testing Features](screenshots/advanced-testing-features.webp)

### 11. FraudLens AI Copilot
![FraudLens Copilot](screenshots/fraudlens-copilot.webp)

### 12. AI Copilot Chat
![FraudLens Copilot Chat](screenshots/fraudlens-copilot-chat.webp)

### 13. Model Configuration
![Model Configuration](screenshots/model-configuration.webp)

## Machine Learning Model

FraudLens uses Logistic Regression for binary classification.

**Model input features:**
- Amount
- V1 to V28

The transaction ID and actual class label are excluded from model input.

**Data preprocessing:**
- Feature scaling using StandardScaler.
- Training and testing dataset separation.
- Binary classification:
  - 0 – Genuine transaction
  - 1 – Fraudulent transaction

## Model Performance

The model achieved the following results on the held-out test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 96.50% |
| Precision | 97.72% |
| Recall | 95.22% |
| F1-Score | 96.45% |
| ROC-AUC | 0.9935 |

These metrics describe performance on the available test dataset. The dataset is balanced, so these results should not be interpreted as a guarantee of performance on real-world banking transactions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Frontend / Dashboard | Streamlit |
| AI Integration | Google Gemini API |
| Model Storage | Joblib / Pickle |
| Development Environment | VS Code, Git, GitHub |

## Project Structure

```text

FraudLens/
│
├── app.py
├── app_backup.py
├── check_models.py
├── requirements.txt
├── .gitignore
│
├── copilot/
│   ├── __init__.py
│   └── assistant.py
│
├── models/
│   └── fraud_detection_model.pkl
│
├── src/
│   ├── data_preprocessing.py
│   └── train_model.py
│
├── screenshots/
│   ├── overview.webp
│   ├── transaction-analysis.webp
│   ├── model-insights.webp
│   ├── manual-testing.webp
│   └── fraudlens-copilot.webp
│
└── dataset/
    └── transactions.csv

```

Note: The dataset and environment files are excluded from the GitHub repository.

## Dataset

FraudLens uses the Credit Card Fraud Detection 2023 dataset obtained from Kaggle.

- Total transactions: 568,630
- Genuine transactions: 284,315
- Fraudulent transactions: 284,315
- Target column: `Class`
- `Class = 0`: Genuine
- `Class = 1`: Fraudulent

Download the dataset separately and place the transaction CSV at:

```text
dataset/transactions.csv
```

The dataset is not included in this repository because of its large file size.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ishikarewadiya2004-max/FraudLens.git
```

### 2. Navigate to the project directory

```bash
cd FraudLens
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If script execution is restricted, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API

Create a `.env` file in the root project directory and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get an API key from Google AI Studio:

https://aistudio.google.com/apikey

Keep your API key private. Never commit your `.env` file to GitHub.

### 7. Add the dataset

Download the Credit Card Fraud Detection 2023 dataset from Kaggle and place the CSV file inside the `dataset` folder with the filename:

```text
transactions.csv
```

### 8. Run the application

```bash
streamlit run app.py
```

The FraudLens dashboard will open in your browser.

## Important Notes

- The trained model is included in the repository.
- The original dataset must be downloaded separately.
- Gemini AI functionality requires a valid API key in the `.env` file.
- Fraud probability represents a model estimate, not confirmation of fraudulent activity.
- Actual dataset labels are available only for labelled transactions.

## Future Enhancements

- Advanced model explainability and visualization.
- Downloadable PDF investigation reports.
- Improved conversational context in the AI Copilot.
- Enhanced dashboard design and analytics.
- Real-time transaction monitoring and alert integration.

## Project Objective

The objective of FraudLens is to demonstrate how machine learning and generative AI can work together to support financial fraud detection, transaction investigation, and data-driven decision-making.

---

**Developed as a Machine Learning and AI project.**

**GitHub:** https://github.com/ishikarewadiya2004-max/FraudLens
