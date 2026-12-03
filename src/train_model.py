import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "dataset" / "transactions.csv"
model_path = BASE_DIR / "models" / "fraud_detection_model.pkl"

print("\n========== FRAUDLENS MODEL TRAINING ==========")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(file_path)

# Remove ID column if it exists
if "id" in df.columns:
    df = df.drop(columns=["id"])

# Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

# Ensure all input features are numeric
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

features = X.columns.tolist()

print("\nDataset shape:", df.shape)
print("Number of features:", len(features))
print("\nClass distribution:")
print(y.value_counts())

# ==========================================
# SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# SCALE FEATURES
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# TRAIN MODEL
# ==========================================

model = LogisticRegression(max_iter=1000)

print("\nTraining model...")
model.fit(X_train_scaled, y_train)

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# ==========================================
# EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print("\n========== MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# SAVE MODEL AND EVALUATION RESULTS
# ==========================================

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report,
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test))
}

model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": features,
        "metrics": metrics
    },
    model_path
)

print("\nModel and evaluation metrics saved successfully!")
print("Saved at:", model_path)
print("\n========== TRAINING COMPLETED ==========")