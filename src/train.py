
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

print("====================================")
print("       OPSLENS AI MODEL TRAINING")
print("====================================")

# Step 1: Set project paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_tickets.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Step 2: Load cleaned dataset

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# Step 3: Prepare input and output

X = df["incident_text"]
y = df["priority"]

print("\nInput data (X):", X.shape)
print("Target data (y):", y.shape)

# Step 4: Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Step 5: Create ML pipeline

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 1),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# Step 6: Train the model

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Step 7: Make predictions

y_pred = model.predict(X_test)

# Step 8: Evaluate the model

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

# Step 9: Create confusion matrix

display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=["low", "medium", "high"],
    display_labels=["Low", "Medium", "High"],
    cmap="Blues"
)

plt.title("OpsLens AI - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_baseline.png",
    dpi=300
)

plt.close()

# Step 10: Save trained model

joblib.dump(
    model,
    MODEL_DIR / "opslens_baseline.pkl"
)

# Step 11: Save evaluation results

metrics = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}])

metrics.to_csv(
    OUTPUT_DIR / "baseline_metrics.csv",
    index=False
)

print("\nModel saved successfully!")
print("Location: models/opslens_baseline.pkl")

print("\nEvaluation saved successfully!")
print("Location: outputs/baseline_metrics.csv")

print("\nConfusion matrix saved successfully!")
print("Location: outputs/confusion_matrix_baseline.png")

print("\nOPSLENS AI TRAINING COMPLETED!")