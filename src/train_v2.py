
import pandas as pd
import joblib
import matplotlib.pyplot as plt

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

print("====================================")
print("   OPSLENS AI - ITERATION 2")
print("====================================")

# Step 1: Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_tickets.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Step 2: Load dataset

df = pd.read_csv(DATA_PATH)

X = df["incident_text"]
y = df["priority"]

# Step 3: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 4: Create improved model

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=42
        )
    )
])

# Step 5: Train model

print("\nTraining improved model...")

model.fit(X_train, y_train)

print("Training completed!")

# Step 6: Predictions

y_pred = model.predict(X_test)

# Step 7: Evaluation

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

print("\n========== ITERATION 2 RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# Step 8: Confusion matrix

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=["low", "medium", "high"],
    display_labels=["Low", "Medium", "High"],
    cmap="Blues"
)

plt.title("OpsLens AI - Iteration 2 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_v2.png",
    dpi=300
)

plt.close()

# Step 9: Save model

joblib.dump(
    model,
    MODEL_DIR / "opslens_v2.pkl"
)

# Step 10: Save metrics

metrics = pd.DataFrame([{
    "Model": "Logistic Regression - Improved TF-IDF",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}])

metrics.to_csv(
    OUTPUT_DIR / "v2_metrics.csv",
    index=False
)

print("\nImproved model saved!")
print("Location: models/opslens_v2.pkl")

print("\nIteration 2 completed successfully!")
