
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support
)


# 1. Project paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_tickets.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load dataset

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df["incident_text"]
y = df["priority"].str.lower()

print("\nDataset distribution:")
print(y.value_counts())


# 3. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Experiment with different class weights

experiments = [
    ("Balanced", "balanced"),
    ("Low weight 1.25", 1.25),
    ("Low weight 1.50", 1.50),
    ("Low weight 1.75", 1.75),
    ("Low weight 2.00", 2.00)
]

results = []
trained_models = {}

for experiment_name, low_weight in experiments:

    print("\n" + "=" * 55)
    print("Training:", experiment_name)
    print("=" * 55)

    if low_weight == "balanced":
        weights = "balanced"
    else:
        weights = {
            "low": low_weight,
            "medium": 1.0,
            "high": 1.0
        }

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
                max_iter=2000,
                class_weight=weights,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    low_precision, low_recall, low_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=["low"],
            zero_division=0
        )
    )

    high_precision, high_recall, high_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=["high"],
            zero_division=0
        )
    )

    medium_precision, medium_recall, medium_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=["medium"],
            zero_division=0
        )
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print(f"Low Precision: {low_precision[0]:.4f}")
    print(f"Low Recall: {low_recall[0]:.4f}")

    print(f"Medium Recall: {medium_recall[0]:.4f}")
    print(f"High Recall: {high_recall[0]:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    results.append({
        "Experiment": experiment_name,
        "Accuracy": accuracy,
        "Weighted F1": weighted_f1,
        "Macro F1": macro_f1,
        "Low Precision": low_precision[0],
        "Low Recall": low_recall[0],
        "Medium Recall": medium_recall[0],
        "High Recall": high_recall[0]
    })

    trained_models[experiment_name] = model


# 5. Compare all experiments

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    OUTPUT_DIR / "v5_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("VERSION 5 MODEL COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))


# 6. Select best balanced model

# Prefer candidates with at least 60% High recall.
eligible = comparison[
    comparison["High Recall"] >= 0.60
]

if not eligible.empty:
    best_name = eligible.iloc[0]["Experiment"]
else:
    best_name = comparison.iloc[0]["Experiment"]

best_model = trained_models[best_name]

print("\nSelected model:", best_name)

joblib.dump(
    best_model,
    MODEL_DIR / "opslens_v5_best.pkl"
)


# 7. Save confusion matrix for selected model

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["high", "low", "medium"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["High", "Low", "Medium"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("OpsLens AI - Version 5 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_v5.png"
)

plt.close()


print("\nVersion 5 training completed!")
print("Best model:", best_name)
print("Model saved: models/opslens_v5_best.pkl")
print("Comparison saved: outputs/v5_comparison.csv")
print("Confusion matrix saved: outputs/confusion_matrix_v5.png")
