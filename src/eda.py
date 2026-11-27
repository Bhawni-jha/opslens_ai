
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

print("Starting OpsLens AI - EDA")

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_tickets.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# 1. Basic information
print("\nDataset shape:")
print(df.shape)

print("\nPriority counts:")
print(df["priority"].value_counts())

# 2. Priority percentages
print("\nPriority percentages:")
print(
    (df["priority"].value_counts(normalize=True) * 100).round(2)
)

# 3. Priority distribution graph
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="priority",
    order=["low", "medium", "high"]
)

plt.title("IT Incident Priority Distribution")
plt.xlabel("Incident Priority")
plt.ylabel("Number of Tickets")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "priority_distribution.png",
    dpi=300
)

plt.show()

# 4. Find most common words
vectorizer = CountVectorizer(
    stop_words="english",
    max_features=15
)

word_matrix = vectorizer.fit_transform(df["incident_text"])

word_counts = word_matrix.sum(axis=0).A1

words = vectorizer.get_feature_names_out()

word_frequency = pd.DataFrame({
    "word": words,
    "frequency": word_counts
})

word_frequency = word_frequency.sort_values(
    by="frequency",
    ascending=False
)

print("\nTop 15 common words:")
print(word_frequency.to_string(index=False))

# 5. Most common words graph
plt.figure(figsize=(10, 6))

sns.barplot(
    data=word_frequency,
    x="frequency",
    y="word"
)

plt.title("Top 15 Common Words in IT Tickets")
plt.xlabel("Frequency")
plt.ylabel("Words")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "common_words.png",
    dpi=300
)

plt.show()

print("\nEDA completed successfully!")
print("Graphs saved inside outputs folder.")
