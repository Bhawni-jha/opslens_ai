
import pandas as pd
import re
from pathlib import Path

print("Starting OpsLens AI preprocessing...")

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "cleaned_tickets.csv"

# Step 1: Load dataset
df = pd.read_csv(DATA_PATH, low_memory=False)

print("\nOriginal dataset shape:", df.shape)

# Step 2: Check required columns
required_columns = ["subject", "body", "priority"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Step 3: Keep English records if language column exists
if "language" in df.columns:
    df["language"] = df["language"].astype(str).str.strip().str.lower()
    df = df[df["language"] == "en"].copy()

print("After language filtering:", df.shape)

# Step 4: Remove rows with missing values
df = df.dropna(subset=["subject", "body", "priority"]).copy()

print("After removing missing values:", df.shape)

# Step 5: Remove duplicate records
df = df.drop_duplicates(subset=["subject", "body", "priority"])

print("After removing duplicates:", df.shape)

# Step 6: Combine subject and body
df["incident_text"] = (
    df["subject"].astype(str) + " " + df["body"].astype(str)
)

# Step 7: Clean text
def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

df["incident_text"] = df["incident_text"].apply(clean_text)

# Step 8: Remove empty descriptions
df = df[df["incident_text"].str.len() > 0].copy()

# Step 9: Clean priority labels
df["priority"] = df["priority"].astype(str).str.strip()

# Step 10: Keep useful columns
df = df[["incident_text", "priority"]].copy()

# Step 11: Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\n========== PREPROCESSING RESULTS ==========")

print("\nFinal dataset shape:")
print(df.shape)

print("\nPriority distribution:")
print(df["priority"].value_counts())

print("\nSample cleaned records:")
print(df.head())

print("\nCleaned dataset saved successfully!")
print("File location:", OUTPUT_PATH)
