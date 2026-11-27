
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
)

if not DATA_PATH.exists():
    print("Dataset not found!")
    print("Please check the CSV file location and filename.")
    raise SystemExit

df = pd.read_csv(DATA_PATH, low_memory=False)

print("\n========== OPSLENS AI ==========")

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Column names:")
print(df.columns.tolist())

print("\n3. First five records:")
print(df.head())

print("\n4. Missing values:")
print(df.isnull().sum())

print("\n5. Dataset information:")
df.info()

print("\n6. Dataset loaded successfully!")
