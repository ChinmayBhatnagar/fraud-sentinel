"""
Step 2: Explore the fraud dataset.
Loads the raw Kaggle credit card fraud dataset and prints key stats
before we build any model.
"""

import pandas as pd

DATA_PATH = "data/creditcard.csv"


def main():
    print(f"Loading {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)

    print("\n=== Shape ===")
    print(f"Rows: {df.shape[0]:,}  Columns: {df.shape[1]}")

    print("\n=== Columns ===")
    print(list(df.columns))

    print("\n=== Missing values ===")
    missing = df.isnull().sum().sum()
    print(f"Total missing values: {missing}")

    print("\n=== Class balance (THE most important number) ===")
    counts = df["Class"].value_counts()
    pct = df["Class"].value_counts(normalize=True) * 100
    print(f"Legitimate (0): {counts[0]:,}  ({pct[0]:.4f}%)")
    print(f"Fraud      (1): {counts[1]:,}  ({pct[1]:.4f}%)")
    print(f"Imbalance ratio: 1 fraud per {counts[0] // counts[1]:,} legitimate transactions")

    print("\n=== Amount stats (all transactions) ===")
    print(df["Amount"].describe().round(2))

    print("\n=== Amount stats (fraud only) ===")
    print(df[df["Class"] == 1]["Amount"].describe().round(2))

    print("\n=== Amount stats (legitimate only) ===")
    print(df[df["Class"] == 0]["Amount"].describe().round(2))

    print("\nDone.")


if __name__ == "__main__":
    main()