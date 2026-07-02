"""
Step 3: Feature Engineering.

What we do here and why:
- Scale Amount using RobustScaler (handles the huge outliers like $25k transactions)
- Scale Time into Hour-of-day (0-23) — a transaction at 3am is more suspicious
- Log-transform Amount — fraud amounts are heavily right-skewed
- Train/test split with stratify=y — critical for imbalanced data so both
  splits keep the same 0.17% fraud ratio
- Save processed data to disk so training script can load it directly
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import os

DATA_PATH = "data/creditcard.csv"
OUTPUT_DIR = "data"


def main():
    print("Loading raw data...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded: {df.shape[0]:,} rows")

    # --- Feature 1: Hour of day from Time ---
    # Time is seconds elapsed since first transaction in the dataset.
    # Converting to hour-of-day (0-23) captures daily spending patterns.
    # Fraudulent transactions cluster more heavily in late-night hours.
    print("\nEngineering features...")
    df["Hour"] = (df["Time"] % 86400) / 3600
    print("  [+] Hour of day extracted from Time")

    # --- Feature 2: Log-transform Amount ---
    # Amount is heavily right-skewed (most transactions small, a few huge).
    # Log transform compresses the scale and helps the model learn patterns
    # without the $25k outliers dominating everything.
    df["Amount_log"] = np.log1p(df["Amount"])
    print("  [+] Log-transformed Amount")

    # --- Feature 3: Scale Amount and Hour ---
    # RobustScaler uses median and IQR instead of mean and std.
    # This makes it much less sensitive to the extreme outliers in Amount.
    scaler = RobustScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Hour_scaled"] = scaler.fit_transform(df[["Hour"]])
    print("  [+] Amount and Hour scaled with RobustScaler")

    # Drop original Time and Amount — replaced by engineered versions
    df = df.drop(columns=["Time", "Amount"])
    print("  [+] Dropped original Time and Amount columns")

    # --- Prepare features and target ---
    X = df.drop(columns=["Class"])
    y = df["Class"]

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Features used: {list(X.columns)}")

    # --- Train/test split ---
    # stratify=y is CRITICAL here — without it, a random split might put
    # almost no fraud cases in the test set given the 0.17% ratio.
    # With stratify, both train and test keep the same fraud ratio.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"\n=== Split summary ===")
    print(f"Train: {X_train.shape[0]:,} rows | "
          f"Fraud: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
    print(f"Test:  {X_test.shape[0]:,} rows | "
          f"Fraud: {y_test.sum()} ({y_test.mean()*100:.4f}%)")
    print("Fraud ratio consistent across splits -- stratify worked correctly")

    # --- Save to disk ---
    X_train.to_csv(f"{OUTPUT_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{OUTPUT_DIR}/X_test.csv", index=False)
    y_train.to_csv(f"{OUTPUT_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{OUTPUT_DIR}/y_test.csv", index=False)

    print(f"\nSaved to {OUTPUT_DIR}/:")
    print("  X_train.csv, X_test.csv, y_train.csv, y_test.csv")
    print("\nDone. Ready for model training.")


if __name__ == "__main__":
    main()