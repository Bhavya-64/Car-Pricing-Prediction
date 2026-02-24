# ============================================================
# data_loader.py
# Responsible for loading and basic inspection of dataset
# ============================================================

import pandas as pd

def load_dataset(file_path):
    """
    Loads the complete dataset from Excel file and performs
    basic inspection to ensure data integrity.
    """

    print("=" * 60)
    print("STEP 1: LOADING DATASET")
    print("=" * 60)

    # Load dataset
    df = pd.read_excel(file_path)

    # Dataset shape
    print("Dataset loaded successfully.")
    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    # Column names
    print("\nColumn Names:")
    for col in df.columns:
        print(" -", col)

    # Preview dataset
    print("\nFirst 5 records:")
    print(df.head())

    return df
