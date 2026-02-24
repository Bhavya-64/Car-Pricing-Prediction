# ============================================================
# preprocessing.py
# Robust preprocessing (FINAL FIX)
# ============================================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_dataset(df):
    """
    Cleans dataset, fixes mixed datatypes,
    encodes categorical features, and scales numeric data.
    """

    print("\n" + "=" * 60)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 60)

    df = df.copy()

    # ------------------------------------------------
    # 1️⃣ Remove ID-like columns (not useful for ML)
    # ------------------------------------------------
    print("\nRemoving ID columns if present...")
    id_columns = [c for c in df.columns if "id" in c.lower()]
    print("Identified ID columns:", id_columns)
    df.drop(columns=id_columns, inplace=True, errors="ignore")

    # ------------------------------------------------
    # 2️⃣ Handle Missing Values
    # ------------------------------------------------
    print("\nHandling missing values...")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["object", "string"]:
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)

    # ------------------------------------------------
    # 3️⃣ Identify categorical columns (IMPORTANT)
    # ------------------------------------------------
    categorical_cols = df.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    print("\nCategorical columns identified:")
    print(categorical_cols)

    # Convert all categorical values to string
    for col in categorical_cols:
        df[col] = df[col].astype(str)

    # ------------------------------------------------
    # 4️⃣ Label Encoding
    # ------------------------------------------------
    print("\nEncoding categorical variables...")
    label_encoders = {}

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        label_encoders[col] = encoder
        print(f"Encoded: {col}")

    # -----------------------------------
    # ------------------------------------------------
    # 5️⃣ Feature Scaling (NUMERIC ONLY)
    # ------------------------------------------------
    print("\nScaling numeric features...")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    print("\nPreprocessing completed successfully.")

    # ✅ THIS RETURN MUST BE PRESENT AND INSIDE THE FUNCTION
    return df, df.values, scaler, label_encoders
