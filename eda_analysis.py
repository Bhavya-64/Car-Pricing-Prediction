# ============================================================
# eda_analysis.py
# Exploratory Data Analysis + Correlation Heatmap (Saved)
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df):
    print("\nGenerating Correlation Heatmap...")

    # -------------------------------
    # Select numeric columns
    # -------------------------------
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    # -------------------------------
    # Compute correlation matrix
    # -------------------------------
    corr_matrix = numeric_df.corr()   # ✅ THIS LINE WAS MISSING

    # -------------------------------
    # Plot heatmap
    # -------------------------------
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        annot=False,
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap (Numeric Features)")
    plt.tight_layout()

    # -------------------------------
    # Save plot
    # -------------------------------
    plt.savefig("plots/correlation_heatmap.png", dpi=300)

    plt.show()
    plt.close()
