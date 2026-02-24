# ============================================================
# evaluation_metrics.py
# Accuracy, Precision, Recall, F1 Score
# ============================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, average="weighted")
    rec = recall_score(y_test, predictions, average="weighted")
    f1 = f1_score(y_test, predictions, average="weighted")

    print("\n===== Evaluation:", model_name, "=====")
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1 Score :", f1)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return acc, prec, rec, f1
import matplotlib.pyplot as plt

def plot_classification_metrics(results_df):
    """
    Plots Accuracy, Precision, Recall, and F1-score comparison
    """

    print("\nGenerating Classification Accuracy Graph...")

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

    results_df.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Classification Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()
