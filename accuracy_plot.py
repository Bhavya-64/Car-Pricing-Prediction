# ============================================================
# accuracy_plot.py
# Accuracy Visualization (Run AFTER main_pipeline.py)
# ============================================================

import json
import matplotlib.pyplot as plt
import os

# -------------------------------
# Ensure plots folder exists
# -------------------------------
os.makedirs("plots", exist_ok=True)

# -------------------------------
# Load saved results
# -------------------------------
with open("classification_results.json", "r") as f:
    results = json.load(f)

models = list(results.keys())
accuracies = list(results.values())

# -------------------------------
# Plot Accuracy Graph
# -------------------------------
plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.ylim(0, 1.05)
plt.xlabel("Classification Models")
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison of Classification Models")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()

# ✅ SAVE THE GRAPH
plt.savefig("plots/accuracy_comparison.png", dpi=300)

# Optional: display the graph
plt.show()
plt.close()
