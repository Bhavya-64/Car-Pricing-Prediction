# ============================================================
# classification_models.py
# Multiple classifiers for pricing prediction (FIXED)
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# -------------------------------
# Logistic Regression (Baseline)
# -------------------------------
def train_logistic(X_train, y_train):

    print("\n===== LOGISTIC REGRESSION =====")

    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs"   # multiclass handled automatically
    )

    model.fit(X_train, y_train)
    return model


# -------------------------------
# Random Forest
# -------------------------------
def train_random_forest(X_train, y_train):

    print("\n===== RANDOM FOREST =====")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        random_state=42
    )

    model.fit(X_train, y_train)
    return model


# -------------------------------
# Gradient Boosting
# -------------------------------
def train_gradient_boosting(X_train, y_train):

    print("\n===== GRADIENT BOOSTING =====")

    model = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        random_state=42
    )

    model.fit(X_train, y_train)
    return model
