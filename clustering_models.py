# ============================================================
# clustering_models.py
# Multiple clustering techniques for pricing segmentation
# ============================================================

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score


# -------------------------------
# 1️⃣ K-Means Clustering
# -------------------------------
def kmeans_clustering(df, scaled_features, n_clusters=3):

    print("\n===== K-MEANS CLUSTERING =====")

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=30,
        max_iter=500,
        random_state=42
    )

    labels = model.fit_predict(scaled_features)
    score = silhouette_score(scaled_features, labels)

    print("Silhouette Score (KMeans):", score)

    df_out = df.copy()
    df_out["price_cluster"] = labels

    return df_out, score


# -------------------------------
# 2️⃣ Hierarchical Clustering (SAMPLED)
# -------------------------------
def hierarchical_clustering(df, scaled_features, n_clusters=3, sample_size=5000):

    print("\n===== HIERARCHICAL CLUSTERING (SAMPLED) =====")

    if len(scaled_features) > sample_size:
        X = scaled_features[:sample_size]
        df_sample = df.iloc[:sample_size].copy()
        print(f"Using sample of {sample_size} records")
    else:
        X = scaled_features
        df_sample = df.copy()

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)

    print("Silhouette Score (Hierarchical - Sampled):", score)

    df_sample["price_cluster"] = labels
    return df_sample, score


# -------------------------------
# 3️⃣ DBSCAN Clustering
# -------------------------------
def dbscan_clustering(df, scaled_features):

    print("\n===== DBSCAN CLUSTERING =====")

    model = DBSCAN(eps=1.2, min_samples=10)
    labels = model.fit_predict(scaled_features)

    df_out = df.copy()
    df_out["price_cluster"] = labels

    mask = labels != -1
    if len(set(labels[mask])) > 1:
        score = silhouette_score(scaled_features[mask], labels[mask])
        print("Silhouette Score (DBSCAN):", score)
    else:
        score = -1
        print("DBSCAN failed to form valid clusters")

    return df_out, score


# -------------------------------
# 4️⃣ Compare Clustering Techniques
# -------------------------------
def compare_clustering_methods(df, scaled_features, n_clusters=3):

    scores = {}

    _, scores["K-Means"] = kmeans_clustering(
        df, scaled_features, n_clusters
    )

    try:
        _, scores["Hierarchical"] = hierarchical_clustering(
            df, scaled_features, n_clusters
        )
    except Exception as e:
        print("Hierarchical failed:", e)
        scores["Hierarchical"] = -1

    try:
        _, scores["DBSCAN"] = dbscan_clustering(df, scaled_features)
    except Exception as e:
        print("DBSCAN failed:", e)
        scores["DBSCAN"] = -1

    print("\n===== CLUSTERING COMPARISON RESULTS =====")
    for k, v in scores.items():
        print(f"{k}: {v}")

    best_method = max(scores, key=scores.get)
    print("\n✅ Best Clustering Technique:", best_method)

    return best_method, scores
