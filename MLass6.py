# ==============================
# Machine Learning Clustering Assignment
# Gaussian Mixture Model + DBSCAN
# Using Iris Dataset
# ==============================

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN

print("Libraries Loaded Successfully")

# ==============================
# 1) Load & Preprocess Data
# ==============================
iris = load_iris()
X = iris.data
y = iris.target

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Data Ready")

# ==============================
# 2) Gaussian Mixture Model
# ==============================
gmm = GaussianMixture(n_components=3, random_state=0)
gmm_labels = gmm.fit_predict(X_scaled)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=gmm_labels, cmap='viridis')
plt.title("GMM Clustering (PCA 2D)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

n_clusters_gmm = len(np.unique(gmm_labels))
print("Number of clusters (GMM):", n_clusters_gmm)
print("Outliers (GMM): None (GMM does not detect noise)")

# ==============================
# 3) DBSCAN
# ==============================
dbscan = DBSCAN(eps=0.8, min_samples=5)
db_labels = dbscan.fit_predict(X_scaled)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=db_labels, cmap='plasma')
plt.title("DBSCAN Clustering (PCA 2D)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

unique_labels = np.unique(db_labels)
n_clusters_dbscan = len(unique_labels[unique_labels != -1])
n_outliers = list(db_labels).count(-1)

print("Number of clusters (DBSCAN):", n_clusters_dbscan)
print("Number of outliers:", n_outliers)

print("\n===== SUMMARY =====")
print("GMM Clusters:", n_clusters_gmm)
print("DBSCAN Clusters:", n_clusters_dbscan)
print("DBSCAN Outliers:", n_outliers)
print("====================")