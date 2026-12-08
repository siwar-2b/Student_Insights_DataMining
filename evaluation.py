
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)

from src.clustering import prepare_features

# 1. Charger le dataset
df = pd.read_csv("student_clusters.csv")

# 2. Préparer et normaliser les données
X = prepare_features(df)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Comparaison des différents K
inertias = []
silhouette_scores = []

print("===== COMPARAISON DES CLUSTERS =====")

for k in range(2, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    inertias.append(inertia)
    silhouette_scores.append(silhouette)

    print(
        f"K = {k} | "
        f"Inertie = {inertia:.2f} | "
        f"Silhouette = {silhouette:.4f}"
    )

# 4. Évaluation du modèle avec K = 3
final_model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

final_labels = final_model.fit_predict(X_scaled)

final_silhouette = silhouette_score(
    X_scaled, final_labels
)

final_davies = davies_bouldin_score(
    X_scaled, final_labels
)

print("\n===== EVALUATION FINALE K = 3 =====")
print("Nombre d'étudiants :", len(df))
print("Nombre de clusters :", len(set(final_labels)))
print("Silhouette Score :", round(final_silhouette, 4))
print("Davies-Bouldin Score :", round(final_davies, 4))

# 5. Graphique Elbow
plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), inertias, marker="o")
plt.xlabel("Nombre de clusters (K)")
plt.ylabel("Inertie")
plt.title("Méthode Elbow")
plt.xticks(range(2, 11))
plt.grid(True)
plt.tight_layout()
plt.savefig("elbow_method.png")
plt.show()

# 6. Graphique Silhouette
plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), silhouette_scores, marker="o")
plt.xlabel("Nombre de clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Comparaison des Silhouette Scores")
plt.xticks(range(2, 11))
plt.grid(True)
plt.tight_layout()
plt.savefig("silhouette_comparison.png")
plt.show()

print("\nGraphiques sauvegardés avec succès.")
