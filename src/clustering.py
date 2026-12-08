import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

FEATURES = [
    "age", "Medu", "Fedu", "studytime", "failures", "absences",
    "G1", "G2", "G3", "health", "freetime", "goout"
]

def prepare_features(df):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Colonnes manquantes dans le CSV : " + ", ".join(missing))
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    x = x.fillna(x.median(numeric_only=True))
    return x

def evaluate_k(x_scaled, k_values=range(2, 7), random_state=42):
    rows = []
    for k in k_values:
        if k >= len(x_scaled):
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(x_scaled)
        score = silhouette_score(x_scaled, labels) if len(set(labels)) > 1 else float("nan")
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": score})
    return pd.DataFrame(rows)

def fit_kmeans(df, k=3, random_state=42):
    x = prepare_features(df)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(x_scaled)
    result = df.copy()
    result["Cluster"] = labels
    return result, model, scaler, x, x_scaled

def make_profile(clustered):
    numeric = [c for c in FEATURES if c in clustered.columns]
    profile = clustered.groupby("Cluster")[numeric].mean().round(2)
    profile["Effectif"] = clustered.groupby("Cluster").size()
    profile["Profil indicatif"] = profile["G3"].apply(
        lambda v: "Résultats élevés" if v >= 14 else
                  ("Résultats intermédiaires" if v >= 10 else "Profil à accompagner")
    )
    return profile.reset_index()
