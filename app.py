
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Student Insights",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

st.title("🎓 Student Insights")
st.subheader("Segmentation des profils étudiants avec Machine Learning")

st.write("""
Cette application analyse les profils des étudiants avec trois algorithmes
de clustering : K-Means, DBSCAN et Clustering hiérarchique.

Elle permet également de comparer les résultats des datasets
Mathématiques et Portugais.
""")


# =====================================================
# 2. CHARGEMENT DES DONNEES
# =====================================================

@st.cache_data
def load_data(file_path):
    if not file_path.exists():
        return None

    try:
        df = pd.read_csv(file_path, sep=";")

        if len(df.columns) == 1:
            df = pd.read_csv(file_path)

        return df

    except Exception as e:
        st.error(f"Erreur de lecture : {e}")
        return None


math_df = load_data(DATA_DIR / "student-mat.csv")
por_df = load_data(DATA_DIR / "student-por.csv")

if math_df is None or por_df is None:
    st.error(
        "Vérifie la présence de student-mat.csv et student-por.csv "
        "dans le dossier data."
    )
    st.stop()


# =====================================================
# 3. VARIABLES UTILISEES
# =====================================================

FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "G3",
    "health",
    "freetime",
    "goout"
]


# =====================================================
# 4. PRETRAITEMENT
# =====================================================

def prepare_data(df):

    missing = [col for col in FEATURES if col not in df.columns]

    if missing:
        raise ValueError(f"Variables manquantes : {missing}")

    X = df[FEATURES].copy()

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")

    if X.empty:
        raise ValueError("Aucune variable exploitable.")

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    return X_scaled


# =====================================================
# 5. EVALUATION DES ALGORITHMES
# =====================================================

def evaluate_clustering(X_scaled, labels):

    labels = np.asarray(labels)

    # DBSCAN utilise -1 pour identifier le bruit.
    # On exclut ces points pour évaluer la séparation des groupes.
    valid_mask = labels != -1

    X_valid = X_scaled[valid_mask]
    labels_valid = labels[valid_mask]

    number_clusters = len(np.unique(labels_valid))
    number_noise = int(np.sum(labels == -1))

    silhouette = np.nan
    davies_bouldin = np.nan

    # Les métriques nécessitent au moins deux clusters
    # et moins de clusters que de points.
    if (
        number_clusters >= 2
        and len(labels_valid) > number_clusters
    ):
        silhouette = silhouette_score(
            X_valid,
            labels_valid
        )

        davies_bouldin = davies_bouldin_score(
            X_valid,
            labels_valid
        )

    return {
        "Nombre de clusters": number_clusters,
        "Points de bruit": number_noise,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Score": davies_bouldin
    }


# =====================================================
# 6. APPLICATION DES TROIS ALGORITHMES
# =====================================================

def run_algorithms(X_scaled, k, eps, min_samples):

    results = {}

    # K-MEANS
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    results["K-Means"] = kmeans.fit_predict(X_scaled)

    # DBSCAN
    dbscan = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    results["DBSCAN"] = dbscan.fit_predict(X_scaled)

    # CLUSTERING HIERARCHIQUE
    hierarchical = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    results["Hiérarchique"] = hierarchical.fit_predict(X_scaled)

    return results


# =====================================================
# 7. PROFILS DES CLUSTERS K-MEANS
# =====================================================

def create_profiles(df, labels):

    result = df.copy()
    result["Cluster"] = labels

    profile_columns = [
        col for col in [
            "G1", "G2", "G3",
            "studytime", "absences",
            "failures", "age"
        ]
        if col in result.columns
    ]

    profiles = result.groupby("Cluster").agg(
        Nombre_etudiants=("Cluster", "count"),
        **{
            col: (col, "mean")
            for col in profile_columns
        }
    ).reset_index()

    return result, profiles


# =====================================================
# 8. ANALYSE COMPLETE D'UN DATASET
# =====================================================

def analyze_dataset(df, k, eps, min_samples):

    X_scaled = prepare_data(df)

    labels_dict = run_algorithms(
        X_scaled,
        k,
        eps,
        min_samples
    )

    metrics = {}

    for algorithm, labels in labels_dict.items():
        metrics[algorithm] = evaluate_clustering(
            X_scaled,
            labels
        )

    # Préparation des résultats
    result_df = df.copy()

    for algorithm, labels in labels_dict.items():
        result_df[f"Cluster_{algorithm}"] = labels

    # La colonne Cluster conserve les résultats K-Means
    result_df["Cluster"] = labels_dict["K-Means"]

    # Profils basés sur K-Means
    _, profiles = create_profiles(
        df,
        labels_dict["K-Means"]
    )

    # PCA pour visualiser les mêmes données
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1]
    })

    pca_df["K-Means"] = labels_dict["K-Means"].astype(str)
    pca_df["DBSCAN"] = [
        "Bruit" if x == -1 else str(x)
        for x in labels_dict["DBSCAN"]
    ]
    pca_df["Hiérarchique"] = (
        labels_dict["Hiérarchique"].astype(str)
    )

    variance = pca.explained_variance_ratio_ * 100

    return {
        "data": result_df,
        "scaled": X_scaled,
        "labels": labels_dict,
        "metrics": metrics,
        "profiles": profiles,
        "pca": pca_df,
        "variance": variance
    }


# =====================================================
# 9. PARAMETRES DANS LA BARRE LATERALE
# =====================================================

st.sidebar.header("⚙️ Paramètres du clustering")

k = st.sidebar.slider(
    "Nombre de clusters K",
    min_value=2,
    max_value=8,
    value=3
)

st.sidebar.divider()

st.sidebar.subheader("Paramètres DBSCAN")

eps = st.sidebar.slider(
    "Epsilon (eps)",
    min_value=0.1,
    max_value=3.0,
    value=1.5,
    step=0.1
)

min_samples = st.sidebar.slider(
    "Nombre minimum de points",
    min_value=2,
    max_value=15,
    value=5
)

st.sidebar.info("""
K contrôle le nombre de groupes de K-Means et du clustering hiérarchique.

Eps et Min Samples contrôlent la détection des groupes avec DBSCAN.
""")


# =====================================================
# 10. EXECUTION DES ANALYSES
# =====================================================

try:
    math_analysis = analyze_dataset(
        math_df, k, eps, min_samples
    )

    por_analysis = analyze_dataset(
        por_df, k, eps, min_samples
    )

except Exception as e:
    st.error(f"Erreur pendant l'analyse : {e}")
    st.stop()


# =====================================================
# 11. COMPARAISON DES DATASETS
# =====================================================

st.header("📊 Comparaison des datasets")

comparison = pd.DataFrame({
    "Indicateur": [
        "Nombre d'étudiants",
        "Nombre de clusters K-Means",
        "Silhouette K-Means",
        "Silhouette DBSCAN",
        "Silhouette Hiérarchique"
    ],
    "Mathématiques": [
        len(math_df),
        math_analysis["metrics"]["K-Means"]["Nombre de clusters"],
        math_analysis["metrics"]["K-Means"]["Silhouette Score"],
        math_analysis["metrics"]["DBSCAN"]["Silhouette Score"],
        math_analysis["metrics"]["Hiérarchique"]["Silhouette Score"]
    ],
    "Portugais": [
        len(por_df),
        por_analysis["metrics"]["K-Means"]["Nombre de clusters"],
        por_analysis["metrics"]["K-Means"]["Silhouette Score"],
        por_analysis["metrics"]["DBSCAN"]["Silhouette Score"],
        por_analysis["metrics"]["Hiérarchique"]["Silhouette Score"]
    ]
})

st.dataframe(
    comparison.round(3),
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 12. COMPARAISON DES TROIS ALGORITHMES
# =====================================================

st.header("🤖 Comparaison des algorithmes")

st.write("""
Nous comparons les trois algorithmes avec les mêmes variables
et les mêmes données standardisées.
""")

def metrics_dataframe(analysis):

    rows = []

    for algorithm, values in analysis["metrics"].items():

        rows.append({
            "Algorithme": algorithm,
            "Nombre de clusters": values["Nombre de clusters"],
            "Points de bruit": values["Points de bruit"],
            "Silhouette Score": values["Silhouette Score"],
            "Davies-Bouldin Score": values["Davies-Bouldin Score"]
        })

    return pd.DataFrame(rows)


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

for tab, analysis, dataset_name in [
    (tab_math, math_analysis, "Mathématiques"),
    (tab_por, por_analysis, "Portugais")
]:

    with tab:

        st.subheader(
            f"Résultats des algorithmes - {dataset_name}"
        )

        metrics_df = metrics_dataframe(analysis)

        st.dataframe(
            metrics_df.round(3),
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            fig_silhouette = px.bar(
                metrics_df,
                x="Algorithme",
                y="Silhouette Score",
                color="Algorithme",
                title="Comparaison Silhouette Score",
                text_auto=".3f"
            )

            st.plotly_chart(
                fig_silhouette,
                use_container_width=True
            )

        with col2:

            fig_db = px.bar(
                metrics_df,
                x="Algorithme",
                y="Davies-Bouldin Score",
                color="Algorithme",
                title="Comparaison Davies-Bouldin Score",
                text_auto=".3f"
            )

            st.plotly_chart(
                fig_db,
                use_container_width=True
            )


# =====================================================
# 13. VISUALISATION PCA DES TROIS ALGORITHMES
# =====================================================

st.header("🔵 Visualisation des clusters en 2D avec PCA")

st.write("""
Chaque point représente un étudiant.
La couleur représente le groupe attribué par l'algorithme sélectionné.
Pour DBSCAN, les points isolés sont affichés comme du bruit.
""")

for tab, analysis, dataset_name in [
    (tab_math, math_analysis, "Mathématiques"),
    (tab_por, por_analysis, "Portugais")
]:

    with tab:

        st.subheader(
            f"Visualisation PCA - {dataset_name}"
        )

        pca_df = analysis["pca"]

        algorithm_choice = st.selectbox(
            "Choisir un algorithme",
            ["K-Means", "DBSCAN", "Hiérarchique"],
            key=f"pca_{dataset_name}"
        )

        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color=algorithm_choice,
            title=f"{algorithm_choice} - {dataset_name}",
            hover_data={
                "PC1": ":.2f",
                "PC2": ":.2f"
            },
            labels={
                "PC1": "Composante principale 1",
                "PC2": "Composante principale 2"
            }
        )

        fig_pca.update_traces(
            marker=dict(size=7, opacity=0.7)
        )

        st.plotly_chart(
            fig_pca,
            use_container_width=True
        )

        variance = analysis["variance"]

        st.caption(
            f"Variance expliquée par les deux axes : "
            f"{variance.sum():.2f}% "
            f"(PC1 : {variance[0]:.2f}% ; "
            f"PC2 : {variance[1]:.2f}%)"
        )


# =====================================================
# 14. REPARTITION DES CLUSTERS
# =====================================================

st.header("👥 Répartition des étudiants")

distribution_rows = []

for dataset_name, analysis in [
    ("Mathématiques", math_analysis),
    ("Portugais", por_analysis)
]:

    for algorithm, labels in analysis["labels"].items():

        unique_labels, counts = np.unique(
            labels,
            return_counts=True
        )

        for label, count in zip(unique_labels, counts):

            cluster_name = (
                "Bruit" if label == -1
                else f"Cluster {label}"
            )

            distribution_rows.append({
                "Dataset": dataset_name,
                "Algorithme": algorithm,
                "Cluster": cluster_name,
                "Nombre d'étudiants": count
            })


distribution_df = pd.DataFrame(distribution_rows)

selected_algorithm = st.selectbox(
    "Choisir l'algorithme pour la répartition",
    ["K-Means", "DBSCAN", "Hiérarchique"]
)

filtered_distribution = distribution_df[
    distribution_df["Algorithme"] == selected_algorithm
]

fig_distribution = px.bar(
    filtered_distribution,
    x="Cluster",
    y="Nombre d'étudiants",
    color="Dataset",
    barmode="group",
    title=f"Répartition des étudiants - {selected_algorithm}",
    text_auto=True
)

st.plotly_chart(
    fig_distribution,
    use_container_width=True
)


# =====================================================
# 15. PROFILS DES ETUDIANTS
# =====================================================

st.header("🔎 Analyse des profils des étudiants")

profile_tab_math, profile_tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

for tab, analysis, dataset_name in [
    (profile_tab_math, math_analysis, "Mathématiques"),
    (profile_tab_por, por_analysis, "Portugais")
]:

    with tab:

        st.subheader(
            f"Profils K-Means - {dataset_name}"
        )

        st.write("""
        Ces profils sont calculés à partir des groupes obtenus
        avec K-Means.
        """)

        st.dataframe(
            analysis["profiles"].round(2),
            use_container_width=True,
            hide_index=True
        )

        result_df = analysis["data"]

        if "G3" in result_df.columns:

            grade_df = (
                result_df.groupby("Cluster")["G3"]
                .mean()
                .reset_index()
            )

            grade_df["Cluster"] = (
                grade_df["Cluster"].astype(str)
            )

            fig_grade = px.bar(
                grade_df,
                x="Cluster",
                y="G3",
                color="Cluster",
                title=f"Moyenne des notes finales G3 - {dataset_name}",
                text_auto=".2f"
            )

            st.plotly_chart(
                fig_grade,
                use_container_width=True
            )

        with st.expander("Afficher les données complètes"):

            st.dataframe(
                result_df,
                use_container_width=True
            )


# =====================================================
# 16. TELECHARGEMENT DES RESULTATS
# =====================================================

st.header("⬇️ Télécharger les résultats")

col1, col2 = st.columns(2)

with col1:

    math_csv = math_analysis["data"].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Télécharger les résultats Mathématiques",
        data=math_csv,
        file_name="student_math_clusters.csv",
        mime="text/csv"
    )

with col2:

    por_csv = por_analysis["data"].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Télécharger les résultats Portugais",
        data=por_csv,
        file_name="student_por_clusters.csv",
        mime="text/csv"
    )


# =====================================================
# 17. CONCLUSION
# =====================================================

st.header("📝 Conclusion")

st.write("""
Ce projet compare trois algorithmes de clustering :
K-Means, DBSCAN et le clustering hiérarchique.

K-Means et le clustering hiérarchique utilisent un nombre de groupes
défini par K. DBSCAN identifie les groupes selon la densité des données
et peut détecter des étudiants isolés.

Les métriques Silhouette et Davies-Bouldin permettent d'évaluer
la séparation des groupes. La PCA facilite leur visualisation en 2D.

Le meilleur résultat dépend des métriques obtenues et de
l'interprétation des groupes.
""")

st.info("""
Les clusters représentent des profils exploratoires.
Ils ne constituent pas une prédiction automatique de la réussite scolaire.
""")

st.divider()

st.caption(
    "Student Insights | Mini-projet Data Mining | 3ème année DNI | 2026"
)
