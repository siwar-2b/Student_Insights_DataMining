
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score


# =========================================================
# 1. CONFIGURATION DE L'APPLICATION
# =========================================================

st.set_page_config(
    page_title="Student Insights",
    page_icon="🎓",
    layout="wide"
)

FEATURES = [
    "age", "Medu", "Fedu", "studytime",
    "failures", "absences", "G1", "G2",
    "G3", "health", "freetime", "goout"
]

DATA_DIR = Path("data")


# =========================================================
# 2. TITRE ET PRESENTATION
# =========================================================

st.title("🎓 Student Insights")

st.subheader(
    "Segmentation et analyse des profils étudiants avec le Data Mining"
)

st.markdown("""
Bienvenue dans **Student Insights** !

Cette application utilise trois algorithmes de clustering
pour analyser et segmenter les profils des étudiants :

- **K-Means :** regroupe les étudiants en un nombre défini
  de clusters selon leurs ressemblances.
- **Agglomerative Clustering :** construit des groupes
  hiérarchiques en fusionnant progressivement les profils proches.
- **DBSCAN :** détecte des groupes selon la densité des données
  et identifie les points considérés comme du bruit.

L'objectif est de découvrir les différents profils des étudiants
à partir de leurs caractéristiques scolaires et personnelles,
puis de comparer les résultats obtenus avec les trois algorithmes.
""")

st.info(
    "Ce projet réalise une segmentation exploratoire. "
    
)


# =========================================================
# 3. PRESENTATION DES ALGORITHMES
# =========================================================

st.header("🧠 Les algorithmes utilisés")

col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("🔵 K-Means")
        st.write("""
        **Principe :**
        - Nombre de clusters fixé à l'avance.
        - Calcul des centroïdes.
        - Regroupement des étudiants selon leur proximité.
        """)
        st.caption("Algorithme de partitionnement")

with col2:
    with st.container(border=True):
        st.subheader("🟢 Agglomerative")
        st.write("""
        **Principe :**
        - Chaque étudiant commence dans un groupe individuel.
        - Les groupes proches sont progressivement fusionnés.
        - Construction d'une segmentation hiérarchique.
        """)
        st.caption("Clustering hiérarchique")

with col3:
    with st.container(border=True):
        st.subheader("🟠 DBSCAN")
        st.write("""
        **Principe :**
        - Recherche des zones de forte densité.
        - Détection automatique des groupes.
        - Identification des points de bruit.
        """)
        st.caption("Clustering basé sur la densité")


# =========================================================
# 4. FONCTIONS DE CHARGEMENT DES DONNEES
# =========================================================

def read_csv_file(uploaded_file):

    try:
        return pd.read_csv(uploaded_file, sep=";")
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)


def load_default_file(filename):

    path = DATA_DIR / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path, sep=";")
    except Exception:
        return pd.read_csv(path)


# =========================================================
# 5. IMPORTATION DES DATASETS
# =========================================================

st.header("📂 Importation des datasets")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("📘 Mathématiques")

        uploaded_math = st.file_uploader(
            "Importer student-mat.csv",
            type=["csv"],
            key="math_upload"
        )

with col2:
    with st.container(border=True):
        st.subheader("📗 Portugais")

        uploaded_por = st.file_uploader(
            "Importer student-por.csv",
            type=["csv"],
            key="por_upload"
        )


# Chargement du dataset Mathématiques
if uploaded_math is not None:
    math_df = read_csv_file(uploaded_math)
else:
    math_df = load_default_file("student-mat.csv")


# Chargement du dataset Portugais
if uploaded_por is not None:
    por_df = read_csv_file(uploaded_por)
else:
    por_df = load_default_file("student-por.csv")


# Vérification des fichiers
if math_df is None or por_df is None:

    st.warning("""
    Les deux datasets sont nécessaires.

    Importez les fichiers CSV ci-dessus ou placez-les dans le dossier data/ :
    - student-mat.csv
    - student-por.csv
    """)

    st.stop()


# Vérification des colonnes nécessaires
for name, df in [
    ("Mathématiques", math_df),
    ("Portugais", por_df)
]:

    missing = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing:
        st.error(
            f"Colonnes manquantes dans {name} : {missing}"
        )
        st.stop()


st.success("Les deux datasets ont été chargés correctement.")


# =========================================================
# 6. INFORMATIONS GENERALES DES DATASETS
# =========================================================

st.header("📌 Vue générale des données")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Étudiants en Mathématiques",
    len(math_df)
)

col2.metric(
    "Étudiants en Portugais",
    len(por_df)
)

col3.metric(
    "Variables sélectionnées",
    len(FEATURES)
)

col4.metric(
    "Datasets chargés",
    "2 / 2"
)


# =========================================================
# 7. EXPLORATION DES DONNEES
# =========================================================

st.header("🔍 Exploration des données")

tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])


def show_data_exploration(df, name):

    st.subheader(f"Exploration du dataset {name}")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre d'étudiants",
        len(df)
    )

    col2.metric(
        "Nombre de variables",
        len(df.columns)
    )

    col3.metric(
        "Valeurs manquantes",
        int(df.isna().sum().sum())
    )

    st.markdown("#### Aperçu des données")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    with st.expander("📊 Statistiques descriptives"):

        st.dataframe(
            df[FEATURES].describe().round(2),
            use_container_width=True
        )

    with st.expander("🔎 Vérification des valeurs manquantes"):

        missing_df = df.isna().sum().reset_index()

        missing_df.columns = [
            "Variable",
            "Valeurs manquantes"
        ]

        st.dataframe(
            missing_df,
            use_container_width=True
        )


with tab_math:
    show_data_exploration(
        math_df,
        "Mathématiques"
    )

with tab_por:
    show_data_exploration(
        por_df,
        "Portugais"
    )


# =========================================================
# 8. PARAMETRES DES ALGORITHMES
# =========================================================

st.sidebar.title("⚙️ Paramètres")

st.sidebar.markdown("### K-Means et Agglomerative")

k = st.sidebar.slider(
    "Nombre de clusters (K)",
    min_value=2,
    max_value=8,
    value=3
)

st.sidebar.markdown("### DBSCAN")

eps = st.sidebar.slider(
    "Epsilon (eps)",
    min_value=0.1,
    max_value=5.0,
    value=1.5,
    step=0.1
)

min_samples = st.sidebar.slider(
    "Min Samples",
    min_value=2,
    max_value=20,
    value=5
)

st.sidebar.caption("""
K contrôle le nombre de groupes pour K-Means
et Agglomerative.

Epsilon et Min Samples contrôlent la densité
utilisée par DBSCAN.
""")


# =========================================================
# 9. PRETRAITEMENT DES DONNEES
# =========================================================

def preprocess_data(df):

    X = df[FEATURES].copy()

    # Conversion en valeurs numériques
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remplacement des valeurs infinies
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remplacement des valeurs manquantes
    imputer = SimpleImputer(
        strategy="median"
    )

    X_imputed = imputer.fit_transform(X)

    # Standardisation
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_imputed
    )

    return X_scaled


# =========================================================
# 10. APPLICATION DES TROIS ALGORITHMES
# =========================================================

def run_algorithms(df):

    X_scaled = preprocess_data(df)

    results = {}

    # K-MEANS
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    results["K-Means"] = (
        kmeans.fit_predict(X_scaled)
    )

    # AGGLOMERATIVE
    agglomerative = AgglomerativeClustering(
        n_clusters=k
    )

    results["Agglomerative"] = (
        agglomerative.fit_predict(X_scaled)
    )

    # DBSCAN
    dbscan = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    results["DBSCAN"] = (
        dbscan.fit_predict(X_scaled)
    )

    return X_scaled, results


# =========================================================
# 11. EXECUTION DES ANALYSES
# =========================================================

st.header("🔬 Analyse et clustering")

try:

    math_scaled, math_results = run_algorithms(
        math_df
    )

    por_scaled, por_results = run_algorithms(
        por_df
    )

except Exception as e:

    st.error(
        f"Erreur pendant l'analyse : {e}"
    )

    st.stop()


st.success(
    "Les trois algorithmes ont été exécutés sur les deux datasets."
)


# =========================================================
# 12. METRIQUES D'EVALUATION
# =========================================================

def calculate_metrics(X_scaled, labels):

    labels = np.array(labels)

    unique_labels = set(labels)

    n_clusters = len(
        unique_labels - {-1}
    )

    n_noise = int(
        np.sum(labels == -1)
    )

    # Exclusion du bruit pour DBSCAN
    if -1 in unique_labels:

        mask = labels != -1

        X_eval = X_scaled[mask]

        labels_eval = labels[mask]

    else:

        X_eval = X_scaled

        labels_eval = labels

    if (
        len(set(labels_eval)) < 2
        or len(set(labels_eval)) >= len(labels_eval)
    ):

        silhouette = np.nan
        davies = np.nan

    else:

        silhouette = silhouette_score(
            X_eval,
            labels_eval
        )

        davies = davies_bouldin_score(
            X_eval,
            labels_eval
        )

    return {
        "Nombre de clusters": n_clusters,
        "Points bruit": n_noise,
        "Silhouette": silhouette,
        "Davies-Bouldin": davies
    }


def create_metrics_table(X_scaled, results):

    rows = []

    for algorithm, labels in results.items():

        metrics = calculate_metrics(
            X_scaled,
            labels
        )

        rows.append({
            "Algorithme": algorithm,
            **metrics
        })

    return pd.DataFrame(rows)


# =========================================================
# 13. COMPARAISON DES ALGORITHMES
# =========================================================

st.header("📊 Comparaison des algorithmes")

st.markdown("""
Nous utilisons deux indicateurs pour évaluer la qualité
des clusters :

- **Silhouette :** mesure la cohésion des groupes et leur séparation.
  Une valeur élevée est généralement préférable.
- **Davies-Bouldin :** mesure la similarité entre les clusters.
  Une valeur faible est généralement préférable.
""")

tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    math_metrics = create_metrics_table(
        math_scaled,
        math_results
    )

    st.dataframe(
        math_metrics,
        use_container_width=True
    )

    fig = px.bar(
        math_metrics,
        x="Algorithme",
        y="Silhouette",
        color="Algorithme",
        title="Comparaison du score Silhouette - Mathématiques"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with tab_por:

    por_metrics = create_metrics_table(
        por_scaled,
        por_results
    )

    st.dataframe(
        por_metrics,
        use_container_width=True
    )

    fig = px.bar(
        por_metrics,
        x="Algorithme",
        y="Silhouette",
        color="Algorithme",
        title="Comparaison du score Silhouette - Portugais"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 14. PROFILS DES CLUSTERS
# =========================================================

st.header("👥 Profils des étudiants")

st.write("""
Cette section présente les caractéristiques moyennes
des étudiants appartenant à chaque cluster.
""")


def create_profiles(df, labels):

    data = df[FEATURES].copy()

    data["Cluster"] = labels

    profiles = data.groupby(
        "Cluster"
    ).mean(
        numeric_only=True
    ).round(2)

    counts = data["Cluster"].value_counts().sort_index()

    profiles.insert(
        0,
        "Nombre d'étudiants",
        counts
    )

    return profiles


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    selected_math = st.selectbox(
        "Choisir un algorithme - Mathématiques",
        list(math_results.keys()),
        key="math_profile"
    )

    math_profiles = create_profiles(
        math_df,
        math_results[selected_math]
    )

    st.dataframe(
        math_profiles,
        use_container_width=True
    )

with tab_por:

    selected_por = st.selectbox(
        "Choisir un algorithme - Portugais",
        list(por_results.keys()),
        key="por_profile"
    )

    por_profiles = create_profiles(
        por_df,
        por_results[selected_por]
    )

    st.dataframe(
        por_profiles,
        use_container_width=True
    )


# =========================================================
# 15. VISUALISATION PCA EN 2D
# =========================================================

st.header("📈 Visualisation des clusters en 2D")

st.write("""
La PCA (Analyse en Composantes Principales) réduit
les données à deux dimensions afin de visualiser
les groupes d'étudiants.
""")


def plot_pca(X_scaled, labels, title):

    pca = PCA(
        n_components=2
    )

    components = pca.fit_transform(
        X_scaled
    )

    pca_df = pd.DataFrame({
        "Composante 1": components[:, 0],
        "Composante 2": components[:, 1],
        "Cluster": labels
    })

    pca_df["Cluster"] = (
        pca_df["Cluster"].astype(str)
    )

    fig = px.scatter(
        pca_df,
        x="Composante 1",
        y="Composante 2",
        color="Cluster",
        title=title,
        opacity=0.7
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    selected_math_pca = st.selectbox(
        "Algorithme - Mathématiques",
        list(math_results.keys()),
        key="math_pca"
    )

    plot_pca(
        math_scaled,
        math_results[selected_math_pca],
        f"PCA - Mathématiques - {selected_math_pca}"
    )

with tab_por:

    selected_por_pca = st.selectbox(
        "Algorithme - Portugais",
        list(por_results.keys()),
        key="por_pca"
    )

    plot_pca(
        por_scaled,
        por_results[selected_por_pca],
        f"PCA - Portugais - {selected_por_pca}"
    )


# =========================================================
# 16. DISTRIBUTION DES CLUSTERS
# =========================================================

st.header("📊 Distribution des étudiants par cluster")


def plot_distribution(results, selected_algorithm, title):

    labels = results[selected_algorithm]

    distribution = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
    )

    distribution_df = pd.DataFrame({
        "Cluster": distribution.index.astype(str),
        "Nombre d'étudiants": distribution.values
    })

    fig = px.bar(
        distribution_df,
        x="Cluster",
        y="Nombre d'étudiants",
        color="Cluster",
        title=title,
        text="Nombre d'étudiants"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    plot_distribution(
        math_results,
        selected_math,
        f"Distribution Mathématiques - {selected_math}"
    )

with tab_por:

    plot_distribution(
        por_results,
        selected_por,
        f"Distribution Portugais - {selected_por}"
    )


# =========================================================
# 17. ANALYSE DES NOTES FINALES
# =========================================================

st.header("📚 Analyse des notes finales")

st.write("""
La variable G3 représente la note finale de l'étudiant.
L'histogramme permet d'observer la distribution des notes
dans chaque dataset.
""")


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    fig = px.histogram(
        math_df,
        x="G3",
        nbins=20,
        title="Distribution des notes finales en Mathématiques",
        labels={
            "G3": "Note finale"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with tab_por:

    fig = px.histogram(
        por_df,
        x="G3",
        nbins=20,
        title="Distribution des notes finales en Portugais",
        labels={
            "G3": "Note finale"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 18. COMPARAISON DES PERFORMANCES PAR CLUSTER
# =========================================================

st.header("📊 Comparaison des performances par cluster")

st.write("""
Les Boxplots permettent de comparer la répartition
des notes finales entre les différents groupes.
""")


tab_math, tab_por = st.tabs([
    "📘 Mathématiques",
    "📗 Portugais"
])

with tab_math:

    math_plot_df = math_df.copy()

    math_plot_df["Cluster"] = (
        math_results[selected_math]
    )

    fig = px.box(
        math_plot_df,
        x="Cluster",
        y="G3",
        color="Cluster",
        title=f"Notes finales par cluster - Mathématiques ({selected_math})"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with tab_por:

    por_plot_df = por_df.copy()

    por_plot_df["Cluster"] = (
        por_results[selected_por]
    )

    fig = px.box(
        por_plot_df,
        x="Cluster",
        y="G3",
        color="Cluster",
        title=f"Notes finales par cluster - Portugais ({selected_por})"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 19. TELECHARGEMENT DES RESULTATS
# =========================================================

st.header("📥 Télécharger les résultats")

st.write("""
Téléchargez les datasets enrichis avec les étiquettes
des clusters générées par les trois algorithmes.
""")


def create_download_df(df, results):

    output = df.copy()

    for algorithm, labels in results.items():

        output[f"Cluster_{algorithm}"] = labels

    return output


math_output = create_download_df(
    math_df,
    math_results
)

por_output = create_download_df(
    por_df,
    por_results
)


col1, col2 = st.columns(2)

with col1:

    st.download_button(
        label="📘 Télécharger Mathématiques",
        data=math_output.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="math_clusters.csv",
        mime="text/csv"
    )

with col2:

    st.download_button(
        label="📗 Télécharger Portugais",
        data=por_output.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="portuguese_clusters.csv",
        mime="text/csv"
    )


# =========================================================
# 20. CONCLUSION
# =========================================================

st.header("💡 Conclusion générale")

st.markdown("""
L'application **Student Insights** permet d'explorer
et de segmenter les profils des étudiants à partir
de leurs caractéristiques scolaires et personnelles.

Trois algorithmes de clustering ont été utilisés :

1. K-Means
2. Agglomerative Clustering
3. DBSCAN

Les résultats sont analysés à travers plusieurs outils :

- Les métriques Silhouette et Davies-Bouldin.
- Les profils moyens des clusters.
- La visualisation PCA en deux dimensions.
- La distribution des étudiants par groupe.
- L'analyse des notes finales.

Cette approche permet de découvrir des groupes d'étudiants
ayant des caractéristiques similaires et de comparer
les comportements des différents algorithmes.


""")

st.divider()

st.caption(
    "Student Insights | Mini-projet Data Mining | 3 DNI | 2026"
)
