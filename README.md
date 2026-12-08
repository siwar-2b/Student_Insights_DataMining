# Student Insights — Segmentation des profils étudiants avec K-Means

**Mini-projet Data Mining — 3ème année Cycle Ingénieur en Téléinformatique — 2026/2027**

## 1. Présentation du projet

**Student Insights** est une application d'analyse et de segmentation des profils étudiants basée sur les techniques de Data Mining.

Le projet exploite les données relatives aux habitudes d'étude, à l'assiduité, à l'environnement familial et aux résultats scolaires. L'algorithme **K-Means** est utilisé pour regrouper les étudiants présentant des caractéristiques similaires.

L'objectif est d'identifier différents profils académiques et de faciliter l'exploration des données éducatives.

Il s'agit d'une analyse exploratoire : les groupes obtenus ne constituent pas un diagnostic individuel et ne permettent pas de décider automatiquement de la réussite d'un étudiant.

## 2. Dataset utilisé

Le projet utilise le jeu de données **Student Performance**, disponible sur l'UCI Machine Learning Repository.

**Source :**  
https://archive.ics.uci.edu/dataset/320/student+performance

Le dataset contient des informations scolaires, familiales et sociales ainsi que les notes des étudiants.

Deux fichiers sont proposés :
- `student-mat.csv` : performances en mathématiques.
- `student-por.csv` : performances en portugais.

Dans ce projet, nous utilisons principalement `student-mat.csv`.

**Caractéristiques du dataset utilisé :**
- Nombre d'étudiants : 395.
- Nombre de variables initiales : 33.
- Variable de note finale : `G3`.

Le fichier est téléchargé automatiquement depuis la source UCI au premier lancement si aucune donnée locale n'est disponible. Il est également possible d'importer un fichier CSV compatible depuis l'application.

**Référence scientifique :**

Cortez, P. & Silva, A. (2008). *Using data mining to predict secondary school student performance.*

## 3. Méthodologie

Le projet suit les étapes classiques d'un processus de Data Mining.

### 3.1. Chargement des données

Chargement du fichier CSV avec Pandas, en utilisant le séparateur `;`.

### 3.2. Prétraitement

- Vérification des colonnes nécessaires.
- Conversion des variables en valeurs numériques.
- Traitement des valeurs manquantes avec la médiane.
- Sélection des variables pertinentes.

### 3.3. Sélection des variables

Les variables utilisées pour la segmentation sont :

| Variable | Description |
|---|---|
| `age` | Âge de l'étudiant |
| `Medu` | Niveau d'éducation de la mère |
| `Fedu` | Niveau d'éducation du père |
| `studytime` | Temps consacré aux études |
| `failures` | Nombre d'échecs scolaires précédents |
| `absences` | Nombre d'absences |
| `G1` | Première note |
| `G2` | Deuxième note |
| `G3` | Note finale |
| `health` | État de santé déclaré |
| `freetime` | Temps libre |
| `goout` | Fréquence des sorties |

### 3.4. Normalisation

Nous utilisons `StandardScaler` de Scikit-learn pour standardiser les variables numériques.

Cette étape permet d'éviter que les variables ayant de grandes valeurs influencent excessivement le calcul des distances.

### 3.5. Clustering avec K-Means

Nous appliquons l'algorithme K-Means pour regrouper les étudiants selon leurs caractéristiques.

Plusieurs valeurs de K sont testées afin de comparer les résultats. Le modèle final utilise **K = 3** pour obtenir trois profils faciles à interpréter.

### 3.6. Profilage des clusters

Après la segmentation, nous calculons les moyennes des variables pour chaque groupe afin de comprendre leurs principales caractéristiques.

Les noms des profils sont attribués à partir de la moyenne de la note finale `G3` :
- Résultats élevés.
- Résultats intermédiaires.
- Profil à accompagner.

Ces appellations sont des interprétations réalisées après le clustering. Elles ne correspondent pas à des catégories fournies par le dataset.

## 4. Évaluation du modèle

Pour étudier la qualité de la segmentation, nous utilisons :

- **Elbow Method :** analyse de l'évolution de l'inertie selon le nombre de clusters.
- **Silhouette Score :** mesure de la cohésion et de la séparation des groupes.
- **Davies-Bouldin Score :** mesure de la similarité entre les clusters ; une valeur plus faible est préférable.

### 4.1. Comparaison des valeurs de K

Les résultats obtenus lors de l'évaluation sont :

| K | Silhouette Score |
|---:|---:|
| 2 | 0,1575 |
| 3 | 0,1139 |
| 4 | 0,1208 |
| 5 | 0,1194 |
| 6 | 0,1107 |
| 7 | 0,1140 |
| 8 | 0,1087 |
| 9 | 0,1120 |
| 10 | 0,1010 |

La meilleure valeur de Silhouette Score parmi les valeurs testées est obtenue pour K = 2.

Nous avons néanmoins retenu K = 3 pour l'analyse finale afin d'étudier trois profils d'étudiants distincts. Ce choix privilégie l'interprétation des groupes, et non l'optimisation du Silhouette Score.

### 4.2. Résultats de l'évaluation finale

Pour K = 3, nous obtenons :

| Indicateur | Résultat |
|---|---:|
| Nombre d'étudiants | 395 |
| Nombre de clusters | 3 |
| Silhouette Score | 0,1139 |
| Davies-Bouldin Score | 2,3489 |

Les scores indiquent une séparation relativement faible entre les groupes. Les résultats doivent donc être interprétés avec prudence.

## 5. Résultats de la segmentation

La segmentation finale avec K = 3 produit la répartition suivante :

| Cluster | Effectif | Pourcentage | Moyenne G3 |
|---|---:|---:|---:|
| Cluster 0 | 172 | 43,5 % | 10,23 |
| Cluster 1 | 145 | 36,7 % | 14,02 |
| Cluster 2 | 78 | 19,7 % | 4,12 |
| **Total** | **395** | **100 %** | — |

### Interprétation

- **Cluster 0 — Résultats intermédiaires :** groupe de 172 étudiants avec une moyenne finale de 10,23/20.
- **Cluster 1 — Résultats élevés :** groupe de 145 étudiants avec une moyenne finale de 14,02/20.
- **Cluster 2 — Profil à accompagner :** groupe de 78 étudiants avec une moyenne finale de 4,12/20.

Ces profils sont établis à partir des moyennes observées et ne représentent pas une prédiction individuelle de la réussite scolaire.

## 6. Application interactive

L'application est développée avec **Streamlit**.

Elle permet notamment de :
- Charger et explorer les données des étudiants.
- Appliquer la segmentation K-Means.
- Consulter les groupes identifiés.
- Visualiser les caractéristiques des clusters.
- Explorer les résultats de l'analyse.

Les résultats peuvent être exportés au format CSV selon les fonctionnalités de l'application.

## 7. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage de programmation |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Normalisation, clustering et évaluation |
| Matplotlib | Visualisation graphique |
| Seaborn | Analyse et visualisation |
| Streamlit | Création de l'application interactive |

## 8. Installation et configuration

### Prérequis

- Python 3.10 ou version plus récente.
- pip.
- Git (facultatif, pour récupérer le dépôt).

### 8.1. Cloner le dépôt

```bash
git clone https://github.com/TON_USERNAME/Student_Insights_DataMining.git
cd Student_Insights_DataMining
```

Remplacer `TON_USERNAME` par le nom de votre compte GitHub.

### 8.2. Créer un environnement virtuel

**Windows :**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS :**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 8.3. Installer les dépendances

```bash
pip install -r requirements.txt
```

## 9. Exécution du projet

### 9.1. Lancer le dashboard Streamlit

```bash
streamlit run app.py
```

L'application sera accessible dans le navigateur à l'adresse :

```text
http://localhost:8501
```

Au premier lancement, une connexion Internet peut être nécessaire pour télécharger le dataset UCI si aucune donnée locale n'est disponible.

Il est également possible de placer `student-mat.csv` dans le dossier `data/` ou d'importer un CSV compatible depuis l'interface.

### 9.2. Exécuter l'analyse

Pour lancer l'analyse en ligne de commande :

```bash
python src/analyze.py
```

### 9.3. Exécuter l'évaluation

```bash
python evaluation.py
```

Cette commande permet de comparer plusieurs valeurs de K et de calculer les indicateurs d'évaluation du clustering.

## 10. Structure du projet

```text
Student_Insights_DataMining/
│
├── app.py
├── evaluation.py
├── requirements.txt
├── README.md
├── RAPPORT_PROJET.md
├── .gitignore
│
├── data/
│   └── README.md
│
├── outputs/
│   └── README.md
│
└── src/
    ├── data_loader.py
    ├── clustering.py
    └── analyze.py
```

Les fichiers CSV et les graphiques générés sont enregistrés dans `outputs/` lorsque les scripts correspondants sont exécutés.

## 11. Limites du projet

Le projet présente certaines limites :

- Le dataset concerne des élèves de deux établissements secondaires au Portugal ; il ne représente pas nécessairement tous les contextes éducatifs.
- Les scores d'évaluation montrent que la séparation entre les groupes reste limitée.
- Les résultats dépendent des variables sélectionnées et du nombre de clusters.
- Les relations observées ne prouvent pas une relation de cause à effet.
- Les profils obtenus ne doivent pas être utilisés comme des diagnostics ou des décisions automatisées concernant les étudiants.

## 12. Perspectives d'amélioration

Plusieurs améliorations peuvent être envisagées :

- Tester d'autres algorithmes de clustering, comme DBSCAN ou le clustering hiérarchique.
- Comparer différentes sélections de variables.
- Améliorer les visualisations interactives.
- Ajouter des analyses statistiques complémentaires.
- Étudier la stabilité des clusters selon les paramètres du modèle.

## 13. Références

- UCI Machine Learning Repository — [Student Performance](https://archive.ics.uci.edu/dataset/320/student-performance)
- Scikit-learn — [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- Scikit-learn — [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- Scikit-learn — [silhouette_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- Scikit-learn — [Davies-Bouldin Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html)

---

**Projet :** Student Insights — Segmentation des profils étudiants avec K-Means  
**Domaine :** Data Mining / Éducation  
**Année universitaire :** 2026–2027