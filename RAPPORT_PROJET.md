# RAPPORT DE MINI-PROJET DATA MINING

# Student Insights — Segmentation des profils étudiants avec K-Means et les algorithmes de clustering
**Nom:** Siwar Ben Othmen
**Niveau :** 3ème année DNI  
**Année universitaire :** 2026  
**Module :** Data Mining

---

## 1. Introduction

Le Data Mining est un domaine qui permet d'extraire des informations utiles à partir de grandes quantités de données. Il aide à découvrir des relations, des tendances et des groupes qui ne sont pas toujours visibles directement.

Dans le domaine de l'éducation, l'analyse des données des étudiants peut permettre de mieux comprendre leurs caractéristiques scolaires et personnelles.

Dans le cadre de ce mini-projet, nous avons développé une application appelée **Student Insights**. Elle utilise des techniques de clustering pour segmenter les étudiants selon leurs caractéristiques et comparer les résultats de plusieurs algorithmes.

L'application est développée en Python avec Streamlit et utilise deux datasets : les performances des étudiants en mathématiques et en portugais.

## 2. Objectifs du projet

Les principaux objectifs de ce projet sont :

- Explorer et analyser les données des étudiants.
- Préparer les données avant leur utilisation.
- Appliquer plusieurs algorithmes de clustering.
- Comparer les résultats des algorithmes.
- Identifier différents profils d'étudiants.
- Visualiser les groupes obtenus.
- Présenter les résultats dans une interface interactive.
- Permettre le téléchargement des résultats au format CSV.

L'objectif principal est de réaliser une segmentation exploratoire et non de prédire automatiquement la réussite ou l'échec d'un étudiant.

## 3. Présentation des datasets

### 3.1 Source des données

Les données utilisées proviennent du dataset **Student Performance**, publié par l'Université de Californie à Irvine (UCI Machine Learning Repository).

Source : https://archive.ics.uci.edu/dataset/320/student+performance

Ce dataset contient des informations sur les étudiants, leurs habitudes, leur environnement familial et leurs résultats scolaires.

### 3.2 Les deux fichiers utilisés

Nous avons utilisé deux fichiers CSV :

| Dataset | Fichier | Nombre d'étudiants |
|---|---|---:|
| Mathématiques | student-mat.csv | 395 |
| Portugais | student-por.csv | 649 |

Chaque fichier contient 33 variables décrivant les caractéristiques des étudiants.

### 3.3 Variables sélectionnées

Pour réaliser le clustering, nous avons sélectionné 12 variables numériques :

| Variable | Signification |
|---|---|
| age | Âge de l'étudiant |
| Medu | Niveau d'éducation de la mère |
| Fedu | Niveau d'éducation du père |
| studytime | Temps consacré aux études |
| failures | Nombre d'échecs scolaires précédents |
| absences | Nombre d'absences |
| G1 | Première note |
| G2 | Deuxième note |
| G3 | Note finale |
| health | État de santé déclaré |
| freetime | Temps libre |
| goout | Fréquence des sorties |

Ces variables ont été choisies pour représenter différents aspects du profil scolaire et personnel des étudiants.

## 4. Prétraitement des données

Avant d'appliquer les algorithmes, les données doivent être préparées afin d'améliorer la qualité de l'analyse.

Le prétraitement est réalisé dans le fichier `app.py`.

### 4.1 Sélection des variables

Nous avons sélectionné les 12 variables numériques définies précédemment.

Cette étape permet de conserver uniquement les informations utilisées pour la segmentation.

### 4.2 Conversion des données

Les variables sont converties en valeurs numériques avec `pd.to_numeric()`.

Les valeurs qui ne peuvent pas être converties deviennent des valeurs manquantes.

### 4.3 Gestion des valeurs manquantes

Nous utilisons `SimpleImputer` avec la stratégie `median`.

Les valeurs manquantes sont remplacées par la médiane de chaque variable.

Cette méthode permet de conserver les observations au lieu de supprimer directement les lignes incomplètes.

### 4.4 Standardisation

Nous utilisons `StandardScaler` pour standardiser les variables.

Cette étape est importante parce que les variables ne possèdent pas toutes la même échelle.

La standardisation transforme les données afin que les variables aient une moyenne proche de 0 et un écart-type proche de 1.

Ainsi, les variables ayant des valeurs plus grandes ne dominent pas automatiquement le calcul des distances.

## 5. Les algorithmes de clustering utilisés

Dans ce projet, nous avons choisi trois algorithmes de clustering afin de comparer différentes méthodes de segmentation.

### 5.1 K-Means

K-Means est un algorithme de clustering qui permet de diviser les données en un nombre défini de groupes appelés clusters.

Son fonctionnement :

1. Choisir le nombre de clusters K.
2. Initialiser les centroïdes.
3. Affecter chaque étudiant au centroïde le plus proche.
4. Recalculer les centroïdes.
5. Répéter les étapes jusqu'à stabilisation.

Dans notre application, le nombre de clusters est configurable entre 2 et 8.

La valeur initiale utilisée est K = 3.

Paramètres utilisés :
- `n_clusters = k`
- `random_state = 42`
- `n_init = 10`

### 5.2 Agglomerative Clustering

Agglomerative Clustering est un algorithme de clustering hiérarchique.

Son fonctionnement :

1. Chaque étudiant commence dans un cluster individuel.
2. L'algorithme recherche les groupes les plus proches.
3. Il fusionne progressivement les groupes.
4. Il continue jusqu'à obtenir le nombre de clusters demandé.

Dans notre application, le nombre de clusters est également configurable.

Cet algorithme permet de comparer une approche hiérarchique avec K-Means.

### 5.3 DBSCAN

DBSCAN est un algorithme de clustering basé sur la densité des données.

Contrairement à K-Means, il ne nécessite pas de fixer directement le nombre de clusters.

Son fonctionnement :

1. Identifier les zones contenant suffisamment de points proches.
2. Former des groupes à partir de ces zones denses.
3. Identifier les points isolés ou considérés comme du bruit.

Les principaux paramètres sont :

- `eps` : distance maximale entre deux points pour considérer leur proximité.
- `min_samples` : nombre minimal de points nécessaires pour former une zone dense.

Dans notre application, ces paramètres sont modifiables depuis la barre latérale.

## 6. Évaluation et comparaison des algorithmes

Pour comparer les résultats des algorithmes, nous utilisons deux métriques principales.

### 6.1 Score Silhouette

Le score Silhouette permet d'évaluer la qualité de la séparation des clusters.

Il varie généralement entre -1 et 1.

- Une valeur proche de 1 indique des groupes bien séparés.
- Une valeur proche de 0 indique des groupes qui se chevauchent.
- Une valeur négative peut indiquer des observations mal affectées.

Un score plus élevé est généralement préférable.

### 6.2 Davies-Bouldin Index

Cet indice mesure la similarité entre les clusters.

- Une valeur faible indique généralement une meilleure séparation.
- Une valeur élevée indique des groupes plus similaires ou moins bien séparés.

Il est donc préférable d'obtenir une valeur faible.

### 6.3 Nombre de clusters et points de bruit

L'application affiche également :

- Le nombre de clusters détectés.
- Le nombre de points de bruit identifiés par DBSCAN.

Pour DBSCAN, les points considérés comme du bruit sont exclus du calcul des deux métriques de qualité.

Si l'algorithme ne détecte pas suffisamment de clusters, les métriques peuvent être indisponibles.

### 6.4 Tableau comparatif

Les résultats sont calculés automatiquement par l'application pour les deux datasets.

| Algorithme | Mathématiques | Portugais |
|---|---|---|
| K-Means | Résultat calculé par l'application | Résultat calculé par l'application |
| Agglomerative | Résultat calculé par l'application | Résultat calculé par l'application |
| DBSCAN | Résultat calculé par l'application | Résultat calculé par l'application |

Les valeurs exactes de Silhouette, Davies-Bouldin, du nombre de clusters et des points de bruit sont affichées dans l'interface après l'exécution.

Il faut les relever à partir de l'exécution finale pour effectuer une comparaison numérique fiable.

## 7. Visualisation des résultats

Plusieurs visualisations ont été intégrées pour faciliter l'interprétation des résultats.

### 7.1 Visualisation PCA en 2D

Nous utilisons PCA (Principal Component Analysis), ou Analyse en Composantes Principales.

La PCA réduit les données à deux dimensions afin de faciliter leur représentation graphique.

Chaque point représente un étudiant et sa couleur indique le cluster auquel il appartient.

**Remarque :** la PCA est utilisée uniquement pour visualiser les données. Les algorithmes de clustering sont appliqués sur les données standardisées originales.

### 7.2 Distribution des clusters

Des graphiques en barres permettent d'afficher le nombre d'étudiants appartenant à chaque cluster.

Cette représentation permet d'observer la répartition des étudiants entre les différents groupes.

### 7.3 Analyse des notes finales

Nous utilisons des histogrammes pour visualiser la distribution des notes finales G3.

Cette analyse permet d'observer les différentes valeurs des notes dans les deux datasets.

### 7.4 Comparaison des performances par cluster

Des Boxplots permettent de comparer les notes finales G3 entre les clusters.

Ils facilitent l'observation de la médiane, de la dispersion et des valeurs extrêmes des notes dans chaque groupe.

## 8. Interprétation des profils étudiants

L'application génère un tableau présentant les caractéristiques moyennes des étudiants dans chaque cluster.

Les variables analysées comprennent notamment :

- L'âge.
- Le niveau d'éducation des parents.
- Le temps d'étude.
- Les échecs précédents.
- Les absences.
- Les notes G1, G2 et G3.
- La santé et les habitudes personnelles.

Ces informations permettent de décrire les caractéristiques des groupes obtenus.

Par exemple, un cluster peut présenter une moyenne de notes finales plus élevée qu'un autre, tandis qu'un autre groupe peut présenter davantage d'absences.

Les identifiants des clusters sont attribués automatiquement par les algorithmes. Ils ne représentent pas directement un classement de réussite.

L'interprétation doit donc se baser sur les valeurs moyennes et les distributions observées.

## 9. Développement de l'application

### 9.1 Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage de programmation |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Prétraitement et clustering |
| Streamlit | Développement de l'interface web |
| Plotly | Création des visualisations |

### 9.2 Organisation de l'interface

L'application est organisée en plusieurs sections :

1. **Présentation :** description du projet et des algorithmes.
2. **Importation :** chargement des fichiers Mathématiques et Portugais.
3. **Vue générale :** affichage du nombre d'étudiants et des variables.
4. **Exploration :** aperçu des données, statistiques descriptives et valeurs manquantes.
5. **Paramètres :** configuration des algorithmes.
6. **Analyse :** exécution des trois algorithmes.
7. **Comparaison :** affichage des métriques d'évaluation.
8. **Profils :** analyse des caractéristiques moyennes des clusters.
9. **Visualisation :** PCA, distribution des groupes et analyse des notes.
10. **Téléchargement :** exportation des résultats au format CSV.
11. **Conclusion :** résumé des objectifs et des observations.

### 9.3 Fonctionnement général

Le fonctionnement de l'application suit les étapes suivantes :

1. L'utilisateur importe les deux fichiers CSV ou utilise les fichiers présents dans le dossier `data/`.
2. L'application vérifie les colonnes nécessaires.
3. Les données sont explorées et prétraitées.
4. Les variables sont standardisées.
5. Les trois algorithmes sont exécutés sur chaque dataset.
6. Les métriques sont calculées.
7. Les résultats sont présentés sous forme de tableaux et de graphiques.
8. L'utilisateur peut télécharger les résultats.

## 10. Structure du projet

L'organisation des fichiers est la suivante :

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
│   ├── student-mat.csv
│   ├── student-por.csv
│   └── README.md
│
├── src/
│   ├── data_loader.py
│   ├── clustering.py
│   └── analyze.py
│
└── outputs/
    └── README.md
```

Le fichier principal `app.py` contient le code de l'application Streamlit.

Le dossier `data/` contient les datasets utilisés.

Le fichier `requirements.txt` contient les bibliothèques Python nécessaires à l'exécution.

L'environnement virtuel `venv/` n'est pas publié sur GitHub. Il peut être recréé à partir du fichier `requirements.txt`.

## 11. Limites du projet

Malgré les fonctionnalités développées, certaines limites doivent être prises en compte :

- Les résultats dépendent des variables sélectionnées.
- La standardisation influence les distances entre les observations.
- Le choix du nombre de clusters peut modifier les résultats de K-Means et Agglomerative.
- DBSCAN est sensible aux paramètres `eps` et `min_samples`.
- Les clusters ne représentent pas des catégories scolaires officielles.
- Les données utilisées ne représentent pas nécessairement tous les profils d'étudiants.
- Les résultats du clustering ne permettent pas de conclure à une relation de causalité entre les habitudes personnelles et les résultats scolaires.

Les scores d'évaluation doivent être interprétés avec prudence, car une bonne valeur numérique ne garantit pas toujours des groupes faciles à interpréter.

## 12. Perspectives d'amélioration

Plusieurs améliorations peuvent être envisagées :

- Ajouter la méthode du coude (Elbow Method) pour aider à choisir K.
- Ajouter une visualisation du dendrogramme pour le clustering hiérarchique.
- Tester différentes valeurs de paramètres pour DBSCAN.
- Ajouter d'autres techniques de réduction de dimension.
- Améliorer l'interprétation automatique des profils.
- Ajouter de nouvelles visualisations interactives.
- Comparer les résultats obtenus sur d'autres datasets éducatifs.

## 13. Conclusion générale

Dans ce mini-projet, nous avons développé une application interactive appelée **Student Insights**, destinée à l'exploration et à la segmentation des profils étudiants.

Nous avons utilisé deux datasets concernant les performances en mathématiques et en portugais.

Après une phase d'exploration et de prétraitement, nous avons appliqué trois algorithmes de clustering : K-Means, Agglomerative Clustering et DBSCAN.

Nous avons ensuite comparé leurs résultats à l'aide des métriques Silhouette et Davies-Bouldin, puis visualisé les groupes avec PCA, des graphiques de distribution, des histogrammes et des Boxplots.

Ce projet nous a permis de mettre en pratique plusieurs notions importantes du Data Mining, notamment le prétraitement, la standardisation, le clustering, l'évaluation et la visualisation des données.

Enfin, l'application offre une interface simple et interactive permettant d'explorer les données, de comparer les algorithmes et de mieux comprendre les différents profils d'étudiants.

## 14. Références bibliographiques

1. UCI Machine Learning Repository — Student Performance Dataset : https://archive.ics.uci.edu/dataset/320/student+performance
2. Scikit-learn Documentation — Clustering : https://scikit-learn.org/stable/modules/clustering.html
3. Scikit-learn Documentation — Preprocessing : https://scikit-learn.org/stable/modules/preprocessing.html
4. Scikit-learn Documentation — PCA : https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
5. Streamlit Documentation : https://docs.streamlit.io/
6. Plotly Python Documentation : https://plotly.com/python/
