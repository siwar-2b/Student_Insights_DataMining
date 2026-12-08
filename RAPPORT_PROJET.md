# Student Insights
## Analyse et segmentation des étudiants avec l'algorithme K-Means

**Mini-projet Data Mining – 3ème année Cycle Ingénieur en Téléinformatique**

---

## 1. Introduction

L'analyse des données éducatives permet de mieux comprendre les comportements et les performances des étudiants. Grâce aux techniques de Data Mining, il est possible d'identifier des groupes d'étudiants présentant des caractéristiques similaires.

Dans ce projet, nous proposons **Student Insights**, une application d'analyse et de segmentation des étudiants basée sur l'algorithme de clustering K-Means.

L'objectif est de regrouper les étudiants selon plusieurs critères liés à leur parcours scolaire, leurs habitudes de travail et leurs résultats académiques, afin de dégager des profils différents.

## 2. Problématique

Les établissements scolaires disposent de nombreuses informations sur les étudiants, mais ces données ne sont pas toujours exploitées pour identifier des profils similaires.

La problématique de notre projet est donc :

**Comment utiliser les techniques de Data Mining pour analyser les données des étudiants et identifier automatiquement des groupes ayant des caractéristiques académiques similaires ?**

## 3. Objectifs du projet

Les principaux objectifs sont :

- Explorer et comprendre un jeu de données éducatives.
- Préparer les données pour leur exploitation.
- Appliquer l'algorithme K-Means.
- Identifier différents groupes d'étudiants.
- Évaluer la qualité de la segmentation.
- Visualiser et interpréter les résultats dans une interface interactive.

## 4. Jeu de données

Nous utilisons le jeu de données **Student Performance**, provenant de l'UCI Machine Learning Repository.

Il contient des informations sur les performances scolaires d'étudiants du secondaire au Portugal.

Pour notre étude, nous utilisons le fichier `student-mat.csv`, relatif aux performances en mathématiques.

**Caractéristiques du jeu de données :**

- Nombre d'étudiants : 395.
- Nombre de variables initiales : 33.
- Type de données : numériques et catégorielles.
- Variable de résultat final : `G3`.

Les variables exploitées pour la segmentation sont notamment :

| Variable | Description |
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

## 5. Méthodologie

Notre travail suit plusieurs étapes.

### 5.1. Chargement des données

Les données sont chargées à partir du fichier CSV avec la bibliothèque Pandas.

### 5.2. Prétraitement

Avant d'appliquer l'algorithme, nous préparons les données :

- Sélection des variables pertinentes.
- Conversion des variables en valeurs numériques.
- Traitement des valeurs manquantes par remplacement avec la médiane.
- Normalisation des données avec `StandardScaler`.

La normalisation est importante car les variables n'ont pas toutes les mêmes échelles.

### 5.3. Application de K-Means

Nous utilisons l'algorithme K-Means, une méthode de clustering non supervisée.

Son principe consiste à répartir les observations en K groupes en minimisant les distances entre les observations et le centre de leur cluster.

Nous avons choisi d'étudier plusieurs valeurs de K, de 2 à 10, afin de comparer les résultats.

Pour notre segmentation finale, nous avons retenu **K = 3**, afin d'obtenir trois profils d'étudiants faciles à interpréter.

## 6. Évaluation du modèle

Pour évaluer la qualité de notre segmentation, nous avons utilisé plusieurs indicateurs.

### 6.1. Méthode du coude (Elbow Method)

La méthode du coude permet d'étudier l'évolution de l'inertie en fonction du nombre de clusters.

L'inertie mesure la somme des distances au carré entre les observations et les centres de leurs clusters.

Une diminution de l'inertie est attendue lorsque le nombre de clusters augmente.

### 6.2. Silhouette Score

Le Silhouette Score mesure la cohésion des groupes et leur séparation.

Sa valeur est comprise entre -1 et 1. Une valeur élevée indique généralement une meilleure séparation des clusters.

Résultats obtenus :

| Nombre de clusters (K) | Silhouette Score |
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

Le meilleur score parmi les valeurs testées est obtenu pour K = 2.

Cependant, nous avons conservé K = 3 pour l'analyse finale afin d'étudier trois profils d'étudiants distincts. Il faut noter que les scores obtenus restent relativement faibles, ce qui indique une séparation limitée entre les groupes.

### 6.3. Davies-Bouldin Score

Le Davies-Bouldin Score mesure la similarité entre les clusters. Une valeur plus faible indique généralement une meilleure séparation.

Pour notre modèle avec K = 3, nous obtenons :

**Davies-Bouldin Score = 2,3489**

Cette valeur confirme que les clusters présentent une séparation perfectible.

### 6.4. Résumé de l'évaluation

| Indicateur | Résultat pour K = 3 |
|---|---:|
| Nombre d'étudiants | 395 |
| Nombre de clusters | 3 |
| Silhouette Score | 0,1139 |
| Davies-Bouldin Score | 2,3489 |

## 7. Résultats et interprétation

Après l'application de K-Means avec trois clusters, nous obtenons la répartition suivante :

| Cluster | Effectif | Pourcentage | Moyenne de G3 |
|---|---:|---:|---:|
| Cluster 0 | 172 | 43,5 % | 10,23 |
| Cluster 1 | 145 | 36,7 % | 14,02 |
| Cluster 2 | 78 | 19,7 % | 4,12 |
| **Total** | **395** | **100 %** | — |

### Interprétation des groupes

**Cluster 0 – Résultats intermédiaires**

Ce groupe contient 172 étudiants, avec une moyenne finale de 10,23/20. Il représente le groupe le plus important.

**Cluster 1 – Résultats élevés**

Ce groupe contient 145 étudiants, avec une moyenne finale de 14,02/20. Il correspond au groupe ayant les meilleurs résultats moyens.

**Cluster 2 – Profil à accompagner**

Ce groupe contient 78 étudiants, avec une moyenne finale de 4,12/20. Ces étudiants présentent des résultats moyens plus faibles et pourraient nécessiter un accompagnement pédagogique supplémentaire.

Ces interprétations sont indicatives et reposent principalement sur la moyenne de la note finale G3. Elles ne constituent pas des diagnostics individuels.

## 8. Outils et technologies utilisés

| Outil / Bibliothèque | Utilisation |
|---|---|
| Python | Langage de programmation |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Normalisation, K-Means et évaluation |
| Matplotlib | Création des graphiques |
| Seaborn | Visualisation des données |
| Streamlit | Développement de l'interface interactive |

## 9. Architecture du projet

Le projet est organisé en plusieurs modules :

- `app.py` : application interactive Streamlit.
- `src/data_loader.py` : chargement des données.
- `src/clustering.py` : préparation des variables et application de K-Means.
- `src/analyze.py` : analyse et génération des résultats.
- `evaluation.py` : évaluation et comparaison des différentes valeurs de K.
- `data/` : répertoire destiné aux données.
- `outputs/` : répertoire destiné aux résultats et graphiques.
- `requirements.txt` : dépendances nécessaires à l'exécution.

## 10. Interface de l'application

L'application Student Insights est développée avec Streamlit.

Elle permet de présenter les données des étudiants, d'effectuer la segmentation et de visualiser les résultats obtenus.

L'utilisateur peut notamment exploiter les résultats de clustering et consulter les profils identifiés.

**Captures d'écran à ajouter :**

- Capture 1 : page principale du dashboard.
- Capture 2 : répartition des étudiants par cluster.
- Capture 3 : visualisation des profils des clusters.
- Capture 4 : résultats de l'évaluation du modèle.

*Les captures doivent être ajoutées après vérification de leur affichage réel dans l'application.*

## 11. Limites du projet

Malgré les résultats obtenus, notre travail présente certaines limites :

- Les scores de séparation indiquent que les clusters ne sont pas parfaitement distincts.
- Le choix de K = 3 privilégie l'interprétation de trois profils plutôt que le meilleur Silhouette Score.
- Les résultats dépendent des variables sélectionnées et de la normalisation.
- Le jeu de données concerne des étudiants d'un contexte scolaire particulier ; les résultats ne sont pas nécessairement généralisables à tous les établissements.
- Les profils identifiés ne permettent pas, à eux seuls, de prédire la réussite individuelle d'un étudiant.

## 12. Perspectives

Plusieurs améliorations peuvent être envisagées :

- Tester d'autres algorithmes de clustering comme DBSCAN ou le clustering hiérarchique.
- Comparer différentes sélections de variables.
- Améliorer la visualisation des groupes.
- Ajouter des analyses statistiques plus approfondies.
- Étudier l'évolution des performances des étudiants.

## 13. Conclusion

Dans ce mini-projet, nous avons développé une application d'analyse et de segmentation des étudiants en utilisant les techniques de Data Mining.

À partir du jeu de données Student Performance, nous avons réalisé les différentes étapes du processus : exploration, prétraitement, normalisation, clustering et évaluation.

L'application de K-Means a permis d'identifier trois groupes présentant des moyennes de résultats différentes : résultats intermédiaires, résultats élevés et profil à accompagner.

Les indicateurs d'évaluation montrent cependant que la séparation des groupes reste limitée. Ce travail nous a permis de mettre en pratique un algorithme de clustering et de comprendre l'intérêt, mais aussi les limites, de l'analyse exploratoire des données éducatives.

**Student Insights constitue ainsi une première approche de l'exploitation des données éducatives pour mieux comprendre les profils des étudiants.**

---

**Projet :** Student Insights – Analyse et segmentation des étudiants avec K-Means  
**Domaine :** Data Mining / Éducation  
**Année universitaire :** 2026–2027