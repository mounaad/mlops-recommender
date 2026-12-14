
# Movie Recommendation System - MLOps

## Description

Ce projet consiste a mettre en place un premier pipeline
de Machine Learning pour un systeme de recommandation
de films base sur le dataset MovieLens 1M.

Le projet suit une architecture organisee en plusieurs
etapes : ingestion des donnees, preprocessing,
entrainement, evaluation et suivi des experiences.

## Objectifs

- Structurer un projet ML selon les bonnes pratiques MLOps.
- Nettoyer et transformer les donnees MovieLens.
- Construire un premier modele baseline de recommandation.
- Evaluer les performances avec la metrique RMSE.
- Suivre les experiences avec MLflow.
- Versionner le code avec Git et GitHub.

## Technologies utilisees

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- PyYAML
- Git / GitHub
- DVC (prevu pour la gestion des donnees)

## Structure du projet

```text
mlops-recommender/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── serving/
│   └── monitoring/
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
├── models/
├── tests/
│   ├── unit/
│   └── integration/
├── configs/
├── notebooks/
├── .github/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

### 1. Cloner le projet

```bash
git clone https://github.com/TON_USERNAME/mlops-recommender.git
cd mlops-recommender
```

### 2. Creer un environnement virtuel

```bash
python -m venv venv
```

Windows PowerShell :

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Installer les dependances

```bash
pip install -r requirements.txt
```

### 4. Telecharger MovieLens 1M

Telecharger le dataset depuis :

https://files.grouplens.org/datasets/movielens/ml-1m.zip

Extraire le contenu dans :

```text
data/raw/
```

Le fichier ratings.dat doit se trouver dans :

```text
data/raw/ml-1m/ratings.dat
```

## Execution du pipeline

### 1. Ingestion et preprocessing

```bash
python -m src.data.load_data
```

### 2. Entrainement et evaluation

```bash
python -m src.models.train
```

### 3. Visualisation MLflow

```bash
mlflow ui
```

Ouvrir http://127.0.0.1:5000

## Modele

Le premier modele implemente est une baseline
qui predit la moyenne des notes par film.

Les performances sont evaluees avec la RMSE.

## Artefacts generes

- models/recommender.pkl
- models/metrics.json
- data/processed/ratings_clean.csv

## Auteur

Nom : Mouna ADMANT

TP-1 MLOps
