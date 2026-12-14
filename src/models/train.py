
import pandas as pd
import mlflow
import numpy as np
import yaml
import logging
import os
import pickle
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 1. Chargement de la configuration
def load_config():
    with open("configs/config.yaml", "r") as f:
        return yaml.safe_load(f)


# 2. Entrainement du modele
def train(config: dict):
    """Entrainement d'un modele baseline de recommandation."""

    # Charger les donnees nettoyees
    df = pd.read_csv(config["data"]["processed_path"])

    logger.info(f"Donnees chargees : {len(df)} ratings")

    # Recuperer la seed
    seed = config["model"]["seed"]

    # Separation train / test
    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=seed
    )

    logger.info(f"Train : {len(train_df)} observations")
    logger.info(f"Test : {len(test_df)} observations")

    # Calculer la moyenne des notes par film
    movie_means = train_df.groupby("movie_id")[
        "rating_normalized"
    ].mean()

    # Moyenne globale pour les films inconnus du train
    global_mean = train_df["rating_normalized"].mean()

    # Generer les predictions
    predictions = test_df["movie_id"].map(movie_means)

    predictions = predictions.fillna(global_mean)

    # Calculer la RMSE
    rmse = np.sqrt(
        mean_squared_error(
            test_df["rating_normalized"],
            predictions
        )
    )

    logger.info(f"RMSE : {rmse:.4f}")

    # 3. Sauvegarder le modele
    os.makedirs("models", exist_ok=True)

    model_artifact = {
        "movie_means": movie_means,
        "global_mean": float(global_mean)
    }

    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(model_artifact, f)

    # 4. Sauvegarder les metriques
    metrics = {
        "rmse": float(rmse)
    }

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return rmse, model_artifact


# 5. Execution et suivi MLflow
if __name__ == "__main__":

    config = load_config()

    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):

        # Enregistrer les parametres
        mlflow.log_params(config["model"])

        # Enregistrer les parametres de donnees
        mlflow.log_params({
            "test_size": config["data"]["test_size"],
            "random_seed": config["data"]["random_seed"]
        })

        # Entrainement
        rmse, model = train(config)

        # Enregistrer les metriques
        mlflow.log_metric("rmse", rmse)

        # Enregistrer les artefacts dans MLflow
        mlflow.log_artifact("models/recommender.pkl")
        mlflow.log_artifact("models/metrics.json")

        logger.info("Run MLflow enregistre !")
