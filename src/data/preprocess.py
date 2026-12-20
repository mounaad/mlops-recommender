
import pandas as pd
import numpy as np
import yaml
import logging
import os
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path="configs/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_preprocess(config):
    """Charge et préprocesse les données MovieLens."""

    logger.info("Chargement des ratings...")

    ratings = pd.read_csv(
        "data/raw/ml-1m/ratings.dat",
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )

    logger.info("Chargement des films...")

    movies = pd.read_csv(
        "data/raw/ml-1m/movies.dat",
        sep="::",
        names=["movie_id", "title", "genres"],
        engine="python",
        encoding="latin-1"
    )

    # Preprocessing
    logger.info("Preprocessing...")

    # Supprimer les doublons
    ratings = ratings.drop_duplicates(
        subset=["user_id", "movie_id"]
    )

    # Normaliser les ratings
    ratings["rating_normalized"] = ratings["rating"] / 5.0

    # Ajouter les genres
    df = ratings.merge(
        movies[["movie_id", "genres"]],
        on="movie_id",
        how="left"
    )

    # Split temporel train/test
    test_size = config["data"]["test_size"]

    threshold = df["timestamp"].quantile(1 - test_size)

    train = df[df["timestamp"] <= threshold]
    test = df[df["timestamp"] > threshold]

    # Statistiques
    n_users = df["user_id"].nunique()
    n_movies = df["movie_id"].nunique()

    sparsity = 1 - len(df) / (n_users * n_movies)

    logger.info(f"Train : {len(train)} ratings")
    logger.info(f"Test : {len(test)} ratings")
    logger.info(f"Users : {n_users}")
    logger.info(f"Films : {n_movies}")
    logger.info(f"Sparsité : {sparsity:.2%}")

    # Créer le dossier de sortie
    os.makedirs("data/processed", exist_ok=True)

    # Sauvegarder les données
    df.to_csv(
        "data/processed/ratings_clean.csv",
        index=False
    )

    train.to_csv(
        "data/processed/train.csv",
        index=False
    )

    test.to_csv(
        "data/processed/test.csv",
        index=False
    )

    # Métriques de qualité
    metrics = {
        "n_ratings": len(df),
        "n_users": int(n_users),
        "n_movies": int(n_movies),
        "n_train": len(train),
        "n_test": len(test),
        "sparsity": float(sparsity)
    }

    # Sauvegarder les métriques
    with open(
        "data/processed/metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    logger.info("Preprocessing terminé!")

    return metrics


if __name__ == "__main__":
    config = load_config()
    metrics = load_and_preprocess(config)
    print(metrics)
