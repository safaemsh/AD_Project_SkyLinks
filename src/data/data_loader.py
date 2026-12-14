
from pathlib import Path
import pandas as pd

from src.data.load_data import PROJECT_ROOT


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# Fichiers préparés disponibles
AVAILABLE_TABLES = [
    "airports_clean",
    "airlines_clean",
    "countries_clean",
    "routes_clean",
    "routes_network",
    "routes_rejected"
]


def load_processed_table(table_name):
    """
    Charge une table préparée à partir de son nom.

    Exemple :
        airports = load_processed_table("airports_clean")
    """

    if table_name not in AVAILABLE_TABLES:
        raise ValueError(
            f"Table inconnue : {table_name}. "
            f"Tables disponibles : {AVAILABLE_TABLES}"
        )

    file_path = PROCESSED_DIR / f"{table_name}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    return pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )


def load_all_processed_data():
    """
    Charge les six tables préparées.

    Retourne un dictionnaire de DataFrames.
    """

    datasets = {}

    for table_name in AVAILABLE_TABLES:
        datasets[table_name] = load_processed_table(table_name)

    return datasets


def load_network_data():
    """
    Charge les tables nécessaires à l'analyse du réseau.

    Destiné principalement au membre 2.
    """

    return {
        "airports": load_processed_table("airports_clean"),
        "airlines": load_processed_table("airlines_clean"),
        "routes": load_processed_table("routes_network")
    }


def load_country_data():
    """
    Charge les tables nécessaires à l'analyse des pays.

    Destiné principalement au membre 3.
    """

    return {
        "airports": load_processed_table("airports_clean"),
        "airlines": load_processed_table("airlines_clean"),
        "countries": load_processed_table("countries_clean"),
        "routes": load_processed_table("routes_network")
    }


if __name__ == "__main__":

    print("=" * 55)
    print("CHARGEMENT DES DONNÉES PRÉPARÉES")
    print("=" * 55)

    # Chargement de toutes les tables
    datasets = load_all_processed_data()

    print("\nToutes les tables :")

    for name, df in datasets.items():
        print(f"- {name} : {df.shape}")

    # Chargement des données réseau
    network_data = load_network_data()

    print("\nDonnées destinées à l'analyse du réseau :")

    for name, df in network_data.items():
        print(f"- {name} : {df.shape}")

    # Chargement des données pays
    country_data = load_country_data()

    print("\nDonnées destinées à l'analyse des pays :")

    for name, df in country_data.items():
        print(f"- {name} : {df.shape}")

    print("\nChargement terminé avec succès.")
