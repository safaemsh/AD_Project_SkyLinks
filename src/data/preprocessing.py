from pathlib import Path
import pandas as pd

from src.data.load_data import load_all_data, PROJECT_ROOT


# Dossier de sortie
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def normalize_text_columns(df):
    """
    Supprime les espaces inutiles et transforme les chaînes vides
    en valeurs manquantes, sans supprimer les lignes.
    """
    df = df.copy()

    text_columns = df.select_dtypes(include=["object", "string"]).columns

    for column in text_columns:
        df[column] = df[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )

        df[column] = df[column].replace("", pd.NA)

    return df


def convert_numeric_columns(df, columns):
    """
    Convertit les colonnes indiquées en valeurs numériques.
    Les valeurs non convertibles deviennent manquantes.
    """
    df = df.copy()

    for column in columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    return df


def prepare_airports(airports):
    airports = normalize_text_columns(airports)

    airports = convert_numeric_columns(
        airports,
        ["Airport_ID", "Latitude", "Longitude", "Altitude",
         "Timezone"]
    )

    airports["Airport_ID"] = airports["Airport_ID"].astype("Int64")

    return airports


def prepare_airlines(airlines):
    airlines = normalize_text_columns(airlines)

    airlines = convert_numeric_columns(
        airlines, ["Airline_ID"]
    )

    airlines["Airline_ID"] = airlines["Airline_ID"].astype("Int64")

    # Harmonisation des valeurs de la colonne Active
    airlines["Active"] = airlines["Active"].str.upper()

    return airlines


def prepare_countries(countries):
    countries = normalize_text_columns(countries)

    return countries


def prepare_routes(routes):
    routes = normalize_text_columns(routes)

    routes = convert_numeric_columns(
        routes,
        [
            "Airline_ID",
            "Source_airport_ID",
            "Destination_airport_ID",
            "Stops"
        ]
    )

    id_columns = [
        "Airline_ID",
        "Source_airport_ID",
        "Destination_airport_ID",
        "Stops"
    ]

    for column in id_columns:
        routes[column] = routes[column].astype("Int64")

    routes["Codeshare"] = routes["Codeshare"].str.upper()

    return routes


def validate_route_references(routes, airports):
    """
    Vérifie les références des aéroports de chaque route.

    Une route est utilisable pour le réseau si ses deux identifiants
    d'aéroports sont présents dans la table airports.
    """

    routes = routes.copy()

    valid_airport_ids = set(
        airports["Airport_ID"].dropna().astype(int)
    )

    source_missing = routes["Source_airport_ID"].isna()
    destination_missing = routes["Destination_airport_ID"].isna()

    source_invalid = (
        routes["Source_airport_ID"].notna()
        & ~routes["Source_airport_ID"].isin(valid_airport_ids)
    )

    destination_invalid = (
        routes["Destination_airport_ID"].notna()
        & ~routes["Destination_airport_ID"].isin(valid_airport_ids)
    )

    rejection_reasons = []

    for index in routes.index:
        reasons = []

        if source_missing.loc[index]:
            reasons.append("missing_source_airport_id")
        elif source_invalid.loc[index]:
            reasons.append("invalid_source_airport_id")

        if destination_missing.loc[index]:
            reasons.append("missing_destination_airport_id")
        elif destination_invalid.loc[index]:
            reasons.append("invalid_destination_airport_id")

        rejection_reasons.append("; ".join(reasons))

    routes["Rejection_reason"] = rejection_reasons

    rejected_mask = routes["Rejection_reason"] != ""

    routes_network = routes.loc[~rejected_mask].drop(
        columns=["Rejection_reason"]
    ).copy()

    routes_rejected = routes.loc[rejected_mask].copy()

    return routes_network, routes_rejected


def save_processed_data(datasets):
    """
    Exporte les tables préparées au format CSV.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in datasets.items():
        output_path = PROCESSED_DATA_DIR / f"{name}.csv"

        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"Fichier enregistré : {output_path.name}")


def preprocess_data():
    """
    Pipeline complet de prétraitement des données SkyLinks.
    """

    print("Chargement des données brutes...")
    raw_data = load_all_data()

    print("\nPréparation des tables...")

    airports_clean = prepare_airports(raw_data["airports"])
    airlines_clean = prepare_airlines(raw_data["airlines"])
    countries_clean = prepare_countries(raw_data["countries"])
    routes_clean = prepare_routes(raw_data["routes"])

    print("\nValidation des références des routes...")

    routes_network, routes_rejected = validate_route_references(
        routes_clean,
        airports_clean
    )

    datasets = {
        "airports_clean": airports_clean,
        "airlines_clean": airlines_clean,
        "countries_clean": countries_clean,
        "routes_clean": routes_clean,
        "routes_network": routes_network,
        "routes_rejected": routes_rejected
    }

    print("\nExport des fichiers préparés...")
    save_processed_data(datasets)

    print("\nBILAN DU PRÉTRAITEMENT")

    for name, df in datasets.items():
        print(f"{name}: {df.shape[0]} lignes, {df.shape[1]} colonnes")

    print("\nPrétraitement terminé.")

    return datasets


if __name__ == "__main__":
    preprocess_data()
