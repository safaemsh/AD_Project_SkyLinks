
import pandas as pd

from src.data.load_data import PROJECT_ROOT


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


EXPECTED_COLUMNS = {
    "airports_clean": [
        "Airport_ID", "Name", "City", "Country", "IATA", "ICAO",
        "Latitude", "Longitude", "Altitude", "Timezone", "DST",
        "Tz_database", "Type", "Source"
    ],
    "airlines_clean": [
        "Airline_ID", "Name", "Alias", "IATA",
        "ICAO", "Callsign", "Country", "Active"
    ],
    "countries_clean": [
        "Country", "ISO", "DAFIF"
    ],
    "routes_clean": [
        "Airline", "Airline_ID", "Source_airport",
        "Source_airport_ID", "Destination_airport",
        "Destination_airport_ID", "Codeshare", "Stops", "Equipment"
    ],
    "routes_network": [
        "Airline", "Airline_ID", "Source_airport",
        "Source_airport_ID", "Destination_airport",
        "Destination_airport_ID", "Codeshare", "Stops", "Equipment"
    ],
    "routes_rejected": [
        "Airline", "Airline_ID", "Source_airport",
        "Source_airport_ID", "Destination_airport",
        "Destination_airport_ID", "Codeshare", "Stops",
        "Equipment", "Rejection_reason"
    ]
}


def load_tables():
    """Charge les six fichiers préparés."""

    datasets = {}

    for name in EXPECTED_COLUMNS:
        path = PROCESSED_DIR / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Fichier manquant : {path}"
            )

        datasets[name] = pd.read_csv(path)

    return datasets


def validate_columns(datasets):
    """Vérifie les colonnes attendues."""

    errors = []

    for name, expected in EXPECTED_COLUMNS.items():
        actual = list(datasets[name].columns)

        if actual != expected:
            errors.append(
                f"{name} : colonnes incorrectes."
            )

    return errors


def validate_identifiers(datasets):
    """Vérifie l'unicité des identifiants principaux."""

    errors = []

    for table_name, column in [
        ("airports_clean", "Airport_ID"),
        ("airlines_clean", "Airline_ID")
    ]:
        df = datasets[table_name]

        if df[column].isna().any():
            errors.append(
                f"{table_name} : identifiants manquants."
            )

        if df[column].duplicated().any():
            errors.append(
                f"{table_name} : identifiants dupliqués."
            )

    return errors


def validate_network_routes(datasets):
    """Vérifie les références des aéroports du réseau."""

    errors = []

    airports = datasets["airports_clean"]
    routes = datasets["routes_network"]

    valid_ids = set(airports["Airport_ID"].dropna())

    for column in [
        "Source_airport_ID",
        "Destination_airport_ID"
    ]:
        if routes[column].isna().any():
            errors.append(
                f"routes_network : valeurs manquantes dans {column}."
            )

        invalid = (
            routes[column].notna()
            & ~routes[column].isin(valid_ids)
        )

        if invalid.any():
            errors.append(
                f"routes_network : références invalides dans {column}."
            )

    return errors


def validate_route_partition(datasets):
    """Vérifie la conservation des routes."""

    routes = datasets["routes_clean"]
    network = datasets["routes_network"]
    rejected = datasets["routes_rejected"]

    errors = []

    if len(network) + len(rejected) != len(routes):
        errors.append(
            "La somme des routes réseau et rejetées "
            "ne correspond pas aux routes initiales."
        )

    if len(routes) != 67663:
        errors.append(
            f"Nombre de routes initial inattendu : {len(routes)}."
        )

    return errors


def validate_rejected_routes(datasets):
    """Vérifie la présence des motifs de rejet."""

    errors = []

    rejected = datasets["routes_rejected"]

    if "Rejection_reason" not in rejected.columns:
        errors.append(
            "La colonne Rejection_reason est absente."
        )
    elif rejected["Rejection_reason"].isna().any():
        errors.append(
            "Certaines routes rejetées n'ont pas de motif."
        )

    return errors


def generate_validation_report():
    """Exécute toutes les validations."""

    print("=" * 55)
    print("VALIDATION FINALE DES DONNÉES — SKYLINKS")
    print("=" * 55)

    try:
        datasets = load_tables()
    except Exception as error:
        print(f"\nERREUR DE CHARGEMENT : {error}")
        return False

    errors = []

    errors.extend(validate_columns(datasets))
    errors.extend(validate_identifiers(datasets))
    errors.extend(validate_network_routes(datasets))
    errors.extend(validate_route_partition(datasets))
    errors.extend(validate_rejected_routes(datasets))

    print("\nDimensions des tables :")

    for name, df in datasets.items():
        print(f"- {name} : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    print("\nRésultats des contrôles :")

    if errors:
        print("\nÉCHEC DE VALIDATION")
        for error in errors:
            print(f"- {error}")

        return False

    print("\nTOUS LES CONTRÔLES SONT VALIDÉS.")
    print("Les données préparées peuvent être utilisées par l'équipe.")

    return True


if __name__ == "__main__":
    success = generate_validation_report()

    if not success:
        raise SystemExit(1)
