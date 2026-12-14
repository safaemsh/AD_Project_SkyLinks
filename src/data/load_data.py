
from pathlib import Path
import pandas as pd


# Racine du projet 
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dossier des données brutes
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


# Définition des colonnes 
AIRPORT_COLUMNS = [
    "Airport_ID", "Name", "City", "Country", "IATA", "ICAO",
    "Latitude", "Longitude", "Altitude", "Timezone", "DST",
    "Tz_database", "Type", "Source"
]

AIRLINE_COLUMNS = [
    "Airline_ID", "Name", "Alias", "IATA",
    "ICAO", "Callsign", "Country", "Active"
]

ROUTE_COLUMNS = [
    "Airline", "Airline_ID", "Source_airport",
    "Source_airport_ID", "Destination_airport",
    "Destination_airport_ID", "Codeshare", "Stops", "Equipment"
]

COUNTRY_COLUMNS = ["Country", "ISO", "DAFIF"]


def load_openflights_file(filename, columns):
    """
    Charge un fichier OpenFlights sans en-tête.
    Les valeurs \\N sont interprétées comme des valeurs manquantes.
    """
    file_path = RAW_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    df = pd.read_csv(
        file_path,
        header=None,
        names=columns,
        na_values="\\N",
        keep_default_na=True
    )

    return df


def load_airports():
    return load_openflights_file("airports.dat", AIRPORT_COLUMNS)


def load_airlines():
    return load_openflights_file("airlines.dat", AIRLINE_COLUMNS)


def load_routes():
    return load_openflights_file("routes.dat", ROUTE_COLUMNS)


def load_countries():
    return load_openflights_file("countries.dat", COUNTRY_COLUMNS)


def load_all_data():
    """
    Charge les quatre jeux de données dans un dictionnaire.
    """
    return {
        "airports": load_airports(),
        "airlines": load_airlines(),
        "routes": load_routes(),
        "countries": load_countries()
    }


if __name__ == "__main__":
    datasets = load_all_data()

    for name, df in datasets.items():
        print(f"\n{name.upper()}")
        print(f"Dimensions : {df.shape}")
        print(df.head(3))
