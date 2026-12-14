
from pathlib import Path
import pandas as pd

from src.data.load_data import PROJECT_ROOT


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"


def load_processed_data():
    """Charge les six tables préparées."""

    filenames = [
        "airports_clean",
        "airlines_clean",
        "countries_clean",
        "routes_clean",
        "routes_network",
        "routes_rejected"
    ]

    datasets = {}

    for name in filenames:
        path = PROCESSED_DIR / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")

        datasets[name] = pd.read_csv(path)

    return datasets


def missing_values_report(df):
    """Calcule le nombre et le pourcentage de valeurs manquantes."""

    missing = df.isna().sum()

    report = pd.DataFrame({
        "Missing_count": missing,
        "Missing_percentage": (missing / len(df) * 100).round(2)
    })

    return report[report["Missing_count"] > 0]


def duplicate_report(df):
    """Calcule les doublons complets."""

    return int(df.duplicated().sum())


def identifier_report(df, column):
    """Vérifie les identifiants manquants et non uniques."""

    return {
        "missing": int(df[column].isna().sum()),
        "unique": int(df[column].nunique()),
        "duplicates": int(df[column].duplicated().sum())
    }


def coordinate_report(airports):
    """Vérifie les coordonnées géographiques."""

    latitude = pd.to_numeric(
        airports["Latitude"], errors="coerce"
    )

    longitude = pd.to_numeric(
        airports["Longitude"], errors="coerce"
    )

    invalid_latitude = (
        latitude.notna()
        & ~latitude.between(-90, 90)
    )

    invalid_longitude = (
        longitude.notna()
        & ~longitude.between(-180, 180)
    )

    return {
        "missing_latitude": int(latitude.isna().sum()),
        "missing_longitude": int(longitude.isna().sum()),
        "invalid_latitude": int(invalid_latitude.sum()),
        "invalid_longitude": int(invalid_longitude.sum())
    }


def route_reference_report(routes, airports):
    """Vérifie les références des aéroports dans les routes."""

    valid_ids = set(airports["Airport_ID"].dropna())

    results = {}

    for column in [
        "Source_airport_ID",
        "Destination_airport_ID"
    ]:
        missing = routes[column].isna()

        invalid = (
            routes[column].notna()
            & ~routes[column].isin(valid_ids)
        )

        results[column] = {
            "missing": int(missing.sum()),
            "invalid": int(invalid.sum()),
            "valid": int((~missing & ~invalid).sum())
        }

    return results


def generate_quality_report():
    """Génère le rapport qualité au format Markdown."""

    datasets = load_processed_data()

    airports = datasets["airports_clean"]
    airlines = datasets["airlines_clean"]
    routes = datasets["routes_clean"]
    routes_network = datasets["routes_network"]
    routes_rejected = datasets["routes_rejected"]

    lines = []

    def add(text=""):
        lines.append(str(text))

    # 1. Présentation des jeux de données
    add("# Rapport de qualité des données — SkyLinks")
    add()
    add("## 1. Présentation des jeux de données")
    add()
    add("| Jeu de données | Lignes | Colonnes |")
    add("|---|---:|---:|")

    for name, df in datasets.items():
        add(f"| {name} | {len(df)} | {len(df.columns)} |")

    # 2. Valeurs manquantes
    add()
    add("## 2. Valeurs manquantes")
    add()

    for name in [
        "airports_clean",
        "airlines_clean",
        "countries_clean",
        "routes_clean"
    ]:
        df = datasets[name]
        missing = missing_values_report(df)

        add(f"### {name}")
        add()

        if missing.empty:
            add("Aucune valeur manquante.")
        else:
            add("| Colonne | Nombre manquant | Pourcentage |")
            add("|---|---:|---:|")

            for column, row in missing.iterrows():
                add(
                    f"| {column} | {int(row['Missing_count'])} "
                    f"| {row['Missing_percentage']:.2f}% |"
                )

        add()

    # 3. Doublons complets
    add("## 3. Doublons complets")
    add()

    for name, df in datasets.items():
        add(f"- **{name}** : {duplicate_report(df)} doublon(s).")

    # 4. Unicité des identifiants
    add()
    add("## 4. Unicité des identifiants")
    add()

    for name, df, column in [
        ("Airports", airports, "Airport_ID"),
        ("Airlines", airlines, "Airline_ID")
    ]:
        result = identifier_report(df, column)

        add(f"### {name}")
        add(f"- Identifiants manquants : {result['missing']}")
        add(f"- Identifiants uniques : {result['unique']}")
        add(f"- Valeurs dupliquées : {result['duplicates']}")
        add()

    # 5. Coordonnées géographiques
    add("## 5. Contrôle des coordonnées géographiques")
    add()

    coordinates = coordinate_report(airports)

    for key, value in coordinates.items():
        add(f"- {key} : {value}")

    # 6. Références des aéroports
    add()
    add("## 6. Références des aéroports dans les routes")
    add()

    references = route_reference_report(routes, airports)

    for column, result in references.items():
        add(f"### {column}")

        for key, value in result.items():
            add(f"- {key} : {value}")

        add()

    # 7. Références des compagnies aériennes
    valid_airline_ids = set(
        airlines["Airline_ID"].dropna()
    )

    missing_airline = routes["Airline_ID"].isna()

    invalid_airline = (
        routes["Airline_ID"].notna()
        & ~routes["Airline_ID"].isin(valid_airline_ids)
    )

    valid_airline = (
        routes["Airline_ID"].notna()
        & routes["Airline_ID"].isin(valid_airline_ids)
    )

    add("## 7. Contrôle des références des compagnies aériennes")
    add()
    add(f"- Airline_ID manquants : {missing_airline.sum()}")
    add(f"- Airline_ID invalides : {invalid_airline.sum()}")
    add(f"- Airline_ID valides : {valid_airline.sum()}")

    # 8. Contrôle des boucles
    same_airport = (
        routes["Source_airport_ID"].notna()
        & routes["Destination_airport_ID"].notna()
        & (
            routes["Source_airport_ID"]
            == routes["Destination_airport_ID"]
        )
    )

    add()
    add("## 8. Contrôle des boucles")
    add()
    add(
        "- Routes avec le même aéroport au départ et à l'arrivée : "
        f"{same_airport.sum()}"
    )
    
    # 9. Analyse des liaisons répétées
    route_pairs = ["Source_airport_ID", "Destination_airport_ID"]

    distinct_pairs = routes_network.drop_duplicates(
        subset=route_pairs
    )

    airline_pairs = routes_network.dropna(
        subset=["Airline_ID"]
    ).drop_duplicates(
        subset=route_pairs + ["Airline_ID"]
    )

    companies_per_pair = airline_pairs.groupby(
        route_pairs
    )["Airline_ID"].nunique()

    multiple_airlines = int((companies_per_pair > 1).sum())

    repeated_same_airline = int(
        routes_network.duplicated(
            subset=route_pairs + ["Airline_ID"]
        ).sum()
    )

    add()
    add("## 9. Analyse des liaisons répétées")
    add()
    add(f"- Couples orientés distincts : {len(distinct_pairs)}")
    add(
        "- Couples desservis par plusieurs compagnies : "
        f"{multiple_airlines}"
    )
    add(
        "- Nombre maximal de compagnies pour un même couple : "
        f"{companies_per_pair.max()}"
    )
    add(
        "- Répétitions pour un même couple et une même compagnie : "
        f"{repeated_same_airline}"
    )
    
    # 10. Répartition des routes
    add()
    add("## 10. Répartition des routes")
    add()

    conservation_ok = (
        len(routes_network) + len(routes_rejected) == len(routes)
    )

    add(f"- Routes initiales : {len(routes)}")
    add(f"- Routes utilisables pour le réseau : {len(routes_network)}")
    add(f"- Routes rejetées : {len(routes_rejected)}")

    add(
        f"- Vérification de conservation : "
        f"{len(routes_network) + len(routes_rejected)} / {len(routes)}"
    )

    add(
        f"- Conservation correcte : "
        f"{'Oui' if conservation_ok else 'Non'}"
    )

    add()
    add("### Motifs de rejet")
    add()

    if "Rejection_reason" in routes_rejected.columns:
        reasons = routes_rejected["Rejection_reason"].value_counts()

        for reason, count in reasons.items():
            add(f"- `{reason}` : {count}")

    # 11. Décisions de prétraitement
    add()
    add("## 11. Décisions de prétraitement")
    add()
    add("- Les données brutes sont conservées sans modification.")
    add("- Les valeurs manquantes ne sont pas supprimées systématiquement.")
    add("- Les chaînes de caractères sont normalisées.")
    add(
        "- Les chaînes vides ou contenant uniquement des espaces "
        "sont converties en valeurs manquantes."
    )
    add(
        "- Cette normalisation a notamment identifié 11 valeurs "
        "manquantes supplémentaires dans la colonne Callsign."
    )
    add("- La valeur Active est harmonisée en majuscules.")
    add(
        "- Les routes avec deux références d'aéroports valides "
        "sont conservées pour le réseau."
    )
    add(
        "- Les routes avec une référence d'aéroport manquante ou "
        "invalide sont isolées dans routes_rejected.csv."
    )
    add("- Les routes rejetées restent disponibles pour consultation.")

    # 12. Limites des données
    add()
    add("## 12. Limites des données")
    add()
    add(
        "Les données OpenFlights utilisées correspondent à un jeu de "
        "données historique. Elles ne permettent pas de confirmer "
        "l'exploitation actuelle des liaisons, le nombre de passagers "
        "ou la fréquence réelle des vols."
    )
    add()

    # Génération du fichier Markdown
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "data_quality_report.md"

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"Rapport généré : {output_path}")

    return output_path


if __name__ == "__main__":
    generate_quality_report()
