import pandas as pd

from src.data.data_loader import load_all_processed_data


def key_figures(data):
    airports = data["airports_clean"]
    airlines = data["airlines_clean"]
    routes = data["routes_network"]
    aeroports_utilises = set(routes["Source_airport_ID"]) | set(routes["Destination_airport_ID"])
    compagnies_utilisees = routes["Airline_ID"].dropna().nunique()
    return pd.DataFrame([
        ("Aéroports référencés", len(airports)),
        ("Aéroports présents dans au moins une route", len(aeroports_utilises)),
        ("Pays (d'après les aéroports)", airports["Country"].nunique()),
        ("Compagnies référencées", len(airlines)),
        ("Compagnies marquées actives", int((airlines["Active"] == "Y").sum())),
        ("Compagnies présentes dans les routes", compagnies_utilisees),
        ("Routes utilisables pour le réseau", len(routes)),
        ("Routes rejetées (aéroport manquant ou inconnu)", len(data["routes_rejected"])),
    ], columns=["indicateur", "valeur"])


def table_sizes(data):
    return pd.DataFrame(
        [(nom, df.shape[0], df.shape[1]) for nom, df in data.items()],
        columns=["table", "lignes", "colonnes"],
    )


def top_countries_by_airports(airports, n=15):
    return (airports["Country"].value_counts().head(n)
            .rename_axis("Country").reset_index(name="n_aeroports"))


def top_airlines_by_routes(routes, airlines, n=15):
    comptage = routes["Airline_ID"].value_counts().head(n).rename_axis("Airline_ID").reset_index(name="n_routes")
    comptage["Airline_ID"] = comptage["Airline_ID"].astype("Int64")
    noms = airlines[["Airline_ID", "Name", "Country"]].astype({"Airline_ID": "Int64"})
    return comptage.merge(noms, on="Airline_ID", how="left")


def direct_routes_share(routes):
    escales = routes["Stops"].fillna(-1).astype(int)
    return pd.DataFrame([
        ("Routes directes (0 escale)", int((escales == 0).sum())),
        ("Routes avec escale", int((escales > 0).sum())),
    ], columns=["type", "n_routes"])


def missing_values(df):
    manquantes = df.isna().sum()
    resultat = pd.DataFrame({"colonne": manquantes.index, "manquantes": manquantes.values})
    resultat["pourcentage"] = (100 * resultat["manquantes"] / len(df)).round(2)
    return resultat[resultat["manquantes"] > 0].sort_values("manquantes", ascending=False)


def rejection_reasons(rejected):
    return (rejected["Rejection_reason"].value_counts()
            .rename_axis("motif").reset_index(name="n_routes"))


if __name__ == "__main__":
    data = load_all_processed_data()
    print(key_figures(data).to_string(index=False))
    print(table_sizes(data).to_string(index=False))
    print(top_countries_by_airports(data["airports_clean"], 5).to_string(index=False))
    print(top_airlines_by_routes(data["routes_network"], data["airlines_clean"], 5).to_string(index=False))
    print(direct_routes_share(data["routes_network"]).to_string(index=False))
    print(missing_values(data["airports_clean"]).to_string(index=False))
    print(rejection_reasons(data["routes_rejected"]).to_string(index=False))
