from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data.data_loader import load_country_data

RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "results"
INDICATORS_FILE = RESULTS_DIR / "country_indicators.csv"
CLUSTERS_FILE = RESULTS_DIR / "country_clusters.csv"

FEATURES = ["n_aeroports", "routes_sortantes", "routes_internationales", "n_pays_connectes"]
K_DEFAULT = 3
SEED = 42
GROUP_NAMES = {0: "Petits réseaux", 1: "Réseaux moyens", 2: "Grands réseaux"}


def build_country_indicators(airports=None, routes=None):
    if airports is None or routes is None:
        data = load_country_data()
        airports, routes = data["airports"], data["routes"]

    pays_par_id = airports.set_index("Airport_ID")["Country"]

    r = routes[["Source_airport_ID", "Destination_airport_ID"]].copy()
    r["Pays_depart"] = r["Source_airport_ID"].map(pays_par_id)
    r["Pays_arrivee"] = r["Destination_airport_ID"].map(pays_par_id)

    inter = r[r["Pays_depart"] != r["Pays_arrivee"]]

    n_aeroports = airports.groupby("Country").size()
    sortantes = r.groupby("Pays_depart").size()
    entrantes = r.groupby("Pays_arrivee").size()
    internationales = inter.groupby("Pays_depart").size()

    sens1 = inter[["Pays_depart", "Pays_arrivee"]].set_axis(["Pays", "Autre"], axis=1)
    sens2 = inter[["Pays_arrivee", "Pays_depart"]].set_axis(["Pays", "Autre"], axis=1)
    n_connectes = pd.concat([sens1, sens2]).groupby("Pays")["Autre"].nunique()

    table = pd.DataFrame({
        "n_aeroports": n_aeroports,
        "routes_sortantes": sortantes,
        "routes_entrantes": entrantes,
        "routes_internationales": internationales,
        "n_pays_connectes": n_connectes,
    }).fillna(0).astype(int)
    table.index.name = "Country"
    return table.reset_index()


def load_country_indicators(recompute=False):
    if INDICATORS_FILE.exists() and not recompute:
        return pd.read_csv(INDICATORS_FILE)
    table = build_country_indicators()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(INDICATORS_FILE, index=False)
    return table


def prepare_features(table, features=FEATURES):
    valeurs_log = np.log1p(table[features])
    valeurs_std = StandardScaler().fit_transform(valeurs_log)
    return pd.DataFrame(valeurs_std, columns=features, index=table["Country"])


def choose_k(X, k_values=range(2, 9), seed=SEED):
    lignes = []
    for k in k_values:
        modele = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        lignes.append({"k": k, "inertie": modele.inertia_, "silhouette": silhouette_score(X, modele.labels_)})
    return pd.DataFrame(lignes)


def run_kmeans(table, k=K_DEFAULT, seed=SEED):
    X = prepare_features(table)
    modele = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)

    resultat = table.copy()
    resultat["cluster"] = modele.labels_
    ordre = resultat.groupby("cluster")["routes_sortantes"].median().sort_values().index
    resultat["cluster"] = resultat["cluster"].map({ancien: nouveau for nouveau, ancien in enumerate(ordre)})

    if k == len(GROUP_NAMES):
        resultat["groupe"] = resultat["cluster"].map(GROUP_NAMES)
    else:
        resultat["groupe"] = "Groupe " + (resultat["cluster"] + 1).astype(str)
    return resultat


def cluster_profiles(clusters):
    profils = clusters.groupby(["cluster", "groupe"])[FEATURES].median()
    profils["n_pays"] = clusters.groupby(["cluster", "groupe"]).size()
    profils["exemples"] = clusters.groupby(["cluster", "groupe"]).apply(
        lambda g: ", ".join(g.nlargest(5, "routes_sortantes")["Country"]))
    return profils.reset_index()


def cluster_stability(table, k=K_DEFAULT, seeds=range(10)):
    X = prepare_features(table)
    reference = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X).labels_
    lignes = []
    for seed in seeds:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
        lignes.append({"seed": seed, "ari": adjusted_rand_score(reference, labels)})
    return pd.DataFrame(lignes)


def load_country_clusters(recompute=False):
    if CLUSTERS_FILE.exists() and not recompute:
        return pd.read_csv(CLUSTERS_FILE)
    clusters = run_kmeans(load_country_indicators(recompute=recompute))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clusters.to_csv(CLUSTERS_FILE, index=False)
    return clusters


if __name__ == "__main__":
    data = load_country_data()
    table = load_country_indicators(recompute=True)
    print(table.shape)
    print(table.sort_values("routes_sortantes", ascending=False).head(8).to_string(index=False))

    n_routes = len(data["routes"])
    print("routes :", n_routes, "| somme sortantes :", table["routes_sortantes"].sum(),
          "| somme entrantes :", table["routes_entrantes"].sum())
    print("aéroports :", len(data["airports"]), "| somme n_aeroports :", table["n_aeroports"].sum())

    X = prepare_features(table)
    print(X.agg(["mean", "std"]).round(2).to_string())
    print(X.loc[["United States", "France", "Iceland"]].round(2).to_string())

    print(choose_k(X).round(3).to_string(index=False))
    clusters = load_country_clusters(recompute=True)
    print(cluster_profiles(clusters).to_string(index=False))
    print("stabilité (ARI minimum sur 10 graines) :", round(cluster_stability(table)["ari"].min(), 3))
