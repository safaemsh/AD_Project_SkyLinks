import networkx as nx
import pandas as pd

from src.data.data_loader import load_network_data
from src.data.load_data import PROJECT_ROOT

Node_Columns = ["Name", "City", "Country", "IATA", "Latitude", "Longitude"]  # attributs des aéroports gardés sur les noeuds
RESULTS_DIR = PROJECT_ROOT / "data" / "results"  # résultats longs à calculer, sauvegardés pour l'interface


# regroupe les routes par couple (source, destination)
def aggregate_routes(routes, keep_loops=False):
    df = routes.copy()
    if not keep_loops:
        df = df[df["Source_airport_ID"] != df["Destination_airport_ID"]]  # retire la boucle PKN -> PKN
    edges = (
        df.groupby(["Source_airport_ID", "Destination_airport_ID"]).agg(
            route_count=("Airline", "size"),  # nombre de lignes dans routes_network pour ce couple
            airline_count=("Airline", "nunique")  # nombre de compagnies différentes
        ).reset_index()
    )
    return edges


# construit le graphe orienté du réseau (DiGraph) : noeuds = aéroports avec au moins une route, arêtes = couples A -> B
def build_graph(airports, routes, keep_loops=False):
    edges = aggregate_routes(routes, keep_loops=keep_loops)
    G = nx.from_pandas_edgelist(
        edges,
        source="Source_airport_ID",
        target="Destination_airport_ID",
        edge_attr=["route_count", "airline_count"],
        create_using=nx.DiGraph
    )
    infos = airports.set_index("Airport_ID")[Node_Columns]  # infos des aéroports à mettre sur les noeuds
    infos = infos[infos.index.isin(G.nodes)]
    infos = infos.astype(object).where(infos.notna(), None)  # NaN -> None
    nx.set_node_attributes(G, infos.to_dict(orient="index"))

    return G


# charge les données et renvoie directement le graphe
def load_graph(keep_loops=False):
    data = load_network_data()
    return build_graph(data["airports"], data["routes"], keep_loops=keep_loops)


# indicateurs globaux du réseau (DataFrame indicateur / valeur)
def graph_summary(G, compare_random=False, seed=42):
    G_und = G.to_undirected()
    n = G.number_of_nodes()

    summary = {
        "noeuds": n,
        "arêtes orientées": G.number_of_edges(),
        "arêtes non orientées": G_und.number_of_edges(),
        "boucles": nx.number_of_selfloops(G),
        "densité": nx.density(G),
        "degré moyen (non orienté)": 2 * G_und.number_of_edges() / n,
        "réciprocité": nx.reciprocity(G),  # part des liaisons A -> B dont le retour existe
        "clustering moyen": nx.average_clustering(G_und),  # triangles : le sens des liaisons n'est pas utile
        "transitivité": nx.transitivity(G_und),
    }

    if compare_random:  # graphe aléatoire de même taille, pour comparer le clustering
        R = nx.gnm_random_graph(n, G_und.number_of_edges(), seed=seed)
        summary["clustering moyen (graphe aléatoire)"] = nx.average_clustering(R)

    return pd.DataFrame(summary.items(), columns=["indicateur", "valeur"])


# degrés entrant, sortant et total de chaque aéroport
def degree_table(G):
    G_und = G.to_undirected()

    df = pd.DataFrame({
        "in_degree": dict(G.in_degree()),  # nombre d'aéroports qui ont une liaison vers lui
        "out_degree": dict(G.out_degree()),  # nombre d'aéroports qu'il dessert
        "degree": dict(G_und.degree()),  # nombre d'aéroports différents reliés, dans un sens ou l'autre
    })

    infos = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index")
    df = infos[["IATA", "Name", "City", "Country"]].join(df)
    df.index.name = "Airport_ID"

    return df.sort_values("degree", ascending=False)


# centralités de chaque aéroport (non orienté et sans poids, sauf PageRank sur le graphe orienté)
def compute_centralities(G, k=None, seed=42):
    G_und = G.to_undirected()  # 97,8 % de liaisons réciproques : l'orientation change très peu

    df = pd.DataFrame({
        "degree_centrality": nx.degree_centrality(G_und),  # qui a le plus de liaisons directes
        "betweenness": nx.betweenness_centrality(G_und, k=k, seed=seed),  # qui est un pont (k=None : calcul exact)
        "closeness": nx.closeness_centrality(G_und),  # qui est à peu de correspondances des autres
        "pagerank": nx.pagerank(G, alpha=0.85),  # qui est relié à des aéroports importants
    })

    infos = degree_table(G)[["IATA", "Name", "City", "Country", "degree"]]
    df = infos.join(df)

    for col in ["degree", "betweenness", "pagerank", "closeness"]:  # rangs (1 = le plus central) pour comparer
        df[f"rank_{col}"] = df[col].rank(ascending=False, method="min").astype(int)

    return df.sort_values("betweenness", ascending=False)


# lit les centralités depuis data/results/centralities.csv, ou les calcule et les sauvegarde
def load_centralities(G=None, recompute=False):
    path = RESULTS_DIR / "centralities.csv"
    if path.exists() and not recompute:
        return pd.read_csv(path, index_col="Airport_ID")

    if G is None:
        G = load_graph()
    df = compute_centralities(G)  # ~1 min avec la betweenness exacte
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


# une ligne par composante (faible ou forte) : taille, part des noeuds, pays et aéroports
def component_summary(G):
    n = G.number_of_nodes()
    rows = []
    for kind, comps in [("faible", nx.weakly_connected_components(G)),  # on ignore le sens des liaisons
                        ("forte", nx.strongly_connected_components(G))]:  # aller ET retour possibles
        for i, comp in enumerate(sorted(comps, key=len, reverse=True)):  # 0 = composante géante
            countries = sorted({G.nodes[a]["Country"] for a in comp if G.nodes[a]["Country"]})
            small = len(comp) < 50  # listes détaillées seulement pour les petites composantes
            rows.append({
                "type": kind,
                "component": i,
                "size": len(comp),
                "share": len(comp) / n,
                "n_countries": len(countries),
                "countries": ", ".join(countries) if small else "",
                "airports": ", ".join(sorted(str(G.nodes[a]["IATA"]) for a in comp)) if small else "",
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    G = load_graph()
    print(graph_summary(G))
