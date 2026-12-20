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


# version non orientée de G : A -> B et B -> A fusionnées, poids = somme des route_count des deux sens
def undirected_weighted(G, giant_only=True):
    U = nx.Graph()
    U.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if U.has_edge(u, v):
            U[u][v]["route_count"] += d["route_count"]  # le retour existe déjà : on additionne
        else:
            U.add_edge(u, v, route_count=d["route_count"])
    if giant_only:  # on garde la composante géante (sans les îlots de l'étape 7)
        U = U.subgraph(max(nx.connected_components(U), key=len)).copy()
    return U


# Louvain : renvoie (DataFrame aéroport -> communauté, modularité), communautés numérotées par taille (0 = la plus grande)
def detect_communities(G, weight="route_count", resolution=1.0, seed=42):
    U = undirected_weighted(G)
    parts = nx.community.louvain_communities(U, weight=weight, resolution=resolution, seed=seed)  # seed : résultat reproductible
    parts = sorted(parts, key=len, reverse=True)
    modularity = nx.community.modularity(U, parts, weight=weight)

    labels = {a: i for i, comp in enumerate(parts) for a in comp}
    df = pd.DataFrame.from_dict(dict(U.nodes(data=True)), orient="index")[Node_Columns]
    df["community"] = pd.Series(labels)
    df["degree"] = pd.Series(dict(U.degree()))
    df.index.name = "Airport_ID"
    return df.sort_values(["community", "degree"], ascending=[True, False]), modularity


# une ligne par communauté : taille, pays principaux et principaux hubs
def community_summary(communities, top=5):
    rows = []
    for c, grp in communities.groupby("community"):
        countries = grp["Country"].value_counts()
        rows.append({
            "community": c,
            "size": len(grp),
            "n_countries": len(countries),
            "main_countries": ", ".join(f"{k} ({v})" for k, v in countries.head(top).items()),
            "main_hubs": ", ".join(grp.nlargest(top, "degree")["IATA"].astype(str)),  # aéroports les plus connectés de la communauté
        })
    return pd.DataFrame(rows)


# relance Louvain avec plusieurs seeds et compare chaque partition à celle de la première seed (ARI, NMI)
def community_stability(G, seeds=range(10), weight="route_count", resolution=1.0):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    rows, ref = [], None
    for s in seeds:
        df, q = detect_communities(G, weight=weight, resolution=resolution, seed=s)
        labels = df["community"].sort_index()
        if ref is None:
            ref = labels  # partition de référence
        rows.append({
            "seed": s,
            "n_communities": labels.nunique(),
            "modularity": q,
            "ARI": adjusted_rand_score(ref, labels),  # 1 = même partition (à la numérotation près)
            "NMI": normalized_mutual_info_score(ref, labels),
        })
    return pd.DataFrame(rows)


# destinations directes d'un aéroport (pour la carte « explorer un aéroport » de l'interface)
def airport_routes(G, airport_id):
    rows = []
    for dest in set(G.successors(airport_id)) | set(G.predecessors(airport_id)):  # départs et arrivées
        out = G.edges[airport_id, dest] if G.has_edge(airport_id, dest) else {}
        back = G.edges[dest, airport_id] if G.has_edge(dest, airport_id) else {}
        rows.append({
            "Airport_ID": dest,
            **{c: G.nodes[dest][c] for c in Node_Columns},
            "direction": "aller-retour" if out and back else ("départ" if out else "arrivée"),
            "airline_count": max(out.get("airline_count", 0), back.get("airline_count", 0)),  # compagnies sur la liaison
        })
    return pd.DataFrame(rows).set_index("Airport_ID").sort_values("airline_count", ascending=False)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    G = load_graph()
    print("=== résumé ===", graph_summary(G, compare_random=True), sep="\n")
    print("=== top 10 degrés ===", degree_table(G).head(10)[["IATA", "City", "degree"]], sep="\n")
    cent = load_centralities(G)
    print("=== top 10 betweenness ===", cent.head(10)[["IATA", "City", "degree", "rank_degree", "betweenness"]], sep="\n")
    comp = component_summary(G)
    print("=== composantes ===", comp.groupby("type")["size"].agg(["count", "max"]), sep="\n")
    communities, q = detect_communities(G)
    print(f"=== communautés : {communities['community'].nunique()}, modularité {q:.3f} ===")
    print(community_summary(communities)[["community", "size", "main_hubs"]])
