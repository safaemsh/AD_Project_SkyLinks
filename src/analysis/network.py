import networkx as nx
import pandas as pd

from src.data.data_loader import load_network_data
from src.data.load_data import PROJECT_ROOT

# attributs des aéroports qu'on garde sur les noeuds
Node_Columns = ["Name", "City", "Country", "IATA", "Latitude", "Longitude"]

# résultats coûteux à calculer, sauvegardés une fois pour toutes (utilisés par l'interface)
RESULTS_DIR = PROJECT_ROOT / "data" / "results"

#On regroupe les routes par couple (source, destination).
def aggregate_routes(routes, keep_loops=False):
    df = routes.copy()
    if not keep_loops:
        df = df[df["Source_airport_ID"] != df["Destination_airport_ID"]]
    edges = (
        df.groupby(["Source_airport_ID", "Destination_airport_ID"]).agg(
            route_count=("Airline", "size"), #nombre de lignes dans routes_network pour ce couple
            airline_count=("Airline", "nunique") #nombre de compagnies différentes
        ).reset_index()
    )
    return edges

#On construit le graphe orienté du réseau (DiGraph)
def build_graph(airports, routes, keep_loops=False):
    #On met en noeuds : aéroports qui apparaissent dans au moins une route
    #On met en arêtes : couples A -> B agrégés (voir aggregate_routes)
    edges = aggregate_routes(routes, keep_loops=keep_loops)
    G = nx.from_pandas_edgelist(
        edges,
        source="Source_airport_ID",
        target="Destination_airport_ID",
        edge_attr=["route_count", "airline_count"],
        create_using=nx.DiGraph
    )
    # on ajoute les infos des aéroports sur les noeuds
    infos = airports.set_index("Airport_ID")[Node_Columns ]
    infos = infos[infos.index.isin(G.nodes)]
    infos = infos.astype(object).where(infos.notna(), None)
    nx.set_node_attributes(G, infos.to_dict(orient="index"))

    return G

#Charge les données et renvoie directement le graphe
def load_graph(keep_loops=False):
    data = load_network_data()
    return build_graph(data["airports"], data["routes"], keep_loops=keep_loops)

def graph_summary(G, compare_random=False, seed=42):
    """
    Indicateurs globaux du réseau, sous forme de DataFrame (indicateur, valeur).

    - densité, degré moyen et réciprocité sont calculés sur le graphe orienté G ;
    - le clustering (moyen et transitivité) est calculé sur la version non orientée,
      car la notion de triangle A-B-C n'a pas besoin du sens des liaisons.
    - compare_random=True ajoute le clustering d'un graphe aléatoire (Erdős–Rényi)
      ayant le même nombre de noeuds et d'arêtes, comme point de comparaison.
    """
    G_und = G.to_undirected()
    n = G.number_of_nodes()

    summary = {
        "noeuds": n,
        "arêtes orientées": G.number_of_edges(),
        "arêtes non orientées": G_und.number_of_edges(),
        "boucles": nx.number_of_selfloops(G),
        "densité": nx.density(G),
        "degré moyen (non orienté)": 2 * G_und.number_of_edges() / n,
        "réciprocité": nx.reciprocity(G),
        "clustering moyen": nx.average_clustering(G_und),
        "transitivité": nx.transitivity(G_und),
    }

    if compare_random:
        R = nx.gnm_random_graph(n, G_und.number_of_edges(), seed=seed)
        summary["clustering moyen (graphe aléatoire)"] = nx.average_clustering(R)

    return pd.DataFrame(summary.items(), columns=["indicateur", "valeur"])


def degree_table(G):
    """
    Degrés de chaque aéroport dans le graphe orienté.

    - in_degree : nombre d'aéroports qui ont une liaison vers lui
    - out_degree : nombre d'aéroports qu'il dessert
    - degree : nombre d'aéroports différents reliés (dans un sens ou l'autre)
    """

    G_und = G.to_undirected()

    df = pd.DataFrame({
        "in_degree": dict(G.in_degree()),
        "out_degree": dict(G.out_degree()),
        "degree": dict(G_und.degree()),
    })

    infos = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index")
    df = infos[["IATA", "Name", "City", "Country"]].join(df)
    df.index.name = "Airport_ID"

    return df.sort_values("degree", ascending=False)


def compute_centralities(G, k=None, seed=42):
    """
    Calcule quatre centralités pour chaque aéroport et les renvoie dans un DataFrame.

    - degree_centrality : degré / (n - 1), sur le graphe non orienté
      -> « qui a le plus de liaisons directes ? »
    - betweenness : part des plus courts chemins qui passent par l'aéroport,
      sur le graphe non orienté -> « qui est un passage obligé ? »
    - closeness : inverse de la distance moyenne (en nombre de vols) vers les autres,
      sur le graphe non orienté -> « qui est proche de tout le monde ? »
      (NetworkX applique la correction de Wasserman-Faust pour les petites composantes)
    - pagerank : sur le graphe orienté -> « qui est relié à des aéroports importants ? »

    Choix :
    - non orienté pour betweenness et closeness : 97,8 % des liaisons sont réciproques
      (les résultats orienté / non orienté sont quasi identiques) et le graphe orienté
      n'est pas fortement connexe, ce qui rend les distances orientées mal définies ;
    - aucune pondération : route_count n'est pas un nombre de vols, et une distance
      « en nombre de correspondances » est plus simple à interpréter ;
    - k=None : betweenness exacte (≈ 1 min). Un entier k donne une approximation
      plus rapide par échantillonnage de k noeuds (reproductible grâce à seed).
    """
    G_und = G.to_undirected()

    df = pd.DataFrame({
        "degree_centrality": nx.degree_centrality(G_und),
        "betweenness": nx.betweenness_centrality(G_und, k=k, seed=seed),
        "closeness": nx.closeness_centrality(G_und),
        "pagerank": nx.pagerank(G, alpha=0.85),
    })

    infos = degree_table(G)[["IATA", "Name", "City", "Country", "degree"]]
    df = infos.join(df)

    # rangs (1 = le plus central), pratiques pour comparer les classements
    for col in ["degree", "betweenness", "pagerank", "closeness"]:
        df[f"rank_{col}"] = df[col].rank(ascending=False, method="min").astype(int)

    return df.sort_values("betweenness", ascending=False)


def load_centralities(G=None, recompute=False):
    """
    Renvoie le DataFrame de compute_centralities, en le lisant depuis
    data/results/centralities.csv s'il existe (calcul exact, une seule fois).
    recompute=True force le recalcul et réécrit le fichier.
    """
    path = RESULTS_DIR / "centralities.csv"
    if path.exists() and not recompute:
        return pd.read_csv(path, index_col="Airport_ID")

    if G is None:
        G = load_graph()
    df = compute_centralities(G)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


if __name__ == "__main__":
    G = load_graph()
    print(graph_summary(G))
