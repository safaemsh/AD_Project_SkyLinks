import networkx as nx
import pandas as pd

from src.data.data_loader import load_network_data

# attributs des aéroports qu'on garde sur les noeuds
Node_Columns = ["Name", "City", "Country", "IATA", "Latitude", "Longitude"]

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


if __name__ == "__main__":
    G = load_graph()
    print(graph_summary(G))
