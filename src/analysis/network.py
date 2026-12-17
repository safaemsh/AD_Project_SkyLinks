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

#Quelques chiffres de base sur le graphe, sous forme de DataFrame.
def graph_summary(G):
    summary = {
        "noeuds": G.number_of_nodes(),
        "arêtes": G.number_of_edges(),
        "boucles": nx.number_of_selfloops(G),
        "densité": nx.density(G),
        "réciprocité": nx.reciprocity(G),
    }
    return pd.DataFrame(summary.items(), columns=["indicateur", "valeur"])


if __name__ == "__main__":
    G = load_graph()
    print(graph_summary(G))
