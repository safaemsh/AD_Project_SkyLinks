# Point d'entrée de la partie réseau pour l'interface Dash : un seul appel, tous les résultats.
#
#   from src.analysis.network_results import load_network_results
#   res = load_network_results()
#
# clé                  type          contenu (index = Airport_ID quand il y a des aéroports)
# "graph"              nx.DiGraph    graphe orienté agrégé (3 214 aéroports, 36 906 liaisons)
# "summary"            DataFrame     indicateurs globaux (indicateur, valeur)
# "degrees"            DataFrame     IATA, Name, City, Country, in_degree, out_degree, degree
# "centralities"       DataFrame     + degree_centrality, betweenness, closeness, pagerank, rank_*
# "components"         DataFrame     type (faible / forte), component, size, share, n_countries, countries, airports
# "communities"        DataFrame     Name, City, Country, IATA, Latitude, Longitude, community, degree
# "community_summary"  DataFrame     community, size, n_countries, main_countries, main_hubs
# "modularity"         float         modularité de la partition de Louvain
# "robustness"         DataFrame     strategy, fraction_removed, giant_component_size, giant_std
#
# Figures correspondantes : src/visualization/charts.py (chaque fonction renvoie une go.Figure).
# Destinations d'un aéroport : network.airport_routes(res["graph"], airport_id).

from src.analysis.network import (load_graph, graph_summary, degree_table, load_centralities,
                                  component_summary, detect_communities, community_summary)
from src.analysis.robustness import load_robustness


# charge le graphe et toutes les analyses ; les calculs longs sont lus depuis data/results/
def load_network_results():
    G = load_graph()
    communities, modularity = detect_communities(G)  # rapide (< 1 s), seed = 42 donc toujours le même résultat
    return {
        "graph": G,
        "summary": graph_summary(G, compare_random=True),
        "degrees": degree_table(G),
        "centralities": load_centralities(G),  # cache : betweenness exacte ≈ 1 min sinon
        "components": component_summary(G),
        "communities": communities,
        "community_summary": community_summary(communities),
        "modularity": modularity,
        "robustness": load_robustness(G),  # cache : simulation ≈ 10 s sinon
    }


if __name__ == "__main__":
    import time

    t = time.time()
    res = load_network_results()
    print(f"chargé en {time.time() - t:.1f} s")
    for key, value in res.items():
        print(f"{key:18} {type(value).__name__:10} {getattr(value, 'shape', value)}")
