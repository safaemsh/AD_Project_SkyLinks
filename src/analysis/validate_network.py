import networkx as nx

from src.analysis.network import (load_graph, degree_table, load_centralities, component_summary,
                                  detect_communities, undirected_weighted)
from src.analysis.robustness import load_robustness, STRATEGIES

# chiffres de référence calculés directement sur data/processed/routes_network.csv
EXPECTED = {
    "noeuds": 3214,
    "arêtes orientées": 36906,  # 36 907 couples distincts moins la boucle PKN -> PKN
    "arêtes non orientées": 18858,
    "lignes de routes hors boucle": 66770,
    "géante faible": 3188,
    "géante forte": 3147,
}


# taille du graphe et conservation des données (aucune route perdue au regroupement)
def check_graph(G):
    errors = []
    found = {
        "noeuds": G.number_of_nodes(),
        "arêtes orientées": G.number_of_edges(),
        "arêtes non orientées": G.to_undirected().number_of_edges(),
        "lignes de routes hors boucle": sum(d["route_count"] for _, _, d in G.edges(data=True)),
        "géante faible": len(max(nx.weakly_connected_components(G), key=len)),
        "géante forte": len(max(nx.strongly_connected_components(G), key=len)),
    }
    for key, value in found.items():
        if value != EXPECTED[key]:
            errors.append(f"{key} : {value} au lieu de {EXPECTED[key]}")
    if nx.number_of_selfloops(G):
        errors.append("le graphe contient encore une boucle")
    if any(G.nodes[a].get("IATA") is None and G.nodes[a].get("Name") is None for a in G.nodes):
        errors.append("des noeuds n'ont pas d'attributs aéroport")
    return errors


# degrés : la somme des degrés sortants = nombre d'arêtes orientées
def check_degrees(G):
    deg = degree_table(G)
    errors = []
    if deg["out_degree"].sum() != G.number_of_edges() or deg["in_degree"].sum() != G.number_of_edges():
        errors.append("somme des degrés incohérente avec le nombre d'arêtes")
    if deg["degree"].min() < 1:
        errors.append("un aéroport du graphe n'a aucune liaison")
    return errors


# le cache des centralités correspond bien au graphe actuel
def check_centralities(G):
    cent = load_centralities(G)
    errors = []
    if set(cent.index) != set(G.nodes):
        errors.append("centralities.csv ne contient pas les mêmes aéroports que le graphe (relancer avec recompute=True)")
    for col in ["degree_centrality", "betweenness", "closeness", "pagerank"]:
        if cent[col].isna().any() or (cent[col] < 0).any():
            errors.append(f"valeurs manquantes ou négatives dans {col}")
    if abs(cent["pagerank"].sum() - 1) > 1e-6:  # le PageRank est une distribution de probabilité
        errors.append("la somme du PageRank ne vaut pas 1")
    return errors


# composantes : la somme des tailles = nombre de noeuds, pour chaque type
def check_components(G):
    comp = component_summary(G)
    return [f"composantes {t} : tailles incohérentes" for t, grp in comp.groupby("type")
            if grp["size"].sum() != G.number_of_nodes()]


# Louvain : reproductible avec la même seed, et toute la composante géante est couverte
def check_communities(G):
    errors = []
    a, qa = detect_communities(G, seed=42)
    b, qb = detect_communities(G, seed=42)
    if not a["community"].equals(b["community"].loc[a.index]) or qa != qb:
        errors.append("Louvain ne donne pas le même résultat avec la même seed")
    if len(a) != undirected_weighted(G).number_of_nodes():
        errors.append("des aéroports de la composante géante n'ont pas de communauté")
    if not 0.3 < qa < 1:
        errors.append(f"modularité inattendue : {qa:.3f}")
    return errors


# robustesse : 4 stratégies, courbes qui partent de 100 % et ne remontent jamais
def check_robustness(G):
    curves = load_robustness(G)
    errors = []
    if set(curves["strategy"]) != set(STRATEGIES):
        errors.append("robustness.csv ne contient pas les 4 stratégies (relancer avec recompute=True)")
    for strategy, grp in curves.groupby("strategy"):
        sizes = grp.sort_values("fraction_removed")["giant_component_size"]
        if abs(sizes.iloc[0] - 1) > 1e-9:
            errors.append(f"{strategy} : la courbe ne part pas de 100 %")
        if (sizes.diff().dropna() > 1e-9).any():
            errors.append(f"{strategy} : la composante géante augmente en retirant des aéroports")
    return errors


# lance tous les contrôles et affiche un rapport
def generate_validation_report():
    print("=" * 55)
    print("VALIDATION DE L'ANALYSE RÉSEAU")
    print("=" * 55)

    G = load_graph()
    checks = {
        "graphe": check_graph, "degrés": check_degrees, "centralités": check_centralities,
        "composantes": check_components, "communautés": check_communities, "robustesse": check_robustness,
    }
    errors = []
    for name, check in checks.items():
        found = check(G)
        print(f"- {name:12} : {'OK' if not found else 'ÉCHEC'}")
        errors += found

    if errors:
        print("\nÉCHEC DE VALIDATION")
        for error in errors:
            print(f"- {error}")
        return False

    print("\nTOUS LES CONTRÔLES SONT VALIDÉS.")
    return True


if __name__ == "__main__":
    if not generate_validation_report():
        raise SystemExit(1)
