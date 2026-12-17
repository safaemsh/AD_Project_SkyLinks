import networkx as nx
import numpy as np
import pandas as pd

from src.analysis.network import load_graph, load_centralities, undirected_weighted

STRATEGIES = ["random", "degree", "degree_adaptive", "betweenness"]


# taille de la plus grande composante restante, en part du nombre d'aéroports de départ
def giant_share(U, n0):
    if U.number_of_nodes() == 0:
        return 0.0
    return len(max(nx.connected_components(U), key=len)) / n0


# ordre de retrait des aéroports pour une stratégie (sauf degree_adaptive, recalculé pendant la simulation)
def removal_order(U, strategy, rng=None, centralities=None):
    nodes = list(U.nodes)
    if strategy == "random":
        return list(rng.permutation(nodes))  # pannes : aéroports tirés au hasard
    if strategy == "degree":
        return sorted(nodes, key=lambda a: U.degree(a), reverse=True)  # classement initial, les plus connectés d'abord
    if strategy == "betweenness":
        btw = centralities["betweenness"]  # betweenness exacte de l'étape 6 (cache), calculée une seule fois
        return sorted(nodes, key=lambda a: btw.get(a, 0), reverse=True)  # les ponts d'abord
    raise ValueError(f"stratégie inconnue : {strategy}")


# retire les aéroports par paquets et mesure la composante géante après chaque paquet
def attack_curve(U, order, fractions):
    H = U.copy()  # on ne modifie jamais le graphe d'origine
    n0 = U.number_of_nodes()
    removed, sizes = 0, []
    for f in fractions:
        target = int(round(f * n0))  # nombre total d'aéroports à avoir retirés
        H.remove_nodes_from(order[removed:target])
        removed = target
        sizes.append(giant_share(H, n0))
    return sizes


# attaque adaptative : on retire à chaque fois l'aéroport qui a le plus grand degré dans le graphe restant
def adaptive_degree_curve(U, fractions):
    H = U.copy()
    n0 = U.number_of_nodes()
    removed, sizes = 0, []
    for f in fractions:
        target = int(round(f * n0))
        while removed < target:
            H.remove_node(max(H.degree, key=lambda x: x[1])[0])  # degré recalculé après chaque retrait
            removed += 1
        sizes.append(giant_share(H, n0))
    return sizes


# courbes de robustesse : une ligne par (stratégie, fraction retirée) ; random = moyenne de n_random tirages
def simulate_robustness(G=None, strategies=STRATEGIES, max_fraction=0.3, step=0.01, n_random=10, seed=42):
    if G is None:
        G = load_graph()
    U = undirected_weighted(G)  # composante géante non orientée (poids ignorés : on regarde la connectivité)
    fractions = np.round(np.arange(0, max_fraction + step / 2, step), 4)
    centralities = load_centralities(G) if "betweenness" in strategies else None

    rows = []
    for strategy in strategies:
        if strategy == "random":
            rng = np.random.default_rng(seed)  # seed : tirages reproductibles
            runs = np.array([attack_curve(U, removal_order(U, "random", rng=rng), fractions) for _ in range(n_random)])
            mean, std = runs.mean(axis=0), runs.std(axis=0)
        elif strategy == "degree_adaptive":
            mean, std = adaptive_degree_curve(U, fractions), np.zeros(len(fractions))
        else:
            order = removal_order(U, strategy, centralities=centralities)
            mean, std = attack_curve(U, order, fractions), np.zeros(len(fractions))

        for f, m, s in zip(fractions, mean, std):
            rows.append({"strategy": strategy, "fraction_removed": f, "giant_component_size": m, "giant_std": s})

    return pd.DataFrame(rows)


# première fraction retirée pour laquelle la composante géante passe sous un seuil (ex. 50 % des aéroports)
def critical_fraction(curves, threshold=0.5):
    res = {}
    for strategy, grp in curves.groupby("strategy"):
        below = grp[grp["giant_component_size"] < threshold]
        res[strategy] = below["fraction_removed"].min() if len(below) else np.nan  # NaN : seuil jamais atteint
    return pd.Series(res, name=f"fraction pour giant < {threshold:.0%}")


if __name__ == "__main__":
    curves = simulate_robustness()
    print(curves.pivot(index="fraction_removed", columns="strategy", values="giant_component_size").round(3).iloc[::5])
    print(critical_fraction(curves))
