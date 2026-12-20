from functools import lru_cache

from src.analysis.clustering import (choose_k, cluster_profiles, cluster_stability, load_country_clusters,
                                     prepare_features, K_DEFAULT)
from src.analysis.network_results import load_network_results
from src.data.data_loader import load_all_processed_data


@lru_cache(maxsize=1)
def load_app_data():
    data = load_all_processed_data()
    clusters = load_country_clusters()
    X = prepare_features(clusters)
    return {
        "data": data,
        "network": load_network_results(),
        "clusters": clusters,
        "profiles": cluster_profiles(clusters),
        "k_scores": choose_k(X),
        "k": K_DEFAULT,
        "stability": cluster_stability(clusters),
    }
