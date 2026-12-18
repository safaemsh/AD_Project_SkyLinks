from dash import dcc, html

from app.components import cards, graph, message, note, row, section, table
from src.analysis import descriptive
from src.analysis.clustering import FEATURES
from src.visualization import charts

FEATURE_LABELS = {
    "n_aeroports": "aéroports",
    "routes_sortantes": "routes au départ",
    "routes_internationales": "routes vers l'étranger",
    "n_pays_connectes": "pays reliés",
}

METRICS = {
    "degree": "nombre d'aéroports reliés",
    "betweenness": "intermédiarité (rôle de pont)",
    "closeness": "proximité (peu de correspondances)",
    "pagerank": "PageRank (relié à des aéroports importants)",
}


def home_page(d):
    data = d["data"]
    res = d["network"]
    return html.Div([
        section("Bienvenue sur SkyLinks",
                html.P("SkyLinks permet d'explorer le réseau aérien mondial : quels aéroports sont les plus importants, "
                       "comment ils sont reliés, et quels pays se ressemblent par leur réseau aérien."),
                html.Ul([
                    html.Li([html.B("Données : "), "ce que contiennent les fichiers et ce qui a été nettoyé."]),
                    html.Li([html.B("Réseau : "), "les aéroports vus comme une toile, avec ses hubs, ses communautés et sa robustesse."]),
                    html.Li([html.B("Pays et groupes : "), "un résumé par pays et des groupes de pays qui se ressemblent."]),
                ]),
                intro="Choisissez un onglet en haut de la page pour commencer."),
        section("Le réseau en quelques chiffres", cards([
            ("aéroports reliés par au moins une route", res["graph"].number_of_nodes()),
            ("liaisons orientées entre aéroports", res["graph"].number_of_edges()),
            ("routes enregistrées", len(data["routes_network"])),
            ("pays avec au moins un aéroport", data["airports_clean"]["Country"].nunique()),
        ])),
        section("À savoir avant de lire les résultats",
                html.Ul([
                    html.Li("Les données OpenFlights sont historiques (vers 2014) : une route n'existe peut-être plus aujourd'hui."),
                    html.Li("Une route est une ligne du fichier, pas un nombre de vols ni de passagers."),
                    html.Li("892 routes ont été écartées car un de leurs aéroports était manquant ou inconnu."),
                ])),
    ])


def data_page(d):
    data = d["data"]
    figures = descriptive.key_figures(data)
    pays = descriptive.top_countries_by_airports(data["airports_clean"])
    compagnies = descriptive.top_airlines_by_routes(data["routes_network"], data["airlines_clean"])
    compagnies["label"] = compagnies["Name"].fillna("inconnue") + " (" + compagnies["Country"].fillna("?") + ")"
    return html.Div([
        section("Les chiffres clés", cards([(i, v) for i, v in figures.itertuples(index=False)])),
        section("Les tables utilisées", table(descriptive.table_sizes(data)),
                note("_clean : données nettoyées · routes_network : routes gardées pour le réseau · "
                     "routes_rejected : routes écartées")),
        row(
            section("Pays avec le plus d'aéroports",
                    graph(charts.simple_bar(pays, "n_aeroports", "Country", "Pays avec le plus d'aéroports",
                                            value_title="nombre d'aéroports"))),
            section("Compagnies avec le plus de routes",
                    graph(charts.simple_bar(compagnies, "n_routes", "label", "Compagnies avec le plus de routes",
                                            "Nombre de routes enregistrées, pas de vols", "nombre de routes"))),
        ),
        section("Routes écartées et pourquoi", table(descriptive.rejection_reasons(data["routes_rejected"])),
                intro="Une route est écartée quand l'aéroport de départ ou d'arrivée est absent ou inconnu."),
        section("Valeurs manquantes par table",
                dcc.Dropdown(id="missing-table", clearable=False, value="airports_clean",
                             options=[{"label": t, "value": t} for t in data]),
                html.Div(id="missing-output"),
                intro="Les informations manquantes (code IATA, ville...) ne sont pas inventées : elles restent vides."),
    ])


def network_page(d):
    res = d["network"]
    resume = res["summary"].copy()
    resume["valeur"] = resume["valeur"].map(lambda v: round(v, 3) if isinstance(v, float) else v)
    hubs = res["community_summary"]
    aeroports = res["degrees"].dropna(subset=["IATA"])
    options_aeroports = [{"label": f"{r.IATA} · {r.City} ({r.Country})", "value": int(i)}
                         for i, r in aeroports.iterrows()]
    cdg = aeroports.index[aeroports["IATA"] == "CDG"]
    return html.Div([
        section("Le réseau vu comme une toile", table(resume, page_size=12),
                intro="Chaque aéroport est un point, chaque liaison entre deux aéroports est une flèche."),
        section("Les aéroports les plus importants",
                row(dcc.Dropdown(id="metric", clearable=False, value="degree",
                                 options=[{"label": v, "value": k} for k, v in METRICS.items()]),
                    dcc.Slider(id="top-n", min=5, max=30, step=5, value=15)),
                graph(id="top-airports"),
                intro="Choisissez une façon de mesurer l'importance : nombre de liaisons, rôle de pont, etc."),
        section("Beaucoup de petits aéroports, quelques géants", graph(charts.degree_distribution(res["degrees"]))),
        section("Être très connecté n'est pas être incontournable", graph(charts.centrality_scatter(res["centralities"]))),
        section("Les communautés d'aéroports",
                dcc.Dropdown(id="community", placeholder="Toutes les communautés",
                             options=[{"label": f"Communauté {r.community} · {r.main_hubs.split(', ')[0]} ({r.size} aéroports)",
                                       "value": int(r.community)} for r in hubs.itertuples()]),
                graph(id="hub-map"),
                graph(charts.community_size_bar(hubs)),
                note(f"Modularité de Louvain : {res['modularity']:.3f} (plus elle est proche de 1, plus les communautés sont nettes)."),
                intro="Louvain regroupe les aéroports très reliés entre eux. Les groupes suivent souvent les continents, "
                      "alors que l'algorithme ne connaît pas la géographie."),
        section("Robustesse : que se passe-t-il si des aéroports ferment ?", graph(charts.robustness_chart(res["robustness"])),
                intro="Des pannes au hasard abîment peu le réseau ; fermer les plus gros hubs le coupe très vite."),
        section("Explorer un aéroport",
                dcc.Dropdown(id="airport", options=options_aeroports, value=int(cdg[0]) if len(cdg) else None,
                             placeholder="Tapez un code ou une ville (ex. CDG, Paris)"),
                html.Div(id="airport-output"),
                intro="Choisissez un aéroport pour voir toutes ses destinations directes."),
    ])


def countries_page(d):
    clusters = d["clusters"]
    profils = d["profiles"]
    stabilite = d["stability"]["ari"].min()
    groupes = profils.sort_values("cluster")["groupe"].tolist()
    profils_affiches = profils.drop(columns="cluster").rename(columns=FEATURE_LABELS)
    return html.Div([
        section("Comment on compare les pays",
                html.Ol([
                    html.Li("Pour chaque pays, on compte ses aéroports, ses routes au départ, ses routes vers l'étranger "
                            "et le nombre de pays auxquels il est relié."),
                    html.Li("On met ces chiffres à la même échelle (logarithme puis standardisation) pour qu'aucun ne domine."),
                    html.Li("L'algorithme K-Means regroupe les pays qui ont des chiffres proches."),
                ]),
                note("Ces groupes dépendent des choix faits (variables, nombre de groupes) : ce ne sont pas des catégories officielles.")),
        section("Combien de groupes ?", graph(charts.k_choice_chart(d["k_scores"], d["k"])),
                note(f"On retient k = {d['k']} : la silhouette est presque aussi bonne qu'avec 2 groupes et la courbe "
                     f"d'inertie se casse à 3. En relançant l'algorithme avec 10 tirages différents, on retrouve les mêmes "
                     f"groupes (indice de Rand ajusté minimum : {stabilite:.2f}, 1 = identique).")),
        section("Les groupes de pays",
                dcc.RadioItems(id="group-filter", value="Tous", inline=True, className="radio",
                               options=["Tous"] + groupes),
                graph(id="cluster-map"),
                graph(id="cluster-scatter"),
                html.Div(id="group-table")),
        section("Le profil type de chaque groupe",
                graph(charts.cluster_profile_chart(profils, FEATURES, FEATURE_LABELS)),
                table(profils_affiches)),
        section("Fiche d'un pays",
                dcc.Dropdown(id="country", value="France", placeholder="Choisissez un pays",
                             options=sorted(clusters["Country"])),
                html.Div(id="country-output")),
    ])


def error_page(erreur):
    return html.Div(className="page", children=[
        html.H1("SkyLinks"),
        message("Les données n'ont pas pu être chargées. Vérifiez que vous lancez l'application depuis la racine du "
                "projet et que le dossier data/processed est présent."),
        html.Pre(str(erreur), className="note"),
    ])
