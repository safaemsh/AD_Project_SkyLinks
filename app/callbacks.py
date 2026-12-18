from dash import Input, Output, html

from app.components import cards, graph, message, table
from app.pages import FEATURE_LABELS, METRICS
from src.analysis import descriptive
from src.analysis.clustering import FEATURES
from src.analysis.network import airport_routes
from src.visualization import charts


def register_callbacks(app, d):
    res = d["network"]
    clusters = d["clusters"]

    @app.callback(Output("missing-output", "children"), Input("missing-table", "value"))
    def missing(nom):
        manquantes = descriptive.missing_values(d["data"][nom])
        if manquantes.empty:
            return message("Aucune valeur manquante dans cette table.")
        return table(manquantes)

    @app.callback(Output("top-airports", "figure"), Input("metric", "value"), Input("top-n", "value"))
    def top_airports(metrique, n):
        return charts.top_airports_bar(res["centralities"], metrique, n, METRICS[metrique])

    @app.callback(Output("hub-map", "figure"), Input("community", "value"))
    def hub_map(communaute):
        return charts.hub_map(res["communities"], highlight=communaute)

    @app.callback(Output("airport-output", "children"), Input("airport", "value"))
    def airport(airport_id):
        if airport_id is None or airport_id not in res["graph"]:
            return message("Choisissez un aéroport dans la liste.")
        destinations = airport_routes(res["graph"], airport_id)
        if destinations.empty:
            return message("Cet aéroport n'a aucune destination directe dans les données.")
        origine = res["graph"].nodes[airport_id]
        top = destinations.head(10)[["IATA", "Name", "City", "Country", "direction", "airline_count"]]
        top = top.rename(columns={"Name": "aéroport", "City": "ville", "Country": "pays",
                                  "airline_count": "compagnies"})
        return html.Div([
            graph(charts.destinations_map(origine, destinations)),
            html.H3("Les 10 liaisons desservies par le plus de compagnies"),
            table(top),
        ])

    @app.callback(Output("cluster-map", "figure"), Output("cluster-scatter", "figure"), Output("group-table", "children"),
                  Input("group-filter", "value"))
    def groups(groupe):
        choix = None if groupe in (None, "Tous") else groupe
        selection = clusters if choix is None else clusters[clusters["groupe"] == choix]
        if selection.empty:
            liste = message("Aucun pays dans ce groupe.")
        else:
            colonnes = ["Country", "groupe"] + FEATURES
            liste = table(selection.sort_values("routes_sortantes", ascending=False)[colonnes]
                          .rename(columns={"Country": "pays", **FEATURE_LABELS}))
        return charts.cluster_map(clusters, choix), charts.cluster_scatter(clusters, choix), liste

    @app.callback(Output("country-output", "children"), Input("country", "value"))
    def country(pays):
        if not pays:
            return message("Choisissez un pays dans la liste.")
        ligne = clusters[clusters["Country"] == pays]
        if ligne.empty:
            return message("Ce pays n'est pas dans les données.")
        ligne = ligne.iloc[0]
        rang = int(clusters["routes_sortantes"].rank(ascending=False, method="min")[ligne.name])
        return html.Div([
            html.H3(f"{pays} · {ligne['groupe']}"),
            cards([(FEATURE_LABELS[f], int(ligne[f])) for f in FEATURES]
                  + [("rang mondial par routes au départ", f"{rang} / {len(clusters)}")]),
        ])
