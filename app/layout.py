from dash import dcc, html

from app.pages import countries_page, data_page, home_page, network_page


def build_layout(d):
    return html.Div(className="page", children=[
        html.Header(className="header", children=[
            html.H1("SkyLinks"),
            html.P("Explorer le réseau aérien mondial, sans être spécialiste des données"),
        ]),
        dcc.Tabs(className="tabs", value="accueil", children=[
            dcc.Tab(label="Accueil", value="accueil", children=home_page(d)),
            dcc.Tab(label="Données", value="donnees", children=data_page(d)),
            dcc.Tab(label="Réseau", value="reseau", children=network_page(d)),
            dcc.Tab(label="Pays et groupes", value="pays", children=countries_page(d)),
        ]),
        html.Footer("Source : OpenFlights (données historiques). Les routes sont des enregistrements, pas des vols réels.",
                    className="footer"),
    ])
