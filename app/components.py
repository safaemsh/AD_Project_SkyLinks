from dash import dash_table, dcc, html


def fmt(valeur):
    if isinstance(valeur, float):
        return f"{valeur:,.3f}".replace(",", " ") if valeur < 100 else f"{valeur:,.0f}".replace(",", " ")
    if isinstance(valeur, int):
        return f"{valeur:,}".replace(",", " ")
    return str(valeur)


def card(titre, valeur, aide=None):
    return html.Div(className="card", children=[
        html.Div(fmt(valeur), className="card-value"),
        html.Div(titre, className="card-title"),
        html.Div(aide, className="card-help") if aide else None,
    ])


def cards(lignes):
    return html.Div(className="cards", children=[card(*ligne) for ligne in lignes])


def section(titre, *enfants, intro=None):
    return html.Section(className="section", children=[
        html.H2(titre),
        html.P(intro, className="intro") if intro else None,
        *enfants,
    ])


def note(texte):
    return html.P(texte, className="note")


def message(texte):
    return html.Div(texte, className="empty")


def graph(figure=None, id=None):
    props = {"figure": figure} if figure is not None else {}
    if id is not None:
        props["id"] = id
    return dcc.Graph(config={"displaylogo": False, "scrollZoom": False}, **props)


def table(df, page_size=10, id=None):
    props = {"id": id} if id is not None else {}
    return dash_table.DataTable(
        data=df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in df.columns],
        page_size=page_size,
        sort_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "inherit", "fontSize": 13, "padding": "6px 10px", "textAlign": "left",
                    "maxWidth": 420, "whiteSpace": "normal"},
        style_header={"fontWeight": 600, "backgroundColor": "#f4f6f8"},
        **props,
    )


def row(*enfants):
    return html.Div(className="row", children=list(enfants))
