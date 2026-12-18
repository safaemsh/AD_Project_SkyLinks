import numpy as np
import pandas as pd
import plotly.graph_objects as go

# couleurs communes à toutes les figures (palette testée pour le daltonisme, ordre fixe)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#c2c2c2"  # éléments « autres » / non mis en avant
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"  # texte principal, texte secondaire, grille
LOG_TICKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]  # graduations des axes en échelle log
SOURCE = "Source : OpenFlights (données historiques ≈ 2014) — liaisons répertoriées, pas des vols réels"


# mise en page commune : fond blanc, grille discrète, titre + sous-titre, source en bas
def _layout(fig, title, subtitle=None, height=500):
    text = f"{title}<br><span style='font-size:13px;color:{INK_2}'>{subtitle}</span>" if subtitle else title
    fig.update_layout(
        title=dict(text=text, x=0.01, xanchor="left", font=dict(size=18, color=INK)),
        template="plotly_white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=INK),
        height=height,
        margin=dict(l=70, r=30, t=90, b=110),
        hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(font=dict(color=INK_2)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GREY, title_font=dict(color=INK_2), tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=GREY, title_font=dict(color=INK_2), tickfont=dict(color=INK_2))
    fig.add_annotation(text=SOURCE, xref="paper", yref="paper", x=0, y=0, yshift=-70, xanchor="left", yanchor="top",
                       showarrow=False, font=dict(size=11, color=INK_2))
    return fig


# 1. top n des aéroports selon une colonne (degree, betweenness, pagerank...) : barres horizontales
def top_airports_bar(df, metric="degree", n=20, label=None):
    top = df.nlargest(n, metric).iloc[::-1]  # inversé : le premier en haut
    names = top["IATA"].astype(str) + " · " + top["City"].astype(str)
    is_int = np.issubdtype(top[metric].dtype, np.integer)
    fig = go.Figure(go.Bar(
        x=top[metric], y=names, orientation="h", marker_color=SERIES[0],
        text=top[metric].map(lambda v: f"{v:,}" if is_int else f"{v:.3f}"), textposition="outside",
        textfont=dict(color=INK_2),
        customdata=np.stack([top["Name"], top["Country"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>" + (label or metric) + " : %{x}<extra></extra>",
    ))
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(title=label or metric, showgrid=False, showticklabels=False)
    return _layout(fig, f"Top {n} des aéroports — {label or metric}", height=max(400, 26 * n + 160))


# 2. distribution des degrés en échelle log-log (nombre d'aéroports ayant chaque degré)
def degree_distribution(df, column="degree"):
    counts = df[column].value_counts().sort_index()
    fig = go.Figure(go.Scatter(
        x=counts.index, y=counts.values, mode="markers",
        marker=dict(size=8, color=SERIES[0], line=dict(width=1, color="white")),
        hovertemplate="degré %{x} : %{y} aéroports<extra></extra>",
    ))
    fig.update_xaxes(type="log", title="degré (nombre d'aéroports reliés, échelle log)", tickvals=LOG_TICKS)
    fig.update_yaxes(type="log", title="nombre d'aéroports (échelle log)", tickvals=LOG_TICKS)
    return _layout(fig, "Distribution des degrés",
                   "Beaucoup de petits aéroports, quelques très gros hubs : distribution à queue lourde")


# 3. carte des aéroports : taille = degré, couleur = communauté (les 8 plus grandes, les autres en gris)
def hub_map(df, color_by="community", size_by="degree", highlight=None, max_colored=8):
    d = df.copy()
    size = 4 + 26 * np.sqrt(d[size_by] / d[size_by].max())  # aire du point proportionnelle au degré
    fig = go.Figure()

    hub = d.sort_values(size_by, ascending=False).groupby(color_by)["IATA"].first()  # nom d'une communauté = son 1er hub
    groups = sorted(d[color_by].unique(), key=lambda g: g == highlight)  # la communauté mise en avant est dessinée en dernier (au-dessus)
    for g in groups:
        sub = d[d[color_by] == g]
        if highlight is not None:  # mode « mise en avant » : une seule communauté en couleur
            color = SERIES[0] if g == highlight else GREY
            name = f"communauté {hub[g]}" if g == highlight else None
        else:
            color = SERIES[g] if g < max_colored else GREY  # couleur fixe par communauté (ne change pas avec les filtres)
            name = f"{g} · {hub[g]}" if g < max_colored else None
        fig.add_trace(go.Scattergeo(
            lon=sub["Longitude"], lat=sub["Latitude"], mode="markers",
            marker=dict(size=size[sub.index], color=color, opacity=0.8, line=dict(width=0.5, color="white")),
            name=name or "autres communautés", legendgroup=name or "autres", showlegend=name is not None,
            customdata=np.stack([sub["IATA"], sub["Name"], sub["Country"], sub[size_by], [hub[g]] * len(sub)], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> — %{customdata[1]}<br>%{customdata[2]}<br>"
                          f"{size_by} : " + "%{customdata[3]}<br>communauté : %{customdata[4]}<extra></extra>",
        ))
    if (highlight is None and len(groups) > max_colored) or highlight is not None:  # une seule entrée de légende pour le gris
        fig.add_trace(go.Scattergeo(lon=[None], lat=[None], mode="markers", marker=dict(size=8, color=GREY),
                                    name="autres communautés", showlegend=True))

    fig.update_geos(projection_type="natural earth", projection_rotation=dict(lon=10), lataxis_range=[-58, 85], showcountries=True, countrycolor="#ffffff",
                    showland=True, landcolor="#f2f2f2", showocean=False, showframe=False, coastlinecolor=GREY)
    fig.update_layout(legend=dict(title="communauté (1er hub)", itemsizing="constant"))
    return _layout(fig, "Carte des aéroports : hubs et communautés",
                   "Taille = nombre d'aéroports reliés · couleur = communauté de Louvain (calculée sans la géographie)",
                   height=600)


# 4. degré vs intermédiarité : les « ponts » sont au-dessus du nuage (peu de liaisons, très incontournables)
def centrality_scatter(cent, x="degree", y="betweenness", annotate=None, n_bridges=6):
    d = cent.copy()
    d["gap"] = d[f"rank_{x}"] - d[f"rank_{y}"]  # écart de rang : grand = pont
    bridges = d[d[f"rank_{y}"] <= 60].nlargest(n_bridges, "gap")
    hubs = d.nsmallest(2, f"rank_{y}")  # les 2 plus incontournables (CDG, LAX)
    labels = pd.concat([hubs, bridges]) if annotate is None else d[d["IATA"].isin(annotate)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d[x], y=d[y], mode="markers", name="aéroports",
        marker=dict(size=7, color=SERIES[0], opacity=0.35),
        customdata=np.stack([d["IATA"], d["City"], d["Country"], d[f"rank_{x}"], d[f"rank_{y}"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b> — %{customdata[1]} (%{customdata[2]})<br>"
                      f"{x} : " + "%{x} (rang %{customdata[3]})<br>" + f"{y} : " + "%{y:.4f} (rang %{customdata[4]})<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=bridges[x], y=bridges[y], mode="markers", name="ponts (fort écart de rang)",
        marker=dict(size=10, color=SERIES[1], line=dict(width=2, color="white")), hoverinfo="skip",
    ))
    for i, (_, r) in enumerate(labels.sort_values(x).iterrows()):  # étiquette reliée au point, alternée haut / bas
        fig.add_annotation(x=np.log10(r[x]), y=r[y], text=str(r["IATA"]), showarrow=True, arrowhead=0,
                           arrowwidth=1, arrowcolor=INK_2, ax=0, ay=-28 if i % 2 == 0 else 28,
                           font=dict(size=11, color=INK))
    fig.update_xaxes(type="log", title=f"{x} (échelle log)", tickvals=LOG_TICKS)
    fig.update_yaxes(title=y, rangemode="tozero")
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _layout(fig, "Être très connecté ≠ être incontournable",
                   "Les points orange ont peu de liaisons mais beaucoup de plus courts chemins passent par eux")


# 5. courbes de robustesse : taille de la composante géante selon la part d'aéroports retirés
ROBUSTNESS_NAMES = {"random": "pannes aléatoires", "degree": "attaque par degré",
                    "degree_adaptive": "attaque par degré (adaptative)", "betweenness": "attaque par intermédiarité"}


def robustness_chart(curves):
    fig = go.Figure()
    for i, strategy in enumerate(ROBUSTNESS_NAMES):  # ordre et couleur fixes pour chaque stratégie
        grp = curves[curves["strategy"] == strategy]
        if grp.empty:
            continue
        x, y = grp["fraction_removed"] * 100, grp["giant_component_size"] * 100
        if strategy == "random" and "giant_std" in grp:  # bande = moyenne ± écart-type des tirages
            sd = grp["giant_std"] * 100
            fig.add_trace(go.Scatter(x=pd.concat([x, x[::-1]]), y=pd.concat([y + sd, (y - sd)[::-1]]),
                                     fill="toself", fillcolor="rgba(37,125,224,0.12)", line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=ROBUSTNESS_NAMES[strategy],
                                 line=dict(width=2, color=SERIES[i]),
                                 hovertemplate=ROBUSTNESS_NAMES[strategy] + "<br>%{x:.0f} % retirés → %{y:.1f} % connectés<extra></extra>"))
    fig.add_hline(y=50, line=dict(width=1.5, dash="dash", color=INK_2),
                  annotation_text="50 % du réseau", annotation_position="top right", annotation_font_color=INK_2)
    fig.update_xaxes(title="aéroports retirés (%)", ticksuffix=" %")
    fig.update_yaxes(title="plus grande composante (% des aéroports)", ticksuffix=" %", range=[0, 102])
    fig.update_layout(hovermode="x unified", legend=dict(x=0.99, y=0.99, xanchor="right", bgcolor="rgba(255,255,255,0.8)"))
    return _layout(fig, "Robustesse : le réseau résiste aux pannes, pas aux attaques",
                   "Part des aéroports encore reliés entre eux quand on en retire une partie")


# 6. taille des communautés de Louvain (barres horizontales, nommées par leur 1er hub)
def community_size_bar(summary, max_colored=8):
    s = summary.sort_values("size")
    names = s["community"].astype(str) + " · " + s["main_hubs"].str.split(", ").str[0]
    colors = [SERIES[c] if c < max_colored else GREY for c in s["community"]]  # même couleur que sur la carte
    fig = go.Figure(go.Bar(
        x=s["size"], y=names, orientation="h", marker_color=colors,
        text=s["size"], textposition="outside", textfont=dict(color=INK_2),
        customdata=np.stack([s["main_countries"], s["main_hubs"]], axis=1),
        hovertemplate="<b>%{y}</b> : %{x} aéroports<br>pays : %{customdata[0]}<br>hubs : %{customdata[1]}<extra></extra>",
    ))
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(title="nombre d'aéroports", showgrid=False, showticklabels=False)
    return _layout(fig, "Taille des communautés (Louvain)", "Communautés nommées par leur principal hub",
                   height=max(400, 26 * len(s) + 160))


GROUP_COLORS = {"Petits réseaux": SERIES[3], "Réseaux moyens": SERIES[0], "Grands réseaux": SERIES[1]}


def _group_color(groupe, i):
    return GROUP_COLORS.get(groupe, SERIES[i % len(SERIES)])


def simple_bar(df, value, label, title, subtitle=None, value_title=None):
    d = df.sort_values(value)
    fig = go.Figure(go.Bar(
        x=d[value], y=d[label].astype(str), orientation="h", marker_color=SERIES[0],
        text=d[value].map(lambda v: f"{v:,}".replace(",", " ")), textposition="outside", textfont=dict(color=INK_2),
        hovertemplate="<b>%{y}</b> : %{x}<extra></extra>",
    ))
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(title=value_title or value, showgrid=False, showticklabels=False)
    return _layout(fig, title, subtitle, height=max(400, 26 * len(d) + 160))


def k_choice_chart(scores, k_retenu=None):
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Inertie (méthode du coude)", "Score silhouette"))
    fig.add_trace(go.Scatter(x=scores["k"], y=scores["inertie"], mode="lines+markers", line=dict(color=SERIES[0]),
                             name="inertie", hovertemplate="k = %{x} : inertie %{y:.0f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=scores["k"], y=scores["silhouette"], mode="lines+markers", line=dict(color=SERIES[1]),
                             name="silhouette", hovertemplate="k = %{x} : silhouette %{y:.3f}<extra></extra>"), row=1, col=2)
    if k_retenu is not None:
        for col in (1, 2):
            fig.add_vline(x=k_retenu, line=dict(width=1.5, dash="dash", color=INK_2), row=1, col=col)
    fig.update_xaxes(title="nombre de groupes k", dtick=1)
    fig.update_layout(showlegend=False)
    fig.update_annotations(font=dict(size=13, color=INK_2))
    return _layout(fig, "Combien de groupes de pays ?",
                   "Inertie : plus bas = groupes plus serrés · silhouette : plus haut = groupes mieux séparés",
                   height=420)


def cluster_map(clusters, highlight=None):
    fig = go.Figure()
    for i, (groupe, sub) in enumerate(clusters.sort_values("cluster").groupby("groupe", sort=False)):
        couleur = _group_color(groupe, i) if highlight in (None, groupe) else GREY
        fig.add_trace(go.Choropleth(
            locations=sub["Country"], locationmode="country names", z=[1] * len(sub),
            colorscale=[[0, couleur], [1, couleur]], showscale=False, name=groupe, showlegend=True,
            marker_line_color="white", marker_line_width=0.5,
            customdata=np.stack([sub["groupe"], sub["n_aeroports"], sub["routes_sortantes"], sub["n_pays_connectes"]], axis=1),
            hovertemplate="<b>%{location}</b><br>%{customdata[0]}<br>aéroports : %{customdata[1]}<br>"
                          "routes au départ : %{customdata[2]}<br>pays reliés : %{customdata[3]}<extra></extra>",
        ))
    fig.update_geos(projection_type="natural earth", lataxis_range=[-58, 85], showframe=False,
                    showcountries=True, countrycolor="white", showland=True, landcolor="#f2f2f2", coastlinecolor=GREY)
    fig.update_layout(legend=dict(title="groupe", x=0.01, y=0.05, xanchor="left", yanchor="bottom",
                                  bgcolor="rgba(255,255,255,0.85)"))
    return _layout(fig, "Carte des groupes de pays (K-Means)",
                   "Pays gris clair : non reconnus par la carte ou absents des données", height=560)


def cluster_scatter(clusters, highlight=None):
    fig = go.Figure()
    for i, (groupe, sub) in enumerate(clusters.sort_values("cluster").groupby("groupe", sort=False)):
        couleur = _group_color(groupe, i) if highlight in (None, groupe) else GREY
        fig.add_trace(go.Scatter(
            x=sub["routes_sortantes"] + 1, y=sub["n_pays_connectes"], mode="markers", name=groupe,
            marker=dict(size=9, color=couleur, opacity=0.8, line=dict(width=1, color="white")),
            customdata=np.stack([sub["Country"], sub["n_aeroports"], sub["routes_sortantes"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>routes au départ : %{customdata[2]}<br>"
                          "pays reliés : %{y}<br>aéroports : %{customdata[1]}<extra></extra>",
        ))
    fig.update_xaxes(type="log", title="routes au départ du pays (+1, échelle log)", tickvals=[1, 3, 10, 30, 100, 300, 1000, 3000, 10000])
    fig.update_yaxes(title="nombre de pays reliés", rangemode="tozero")
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _layout(fig, "Chaque point est un pays",
                   "Plus un pays a de routes, plus il est relié à de pays différents")


def cluster_profile_chart(profiles, features, labels=None):
    labels = labels or {}
    fig = go.Figure()
    for i, (_, ligne) in enumerate(profiles.sort_values("cluster").iterrows()):
        fig.add_trace(go.Bar(
            x=[labels.get(f, f) for f in features], y=[ligne[f] for f in features], name=ligne["groupe"],
            marker_color=_group_color(ligne["groupe"], i), text=[f"{ligne[f]:g}" for f in features],
            textposition="outside", textfont=dict(color=INK_2),
            hovertemplate=ligne["groupe"] + "<br>%{x} : %{y} (médiane)<extra></extra>",
        ))
    fig.update_yaxes(type="log", title="valeur médiane du groupe (échelle log)")
    fig.update_layout(barmode="group", bargap=0.25, legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"))
    return _layout(fig, "Profil type de chaque groupe", "Valeur médiane : la moitié des pays du groupe est au-dessus, l'autre au-dessous")


def destinations_map(origin, destinations):
    fig = go.Figure()
    for _, d in destinations.iterrows():
        fig.add_trace(go.Scattergeo(lon=[origin["Longitude"], d["Longitude"]], lat=[origin["Latitude"], d["Latitude"]],
                                    mode="lines", line=dict(width=1, color=SERIES[0]), opacity=0.35,
                                    hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattergeo(
        lon=destinations["Longitude"], lat=destinations["Latitude"], mode="markers", name="destinations",
        marker=dict(size=6, color=SERIES[0], line=dict(width=0.5, color="white")),
        customdata=np.stack([destinations["IATA"], destinations["City"], destinations["Country"],
                             destinations["direction"], destinations["airline_count"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b> — %{customdata[1]} (%{customdata[2]})<br>"
                      "%{customdata[3]} · %{customdata[4]} compagnie(s)<extra></extra>",
    ))
    fig.add_trace(go.Scattergeo(lon=[origin["Longitude"]], lat=[origin["Latitude"]], mode="markers", name=origin["IATA"],
                                marker=dict(size=14, color=SERIES[1], line=dict(width=2, color="white")),
                                hovertemplate=f"<b>{origin['Name']}</b><extra></extra>"))
    fig.update_geos(projection_type="natural earth", lataxis_range=[-58, 85], showframe=False, showcountries=True,
                    countrycolor="white", showland=True, landcolor="#f2f2f2", coastlinecolor=GREY)
    fig.update_layout(showlegend=False)
    return _layout(fig, f"Destinations directes depuis {origin['IATA']} · {origin['City']}",
                   f"{len(destinations)} aéroports reliés directement (départ, arrivée ou aller-retour)", height=560)
