import os

from dash import Dash

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

app = Dash(__name__, title="SkyLinks", suppress_callback_exceptions=True)
server = app.server

try:
    from app.callbacks import register_callbacks
    from app.data import load_app_data
    from app.layout import build_layout

    donnees = load_app_data()
    app.layout = build_layout(donnees)
    register_callbacks(app, donnees)
except Exception as erreur:
    from app.pages import error_page

    app.layout = error_page(erreur)


if __name__ == "__main__":
    app.run(debug=False, port=8050)
