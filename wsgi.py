# Point d'entrée pour le serveur de production (gunicorn wsgi:server).
# app.py porte le même nom que le dossier app/ : "import app" chargerait le dossier.
# On charge donc app.py par son chemin pour récupérer le serveur Flask de Dash.
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("skylinks_app", Path(__file__).with_name("app.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

server = _module.server
