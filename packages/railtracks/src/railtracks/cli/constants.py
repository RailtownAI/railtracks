# Shared CLI constants (no FastAPI / heavy imports).

cli_name = "railtracks"
cli_directory = ".railtracks"
DEFAULT_PORT = 3031
LEGACY_PORT = 3030
# In the index.html of every UI build that can open the server in a `?source=` link.
UI_LINK_TAG = '<meta name="railtracks-ui" content="source-link"'
BETA_UI_URL_ENV = "RAILTRACKS_BETA_UI_URL"

# TODO: Once we are releasing to PyPi change this to the release asset instead
legacy_ui_url = "https://railtownazureb2c.blob.core.windows.net/cdn/rc-viz/latest.zip"

# The UI that `railtracks viz` serves. Development builds can supply another URL
# at runtime through BETA_UI_URL_ENV without patching the installed package.
ui_url = "https://railtracksstorage.blob.core.windows.net/railtrackswebsite/v2-visualizer/v2.0.0-beta.zip"
