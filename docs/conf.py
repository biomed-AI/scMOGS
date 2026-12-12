project = "scMOGS"
copyright = "scMOGS contributors"
author = "scMOGS contributors"

extensions = ["myst_nb"]
root_doc = "docs/index"
source_suffix = {
    ".rst": "restructuredtext",
    ".ipynb": "myst-nb",
}
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "Data_example.zip",
    "outputs",
    "results",
    "README.md",
    "Data_example/README.md",
]

nb_execution_mode = "off"
nb_execution_raise_on_error = True

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 3,
}
html_static_path = []
