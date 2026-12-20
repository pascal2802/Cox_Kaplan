"""Configuration Sphinx pour la documentation pédagogique de Cox & Kaplan-Meier."""

import os
import sys

# Ajout du dossier src au PYTHONPATH pour autodoc et exécution myst-nb
sys.path.insert(0, os.path.abspath("../src"))

project = "Cox & Kaplan-Meier"
copyright = "2026, Équipe R&D Proba Stat"
author = "Équipe R&D Proba Stat"
release = "0.1.0"

# Extensions Sphinx
extensions = [
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# Configuration MyST-NB (Markdown exécutable)
source_suffix = {
    ".md": "myst-nb",
}

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "fieldlist",
]

# Mode d'exécution des notebooks Markdown : 'auto' exécute si pas de cache
nb_execution_mode = "auto"
nb_execution_timeout = 90
nb_execution_raise_on_error = True

# Configuration MathJax
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"

mathjax3_config = {
    "tex": {
        "inlineMath": [["\\(", "\\)"], ["$", "$"]],
        "displayMath": [["\\[", "\\]"], ["$$", "$$"]],
        "processEscapes": True,
        "processEnvironments": True,
    },
    "options": {
        "processHtmlClass": "tex2jax_process|mathjax_process|math|output_area",
    },
}

# Thème HTML Furo (moderne, mode sombre/clair, mise en page épurée)
html_theme = "furo"
html_title = "Cox & Kaplan-Meier : Guide Didactique"

html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary": "#2b5c8f",
        "color-brand-content": "#2b5c8f",
    },
    "dark_css_variables": {
        "color-brand-primary": "#5c92cc",
        "color-brand-content": "#5c92cc",
    },
}

# Configuration Napoleon pour docstrings Google/NumPy
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True

# Templates et exclusions
templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    ".jupyter_cache",
    "downloads",
]


# Hook Sphinx : Génération automatique des scripts et notebooks lors du build
def generate_downloadable_artifacts(app):
    """Génère automatiquement les notebooks .ipynb et scripts .py à partir des fichiers .md."""
    from pathlib import Path

    import jupytext

    doc_dir = Path(app.confdir)
    downloads_dir = doc_dir / "downloads"
    nb_dir = downloads_dir / "notebooks"
    py_dir = downloads_dir / "scripts"

    nb_dir.mkdir(parents=True, exist_ok=True)
    py_dir.mkdir(parents=True, exist_ok=True)

    chapters = [
        "01_concepts_survie.md",
        "02_simulation_donnees.md",
        "03_kaplan_meier.md",
        "04_cox_hazard_ratio.md",
        "05_validation_croisee.md",
    ]

    for filename in chapters:
        md_path = doc_dir / filename
        if not md_path.exists():
            continue

        stem = md_path.stem
        nb = jupytext.read(md_path)

        # 1. Génération du Jupyter Notebook (.ipynb)
        ipynb_target = nb_dir / f"{stem}.ipynb"
        jupytext.write(nb, ipynb_target, fmt="notebook")

        # 2. Génération du Script Python exécutable (.py)
        py_target = py_dir / f"{stem}.py"
        jupytext.write(nb, py_target, fmt="py:percent")


def setup(app):
    """Enregistre les hooks d'événements Sphinx."""
    app.connect("builder-inited", generate_downloadable_artifacts)
