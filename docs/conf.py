"""Sphinx configuration for DynaST Read the Docs documentation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

project = "DynaST"
author = "Yu & Chen Lab"
copyright = "2026, Yu & Chen Lab"
release = "0.1.0"
version = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "source_material/**"]
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# Pre-executed notebooks render directly on Read the Docs without needing GPUs
nb_execution_mode = "off"
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
]

autodoc_mock_imports = [
    "torch",
    "torchdiffeq",
    "ot",
    "POT",
    "scanpy",
    "skimage",
    "sklearn",
    "anndata",
    "h5py",
    "open3d",
    "plotly",
    "dash",
    "imageio",
    "zarr",
    "gseapy",
    "umap",
]
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
maximum_signature_line_length = 88
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {}

html_theme = "pydata_sphinx_theme"
html_title = "DynaST"
html_logo = "_static/logo/dynast_logo_horizontal.svg"
html_favicon = "_static/logo/favicon.png"
html_static_path = ["_static"]

html_theme_options = {
    "logo": {
        "image_light": "_static/logo/dynast_logo_horizontal.svg",
        "image_dark": "_static/logo/dynast_logo_dark.svg",
    },
    "github_url": "https://github.com/GYQ-form/DynaST",
    "show_nav_level": 2,
    "navigation_with_keys": False,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": False,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}

html_context = {
    "default_mode": "auto",
}
