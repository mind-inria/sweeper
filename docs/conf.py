"""Configuration file for the Sphinx documentation builder.

See https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

import os
import sys

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("../src"))

from sweeper import __version__  # noqa: E402

# -- Project information -----------------------------------------------------

project = "sweeper"
copyright = "2026, sweeper contributors"
author = "sweeper contributors"
release = __version__
version = __version__

GITHUB_REPO = "https://github.com/mind-inria/sweeper"
GITHUB_VERSION = "main"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx.ext.duration",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    # `.. cyclopts::` renders the command-line reference from the app itself.
    "cyclopts.ext.sphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Bare `name` references resolve to Python objects, as in the docstrings.
default_role = "py:obj"

autosummary_generate = True
autosummary_imported_members = True
autosummary_ignore_module_all = False
autodoc_inherit_docstrings = True
autodoc_member_order = "bysource"
autodoc_typehints = "both"
autodoc_typehints_description_target = "documented_params"
autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    "show-inheritance": True,
    "undoc-members": False,
}

napoleon_include_private_with_doc = False
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_use_admonition_for_references = True

pygments_style = "sphinx"
highlight_language = "python"

# Unresolved references to third party types in signatures are not errors.
nitpicky = False
suppress_warnings = ["config.cache"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "use_edit_page_button": True,
    "secondary_sidebar_items": {
        "*": ["page-toc", "edit-this-page"],
        "explanations/**": ["page-toc"],
    },
    "header_links_before_dropdown": 5,
    "icon_links": [
        {
            "name": "GitHub",
            "url": GITHUB_REPO,
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
    ],
}

html_title = "sweeper documentation"
html_copy_source = False
html_show_sourcelink = False
html_context = {
    "github_user": "mind-inria",
    "github_repo": "sweeper",
    "github_version": GITHUB_VERSION,
    "doc_path": "docs/",
}
