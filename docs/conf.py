"""Sphinx configuration for cosmiq's docs site, docs.identityoperator.com/cosmiq.

Build it (the docs group, every extra, warnings as errors; the tutorials run at each build):

    uv sync --extra pennylane --extra qiskit --extra qec --group docs
    uv run sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html
    uv run python docs/_ext/check_links.py docs/_build/html

The site's sources are docs/*.md (used as they are), the pages written for the site, and the
tutorial scripts in docs/tutorials/.

The site is one version, the current release's, at docs.identityoperator.com/cosmiq/: no version
menu and no older copies.

Environment: COSMIQ_DOCS_BASEURL is the site's address, and COSMIQ_DOCS_EXECUTE myst-nb's
execution mode ("force", the default, runs every tutorial).
"""

import os
import sys
from pathlib import Path

import cosmiq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "_ext"), str(HERE.parent)]  # cosmiq_docs, and tools/ for its tables

project = "cosmiq"
author = "Identity Quantum Computing"
copyright = "2026 Identity Quantum Computing"
release = cosmiq.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",  # MyST Markdown (myst-parser, which it loads) and the executed tutorials
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "cosmiq_docs",
]

exclude_patterns = [
    "_build",
    "_ext",
    "*.py",  # conf.py (the tutorials, tutorials/*.py, are sources)
    "jupyter_execute",
    "**.ipynb_checkpoints",
]
suppress_warnings = [
    # docs/emulator.md goes from ## to #### in three places; the docs are used as they are.
    "myst.header",
]

# -- MyST and the tutorials -------------------------------------------------------------------

myst_enable_extensions = ["dollarmath", "amsmath"]  # $...$, $$...$$ and amsmath environments
myst_heading_anchors = 4  # "remote.md#the-virtual-qpu", as GitHub makes them
myst_disable_syntax = ["html_inline"]  # "<target>" in prose is a placeholder, not a tag

nb_custom_formats = {".py": ["cosmiq_docs.read_tutorial", {}, False]}
nb_execution_mode = os.environ.get("COSMIQ_DOCS_EXECUTE", "force")
nb_execution_timeout = 1800
nb_execution_raise_on_error = True  # a tutorial that fails fails the build
nb_execution_show_tb = True
nb_execution_in_temp = True
nb_output_stderr = "warn"  # a warning printed by a tutorial is a build warning

# The algorithm pages' figure cells (tagged "docs-only") run `import cosmiq_figures`, the docs'
# own helper in _ext/. The kernel runs in a temporary folder, so it finds _ext/ through
# PYTHONPATH, which it inherits from this process. Nothing else in _ext/ is imported by a page.
_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
if str(HERE / "_ext") not in _paths:
    os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE / "_ext"), *_paths])

# -- The API reference ------------------------------------------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_inherit_docstrings = False  # torch's and pydantic's docstrings aren't ours
autodoc_preserve_defaults = True
autosummary_generate = False  # the pages come from api/public_api.txt (cosmiq_docs)
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pennylane": ("https://docs.pennylane.ai/en/stable", None),
    # IBM's site refuses scripts the inventory; Qiskit's documentation repo holds the same file.
    "qiskit": (
        "https://quantum.cloud.ibm.com/docs/api/qiskit",
        "https://raw.githubusercontent.com/Qiskit/documentation/main/public/docs/api/qiskit/objects.inv",
    ),
}
intersphinx_timeout = 30

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- The run buttons (D94) --------------------------------------------------------------------

html_baseurl = os.environ.get("COSMIQ_DOCS_BASEURL", "https://docs.identityoperator.com/cosmiq/")
html_baseurl = html_baseurl.rstrip("/") + "/"  # the notebooks' URLs below are relative to it
cosmiq_notebooks_url = html_baseurl + "notebooks/"
"""Where each tutorial's script and Colab copy are served: <build>/notebooks/ (cosmiq_docs)."""

# Code Studio's link-in route, /<locale>/studio/new: `source` is the tutorial's script on this
# site (<build>/notebooks/<stem>.py, so /cosmiq/notebooks/),
# which Code Studio fetches into a new project holding that one file, named after it; `title`
# names the project. Code Studio accepts only https://docs.identityoperator.com/cosmiq/[<version>/]
# notebooks/<stem>.py, exactly so: no query, no port, a numeric version, a stem of letters,
# digits, "_" and "-". Any other `source` is refused with a message, and a blank project is
# offered instead. Fields: {stem}, {title}, {source_url}, each URL-quoted.
code_studio_url_template = (
    "https://identityoperator.com/en/studio/new?template=blank&title={title}&source={source_url}"
)
# Colab opens notebooks from GitHub only. The build writes each tutorial's Colab copy to
# <build>/notebooks/<stem>.ipynb; each release copies those files to the repository's
# `notebooks` branch (CONTRIBUTING.md, "Releasing"), which this URL reads.
colab_url_template = (
    "https://colab.research.google.com/github/Identity-Operator/cosmiq/blob/notebooks/{stem}.ipynb"
)

# -- HTML: the PyData theme (BSD-3-Clause), in identityoperator.com's design ------------------
# The site copies identityoperator.com's look: _static/cosmiq.css restyles the theme with the
# website's tokens, Inter and its code blocks, and the templates in _templates/ give the header
# the website's theme toggle and red call to action (cosmiq-theme-toggle.html, cosmiq-cta.html)
# and the website's dark footer (cosmiq-footer.html).

html_theme = "pydata_sphinx_theme"
html_title = "cosmiq"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = [
    # Inter, the website's font (next/font/google in its src/app/layout.tsx), from Google Fonts.
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
    "cosmiq.css",
    # The algorithm pages' figures: the website's io-figures bundle (its build, without its data,
    # which is in _figures/data/), copied to _static/io-figures/ before the build. It draws
    # each <div class="io-fig"> that docs/_ext/cosmiq_figures.py writes; no CDN.
    "io-figures/io-figures.css",
    "io-figures/katex.min.css",
]
html_js_files = [
    ("io-figures/io-figures.js", {"type": "module"}),  # an ES module, which loads its chunks
]
# The logo and the icon are Identity Quantum Computing's, copied from the website repo (read-only):
# public/logo.png and public/logo-dark.png (the header's light and dark wordmarks),
# public/logo-footer.png (the always-dark footer's wordmark), and src/app/icon.png as the
# favicon. The colours in _static/cosmiq.css are its src/app/globals.css tokens.
html_favicon = "_static/favicon.png"
html_copy_source = False
html_show_sourcelink = False
# No Sphinx-generated index pages (genindex.html, py-modindex.html): they are Sphinx's own
# design, nothing links to them, and search and the API reference cover what they list.
html_use_index = False
html_domain_indices = False

html_theme_options = {
    "logo": {
        "image_light": "_static/logo.png",
        "image_dark": "_static/logo-dark.png",
        "alt_text": "Identity Quantum Computing: cosmiq",
        "text": "cosmiq",
    },
    # The website's header: the wordmark; the links; then the website's own sun/moon toggle and
    # the red "Open Studio". No version menu: the site is one version. No GitHub icon: the
    # website's header has none ("Edit on GitHub" stays on each page).
    "navbar_start": ["navbar-logo"],
    "navbar_end": ["cosmiq-theme-toggle", "cosmiq-cta"],
    "footer_start": ["cosmiq-footer"],
    "footer_center": [],
    "footer_end": [],
    "header_links_before_dropdown": 5,  # the rest under "More", as the website's Resources menu
    "use_edit_page_button": True,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/Identity-Operator/cosmiq",
            "icon": "fa-brands fa-github",
        },
    ],
    "show_toc_level": 2,
}
html_context = {
    "github_user": "Identity-Operator",
    "github_repo": "cosmiq",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "light",  # the website's default (ThemeProvider defaultTheme="light")
}
