from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "HARTMAX"
author = "HARTMAX contributors"
copyright = f"{datetime.now(timezone.utc).year}, HARTMAX contributors"
release = "2.0.1"

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx_design",
]

source_suffix = {
    ".md": "markdown",
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Publisher sites return 403 to automated clients for valid articles. Sphinx applies
# linkcheck_ignore to redirect targets too, so a DOI link to these hosts is checked
# at doi.org (an unknown DOI still fails with 404) and the publisher page is skipped.
linkcheck_ignore = [
    r"(?i)https?://([a-z0-9-]+\.)*"
    r"(aip\.org|aps\.org|asme\.org|acm\.org|iop\.org|mdpi\.com|pnas\.org"
    r"|siam\.org|tandfonline\.com|wiley\.com|worldscientific\.com)/.*",
]

# GitHub renders a Markdown heading's anchor as "user-content-<slug>", so the checker cannot find the anchor
# of a link into a file at a fixed commit. It still checks that the file exists at that commit.
linkcheck_anchors_ignore_for_url = [r"https://github\.com/uwplasma/(LMhdX|HARTMAX)/blob/.*"]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
]

html_theme = "furo"
html_title = "HARTMAX"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/uwplasma/HARTMAX/",
    "source_branch": "main",
    "source_directory": "docs/",
    "navigation_with_keys": True,
}
