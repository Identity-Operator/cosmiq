"""The docs site's sources (docs/conf.py; D92-D96): docs/dev/ stays out of the site, every
tutorial is a jupytext percent script listed on the tutorials page, and every guide in docs/ is
on the site. The site itself is built, its tutorials run and its links checked on the build box
(docs/conf.py's docstring)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"


def test_docs_dev_is_excluded_from_the_site() -> None:
    conf = (DOCS / "conf.py").read_text(encoding="utf-8")
    assert re.search(r'^\s*"dev",', conf, re.M)


def test_every_tutorial_is_a_percent_script_on_the_tutorials_page() -> None:
    index = (DOCS / "tutorials" / "index.md").read_text(encoding="utf-8")
    scripts = sorted((DOCS / "tutorials").glob("*.py"))
    assert scripts
    for path in scripts:
        assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
        assert f"\n{path.stem}\n" in index, path.name


def test_every_guide_is_on_the_site() -> None:
    using = (DOCS / "using.md").read_text(encoding="utf-8")
    for path in sorted(DOCS.glob("*.md")):
        if path.stem not in ("index", "using"):
            assert f"\n{path.stem}\n" in using, path.name
