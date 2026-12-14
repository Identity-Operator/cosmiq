"""The docs site's sources (docs/conf.py; D92-D96): every tutorial (the getting-started
tutorials and the algorithm pages, all in docs/tutorials/) is a jupytext percent script listed
on the tutorials page, their scripts make one flat notebooks/ folder, and every guide in docs/
is on the site. The site itself is built, its tutorials run and its links checked by
sphinx-build (docs/conf.py's docstring)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
STEM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")
"""A stem Code Studio accepts in /cosmiq/notebooks/<stem>.py (the website's studioSource.ts)."""


def scripts() -> list[Path]:
    return sorted((DOCS / "tutorials").glob("*.py"))


def test_every_tutorial_is_a_percent_script_on_the_tutorials_page() -> None:
    """All 32 pages, each with a row and a toctree entry; every row has its page."""
    index = (DOCS / "tutorials" / "index.md").read_text(encoding="utf-8")
    pages = scripts()
    assert len(pages) == 32
    for path in pages:
        assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
        assert f"\n{path.stem}\n" in index, path.name
        assert f"]({path.name})" in index, path.name
    listed = re.findall(r"\]\(([^)/]+)\.py\)", index)
    assert sorted(listed) == sorted(path.stem for path in pages), "a row without its page"
    toctree = index.split("```{toctree}", 1)[1].split("```", 1)[0]
    entries = [line for line in toctree.splitlines()[1:] if line and not line.startswith(":")]
    assert entries == listed, "the toctree lists the pages in the tables' order"


def test_the_notebooks_are_one_flat_folder_code_studio_accepts() -> None:
    """The build writes every tutorial's script and notebook to notebooks/<stem>.*, with no
    subfolder (docs/_ext/cosmiq_docs.py): two pages can't share a stem, and Code Studio accepts
    each stem."""
    stems = [path.stem for path in scripts()]
    assert len(stems) == len(set(stems)), "two tutorials would share notebooks/<stem>"
    for stem in stems:
        assert STEM.fullmatch(stem), f"Code Studio refuses notebooks/{stem}.py"


def test_claims_and_limits_is_off_the_header_but_on_the_site() -> None:
    """The header's tabs are the home page's toctree, without Claims and limits: its pages stay,
    reached from the footer and the guides, and the claims index is an orphan (no -W warning)."""
    home = (DOCS / "index.md").read_text(encoding="utf-8")
    toctree = home.split("```{toctree}", 1)[1].split("```", 1)[0]  # the header's tabs
    assert "\ntutorials/index\napi/index\n" in toctree
    assert "claims/index" not in toctree  # the text may still link to it
    assert "algorithms/index" not in home
    claims = (DOCS / "claims" / "index.md").read_text(encoding="utf-8")
    assert claims.startswith("---\norphan: true\n---\n")
    footer = (DOCS / "_templates" / "cosmiq-footer.html").read_text(encoding="utf-8")
    assert "pathto('claims/index')" in footer


def test_every_guide_is_on_the_site() -> None:
    using = (DOCS / "using.md").read_text(encoding="utf-8")
    for path in sorted(DOCS.glob("*.md")):
        if path.stem not in ("index", "using"):
            assert f"\n{path.stem}\n" in using, path.name
