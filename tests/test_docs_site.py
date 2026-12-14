"""The docs site's sources (docs/conf.py; D92-D96): every tutorial and algorithm page is a
jupytext percent script listed on its section's index, their scripts make one flat notebooks/
folder, and every guide in docs/ is on the site. The site itself is built, its runnable pages
run and its links checked by sphinx-build (docs/conf.py's docstring)."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
STEM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")
"""A stem Code Studio accepts in /cosmiq/notebooks/<stem>.py (the website's studioSource.ts)."""


def runnable(section: str) -> list[Path]:
    return sorted((DOCS / section).glob("*.py"))


def test_every_tutorial_is_a_percent_script_on_the_tutorials_page() -> None:
    index = (DOCS / "tutorials" / "index.md").read_text(encoding="utf-8")
    scripts = runnable("tutorials")
    assert scripts
    for path in scripts:
        assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
        assert f"\n{path.stem}\n" in index, path.name


def test_every_algorithm_page_is_a_percent_script_on_the_algorithms_page() -> None:
    index = (DOCS / "algorithms" / "index.md").read_text(encoding="utf-8")
    scripts = runnable("algorithms")
    assert scripts
    for path in scripts:
        assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
        assert f"\n{path.stem}\n" in index, path.name
        assert f"]({path.name})" in index, path.name
    listed = re.findall(r"\]\(([^)/]+)\.py\)", index)
    assert sorted(listed) == sorted(path.stem for path in scripts), "a row without its page"


def test_the_notebooks_are_one_flat_folder_code_studio_accepts() -> None:
    """The build writes every runnable page's script and notebook to notebooks/<stem>.*, with no
    subfolder (docs/_ext/cosmiq_docs.py): two pages can't share a stem, and Code Studio accepts
    each stem."""
    stems = [path.stem for section in ("tutorials", "algorithms") for path in runnable(section)]
    assert len(stems) == len(set(stems)), "two runnable pages would share notebooks/<stem>"
    for stem in stems:
        assert STEM.fullmatch(stem), f"Code Studio refuses notebooks/{stem}.py"


def test_the_algorithms_section_is_on_the_site() -> None:
    home = (DOCS / "index.md").read_text(encoding="utf-8")
    assert "\ntutorials/index\nalgorithms/index\n" in home
    tutorials = (DOCS / "tutorials" / "index.md").read_text(encoding="utf-8")
    assert "(../algorithms/index.md)" in tutorials


def test_every_guide_is_on_the_site() -> None:
    using = (DOCS / "using.md").read_text(encoding="utf-8")
    for path in sorted(DOCS.glob("*.md")):
        if path.stem not in ("index", "using"):
            assert f"\n{path.stem}\n" in using, path.name
