"""The docs' "Algorithms with cosmiq" pages, docs/algorithms/<slug>.py: one jupytext percent
script for each cosmiq example on identityoperator.com/en/quantum-algorithms, named by the
website's slug.

- Each page runs in full as a script, one case per page, in a fresh interpreter, warnings as
  errors, as test_tutorials.py runs the tutorials (the docs build runs them again). A page whose
  requirement (an extra, or scikit-learn from the examples group) isn't installed is skipped.
- Each page starts with its title, is listed on docs/algorithms/index.md, and its code is the
  website's: the page's code (`code_of`) equals tests/data/algorithms/<slug>.py, a copy of the
  website's script, byte for byte. A cell tagged "docs-only" (a docs figure) isn't the
  website's code, so `code_of` drops it.
- The pages are exactly the website's slugs below, refreshed when the website adds one.
"""

import re
from pathlib import Path

import pytest

from test_tutorials import marks, run, skip_if_missing

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "docs" / "algorithms"
COPIES = ROOT / "tests" / "data" / "algorithms"
SLUGS = [
    "bernstein-vazirani",
    "deutsch-jozsa",
    "grover",
    "hadamard-test",
    "hhl",
    "qec",
    "qml",
    "quantum-adiabatic",
    "quantum-approximate-optimization",
    "quantum-counting",
    "quantum-fourier-transform",
    "quantum-gan",
    "quantum-kernel",
    "quantum-natural-gradient",
    "quantum-pca",
    "quantum-phase-estimation",
    "quantum-svm",
    "quantum-teleportation",
    "quantum-walk",
    "shor",
    "simons",
    "simulation",
    "superdense-coding",
    "swap-test",
    "variational",
]
"""The website's algorithm pages that have a cosmiq example (bb84 has none)."""
SCRIPTS = sorted(PAGES.glob("*.py"))
DOCS_ONLY = re.compile(r'\btags=\[[^\]]*"docs-only"')
"""A cell marker's tags that include "docs-only": the cell is the docs' own (a figure), not the
website's code."""


def code_of(page: str) -> str:
    """A page's code as the website shows it: the page without its jupytext cell markers (each
    line that starts with `# %%`), its markdown cells (a `# %% [markdown]` line and every line up
    to the next marker) and its docs-only cells (a marker whose `tags=[...]` include
    "docs-only", such as the docs' figures, and every line up to the next marker), which are
    dropped like markdown cells.

    Blank lines (whitespace only) are counted, not copied: wherever code resumes, it gets the
    longest run of blank lines seen since the code line before it, markers, markdown cells and
    docs-only cells in between included. ruff puts two blank lines before a marker that leads a
    `def` even when a markdown cell ends one blank line after the code above it; those two are
    the two the website's code has there. No blank line comes before the first code line or after
    the last, and the code ends with one newline. Every other line is kept byte for byte."""
    out: list[str] = []
    gap = streak = 0  # the longest run of blank lines since the last code line, and the current
    dropped = False  # in a markdown or docs-only cell
    for line in page.splitlines():
        if line.startswith("# %%"):
            header = line[4:].strip()
            dropped = (
                header.startswith(("[markdown]", "[md]")) or DOCS_ONLY.search(header) is not None
            )
            streak = 0
        elif not line.strip():
            streak += 1
            gap = max(gap, streak)
        elif dropped:
            streak = 0
        else:
            if out:
                out += [""] * gap
            out.append(line)
            gap = streak = 0
    return "\n".join(out) + "\n"


def cases() -> list[object]:
    return [
        pytest.param(path, id=path.stem, marks=marks(path.read_text("utf-8"))) for path in SCRIPTS
    ]


@pytest.mark.parametrize("path", cases())
def test_the_page_runs_in_full(path: Path, tmp_path: Path) -> None:
    code = path.read_text(encoding="utf-8")
    skip_if_missing(path, code)
    result = run(code, tmp_path, quick=False)
    assert result.returncode == 0, result.stderr


def test_the_pages_are_the_websites_slugs() -> None:
    assert sorted(path.stem for path in SCRIPTS) == sorted(SLUGS)
    assert sorted(path.stem for path in COPIES.glob("*.py")) == sorted(SLUGS)


@pytest.mark.parametrize("path", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_page_starts_with_its_title_and_is_listed(path: Path) -> None:
    index = (PAGES / "index.md").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
    assert f"\n{path.stem}\n" in index, f"{path.stem} isn't in algorithms/index.md's toctree"
    assert f"]({path.name})" in index, f"{path.stem} has no row on algorithms/index.md"


@pytest.mark.parametrize("path", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_pages_code_is_the_websites(path: Path) -> None:
    copy = COPIES / path.name
    assert copy.is_file(), f"no copy of the website's script: tests/data/algorithms/{path.name}"
    code = code_of(path.read_text(encoding="utf-8"))
    assert code == copy.read_text(encoding="utf-8")


def test_code_of_drops_the_markers_and_markdown_and_keeps_the_code() -> None:
    page = (
        "# %% [markdown]\n# # Title\n#\n# Some text.\n\n"
        "# %%\nimport math\n\n"
        '# %% tags=["docs-only", "remove-input"]\nimport os\n\nprint(os.sep)\n\n'
        "# %% [markdown]\n# ## A step\n\n"
        "# %%\nx = 1\n\n\n"
        "# %% [markdown]\n# ## Another\n\n\n"
        "# %%\ndef f() -> int:\n    # a comment stays\n\n    return 2\n\n\n"
        "# %% A titled code cell\nprint(f(), math.pi)\n\n"
        "# %% [markdown]\n# The full explanation: a link.\n"
    )
    assert code_of(page) == (
        "import math\n\nx = 1\n\n\ndef f() -> int:\n    # a comment stays\n\n    return 2\n\n\n"
        "print(f(), math.pi)\n"
    )
    assert code_of("# %%\nx = 1\n\n# %%\ny = 2\n") == "x = 1\n\ny = 2\n"
    # A docs-only cell's blank lines count as a markdown cell's do; other tags keep the code.
    docs_only = '# %%\nx = 1\n\n# %% tags=["docs-only"]\ny = 2\n\n\nz = 3\n\n# %%\nw = 4\n'
    assert code_of(docs_only) == "x = 1\n\n\nw = 4\n"
    assert code_of('# %%\nx = 1\n\n# %% tags=["remove-input"]\ny = 2\n') == "x = 1\n\ny = 2\n"
