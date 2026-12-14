"""The docs' algorithm pages, docs/tutorials/<slug>.py: one jupytext percent script for each
cosmiq example on identityoperator.com/en/quantum-algorithms, named by the website's slug. They
share the Tutorials section with the getting-started tutorials (docs/tutorials/0N_*.py, which
tests/test_tutorials.py runs in their quick mode).

- Each page runs in full as a script, one case per page, in a fresh interpreter, warnings as
  errors, as test_tutorials.py runs the tutorials (the docs build runs them again). It runs
  without its docs-only cells (`code_of`), as users get it, so this needs neither the figures'
  helper (docs/_ext/cosmiq_figures.py) nor the website's bundle. A page whose requirement (an
  extra, or scikit-learn from the examples group) isn't installed is skipped.
- Each figure cell (tagged "docs-only") ends with one call of the figures' helper,
  `fig.<kind>(...)`, read from its text, not run; the website's circuits, counts and charts in
  docs/_figures/data/<slug>.json are each on their page exactly once. The downloads drop the
  docs-only cells with the helper's `strip_docs_only`.
- Each page starts with its title, is listed on docs/tutorials/index.md, and its code is the
  website's: the page's code (`code_of`) equals tests/data/algorithms/<slug>.py, a copy of the
  website's script, byte for byte. A cell tagged "docs-only" (a docs figure) isn't the
  website's code, so `code_of` drops it.
- The pages are exactly the website's slugs below, refreshed when the website adds one: every
  script in docs/tutorials/ is a getting-started tutorial or one of them.
"""

import ast
import importlib.util
import json
import re
import types
from collections import Counter
from pathlib import Path

import pytest

from test_tutorials import marks, run, skip_if_missing

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "docs" / "tutorials"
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
TUTORIAL = re.compile(r"\d\d_\w+")
"""A getting-started tutorial's stem (01_detuning_sweep): docs/tutorials/'s other scripts are the
algorithm pages."""
SCRIPTS = [PAGES / f"{slug}.py" for slug in sorted(SLUGS)]
DOCS_ONLY = re.compile(r'\btags=\[[^\]]*"docs-only"')
"""A cell marker's tags that include "docs-only": the cell is the docs' own (a figure), not the
website's code."""
FIGURE_DATA = ROOT / "docs" / "_figures" / "data"
"""The website's circuits, counts and charts for each page: docs/_figures/data/<slug>.json."""
HELPER = ROOT / "docs" / "_ext" / "cosmiq_figures.py"
"""The figures' helper (docs-only): imported here by its path, for its pure parts."""
KINDS = ("circuit", "counts", "chart", "register", "schedule")
"""The helper's figure functions, `fig.<kind>(...)` in a figure cell."""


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
        pytest.param(
            path, id=path.stem, marks=marks(path.read_text("utf-8")) if path.is_file() else []
        )
        for path in SCRIPTS
    ]


@pytest.mark.parametrize("path", cases())
def test_the_page_runs_in_full(path: Path, tmp_path: Path) -> None:
    code = code_of(path.read_text(encoding="utf-8"))  # without its docs-only cells
    skip_if_missing(path, code)
    result = run(code, tmp_path, quick=False)
    assert result.returncode == 0, result.stderr


def test_the_pages_are_the_websites_slugs() -> None:
    for path in SCRIPTS:
        assert path.is_file(), f"no page for {path.stem}: docs/tutorials/{path.name}"
    others = [p.stem for p in PAGES.glob("*.py") if p.stem not in SLUGS]
    strays = [stem for stem in others if not TUTORIAL.fullmatch(stem)]
    assert not strays, f"docs/tutorials/ scripts neither a tutorial nor a slug: {strays}"
    assert len(SLUGS) == len(set(SLUGS)) == 25
    assert sorted(path.stem for path in COPIES.glob("*.py")) == sorted(SLUGS)


@pytest.mark.parametrize("path", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_page_starts_with_its_title_and_is_listed(path: Path) -> None:
    index = (PAGES / "index.md").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8").startswith("# %% [markdown]\n# # "), path.name
    assert f"\n{path.stem}\n" in index, f"{path.stem} isn't in tutorials/index.md's toctree"
    assert f"]({path.name})" in index, f"{path.stem} has no row on tutorials/index.md"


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


# -- The figures --------------------------------------------------------------------------------


def helper() -> types.ModuleType:
    """docs/_ext/cosmiq_figures.py, by its path (docs/_ext isn't a package). Importing it needs
    neither cosmiq's heavy parts nor the website's bundle: register and schedule import cosmiq
    when called."""
    spec = importlib.util.spec_from_file_location("cosmiq_figures", HELPER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def figure_cells(page: str) -> list[tuple[str, str]]:
    """Each docs-only cell of a page: its marker line and its code."""
    cells: list[tuple[str, str]] = []
    marker: str | None = None
    lines: list[str] = []
    for line in [*page.splitlines(), "# %% end"]:
        if line.startswith("# %%"):
            if marker is not None and DOCS_ONLY.search(marker[4:]):
                cells.append((marker, "\n".join(lines) + "\n"))
            marker, lines = line, []
        else:
            lines.append(line)
    return cells


def figure_call(code: str) -> tuple[str, list[object]]:
    """A figure cell's figure: its last statement, `fig.<kind>(...)`, as the kind and its
    arguments (each literal's value, None for any other expression)."""
    body = ast.parse(code).body
    assert body, "an empty figure cell"
    last = body[-1]
    ends = "a figure cell ends with its fig.<kind>(...) call, so the cell shows it"
    assert isinstance(last, ast.Expr), ends
    assert isinstance(last.value, ast.Call), ends
    func = last.value.func
    assert isinstance(func, ast.Attribute), ast.unparse(last)
    assert isinstance(func.value, ast.Name), ast.unparse(last)
    assert func.value.id == "fig", ast.unparse(last)
    assert func.attr in KINDS, ast.unparse(last)
    args: list[object] = [
        arg.value if isinstance(arg, ast.Constant) else None for arg in last.value.args
    ]
    return func.attr, args


@pytest.mark.parametrize("path", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_figures_name_the_websites_data(path: Path) -> None:
    """Every figure cell imports the helper as `fig` and ends with one `fig.<kind>(...)` call;
    circuit, counts and chart name this page's slug and a chart id its data has. Each circuit,
    counts and chart in the page's data is on the page exactly once (registers and schedules
    are the page's own objects)."""
    data = json.loads((FIGURE_DATA / f"{path.stem}.json").read_text(encoding="utf-8"))
    offered = Counter({("chart", item["id"]): 1 for item in data["charts"]})
    if data["circuit"] is not None:
        offered["circuit", None] = 1
    if data["counts"] is not None:
        offered["counts", None] = 1
    placed: Counter[tuple[str, object]] = Counter()
    for marker, code in figure_cells(path.read_text(encoding="utf-8")):
        assert '"remove-input"' in marker, f"{marker!r}: a figure shows no code"
        assert "import cosmiq_figures as fig" in code.splitlines(), code
        kind, args = figure_call(code)
        if kind in ("circuit", "counts", "chart"):
            assert args[:1] == [path.stem], f"fig.{kind}{tuple(args)} on {path.name}"
        if kind == "chart":
            assert len(args) == 2, f"fig.chart{tuple(args)}: a slug and a chart id"
            placed["chart", args[1]] += 1
        elif kind in ("circuit", "counts"):
            assert len(args) == 1, f"fig.{kind}{tuple(args)}: the slug only"
            placed[kind, None] += 1
    assert placed == offered, f"{path.name}: placed {dict(placed)}, the data has {dict(offered)}"


def test_every_figure_data_file_is_a_page() -> None:
    assert sorted(path.stem for path in FIGURE_DATA.glob("*.json")) == sorted(SLUGS)
    for slug in SLUGS:
        data = json.loads((FIGURE_DATA / f"{slug}.json").read_text(encoding="utf-8"))
        assert data["slug"] == slug
        assert {"circuit", "counts", "shots", "charts"} <= set(data), slug


def test_figure_cells_are_read_from_the_text() -> None:
    page = (
        "# %% [markdown]\n# # Title\n\n# %%\nx = 1\n\n"
        '# %% tags=["docs-only", "remove-input"]\nimport cosmiq_figures as fig\n\n'
        'fig.chart("grover", "grover-cosmiq-noise")\n\n'
        '# %% tags=["remove-input"]\ny = 2\n\n'
        '# %% tags=["docs-only", "remove-input"]\nimport cosmiq_figures as fig\n\n'
        "fig.register(register)\n"
    )
    cells = figure_cells(page)
    assert [figure_call(code) for _, code in cells] == [
        ("chart", ["grover", "grover-cosmiq-noise"]),
        ("register", [None]),
    ]
    with pytest.raises(AssertionError):
        figure_call("import cosmiq_figures as fig\n\nshown = fig.circuit('grover')\n")
    with pytest.raises(AssertionError):
        figure_call("print('not a figure')\n")


def test_the_downloads_drop_the_docs_only_cells_and_keep_the_rest() -> None:
    strip = helper().strip_docs_only
    page = (
        "# %% [markdown]\n# # Title\n\n"
        "# %%\nx = 1\n\n"
        '# %% tags=["docs-only", "remove-input"]\nimport cosmiq_figures as fig\n\n'
        'fig.circuit("grover")\n\n\n'
        "# %%\ndef f() -> int:\n    return 2\n\n\n"
        '# %% tags=["remove-input"]\ny = f()\n\n'
        "# %% [markdown]\n# The full explanation.\n\n"
        '# %% tags=["docs-only"]\nimport cosmiq_figures as fig\n\nfig.counts("shor")\n'
    )
    assert strip(page) == (
        "# %% [markdown]\n# # Title\n\n"
        "# %%\nx = 1\n\n\n"  # the dropped cell's two blank lines, which ruff gives a def
        "# %%\ndef f() -> int:\n    return 2\n\n\n"
        '# %% tags=["remove-input"]\ny = f()\n\n'
        "# %% [markdown]\n# The full explanation.\n"
    )
    assert strip(strip(page)) == strip(page)
    plain = "# %% [markdown]\n# # Title\n\n# %%\nx = 1\n"
    assert strip(plain) == plain
    for path in sorted(PAGES.glob("*.py")):  # every page, the tutorials unchanged
        text = path.read_text(encoding="utf-8")
        stripped = strip(text)
        assert not any(DOCS_ONLY.search(line) for line in stripped.splitlines()), path.name
        if not figure_cells(text):
            assert stripped == text, path.name
        if path.stem in SLUGS:
            assert code_of(stripped) == code_of(text), path.name


def test_a_figure_is_the_contract_div_with_escaped_json() -> None:
    fig = helper()
    payload = {"title": "a </script> in text", "values": [1, 2.5], "unit": "µs"}
    shown = fig.Figure("chart", fig.compact(payload))._repr_html_()
    head = '<div class="io-fig" data-kind="chart"><script type="application/json">'
    assert shown.startswith(head)
    assert shown.endswith("</script></div>")
    text = shown[len(head) : -len("</script></div>")]
    assert "</" not in text
    assert "<\\/script>" in text
    assert " " not in text.replace("a <\\/script> in text", "")  # compact separators
    assert json.loads(text) == payload  # "<\/" is JSON's own escape for "/"
    qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
    assert fig.html("circuit", qasm).count(qasm) == 1  # a circuit is its QASM, as text
    with pytest.raises(ValueError, match="no figure kind"):
        fig.Figure("image", "{}")
    with pytest.raises(ValueError, match="no circuit"):
        fig.circuit("deutsch-jozsa")
    with pytest.raises(ValueError, match="no counts"):
        fig.counts("grover")
    with pytest.raises(KeyError, match="no chart"):
        fig.chart("grover", "not-a-chart")
    assert fig.chart("grover", "grover-cosmiq-noise").kind == "chart"
    assert json.loads(fig.counts("shor").text)["shots"] == 1024
