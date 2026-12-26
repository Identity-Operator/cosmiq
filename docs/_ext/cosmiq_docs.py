"""The docs site's own Sphinx extension (docs/conf.py loads it).

- **Markdown docstrings.** cosmiq's docstrings are Markdown. Each one's first paragraph is
  turned into plain reStructuredText (so autosummary can take its first sentence), and the rest
  is rendered by MyST, through the `cosmiq-md` directive. Their math is reStructuredText's
  `:math:` role, in both parts. napoleon doesn't read an attribute's first line as a type.
- **The API pages,** one per public module, written from api/public_api.txt before Sphinx reads
  anything, so they can't drift from the snapshot (which tests/test_public_api.py checks).
- **Tutorials** (the getting-started tutorials and the algorithm pages, all in tutorials/),
  read from their jupytext percent scripts, with "Open in Code Studio" first and "Open in Colab"
  second; the Colab copy (an .ipynb) and the script are written to the build's one flat
  notebooks/ folder.
- **Generated tables:** the refusal codes (tools/refusal_table.py's rows, from the registry), the
  release notes and the deprecations (reno's notes), and api/deprecated.txt.
"""

import hashlib
import importlib
import inspect
import re
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import jupytext
import nbformat
from cosmiq_figures import strip_docs_only
from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from docutils.utils import new_document
from sphinx.application import Sphinx
from sphinx.errors import ExtensionError
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = "tutorials/"
FIRST_TUTORIAL = "tutorials/01_detuning_sweep"
"""The home page's "Open in Code Studio" opens this tutorial, named rather than found by sorting:
tutorials/ also holds the algorithm pages."""

# -- Tutorials --------------------------------------------------------------------------------


def read_tutorial(text: str, **_: Any) -> nbformat.NotebookNode:
    """A runnable page's script (jupytext percent cells) as a notebook, run by the python3
    kernel."""
    notebook = jupytext.reads(text, fmt="py:percent")
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    return notebook


REQUIREMENTS = {
    "pennylane": r"^\s*(import|from) pennylane\b",
    "qiskit": (
        r"^\s*((import|from) (qiskit|cosmiq\.qiskit|cosmiq\.library\.iqp)\b"
        r"|from cosmiq import [^\n]*\bqiskit\b|from cosmiq\.library import [^\n]*\biqp\b)"
    ),
    "qec": r"^\s*(from cosmiq import qec|(import|from) (stim|cosmiq\.qec))\b",
    "scikit-learn": r"^\s*(import|from) sklearn\b",
}
"""Each requirement a runnable page may have beyond cosmiq, and the imports that say so: one of
cosmiq's extras (`cosmiq.library.iqp` imports Qiskit), or scikit-learn (the examples group)."""
EXTRAS = ("pennylane", "qiskit", "qec")
"""The requirements that are cosmiq's extras; the others are packages of their own."""


def requirements(text: str) -> list[str]:
    """Every requirement a page's script has, in REQUIREMENTS' order: as tests/test_tutorials.py
    decides it."""
    return [name for name, pattern in REQUIREMENTS.items() if re.search(pattern, text, re.M)]


def install_command(names: list[str]) -> str:
    """The Colab copy's install cell: `%pip install --quiet "cosmiq[qiskit]" scikit-learn`."""
    extras = [name for name in names if name in EXTRAS]
    others = [name for name in names if name not in EXTRAS]
    package = f'"cosmiq[{",".join(extras)}]"' if extras else "cosmiq"
    return " ".join(["%pip install --quiet", package, *others])


def tutorial_links(config: Any, docname: str, title: str) -> dict[str, str]:
    """The run buttons' and downloads' targets for one runnable page (notebooks/ is flat)."""
    stem = docname.rsplit("/", 1)[-1]
    up = "../" * docname.count("/")
    source_url = config.cosmiq_notebooks_url + stem + ".py"
    fields = {"stem": stem, "title": title, "source_url": source_url}
    return {
        "studio": format_url(config.code_studio_url_template, fields),
        "colab": format_url(config.colab_url_template, fields),
        "py": f"{up}notebooks/{stem}.py",
        "ipynb": f"{up}notebooks/{stem}.ipynb",
    }


def format_url(template: str, fields: dict[str, str]) -> str:
    from urllib.parse import quote

    return template.format(**{key: quote(value, safe="") for key, value in fields.items()})


def run_buttons(config: Any, docname: str, title: str) -> nodes.raw:
    links = tutorial_links(config, docname, title)
    html = (
        '<div class="cosmiq-run">'
        f'<a class="cosmiq-run-studio" href="{links["studio"]}">Open in Code Studio</a>'
        f'<a class="cosmiq-run-colab" href="{links["colab"]}">Open in Colab</a>'
        f'<a class="cosmiq-run-file" href="{links["py"]}" download>Script (.py)</a>'
        f'<a class="cosmiq-run-file" href="{links["ipynb"]}" download>Notebook (.ipynb)</a>'
        "</div>"
    )
    return nodes.raw("", html, format="html")


def is_tutorial(env: Any, docname: str) -> bool:
    """Whether a page is a runnable script: a .py page under tutorials/ (a getting-started
    tutorial or an algorithm page). Each gets the run buttons, a notebook and the downloads."""
    return docname.startswith(TUTORIALS) and Path(env.doc2path(docname)).suffix == ".py"


def add_run_buttons(app: Sphinx, doctree: nodes.document) -> None:
    """Under each runnable page's title: Code Studio first, Colab second, then the downloads."""
    docname = app.env.docname
    if not is_tutorial(app.env, docname):
        return
    section = next(iter(doctree.findall(nodes.section)), None)
    if section is None or not isinstance(section[0], nodes.title):
        LOG.warning("runnable page %s has no title for its run buttons", docname)
        return
    section.insert(1, run_buttons(app.config, docname, section[0].astext()))


def write_notebooks(app: Sphinx, exception: Exception | None) -> None:
    """Each runnable page's script, and its Colab copy (an install cell first), in the build's
    notebooks/ folder. The folder is flat: Code Studio accepts only notebooks/<stem>.py, and
    Colab reads the `notebooks` branch's top level. The Colab note names the script's folder
    from its docname. Both are the page without its docs-only cells (`downloaded`)."""
    if exception is not None or app.builder.format != "html":
        return
    out = Path(app.outdir) / "notebooks"
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for docname in sorted(app.env.found_docs):
        if not is_tutorial(app.env, docname):
            continue
        source = Path(app.env.doc2path(docname))
        if source.stem in written:
            raise ExtensionError(
                f"cosmiq_docs: {docname} and {written[source.stem]} would both be "
                f"notebooks/{source.stem}: the notebooks folder is flat"
            )
        written[source.stem] = docname
        text = downloaded(source.read_text(encoding="utf-8"), docname)
        notebook = read_tutorial(text)
        folder = docname.rsplit("/", 1)[0]
        needs = requirements(text)
        others = [name for name in needs if name not in EXTRAS]
        installs = " and ".join(["cosmiq", *others])
        notebook.cells[:0] = [
            nbformat.v4.new_markdown_cell(
                f"Generated from cosmiq's `docs/{folder}/{source.name}` for Colab: the first "
                f"cell installs {installs}."
            ),
            nbformat.v4.new_code_cell(install_command(needs)),
        ]
        nbformat.write(notebook, str(out / f"{source.stem}.ipynb"))
        (out / source.name).write_text(text, encoding="utf-8")


def is_docs_only(cell: Any) -> bool:
    """A cell tagged "docs-only" (a figure): the docs' own, not part of the downloads."""
    return "docs-only" in cell.metadata.get("tags", [])


def downloaded(text: str, docname: str) -> str:
    """A page's script as users get it: without its docs-only cells (`strip_docs_only`, which
    reads the cell markers). Checked against jupytext's reading of the cells' tags: every
    docs-only cell is gone and every other cell is kept."""
    stripped = strip_docs_only(text)
    before = read_tutorial(text).cells
    after = read_tutorial(stripped).cells
    kept = [cell for cell in before if not is_docs_only(cell)]
    if any(is_docs_only(cell) for cell in after) or len(after) != len(kept):
        raise ExtensionError(
            f"cosmiq_docs: {docname}'s docs-only cells (tag \"docs-only\") aren't all on a cell "
            "marker of their own: the downloads would keep one or lose another cell"
        )
    return stripped


class Buttons(SphinxDirective):
    """The home page's buttons: Get started, Tutorials, and tutorial 1 (FIRST_TUTORIAL) in Code
    Studio. The build fails if that tutorial is gone, rather than link nowhere."""

    def run(self) -> list[nodes.Node]:
        up = "../" * self.env.docname.count("/")
        if FIRST_TUTORIAL not in self.env.found_docs or not is_tutorial(self.env, FIRST_TUTORIAL):
            raise ExtensionError(f"cosmiq_docs: the home page's buttons need {FIRST_TUTORIAL}.py")
        studio = tutorial_links(self.config, FIRST_TUTORIAL, FIRST_TUTORIAL)["studio"]
        html = (
            '<div class="cosmiq-home-buttons">'
            f'<a class="cosmiq-run-studio" href="{up}get-started/index.html">Get started</a>'
            f'<a class="cosmiq-run-colab" href="{up}tutorials/index.html">Tutorials</a>'
            f'<a class="cosmiq-run-colab" href="{studio}">Open in Code Studio</a>'
            "</div>"
        )
        return [nodes.raw("", html, format="html")]


# -- Markdown docstrings ----------------------------------------------------------------------

MARKDOWN: dict[str, str] = {}
"""Each docstring's Markdown body, by its digest, for the `cosmiq-md` directive."""

CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
BLOCK_START = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|>|#|```|~~~|\|\s)")
RULE = re.compile(r"^\s*[-=~^\"'`#*+.:_]{3,}\s*$")
EMPHASIS = re.compile(
    r"(\*\*[^*\s](?:[^*]*[^*\s])?\*\*|(?<![\w*])\*[^*\s](?:[^*]*[^*\s])?\*(?![\w*]))"
)
MATH_ROLE = re.compile(r":math:`([^`]+)`")
"""A docstring's math, `:math:` as in reStructuredText (MyST's `{math}` in the Markdown part)."""
GOOGLE = re.compile(r"^\s*(?::param |:type |:returns?:|:rtype:|:raises |\.\. rubric::)")


def rst_text(text: str) -> str:
    """Markdown prose (no code span) as reStructuredText that means the same."""
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")
    text = re.sub(r"(?<=[\w\]])_(?=\W|$)", r"\\_", text)
    text = text.replace("::", ":\\:")
    parts = EMPHASIS.split(text)
    return "".join(
        f"\\ {part}\\ " if index % 2 else part.replace("*", "\\*")
        for index, part in enumerate(parts)
    )


def rst_line(line: str) -> str:
    """One line of a Markdown paragraph as reStructuredText: code spans become literals, and
    `:math:` roles stay roles."""
    parts = MATH_ROLE.split(line)  # text, math, text, ...
    return "".join(f"\\ :math:`{p}`\\ " if i % 2 else rst_code_line(p) for i, p in enumerate(parts))


def rst_code_line(line: str) -> str:
    """Markdown text with code spans (no math) as reStructuredText: code spans become literals."""
    out, last = [], 0
    for match in CODE_SPAN.finditer(line):
        out.append(rst_text(line[last : match.start()]))
        code = match.group(2).strip()
        out.append(f"\\ ``{code}``\\ " if code and "``" not in code else rst_text(match.group(0)))
        last = match.end()
    out.append(rst_text(line[last:]))
    return "".join(out)


def split_summary(lines: list[str]) -> tuple[list[str], list[str]]:
    """The first paragraph, when it is plain prose, and the rest; else ([], lines)."""
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = start
    while end < len(lines) and lines[end].strip():
        line = lines[end]
        if RULE.match(line):
            return [], lines
        if end > start and (BLOCK_START.match(line) or line[:1].isspace()):
            break
        end += 1
    first = lines[start:end]
    plain = first and not BLOCK_START.match(first[0]) and not first[0][:1].isspace()
    if not plain or first[0].lstrip().startswith((">>>", "..", "::")):
        return [], lines
    return first, lines[end:]


def process_docstring(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Runs after napoleon: a docstring napoleon turned into fields stays reStructuredText."""
    own = inspect.cleandoc(getattr(type(obj), "__doc__", None) or "")
    if what in ("data", "attribute") and lines and "\n".join(lines).strip() == own:
        lines[:] = []  # a value's type's docstring isn't the value's
        return
    if not lines or any(GOOGLE.match(line) for line in lines):
        return
    first, rest = split_summary(lines)
    new = [rst_line(line) for line in first]
    if new and rst_problems("\n".join(new)):
        LOG.info("cosmiq_docs: %s's first paragraph stays Markdown", name)
        new, rest = [], lines
    body = "\n".join(rest).strip("\n")
    if body.strip():
        key = hashlib.sha256(body.encode()).hexdigest()[:16]
        MARKDOWN[key] = MATH_ROLE.sub(r"{math}`\1`", body)
        # An empty comment first, so autosummary's summary is empty rather than the directive.
        new = [*(new or [".."]), "", f".. cosmiq-md:: {key}", ""]
    lines[:] = new


class MarkdownDocstring(SphinxDirective):
    """`.. cosmiq-md:: <key>`: a docstring's Markdown, rendered by MyST in place."""

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        text = MARKDOWN.get(self.arguments[0])
        if text is None:
            return []
        source = self.get_source_info()[0] or "<docstring>"
        document = new_document(source, self.state.document.settings)
        try:
            from myst_parser.mdit_to_docutils.sphinx_ import SphinxRenderer
            from myst_parser.parsers.mdit import create_md_parser
        except ImportError:  # another MyST layout: its parser, raw HTML and all
            from myst_parser.parsers.sphinx_ import MystParser

            MystParser().parse(text, document)
        else:
            config = getattr(self.env, "myst_config", None)
            if config is None:
                raise self.error("no MyST configuration: is myst_nb loaded?")
            parser = create_md_parser(config, SphinxRenderer)
            # In a docstring, "<key>" is a placeholder and "$" a dollar, never HTML or math.
            off = ["html_inline", "html_block", "math_inline", "math_block", "math_block_label"]
            parser.disable(off, True)
            parser.options["document"] = document
            parser.render(text)
        return list(document.children)


# -- The API pages ----------------------------------------------------------------------------


def resolve(dotted: str) -> Any:
    parts = dotted.split(".")
    obj: Any = importlib.import_module(parts[0])
    for part in parts[1:]:
        obj = getattr(obj, part)
    return obj


def snapshot() -> dict[str, str]:
    """api/public_api.txt: each public name and its kind."""
    entries = {}
    for line in (ROOT / "api" / "public_api.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, _, kind = line.partition(": ")
            entries[name] = kind
    return entries


def module_of(name: str, cache: dict[str, bool]) -> str:
    """The longest prefix of `name` that is a module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        prefix = ".".join(parts[:end])
        if prefix not in cache:
            try:
                cache[prefix] = isinstance(resolve(prefix), types.ModuleType)
            except (ImportError, AttributeError):
                cache[prefix] = False
        if cache[prefix]:
            return prefix
    raise ValueError(f"{name} is in no module")


def api_model(entries: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Per module: its top-level names (with kinds) and each class's public members."""
    cache: dict[str, bool] = {}
    modules: dict[str, dict[str, Any]] = {}
    for name, kind in entries.items():
        module = module_of(name, cache)
        page = modules.setdefault(module, {"names": {}, "members": {}})
        rest = name[len(module) + 1 :]
        if module == name and kind == "module":  # a submodule its parent's __all__ names
            parent = module_of(name.rsplit(".", 1)[0], cache)
            names = modules.setdefault(parent, {"names": {}, "members": {}})["names"]
            names[name.rsplit(".", 1)[1]] = kind
        elif rest and "." not in rest:
            page["names"][rest] = kind
        elif rest.count(".") == 1:
            owner, member = rest.split(".")
            page["members"].setdefault(owner, []).append(member)
    return modules


def class_members(dotted: str, wanted: list[str]) -> list[str]:
    """The members autodoc can find, in the snapshot's order (no "missing attribute")."""
    try:
        from sphinx.ext.autodoc.importer import get_class_members
        from sphinx.util.inspect import safe_getattr

        found = get_class_members(resolve(dotted), dotted.split("."), safe_getattr)
    except Exception as error:  # an autodoc that moved: document them all, it will say
        LOG.info("cosmiq_docs: members of %s not checked (%s)", dotted, error)
        return [m for m in wanted if m != "__init__"]
    missing = [m for m in wanted if m not in found and m != "__init__"]
    if missing:
        LOG.info("cosmiq_docs: autodoc finds no %s on %s", ", ".join(missing), dotted)
    return [m for m in wanted if m in found and m != "__init__"]


def module_page(
    module: str,
    page: dict[str, Any],
    modules: dict[str, Any],
    entries: dict[str, str],
    indexed: set[int],
) -> str:
    """One module's page. An object a page before this one documented (`cq.Emulator` is
    `cosmiq.emulator.Emulator`) is documented again here with :no-index:."""
    names: dict[str, str] = page["names"]
    groups: dict[str, list[str]] = {"Submodules": [], "Classes": [], "Functions": [], "Values": []}
    for name, kind in names.items():
        dotted = f"{module}.{name}"
        if dotted in modules:
            groups["Submodules"].append(name)
        elif kind == "class":
            groups["Classes"].append(name)
        elif kind.startswith(("function", "callable")):
            groups["Functions"].append(name)
        else:
            groups["Values"].append(name)
    lines = [f"# {module}", "", "```{eval-rst}", f".. automodule:: {module}", ""]
    callable_kind = entries.get(module, "")
    if callable_kind.startswith("callable"):
        signature = callable_kind[len("callable") :]
        short = "cq." + module.split(".", 1)[1]
        lines += [
            f".. rubric:: ``{short}`` is itself callable",
            "",
            ".. code-block:: python",
            "",
            f"   {short}{signature}",
            "",
        ]
    listed = [f"{module}.{n}" for g in groups.values() for n in g]
    if listed:
        lines += [".. autosummary::", "   :nosignatures:", ""]
        lines += [f"   {dotted[len(module) + 1 :]}" for dotted in listed]
        lines.append("")
    for group, members in groups.items():
        if not members:
            continue
        lines += [f".. rubric:: {group}", ""]
        if group == "Submodules":
            lines += [".. toctree::", "   :maxdepth: 1", ""]
            lines += [f"   {module}.{name}" for name in members]
            lines.append("")
            continue
        for name in members:
            dotted = f"{module}.{name}"
            again = []
            if group != "Values":
                again = ["   :no-index:"] if id(resolve(dotted)) in indexed else []
                indexed.add(id(resolve(dotted)))
            if group == "Classes":
                wanted = class_members(dotted, page["members"].get(name, []))
                lines += [f".. autoclass:: {dotted}", *again]
                if wanted:
                    lines += [f"   :members: {', '.join(wanted)}", "   :undoc-members:"]
                else:
                    lines.append("   :no-members:")
                lines += ["   :show-inheritance:", ""]
            elif group == "Functions":
                lines += [f".. autofunction:: {dotted}", *again, ""]
            else:
                value = resolve(dotted)
                lines.append(f".. autodata:: {dotted}")
                if len(repr(value)) > 100:
                    lines.append("   :no-value:")
                lines.append("")
    lines += ["```", ""]
    return "\n".join(lines)


def write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def write_api_pages(app: Sphinx) -> None:
    """docs/api/: an index and one page per public module, from api/public_api.txt."""
    out = Path(app.srcdir) / "api"
    out.mkdir(exist_ok=True)
    entries = snapshot()
    modules = api_model(entries)
    top = sorted(m for m in modules if m.count(".") <= 1)
    index = [
        "# API reference",
        "",
        "One page per public module, generated from the code's docstrings. A name is public when",
        "it is in its module's `__all__`; the list is cosmiq's API snapshot, `api/public_api.txt`,",
        "which the tests check against the code. Anything else may change without notice.",
        "",
        "```{toctree}",
        ":maxdepth: 1",
        "",
        *top,
        "```",
        "",
    ]
    wanted = {f"{m}.md" for m in modules} | {"index.md"}
    for stale in out.glob("*.md"):
        if stale.name not in wanted:
            stale.unlink()
    write_if_changed(out / "index.md", "\n".join(index))
    indexed: set[int] = set()
    for module in sorted(modules):
        page = module_page(module, modules[module], modules, entries, indexed)
        write_if_changed(out / f"{module}.md", page)


# -- Generated tables -------------------------------------------------------------------------


class RefusalTable(SphinxDirective):
    """The refusal codes, rendered by tools/refusal_table.py from the registry."""

    def run(self) -> list[nodes.Node]:
        from tools.refusal_table import END, START, render

        lines = [line for line in render().splitlines() if line not in (START, END)]
        node = nodes.container(classes=["cosmiq-refusals"])
        self.state.nested_parse(StringList(lines, "tools/refusal_table.py"), 0, node)
        return [node]


class DeprecatedApi(SphinxDirective):
    """api/deprecated.txt's entries as a table, or a sentence saying there are none."""

    def run(self) -> list[nodes.Node]:
        path = ROOT / "api" / "deprecated.txt"
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                name, *fields = line.split()
                values = dict(f.split("=", 1) for f in fields if "=" in f)
                since, removal = values.get("since", ""), values.get("removal", "")
                rows.append(f"| `{name}` | {since} | {removal} |")
        if not rows:
            text = ["Nothing is deprecated in this release: `api/deprecated.txt` lists no name."]
        else:
            text = ["| Name | Deprecated in | Removed in |", "| --- | --- | --- |", *rows]
        node = nodes.container()
        self.state.nested_parse(StringList(text, str(path)), 0, node)
        return node.children


class ReleaseNotes(SphinxDirective):
    """reno's notes, newest version first; `:section: deprecations` shows one section.

    Used inside ```{eval-rst}```: the notes are reStructuredText. A tag's "v" is dropped from
    its title. Before the first tag reno puts every note under "0.0.0", which is titled with
    cosmiq's version: as it is for a release, and as unreleased for a development version.
    """

    option_spec: ClassVar[dict[str, Any]] = {"section": directives.unchanged}

    def run(self) -> list[nodes.Node]:
        from reno import config, loader

        import cosmiq

        conf = config.Config(str(ROOT), "releasenotes")
        conf.override(collapse_pre_releases=True, stop_at_branch_base=False)
        only = self.options.get("section")
        sections = [(s.name, s.title) for s in conf.sections]
        if only:
            sections = [(n, t) for n, t in sections if n == only]
        out: list[nodes.Node] = []
        with loader.Loader(conf) as notes:
            for version in notes.versions:
                bodies = [notes.parse_note_file(f, sha) for f, sha in notes[version]]
                groups = [(t, list(self.items(bodies, n))) for n, t in sections]
                groups = [(t, items) for t, items in groups if items]
                if not groups:
                    continue
                title = release_title(version, cosmiq.__version__)
                version_node = self.section(title, version)
                out.append(version_node)
                for heading, items in groups:
                    target = version_node
                    if not only:
                        target = self.section(heading, f"{version}-{heading}")
                        version_node.append(target)
                    bullets = nodes.bullet_list()
                    for text in items:
                        bullets += self.item(text)
                    target.append(bullets)
        return out

    def item(self, text: str) -> nodes.list_item:
        """One note, parsed as reStructuredText; shown as written if docutils finds it broken."""
        item = nodes.list_item()
        if rst_problems(text):
            LOG.info("cosmiq_docs: a release note isn't valid reStructuredText: %s", text[:60])
            item += nodes.literal_block(text, text)
        else:
            self.state.nested_parse(StringList(text.splitlines(), "releasenotes"), 0, item)
        return item

    def items(self, bodies: list[dict[str, Any]], name: str) -> Iterator[str]:
        for body in bodies:
            value = body.get(name)
            for text in [value] if isinstance(value, str) else value or []:
                yield escape_pipes(text)

    def section(self, title: str, key: str) -> nodes.section:
        node = nodes.section(ids=[nodes.make_id(f"release-{key}")])
        node += nodes.title(title, title)
        return node


def release_title(version: str, current: str) -> str:
    """A release-notes version's title: "0.1.0" for reno's "v0.1.0" or "0.1.0"; before the first
    tag (reno's "0.0.0"), cosmiq's version, or "Unreleased (...)" for a development version."""
    if version != "0.0.0":
        return version.removeprefix("v")
    if re.search(r"(dev|a|b|rc)\d*$", current):
        return f"Unreleased ({current})"
    return current


def rst_problems(text: str) -> bool:
    """Whether plain docutils reports anything (a warning or worse) in `text`."""
    import io

    from docutils.core import publish_doctree

    overrides = {"report_level": 5, "halt_level": 5, "warning_stream": io.StringIO()}
    document = publish_doctree(text, settings_overrides=overrides)
    return any(m["level"] >= 2 for m in document.findall(nodes.system_message))


def escape_pipes(text: str) -> str:
    """A note's "|Δ|" is an absolute value, not a substitution: escape | outside literals and
    math."""
    parts = re.split(r"(``.*?``|:math:`[^`]*`)", text, flags=re.S)
    return "".join(p if i % 2 else p.replace("|", "\\|") for i, p in enumerate(parts))


# -- Pages ------------------------------------------------------------------------------------


def page_context(
    app: Sphinx, pagename: str, templatename: str, context: dict[str, Any], doctree: Any
) -> None:
    """The API pages are generated (docs/api/ isn't in git): no "Edit on GitHub" for them."""
    if pagename.startswith("api/"):
        context["theme_use_edit_page_button"] = False


def napoleon_without_inline_types(app: Sphinx) -> None:
    """napoleon, except that it never reads an attribute's, a property's or a value's first line
    as Google style's inline type. Our docstrings are prose: on "Where the state lived: "cpu",
    "cuda:0"." it took "Where the state lived" for a type, and the page lost the docstring's
    start and showed a stray ":type: Where the state lived" line. So napoleon reads those
    docstrings as it reads a function's: its sections still work there."""
    app.setup_extension("sphinx.ext.napoleon")
    listeners = app.events.listeners["autodoc-process-docstring"]
    found = [x for x in listeners if x.handler.__module__.startswith("sphinx.ext.napoleon")]
    if len(found) != 1:
        raise ExtensionError(f"cosmiq_docs: expected napoleon's one listener, found {len(found)}")
    napoleon = found[0]
    app.disconnect(napoleon.id)

    def process(
        app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
    ) -> None:
        inline = what in ("attribute", "data", "property")
        napoleon.handler(app, "object" if inline else what, name, obj, options, lines)

    app.connect("autodoc-process-docstring", process, priority=napoleon.priority)


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_config_value("code_studio_url_template", "", "html", str)
    app.add_config_value("colab_url_template", "", "html", str)
    app.add_config_value("cosmiq_notebooks_url", "", "html", str)
    app.add_directive("cosmiq-md", MarkdownDocstring)
    app.add_directive("cosmiq-refusal-table", RefusalTable)
    app.add_directive("cosmiq-deprecated-api", DeprecatedApi)
    app.add_directive("cosmiq-release-notes", ReleaseNotes)
    app.add_directive("cosmiq-buttons", Buttons)
    app.connect("builder-inited", write_api_pages)
    napoleon_without_inline_types(app)
    app.connect("autodoc-process-docstring", process_docstring, priority=600)
    app.connect("doctree-read", add_run_buttons)
    app.connect("html-page-context", page_context)
    app.connect("build-finished", write_notebooks)
    return {"version": "1", "parallel_read_safe": False, "parallel_write_safe": True}
