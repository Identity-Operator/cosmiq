"""The algorithm pages' figures: the docs' own helper, not part of cosmiq or its API.

Each algorithm page (docs/tutorials/<slug>.py) has figure cells tagged "docs-only" and
"remove-input", which the build runs and the downloads drop (`strip_docs_only`, below):

    import cosmiq_figures as fig

    fig.circuit("grover")

Each function returns a Figure, whose `_repr_html_` is the website's figure contract,

    <div class="io-fig" data-kind="KIND"><script type="application/json">TEXT</script></div>

which the website's io-figures bundle (docs/_static/io-figures/, html_js_files in conf.py)
draws. TEXT is compact JSON, except a circuit's, which is the QASM itself (the bundle reads a
circuit as text); in both, "</" is written "<\\/" so the text can't close the script element.

- `circuit`, `counts` and `chart` read the website's data, docs/_figures/data/<slug>.json
  ({slug, filename, circuit, counts, shots, charts: [{id, chart}]}), so each page shows the
  website's circuit and results exactly.
- `register` and `schedule` are drawn from the page's own live objects: a register with its CZ
  reach (the digital profile's `cz_range_um`), and a program's schedule in Code Studio's
  cosmiq-schedule export, whose drive gives the blockade radius.

The kernel finds this module through PYTHONPATH (docs/conf.py).
"""

import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent.parent / "_figures" / "data"
"""The website's data for each algorithm page: docs/_figures/data/<slug>.json."""
DEVICE = "cosmiq-ref-1"
"""The device whose digital profile gives a register's CZ reach."""
KINDS = ("circuit", "counts", "chart", "register", "schedule")
"""The figure kinds the bundle draws (its data-kind)."""


class Figure:
    """One figure: its kind and the text of its script element. Displayed as HTML."""

    def __init__(self, kind: str, text: str) -> None:
        if kind not in KINDS:
            raise ValueError(f"no figure kind {kind!r}: one of {', '.join(KINDS)}")
        self.kind = kind
        self.text = text

    def _repr_html_(self) -> str:
        return html(self.kind, self.text)

    def __repr__(self) -> str:
        return f"<{self.kind} figure>"


def compact(payload: Any) -> str:
    """A payload as compact JSON (no spaces, no NaN)."""
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def html(kind: str, text: str) -> str:
    """The figure contract: the text in a JSON script element, with "</" written "<\\/"."""
    safe = text.replace("</", "<\\/")
    return (
        f'<div class="io-fig" data-kind="{kind}">'
        f'<script type="application/json">{safe}</script></div>'
    )


def data(slug: str) -> dict[str, Any]:
    """The website's data for one page. Raises FileNotFoundError for an unknown slug."""
    path = DATA / f"{slug}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no figure data for {slug!r}: docs/_figures/data/{slug}.json")
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def circuit(slug: str) -> Figure:
    """The website's circuit for the page, as QASM. Raises ValueError if it has none."""
    qasm = data(slug)["circuit"]
    if not isinstance(qasm, str) or not qasm:
        raise ValueError(f"{slug} has no circuit in docs/_figures/data/{slug}.json")
    return Figure("circuit", qasm)


def counts(slug: str) -> Figure:
    """The website's counts for the page, and its shots. Raises ValueError if it has none."""
    found = data(slug)
    if not isinstance(found["counts"], dict) or not found["shots"]:
        raise ValueError(f"{slug} has no counts in docs/_figures/data/{slug}.json")
    return Figure("counts", compact({"counts": found["counts"], "shots": found["shots"]}))


def chart(slug: str, id: str) -> Figure:
    """The website's chart `id` for the page. Raises KeyError if the page has no such chart."""
    charts = {item["id"]: item["chart"] for item in data(slug)["charts"]}
    if id not in charts:
        known = ", ".join(sorted(charts)) or "none"
        raise KeyError(f"{slug} has no chart {id!r} (its charts: {known})")
    return Figure("chart", compact(charts[id]))


def register(reg: Any, title: str | None = None) -> Figure:
    """A register's atoms with their CZ reach: `reg` is a cosmiq.Register, or a list of [x, y]
    coordinates in µm (made a Register with Register.from_coordinates, so labelled as it labels
    them). The reach is DEVICE's digital profile's `cz_range_um`, never a radius of our own."""
    import cosmiq
    import cosmiq.digital

    if not isinstance(reg, cosmiq.Register):
        reg = cosmiq.Register.from_coordinates(reg)  # refuses anything but [x, y] pairs
    reach = cosmiq.digital.profile(DEVICE).cz_range_um
    payload: dict[str, Any] = {
        "positions": [[float(x), float(y)] for x, y in reg.positions.tolist()],
        "labels": [str(label) for label in reg.labels],
        "reach": {"kind": "cz", "radius": float(reach)},
    }
    if title is not None:
        payload["title"] = title
    return Figure("register", compact(payload))


def schedule(
    obj: Any,
    annotations: Mapping[str, str] | None = None,
    titles: Mapping[str, str] | None = None,
) -> Figure:
    """A program's schedule in Code Studio's cosmiq-schedule format, as its export writes it,
    one row: the register with its blockade radius, and the drive.

    `obj` is either
    - a program (a cosmiq.AnalogProgram, such as `cq.program(...).to_target(...)`) that takes no
      inputs: it is called once, `obj()`, without autograd (`sweep(5.0)`, `pulse(register,
      0.40)`, each a targeted program); or
    - a cosmiq.Schedule: what calling a program returns, `program(x)` for one that takes inputs
      (`layer(X_train[:1])`). Its values may require grad: they are read detached
      (formats.dumps writes Schedule.to_data, detached copies). No parameter is changed.

    The device's C6 (for the blockade radius) is the program's target's when the schedule is for
    that device, else the bundled device of the schedule's id, else None (an untargeted
    schedule: no blockade radius drawn). A batched schedule keeps its first row.

    `annotations` ({"start": ..., "end": ...}) label the drive's ends; `titles`
    ({"register": ..., "drive": ...}) replace the two figures' default titles."""
    import torch

    import cosmiq
    from cosmiq import formats

    if isinstance(obj, cosmiq.AnalogProgram):
        with torch.no_grad():  # only the values are drawn
            sched = obj()
        program, name = obj, "program"
    elif isinstance(obj, cosmiq.Schedule):
        program, sched, name = None, obj, "schedule"
    else:
        raise TypeError(f"schedule() takes a cosmiq program or a cosmiq.Schedule, not {obj!r}")
    if not isinstance(sched, cosmiq.Schedule):
        raise TypeError(f"the program returned {type(sched).__name__}, not a cosmiq.Schedule")
    payload: dict[str, Any] = {
        "kind": "cosmiq-schedule",
        "version": 1,
        "name": name,
        "device": device_of(program, sched),
        "rows": 1,
        "rows_total": 1,
        "calls": 1,
        "document": json.loads(formats.dumps(first_row(sched))),
    }
    if annotations is not None:
        payload["annotations"] = dict(annotations)
    if titles is not None:
        payload["titles"] = dict(titles)
    return Figure("schedule", compact(payload))


def first_row(sched: Any) -> Any:
    """The schedule's first row, detached (as Code Studio's export trims a batch, to one row)."""
    if sched.batch_size <= 1:
        return sched  # formats.dumps detaches it (Schedule.to_data)
    channels = {
        name: dataclasses.replace(channel, values=channel.values.detach()[:1])
        for name, channel in sched.channels.items()
    }
    return dataclasses.replace(sched, channels=channels, batch_size=1)


def device_of(program: Any, sched: Any) -> dict[str, Any]:
    """{"id", "c6"} as Code Studio's export finds them: the program's target's C6 when it
    is the schedule's device, else the bundled device's; None for an untargeted schedule."""
    from cosmiq import devices

    device_id = sched.device
    c6 = None
    if device_id is not None:
        spec = None if program is None else program.target
        if spec is not None and spec.device.id == device_id:
            c6 = float(spec.species.c6)
        elif device_id in devices.available():
            c6 = float(devices.get(device_id).species.c6)
    return {"id": device_id, "c6": c6}


# -- The downloads ----------------------------------------------------------------------------

DOCS_ONLY = re.compile(r'\btags=\[[^\]]*"docs-only"')
"""A jupytext cell marker whose tags include "docs-only" (tests/test_algorithms.py's DOCS_ONLY):
the cell is the docs' own, a figure, and no part of what users get."""


def strip_docs_only(text: str) -> str:
    """A page's script without its docs-only cells: what users download (the script, and the
    Colab copy made from it; cosmiq_docs.write_notebooks). Every other line is kept as it is, so
    a page without such cells comes back unchanged.

    A docs-only cell goes from its marker (`# %% tags=[..., "docs-only", ...]`) up to the next
    marker or the end. Where one is dropped, the blank lines between the cells around it are the
    larger of the two runs (before its marker, at its end), so a `def` keeps the two blank lines
    ruff gives it; a page that ends with one ends with its last kept line."""
    out: list[str] = []
    dropping = False
    blanks = 0  # the dropped cell's trailing blank lines
    for line in text.splitlines(keepends=True):
        if line.startswith("# %%"):
            if dropping:
                _pad(out, blanks)
            dropping = DOCS_ONLY.search(line[4:]) is not None
            blanks = 0
        if dropping:
            blanks = 0 if line.strip() else blanks + 1
            continue
        out.append(line)
    if dropping:  # the page ended with a docs-only cell
        while out and not out[-1].strip():
            out.pop()
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
    return "".join(out)


def _pad(out: list[str], blanks: int) -> None:
    """At least `blanks` blank lines at the end of `out` (none at the start of a page)."""
    if not out:
        return
    have = 0
    while have < len(out) and not out[-1 - have].strip():
        have += 1
    out.extend("\n" for _ in range(blanks - have))
