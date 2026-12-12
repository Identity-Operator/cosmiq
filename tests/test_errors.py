"""The refusal registry and its helpers (Stage 6c-1, contracts C1-C4; Stage 6c-2 §1.1): the
codes, kinds and numbers; `Checks` (eager or not), `Accepted`, `refuse` and the errors they
raise; the docs table against the registry."""

import pickle
import re
from pathlib import Path

import pytest
from tools.refusal_table import END, REFUSES, START, missing, render
from tools.refusal_table import main as refusal_table_main

import cosmiq as cq
from cosmiq import CapabilityError, FormatError
from cosmiq._errors import (
    CODE_PATTERN,
    REFUSALS,
    STRICT,
    TENSOR_HELD,
    Accepted,
    CapabilityRefusal,
    Checks,
    FormatRefusal,
    Hit,
    MemoryRefusal,
    Refusal,
    Refused,
    RuntimeRefusal,
    UnverifiedWarning,
    line,
    refuse,
    through,
)

FULL = {"DM_SIZE", "DM_GRAD_SIZE", "TRAJ_SIZE", "TRAJ_C64", "ENG_CPU"}
"""6c-2: the full space's codes the hatch opens, and nothing else there (DM_GRAD_SIZE and
TRAJ_SIZE since 6c-2's follow-up fixed their memory estimates)."""
TENSOR = {"TN_SIZE", "TN_GRAD", "TN_BOND", "TN_DT"}
"""8.2: UNTESTED, but held hard: no escape hatch for space='tensor' in v0.1 (the lead's ruling)."""
HELD_TEXT = {TENSOR_HELD: "no (v0.1)"}
"""The docs table's Bypassable cell of a held code, by its reason."""
BLOCKADE = {
    "BLK_SIZE",
    "BLK_CELL",
    "BLK_UNRUN",
    "BLK_FAILED",
    "BLK_C64",
    "BLK_CUDA",
    "BLK_LEVEL",
    "BLK_GRAD_OBS",
    "BLK_GRAD_CLASS",
    "BLK_GRAD_KNOTS",
    "BLK_DT",
    "BLK_C6",
    "BLK_READOUT_CUDA",
}
"""contracts C3.1: what the hatch opens in the blockade space (6c-1), and nothing else."""
FAILED_FULL = {"ENG_TOL_SINGLE"}
"""0.2.0 B3: the full space's FAILED code, bypassed by unverified= (contracts §2.2)."""
BYPASSABLE = BLOCKADE | FULL | FAILED_FULL
KINDS = {
    "BLK_REGISTER": "NOT_IMPLEMENTED",
    "BLK_BAND": "NOT_IMPLEMENTED",
    "BLK_SIZE": "UNTESTED",
    "BLK_CELL": "UNTESTED",
    "BLK_UNRUN": "UNTESTED",
    "BLK_FAILED": "FAILED",
    "BLK_C64": "UNTESTED",
    "BLK_CUDA": "UNTESTED",
    "BLK_LEVEL": "UNTESTED",
    "BLK_GRAD_OBS": "UNTESTED",
    "BLK_GRAD_CLASS": "UNTESTED",
    "BLK_GRAD_KNOTS": "UNTESTED",
    "BLK_DT": "UNTESTED",
    "BLK_C6": "UNTESTED",
    "BLK_READOUT_CUDA": "UNTESTED",
    "BLK_PROGRAM": "NOT_IMPLEMENTED",
    "BLK_STEP": "NOT_IMPLEMENTED",
    "BLK_FEATURES": "NOT_IMPLEMENTED",
    "BLK_GRAD_PHASE": "NOT_IMPLEMENTED",
    "BLK_GRAD_READOUT": "NOT_IMPLEMENTED",
    "BLK_C64_OMEGA_GRAD": "NOT_IMPLEMENTED",
    "BLK_OBSERVABLE": "NOT_IMPLEMENTED",
    "BLK_SAMPLES_ONLY": "NOT_IMPLEMENTED",
    "BLK_OPTIONS": "NOT_IMPLEMENTED",
    "BLK_STATE": "NOT_IMPLEMENTED",
    "BLK_NOISE": "NOT_IMPLEMENTED",
    "BLK_MPS": "NOT_IMPLEMENTED",
    "BLK_ATOMS_63": "NOT_IMPLEMENTED",
    "BLK_REGIME": "INVALID",
    "BLK_JUMP": "INVALID",
    "BLK_DT_GRID": "INVALID",
    "BLK_FRAME": "INVALID",
    "BLK_MEMORY": "LIMIT",
    "DM_SIZE": "UNTESTED",
    "DM_GRAD_SIZE": "UNTESTED",
    "TRAJ_SIZE": "UNTESTED",
    "TRAJ_C64": "UNTESTED",
    "ENG_CPU": "UNTESTED",
    "DM_C64": "NOT_IMPLEMENTED",
    "DM_OPTIONS": "NOT_IMPLEMENTED",
    "TRAJ_ORDER4": "NOT_IMPLEMENTED",
    "TRAJ_SCOPE": "NOT_IMPLEMENTED",
    "TRAJ_CHUNK": "NOT_IMPLEMENTED",
    "TRAJ_DEFERRAL": "NOT_IMPLEMENTED",
    "ENG_KRYLOV_GRAD": "NOT_IMPLEMENTED",
    "ENG_OPEN": "NOT_IMPLEMENTED",
    "NOISE_HW_GRAD": "NOT_IMPLEMENTED",
    "API_STATE_NOISE": "NOT_IMPLEMENTED",
    "API_MPS": "NOT_IMPLEMENTED",
    "ENG_TOL_FLOOR": "INVALID",
    "ENG_TOL_SINGLE": "FAILED",
    "CF4_SCOPE": "NOT_IMPLEMENTED",
    "CF4_PHASE": "NOT_IMPLEMENTED",
    "ENG_CONVERGE": "INVALID",
    "ENG_MEMORY": "LIMIT",
    "ENG_NSUB": "LIMIT",
    "API_NO_CUDA": "LIMIT",
    "DENSE_SIZE": "LIMIT",
    "PROBS_LARGE": "LIMIT",
    "TN_REGISTER": "NOT_IMPLEMENTED",
    "TN_SIZE": "UNTESTED",
    "TN_PROGRAM": "NOT_IMPLEMENTED",
    "TN_DRIVE": "NOT_IMPLEMENTED",
    "TN_LEVEL": "NOT_IMPLEMENTED",
    "TN_GRAD": "UNTESTED",
    "TN_BOND": "UNTESTED",
    "TN_DT": "UNTESTED",
    "TN_DEVICE": "NOT_IMPLEMENTED",
    "TN_PRECISION": "NOT_IMPLEMENTED",
    "TN_NOISE": "NOT_IMPLEMENTED",
    "TN_OPTIONS": "NOT_IMPLEMENTED",
    "TN_PATH": "NOT_IMPLEMENTED",
    "TN_LANCZOS": "INVALID",
    "TN_TRUNCATION": "INVALID",
    "PL_UNVERIFIED": "MISUSE",
    "GE_UNVERIFIED": "MISUSE",
    "DIGITAL_SIZE": "LIMIT",
    "DIGITAL_MIDCIRCUIT": "NOT_IMPLEMENTED",
    "DIGITAL_GATE": "NOT_IMPLEMENTED",
    "DIGITAL_RANGE": "INVALID",
    "DIGITAL_PARAM_EXPR": "NOT_IMPLEMENTED",
    "DIGITAL_DEVICE": "NOT_IMPLEMENTED",
    "DIGITAL_TARGET": "NOT_IMPLEMENTED",
    "LIB_MARGIN": "INVALID",
    "LIB_SIZE": "LIMIT",
    "LIB_CZ_GRAPH": "NOT_IMPLEMENTED",
    "QEC_CODE": "NOT_IMPLEMENTED",
    "QEC_DISTANCE": "LIMIT",
    "QEC_CALIBRATION": "NOT_IMPLEMENTED",
}
"""contracts C3's table, written out by hand: every code and its kind."""
ALTERNATIVES = {
    "BLK_REGISTER": "space='full'",
    "BLK_PROGRAM": "space='full'",
    "BLK_STEP": "space='full'",
    "BLK_FEATURES": "space='full'",
    "BLK_GRAD_PHASE": "space='full'",
    "BLK_GRAD_READOUT": "detach",
    "BLK_C64_OMEGA_GRAD": "precision='double'",
    "BLK_OBSERVABLE": "weight probabilities() yourself",
    "BLK_OPTIONS": "'auto'",
    "BLK_STATE": "space='full'",
    "BLK_NOISE": "include=['spam']",
    "BLK_MPS": "device='cpu'",
    "BLK_REGIME": "a lower Ω or Δ, or space='full'",
    "BLK_JUMP": "a smaller step, or space='full'",
    "BLK_DT_GRID": "a dt that divides 2 µs",
    "BLK_FRAME": "space='full'",
    "BLK_MEMORY": "max_memory=, a smaller register or a bigger machine",
    "DM_C64": "precision='auto' or 'double'",
    "ENG_KRYLOV_GRAD": "method='split'",
    "ENG_OPEN": "method='split'",
    "NOISE_HW_GRAD": "noise='device'",
    "API_MPS": "device='cpu'",
    "ENG_TOL_FLOOR": "a larger tol",
    "CF4_SCOPE": "cells='midpoint'",
    "CF4_PHASE": "a PWC phase on the dt grid, or cells='midpoint'",
    "ENG_CONVERGE": "method='split'",
    "ENG_MEMORY": "max_memory=",
    "ENG_NSUB": "a larger dt or tol",
    "API_NO_CUDA": "device='cpu'",
    "DENSE_SIZE": "method='split'",
    "PROBS_LARGE": "allow_large=True",
    "QEC_CODE": "qec.register_code",
    "QEC_DISTANCE": "d=3 or d=5",
    "QEC_CALIBRATION": "qec.Noise",
    "TN_REGISTER": "space='full'",
    "TN_DEVICE": "device='cpu'",
    "TN_PRECISION": "precision='auto'",
    "TN_PATH": "Emulator(space='tensor') here",
}
"""contracts C3's alternative per hard code, as the fix names it."""
DOCS = Path(__file__).resolve().parent.parent / "docs"
"""The docs site's sources: docs/claims/refusals.md renders the refusal table at each build."""


# --- the registry (contracts C4's registry tests) --------------------------------------------


def test_every_code_and_kind_is_the_contracts() -> None:
    assert {code: r.kind for code, r in REFUSALS.items()} == KINDS
    assert all(code == r.code for code, r in REFUSALS.items())
    assert {code for code, r in REFUSALS.items() if r.bypassable} == BYPASSABLE


def test_every_code_matches_the_pattern() -> None:
    for code in REFUSALS:
        assert CODE_PATTERN.match(code), code
    assert not CODE_PATTERN.match("Blk_size")
    assert not CODE_PATTERN.match("AB")


def test_failed_iff_measured_and_rule() -> None:
    for code, refusal in REFUSALS.items():
        failed = refusal.kind == "FAILED"
        assert failed == (refusal.measured is not None and refusal.rule is not None), code
        assert failed or (refusal.measured is None and refusal.rule is None), code
    tri = REFUSALS["BLK_FAILED"]
    assert (tri.measured, tri.rule) == (1.0022708198137997e-3, 1e-3)
    single = REFUSALS["ENG_TOL_SINGLE"]
    assert (single.measured, single.rule) == (5.578978378950605e-05, 1e-05)


def test_the_full_space_opens_its_five_untested_codes() -> None:
    for code in FULL | TENSOR:
        assert REFUSALS[code].kind == "UNTESTED"
    for code in FULL:
        assert REFUSALS[code].bypassable
    assert {code for code, r in REFUSALS.items() if r.held} == TENSOR
    for code in TENSOR:
        assert REFUSALS[code].held == TENSOR_HELD
        assert not REFUSALS[code].bypassable
    assert not hasattr(REFUSALS["DM_SIZE"], "deferred")  # no code is deferred after 6c-2


def test_every_hard_alternative_names_the_contracts() -> None:
    for code, words in ALTERNATIVES.items():
        refusal = REFUSALS[code]
        assert refusal.alternative is not None, code
        assert words in refusal.alternative, code


def test_the_raised_types_are_the_sites_old_ones() -> None:
    raised = {code: r.raises for code, r in REFUSALS.items()}
    assert raised["BLK_MEMORY"] is MemoryError
    assert raised["ENG_MEMORY"] is MemoryError
    assert raised["PROBS_LARGE"] is MemoryError
    assert raised["BLK_FRAME"] is RuntimeError
    assert raised["ENG_CONVERGE"] is RuntimeError
    assert raised["BLK_MPS"] is FormatError
    assert raised["API_NO_CUDA"] is CapabilityError
    assert set(raised.values()) == {CapabilityError, FormatError, MemoryError, RuntimeError}


# --- the docs table (contracts C9.4) ---------------------------------------------------------


def docs_table() -> dict[str, tuple[str, str]]:
    """The table docs/claims/refusals.md renders (tools/refusal_table.py's, from the registry):
    code -> (kind, bypassable)."""
    text = render()
    start = text.index("<!-- refusal table")
    end = text.index("<!-- end refusal table -->")
    rows = {}
    for row in text[start:end].splitlines():
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"`[A-Z0-9_]+`", cells[0]):
            rows[cells[0].strip("`")] = (cells[1], cells[2])
    return rows


def test_the_docs_table_is_the_registry() -> None:
    rows = docs_table()
    assert set(rows) == set(REFUSALS)
    assert list(rows) == list(REFUSALS)  # one row per code, in the registry's order
    for code, (kind, bypassable) in rows.items():
        refusal = REFUSALS[code]
        assert kind == refusal.kind, code
        if refusal.held:
            assert bypassable == HELD_TEXT[refusal.held], code
        else:
            assert bypassable == ("yes" if refusal.bypassable else "no"), code


def test_every_code_has_its_words_and_the_tool_prints_the_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert set(REFUSES) == set(REFUSALS)
    assert missing() == []
    assert refusal_table_main([]) == 0
    assert capsys.readouterr().out == render() + "\n"


def test_the_refusals_page_renders_the_table_and_no_page_copies_it() -> None:
    """The table lives in one place: refusals.md renders it from the registry at each build, and
    no page carries a hand-kept copy that could go stale."""
    page = (DOCS / "claims" / "refusals.md").read_text(encoding="utf-8")
    assert "```{cosmiq-refusal-table}" in page
    for path in sorted(DOCS.rglob("*.md")):
        assert START not in path.read_text(encoding="utf-8"), path


def test_the_table_reads_in_plain_words() -> None:
    """No project-internal reference (plan stages, decision or rule numbers, test-round names,
    private files) reaches the rendered table."""
    internal = re.compile(
        r"\bround \d|\bcontracts\b|\bStage\b|\b[Dd]\d{2,3}\b|\bexits?\b|\.py\b|lead's|"
        r"\bP\d\b|\bQ\d\b|\b[56]c\b"
    )
    for row in render().splitlines():
        if row not in (START, END):  # the markers name the tool that renders the table
            assert not internal.search(row), row


# --- the lines and the errors (contracts C1) -------------------------------------------------


def test_a_line_per_kind() -> None:
    assert line(Hit("BLK_DT", {"dt": 0.01})) == (
        "[BLK_DT] space='blockade' runs on 20 ns cells, as tested; dt must be None or 0.02, not "
        "0.01"
    )
    failed = line(
        Hit("BLK_FAILED", {"label": "the gradient layout (class f) on tri 3x3", "reason": "r"})
    )
    assert failed.endswith(": measured 0.0010022708198137997 against the rule 0.001")
    assert (
        line(Hit("BLK_FRAME", {}))
        == "[BLK_FRAME] the frame series didn't converge; fix: space='full'"
    )
    assert line(
        Hit(
            "BLK_BAND",
            {"n": 1, "nearest": 5.3, "low": 5.15, "high": 5.45, "tested": "t", "tolerance": 0.01},
        )
    ).startswith(
        "[BLK_BAND] this register of 1 atoms (nearest neighbours 5.300 µm; the 5.15-5.45 µm band"
    )
    untested = Hit("ENG_CPU", {"what": "w", "device": "cuda"})
    assert line(untested) == (
        "[ENG_CPU] w is tested on CPU only, not on cuda; fix: run it on the CPU (device='cpu')"
    )  # an UNTESTED code's alternative isn't added
    held = Hit("TN_BOND", {"tested": 32, "bond_dim": 16})
    plain = "[TN_BOND] space='tensor' was tested at bond_dim 32, not 16"
    assert line(held) == plain
    assert line(held, flagged=True) == f"{plain}; {TENSOR_HELD}"
    own = line(Hit("ENG_MEMORY", {"why": "one trajectory", "fix": "fewer atoms"}))
    assert own == "[ENG_MEMORY] one trajectory; fix: fewer atoms"  # a site's own (audit m5)


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("BLK_REGISTER", CapabilityRefusal),
        ("BLK_MPS", FormatRefusal),
        ("BLK_MEMORY", MemoryRefusal),
        ("BLK_FRAME", RuntimeRefusal),
    ],
)
def test_refuse_raises_a_subclass_of_the_old_type(code: str, kind: type[Refused]) -> None:
    detail = {
        "n": 2,
        "nearest": 4.8,
        "tested": "t",
        "tolerance": 0.01,
        "shape": "chain 2",
        "estimate": 9,
        "dp": 3,
        "budget": 1,
    }
    with pytest.raises(kind) as info:
        refuse(code, **detail)
    error = info.value
    assert isinstance(error, REFUSALS[code].raises)
    assert isinstance(error, Refused)
    assert error.codes == (code,)
    assert error.refusals == (REFUSALS[code],)
    assert error.hits[0].code == code
    assert str(error).startswith(f"[{code}] ")
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301 (our own bytes)
    assert str(copy) == str(error)


def test_refuse_takes_hard_codes_only() -> None:
    with pytest.raises(RuntimeError, match="internal: BLK_SIZE is bypassable"):
        refuse("BLK_SIZE")
    with pytest.raises(KeyError):
        refuse("NO_SUCH_CODE")


SIZE = {"subject": "chain 9", "why": "tested at 8"}
CELL = {"label": "the sweep (class a) on chain 9", "why": "this class wasn't tested"}


def test_checks_strict_raise_every_hit_at_close() -> None:
    checks = Checks(allow_unverified=False)
    assert Checks(allow_unverified=False).close() == ()
    checks.hit("BLK_SIZE", **SIZE)
    checks.hit("BLK_CELL", **CELL)
    checks.hit("BLK_CELL", **CELL)  # the same line once
    with pytest.raises(CapabilityRefusal) as info:
        checks.close()
    assert info.value.codes == ("BLK_SIZE", "BLK_CELL")
    assert len(info.value.hits) == 3
    assert str(info.value).splitlines() == [
        "[BLK_SIZE] chain 9: tested at 8",
        "[BLK_CELL] the sweep (class a) on chain 9: this class wasn't tested",
    ]
    with pytest.raises(RuntimeError, match="internal: check after close"):
        checks.hit("BLK_SIZE", **SIZE)
    with pytest.raises(RuntimeError, match="internal: check after close"):
        checks.close()


def test_checks_through_the_hatch_return_their_hits() -> None:
    checks = Checks(allow_unverified=True)
    checks.hit("BLK_DT", dt=0.01)
    hits = checks.close()
    assert [hit.code for hit in hits] == ["BLK_DT"]
    assert dict(hits[0].detail) == {"dt": 0.01}


@pytest.mark.parametrize("allow", [False, True])
def test_a_hard_hit_raises_at_once_listing_it_first(allow: bool) -> None:
    checks = Checks(allow_unverified=allow)
    checks.hit("BLK_DT", dt=0.01)
    with pytest.raises(CapabilityRefusal) as info:
        checks.hit("BLK_STATE")
    lines = str(info.value).splitlines()
    assert info.value.codes == ("BLK_STATE", "BLK_DT")
    assert lines[0].startswith("[BLK_STATE] keep_state and initial= are refused")
    assert lines[0].endswith("; fix: ask for observables or shots, or use space='full'")
    assert lines[1].startswith("[BLK_DT]")
    if allow:
        assert lines[-1] == "not bypassable by unverified=: BLK_STATE"
    else:
        assert len(lines) == 2


def test_the_raised_type_is_the_first_hard_hits() -> None:
    checks = Checks(allow_unverified=False)
    checks.hit("BLK_SIZE", **SIZE)
    with pytest.raises(FormatRefusal) as info:
        checks.fail("BLK_MPS")
    assert info.value.codes == ("BLK_MPS", "BLK_SIZE")
    with pytest.raises(RuntimeError, match="internal: BLK_SIZE is bypassable"):
        Checks(allow_unverified=True).fail("BLK_SIZE")


def test_through_an_unverified_emulator_an_error_names_what_it_cant_open() -> None:
    with pytest.raises(FormatRefusal) as info, through(True):
        refuse("DM_C64")
    lines = str(info.value).splitlines()
    assert lines == [
        "[DM_C64] method='density_matrix' runs in complex128 only (complex64 is untested); fix: "
        "precision='auto' or 'double'",
        "not bypassable by unverified=: DM_C64",
    ]
    with pytest.raises(FormatRefusal) as strict, through(False):
        refuse("DM_C64")
    assert str(strict.value) == lines[0]
    with pytest.raises(FormatRefusal) as held, through(True):  # a held code says why
        refuse("TN_BOND", tested=32, bond_dim=16)
    assert str(held.value).splitlines() == [
        f"[TN_BOND] space='tensor' was tested at bond_dim 32, not 16; {TENSOR_HELD}",
        "not bypassable by unverified=: TN_BOND",
    ]
    with pytest.raises(ValueError, match="other"), through(True):
        raise ValueError("other")  # not a refusal: untouched
    error = strict.value
    error._add("this call had bypassed: DM_SIZE")
    assert str(error).splitlines()[-1] == "this call had bypassed: DM_SIZE"
    error._flag()
    assert str(error).splitlines()[-2:] == [
        "not bypassable by unverified=: DM_C64",
        "this call had bypassed: DM_SIZE",
    ]


# --- the gates of the full space (6c-2 §1.1) -------------------------------------------------

DM_SIZE = {"limit": 12, "mib": 256.0, "atoms": 13}
DM_SIZE_TEXT = (
    "[DM_SIZE] method='density_matrix' takes at most 12 atoms (rho is 256 MiB a row there); "
    "this problem has 13"
)


def test_an_eager_strict_check_raises_a_bypassable_hit_at_once_as_refuse_did() -> None:
    checks = Checks(allow_unverified=False, eager=True)
    with pytest.raises(FormatRefusal) as info:
        checks.hit("DM_SIZE", **DM_SIZE)
    assert (type(info.value).__name__, str(info.value)) == ("FormatRefusal", DM_SIZE_TEXT)
    assert info.value.codes == ("DM_SIZE",)
    assert checks.recorded() == ()
    assert checks.close() == ()
    lazy = Checks(allow_unverified=False)  # blockade's: every hit first
    lazy.hit("DM_SIZE", **DM_SIZE)
    assert [hit.code for hit in lazy.recorded()] == ["DM_SIZE"]
    with pytest.raises(FormatRefusal):
        lazy.close()


def test_an_eager_unverified_check_records_and_replays() -> None:
    checks = Checks(allow_unverified=True, eager=True)
    stored = (Hit("TRAJ_C64", {}),)
    checks.replay(stored)
    checks.hit("DM_SIZE", **DM_SIZE)
    assert [hit.code for hit in checks.recorded()] == ["TRAJ_C64", "DM_SIZE"]
    hits = checks.close()
    assert hits == checks.recorded()
    assert dict(hits[1].detail) == DM_SIZE
    checks.replay(())  # nothing to replay: no check, so no "check after close"
    with pytest.raises(FormatRefusal):  # a strict replay raises at its first hit
        Checks(allow_unverified=False, eager=True).replay(stored)
    with pytest.raises(CapabilityRefusal) as hard:  # a hard code raises at once, eager or not
        Checks(allow_unverified=True, eager=True).fail("BLK_STATE")
    assert hard.value.codes == ("BLK_STATE",)


def test_accepted_lets_through_only_its_codes() -> None:
    hits = (Hit("DM_SIZE", DM_SIZE), Hit("DM_SIZE", DM_SIZE), Hit("ENG_CPU", {}))
    accepted = Accepted.of(hits)
    assert accepted.codes == frozenset({"DM_SIZE", "ENG_CPU"})
    accepted.hit("DM_SIZE", **DM_SIZE)
    with pytest.raises(FormatRefusal) as info:
        accepted.hit("TRAJ_C64")
    assert info.value.codes == ("TRAJ_C64",)
    assert STRICT == Accepted() == Accepted.of(())
    # 6c-2 audit m1: a held or hard code in the set still raises (the set is trusted only for
    # bypassable codes), so an `Accepted` built by hand can't open TN_BOND or DENSE_SIZE.
    opened = Accepted(frozenset({"TN_BOND", "DENSE_SIZE"}))
    with pytest.raises(FormatRefusal) as shut:
        opened.hit("TN_BOND", tested=32, bond_dim=16)
    assert shut.value.codes == ("TN_BOND",)
    with pytest.raises(FormatRefusal) as hard:
        opened.hit("DENSE_SIZE", size=8192, limit=12, atoms=13)
    assert hard.value.codes == ("DENSE_SIZE",)
    with pytest.raises(FormatRefusal) as strict:
        STRICT.hit("DM_SIZE", **DM_SIZE)
    assert str(strict.value) == DM_SIZE_TEXT


def test_the_warning_lists_what_was_bypassed() -> None:
    hits = (
        Hit("BLK_DT", {"dt": 0.01}),
        Hit("BLK_FAILED", {"label": "the gradient layout (class f) on tri 3x3", "reason": "r"}),
    )
    warning = UnverifiedWarning(hits=hits, reason="a study", site="here.py:3")
    assert isinstance(warning, UserWarning)
    assert warning.codes == ("BLK_DT", "BLK_FAILED")
    assert warning.refusals == (REFUSALS["BLK_DT"], REFUSALS["BLK_FAILED"])
    assert (warning.reason, warning.site) == ("a study", "here.py:3")
    lines = str(warning).splitlines()
    assert lines[0] == "unverified run (a study; emulator built at here.py:3): 2 refusals bypassed"
    assert lines[1].startswith("[BLK_DT]")
    assert "1.0022708198137997e-3" not in lines[2]  # the FAILED line has its repr
    assert lines[2].endswith("measured 0.0010022708198137997 against the rule 0.001")
    assert lines[-1] == "no accuracy claim applies to this result"
    one = UnverifiedWarning(hits=hits[:1], reason="r", site="s")
    assert str(one).splitlines()[0].endswith(": 1 refusal bypassed")
    assert str(UnverifiedWarning("given")) == "given"


def test_the_names_are_exported() -> None:
    assert cq.UnverifiedWarning is UnverifiedWarning
    assert cq.emulator.UnverifiedWarning is UnverifiedWarning
    assert isinstance(REFUSALS["BLK_DT"], Refusal)
