"""Where a process stands (contracts R2.6, R4.1, R4.8, R7; exit E5-L's in-process half): the
runtime's environment, the session hook, the bypass count's one reader, and the decorator's
refusals under a simulated runtime environment."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import cosmiq as cq
from cosmiq.runtime import RefusedError, _env, _local, runtime
from cosmiq.runtime._local import LocalRun, Runtime


def plain(cfg: dict[str, Any]) -> dict[str, Any]:
    """A module-level function."""
    return {"got": cfg}


def test_the_runtime_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (_env.RUNTIME, _env.RUNTIME_DIR, _env.RESUME):
        monkeypatch.delenv(name, raising=False)
    assert not _env.in_runtime()
    assert _env.runtime_dir() is None
    assert _env.resume_checkpoint() is None
    monkeypatch.setenv(_env.RUNTIME_DIR, str(tmp_path))
    assert _env.runtime_dir() is None  # not a runtime without COSMIQ_RUNTIME
    monkeypatch.setenv(_env.RUNTIME, "local")
    assert _env.in_runtime()
    assert _env.runtime_dir() == tmp_path
    monkeypatch.setenv(_env.RESUME, str(tmp_path / "resume.ckpt"))
    assert _env.resume_checkpoint() == tmp_path / "resume.ckpt"


def test_the_bypass_count_is_the_emulators() -> None:
    import cosmiq.emulator

    assert _env.bypass_count() == cosmiq.emulator.unverified_bypass_count()


def test_remote_emu_sessions_are_refused_inside_a_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_env.RUNTIME, raising=False)
    monkeypatch.delenv(_env.REHEARSE, raising=False)
    assert _env.session_hook("emu:gpu") is None
    assert _env.session_hook("emu:gpu", keep=True) is None  # keep is the rehearsal's only
    monkeypatch.setenv(_env.RUNTIME, "local")
    for target in ("emu:gpu", "emu:cpu"):
        with pytest.raises(RefusedError, match="RUNTIME_LOCAL_ONLY"):
            cq.remote.session(target, max_minutes=1)
        with pytest.raises(RefusedError, match="RUNTIME_LOCAL_ONLY"):
            cq.remote.session(target, max_minutes=1, keep=True)
    assert _env.session_hook("vqpu:cosmiq-ref-1") is None
    assert _env.session_hook("vqpu:cosmiq-ref-1", keep=True) is None


def test_session_returns_what_the_hook_gives(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel: Any = object()
    monkeypatch.setattr(_env, "session_hook", lambda target, keep=False: sentinel)
    assert cq.remote.session("emu:gpu", max_minutes=1) is sentinel


def test_session_passes_keep_to_the_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """7a-2: the hook gets `keep`, after a vQPU session's own keyword checks; an emu session's
    hook is asked first, as before."""
    asked: list[tuple[str, bool]] = []

    def hook(target: str, *, keep: bool = False) -> None:
        asked.append((target, keep))

    monkeypatch.setattr(_env, "session_hook", hook)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    monkeypatch.setenv("COSMIQ_API_KEY", "cq_abcd1234_" + "x" * 20)
    for keep in (False, True):
        found = cq.remote.session("vqpu:cosmiq-ref-1", keep=keep)
        assert isinstance(found, cq.remote.RemoteSession)
    with pytest.raises(TypeError, match="takes no max_minutes"):
        cq.remote.session("vqpu:cosmiq-ref-1", max_minutes=1)
    with pytest.raises(cq.FormatError, match="keep must be True or False"):
        cq.remote.session("vqpu:cosmiq-ref-1", keep=1)  # type: ignore[arg-type]
    with pytest.raises(cq.FormatError, match="target is one of"):
        cq.remote.session("emu:tpu", max_minutes=1, keep=True)  # type: ignore[arg-type]
    assert asked == [
        ("vqpu:cosmiq-ref-1", False),
        ("vqpu:cosmiq-ref-1", True),
        ("emu:tpu", True),
    ]


def test_the_decorator_and_its_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_env.RUNTIME, "local")  # the checks hold inside a runtime too
    train = runtime(max_minutes=5, include=["models"])(plain)
    assert isinstance(train, Runtime)
    assert train({"a": 1}) == {"got": {"a": 1}}
    assert (train.target, train.max_minutes, train.include) == ("emu:gpu", 5, ("models",))
    assert vars(train)["__name__"] == "plain"
    assert train.__doc__ == "A module-level function."
    assert vars(train)["__wrapped__"] is plain
    module: Any = cq.runtime
    assert module(max_minutes=1)(plain).function is plain
    with pytest.raises(RefusedError, match="NOT_A_MODULE"):
        runtime(max_minutes=5)(5)  # type: ignore[arg-type]
    with pytest.raises(RefusedError, match="NOT_IN_V1"):
        runtime("emu:cpu", max_minutes=5)
    with pytest.raises(RefusedError, match="NO_DEPS_IN_V1"):
        runtime(max_minutes=5, deps=["numpy"])
    with pytest.raises(RefusedError, match="NO_DEPS_IN_V1"):
        module(max_minutes=5, deps=None)
    bad: list[dict[str, Any]] = [
        {"max_minutes": 0},
        {"max_minutes": True},
        {"max_minutes": 1.5},
        {"max_minutes": 1, "include": "models"},
        {"max_minutes": 1, "include": [1]},
    ]
    for kwargs in bad:
        with pytest.raises(cq.FormatError):
            runtime(**kwargs)
    with pytest.raises(RefusedError, match="ALREADY_ON_A_BOX"):
        train.local({})
    monkeypatch.delenv(_env.RUNTIME)
    with pytest.raises(RefusedError, match="NOT_IN_V1"):  # 7a-2: only with resume_from=
        train.local({}, rehearse="vqpu:cosmiq-ref-1", resume_from="/nowhere")
    with pytest.raises(RefusedError, match="REHEARSAL_TARGET"):
        train.local({}, rehearse="emu:gpu")
    assert repr(_local._NO_DEPS) == "<no deps>"


def test_only_named_codes_are_refusals() -> None:
    error = RefusedError("STEPS_ONCE", "why")
    assert (str(error), error.code, error.detail) == ("[STEPS_ONCE] why", "STEPS_ONCE", "why")
    with pytest.raises(ValueError, match="not a runtime refusal code"):
        RefusedError("SOMETHING_ELSE", "why")


def test_a_run_dir_without_checkpoints_has_none(tmp_path: Path) -> None:
    run = LocalRun("lost", -9, None, tmp_path, (), False)
    assert run.checkpoint() is None


def test_import_cosmiq_leaves_the_runtime_unloaded() -> None:
    code = (
        "import sys\nimport cosmiq\nprint('cosmiq.runtime' in sys.modules)\n"
        "print(callable(cosmiq.runtime), cosmiq.runtime.steps.__module__)\n"
    )
    result = subprocess.run(  # noqa: S603 (our own interpreter and code)
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "False\nTrue cosmiq.runtime._steps\n"
