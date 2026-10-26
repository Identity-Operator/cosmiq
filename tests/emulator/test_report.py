"""EmulationReport (plan §4.6): the engine's account over the chunks, and a readable summary."""

from typing import Any

import torch

from cosmiq.emulator import EmulationReport
from cosmiq.emulator._contracts import EngineInfo


def info(**changes: Any) -> EngineInfo:
    fields: dict[str, Any] = {
        "method": "split",
        "backend": "torch-kron",
        "dtype": "complex128",
        "n_sub": 4,
        "error_estimate": 1e-8,
        "re_estimated": False,
        "estimate_seconds": 0.5,
        "wall_seconds": 1.0,
        "peak_memory": None,
        "notes": ("triton off: no CUDA",),
    }
    fields.update(changes)
    return EngineInfo(**fields)


def report(infos: list[EngineInfo | None], **changes: Any) -> EmulationReport:
    fields: dict[str, Any] = {
        "device": "cosmiq-ref-1@1.0.0",
        "torch_device": "cpu",
        "dt": 0.004,
        "n_cells": 250,
        "batch_size": 2,
        "trajectories": 1,
        "shots": None,
        "shots_per_trajectory": None,
        "effective_sample_size": None,
        "noise_used": (),
        "noise_unused": {},
        "standard_error": {},
        "calibration_id": None,
        "seed": None,
        "chunks": len(infos),
        "checkpointed": False,
        "wall_seconds": 1.25,
        "notes": ("triton off: no CUDA", "front end note"),
        "infos": infos,
    }
    fields.update(changes)
    return EmulationReport(**fields)


def test_one_chunk() -> None:
    r = report([info()])
    assert (r.method, r.backend, r.dtype, r.n_sub) == ("split", "torch-kron", "complex128", 4)
    assert r.error_estimate == 1e-8
    assert r.estimate_seconds == 0.5
    assert r.peak_memory is None
    assert r.certificate is None
    assert r.gradient_mode is None
    assert r.all_notes == ("triton off: no CUDA", "front end note")
    text = str(r)
    assert "emulation on cosmiq-ref-1@1.0.0 (cpu): 2 row(s), 250 cells of 0.004 µs" in text
    assert "engine: split / torch-kron, complex128, 4 substeps, error estimate 1.00e-08" in text
    assert "noise: none" in text
    assert "seed" not in text
    assert "certificate" not in text
    assert "unused" not in text


def test_several_chunks_take_the_worst_case() -> None:
    first, second = info(), info(n_sub=8, peak_memory=100)
    live: list[EngineInfo | None] = [first, second, None]
    r = report(
        live,
        checkpointed=True,
        seed=7,
        shots=10,
        shots_per_trajectory=2,
        effective_sample_size=5,
        noise_used=("laser.waist",),
        calibration_id="c/1",
        noise_unused={"ramp.x": "later"},
        trajectories=5,
    )
    assert len(r.engines) == 2
    assert r.n_sub == 8
    assert r.peak_memory == 100
    assert r.estimate_seconds == 1.0
    # A backward pass fills in the certificates later: the report reads them live.
    first.certificate, first.gradient_mode = 1e-14, "adjoint"
    second.certificate, second.gradient_mode = 3e-13, "checkpoint"
    assert r.certificate == 3e-13
    assert r.gradient_mode == "adjoint+checkpoint"
    text = str(r)
    for part in (
        "trajectories: 5, shots: 10 (effective sample size 5)",
        "noise: laser.waist (calibration c/1)",
        "unused: ramp.x: later",
        "seed: 7",
        "certificate: 3.00e-13 (adjoint+checkpoint)",
        "3 chunk(s), checkpointed, 1.250 s",
        "note: front end note",
    ):
        assert part in text


def test_a_dense_run_has_no_backend_or_substeps() -> None:
    r = report(
        [info(method="dense", backend=None, n_sub=None, error_estimate=None, notes=())],
        standard_error={"density": torch.zeros(1)},
    )
    assert r.backend is None
    assert r.n_sub is None
    assert r.error_estimate is None
    assert "engine: dense, complex128\n" in str(r)
    assert report([]).method == ""
