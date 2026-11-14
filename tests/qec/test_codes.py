"""The built-in codes, the heralded erasures added to them, and exit Q4 (Stage 8.4)."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("networkx")
pytestmark = pytest.mark.qec

from cosmiq import qec  # noqa: E402
from cosmiq._errors import Refused  # noqa: E402
from cosmiq.qec import _codes  # noqa: E402
from cosmiq.qec._codes import TASKS  # noqa: E402
from cosmiq.qec._erasure import isolated, records, with_erasure  # noqa: E402

CODES = [(name, d) for name in ("surface", "repetition") for d in (3, 5)]


def qubits(name: str, d: int) -> tuple[int, int]:
    """(data, ancillas) of the built-in code."""
    return (d * d, d * d - 1) if name == "surface" else (d, d - 1)


def base(name: str, d: int, p: float) -> Any:
    return stim.Circuit.generated(
        TASKS[name],
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


@pytest.mark.parametrize(("name", "d"), CODES)
def test_every_qubit_is_erased_once_per_round(name: str, d: int) -> None:
    code = qec.code(name, d)
    assert code.distance == d
    erasures = code.erasure_locations()
    data, ancillas = qubits(name, d)
    assert len(erasures) == d * (data + ancillas)
    per_qubit: dict[int, list[int]] = {}
    for erasure in erasures:
        per_qubit.setdefault(erasure.qubit, []).append(erasure.round)
    assert len(per_qubit) == data + ancillas
    assert all(sorted(rounds) == list(range(d)) for rounds in per_qubit.values())
    assert len({e.record for e in erasures}) == len(erasures)
    # The same locations at any noise: the record's layout doesn't depend on it.
    circuit = code.circuit(qec.Noise(1e-3, 0.01), d)
    assert code.erasure_locations() == erasures
    assert max(e.record for e in erasures) < circuit.num_measurements


@pytest.mark.parametrize(("name", "d"), CODES)
def test_each_herald_is_a_heralded_erase_record_in_its_place(name: str, d: int) -> None:
    code = qec.code(name, d)
    circuit = code.circuit(qec.Noise(1e-3, 0.01), d)
    data = {e.qubit for e in code.erasure_locations()} - {
        t.value for inst in circuit.flattened() if inst.name == "MR" for t in inst.targets_copy()
    }
    flat = list(circuit.flattened())
    heralds: list[int] = []
    count = 0
    for i, inst in enumerate(flat):
        if inst.name == "HERALDED_ERASE":
            targets = [t.value for t in inst.targets_copy()]
            assert inst.gate_args_copy() == [0.01]
            if set(targets) == data:  # data: right after a TICK, before the round's gates
                assert flat[i - 1].name == "TICK"
            else:  # ancillas: just before their measurement
                assert flat[i + 1].name == "MR"
                assert [t.value for t in flat[i + 1].targets_copy()] == targets
            heralds.extend(range(count, count + len(targets)))
        count += records(inst)
    assert heralds == sorted(e.record for e in code.erasure_locations())


@pytest.mark.parametrize(("name", "d"), CODES)
def test_at_no_loss_the_error_model_is_stims_own(name: str, d: int) -> None:
    """The re-pointed records keep every detector and observable: at p_loss = 0 the error model
    is the generated circuit's."""

    def errors(circuit: Any) -> dict[str, float]:
        out: dict[str, float] = {}
        model = circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
        for inst in model.flattened():
            if inst.type == "error":
                key = " ".join(str(t) for t in inst.targets_copy())
                old, p = out.get(key, 0.0), inst.args_copy()[0]
                out[key] = old + p - 2 * old * p  # a repeat of the same error, combined
        return out

    ours = errors(qec.code(name, d).circuit(qec.Noise(1e-3), d))
    stims = errors(base(name, d, 1e-3))
    assert ours.keys() == stims.keys()
    assert all(math.isclose(ours[k], stims[k], rel_tol=1e-6) for k in ours), [
        (k, ours[k], stims[k]) for k in ours if not math.isclose(ours[k], stims[k], rel_tol=1e-9)
    ][:3]
    flat = qec.code(name, d).circuit(qec.Noise(1e-3), d)
    assert flat.num_detectors == base(name, d, 1e-3).num_detectors
    assert flat.num_observables == 1


@pytest.mark.parametrize(("name", "d"), CODES)
def test_the_herald_columns_are_there_and_fire_when_there_is_loss(name: str, d: int) -> None:
    code = qec.code(name, d)
    erasures = code.erasure_locations()
    lossy = qec.sample(code.circuit(qec.Noise(1e-3, 0.05), d), erasures, 200, seed=3)
    assert lossy.erased.shape == (200, len(erasures))
    assert lossy.erased.any()
    lossless = qec.sample(code.circuit(qec.Noise(1e-3), d), erasures, 200, seed=3)
    assert lossless.erased.shape == (200, len(erasures))
    assert not lossless.erased.any()


def test_a_code_capacity_circuit_erases_the_data_only() -> None:
    plain = stim.Circuit.generated(TASKS["surface"], distance=3, rounds=1)
    circuit, erasures = with_erasure(plain, 0.1, 1, ancillas=False)
    assert sorted(e.qubit for e in erasures) == sorted(
        t.value for inst in plain.flattened() if inst.name == "M" for t in inst.targets_copy()
    )
    assert {e.round for e in erasures} == {0}
    assert circuit.num_measurements == plain.num_measurements + 9


# --- exit Q4: the herald rate ------------------------------------------------------------------


@pytest.mark.parametrize(("name", "d"), CODES)
@pytest.mark.parametrize("p_loss", [0.01, 0.02])
def test_q4_the_herald_rate_is_p_loss_per_qubit_round(name: str, d: int, p_loss: float) -> None:
    code = qec.code(name, d)
    erasures = code.erasure_locations()
    shots = 4_000
    samples = qec.sample(code.circuit(qec.Noise(1e-3, p_loss), d), erasures, shots, seed=84_400)
    data, ancillas = qubits(name, d)
    qubit_rounds = d * (data + ancillas)
    assert samples.erased.shape[1] == qubit_rounds
    fired = int(samples.erased.sum())
    mean = shots * qubit_rounds * p_loss
    sigma = math.sqrt(shots * qubit_rounds * p_loss * (1 - p_loss))
    assert abs(fired - mean) <= 4 * sigma, (fired, mean, sigma)


# --- refusals and the registry ----------------------------------------------------------------


def refused(call: Callable[[], object]) -> Refused:
    with pytest.raises(Refused) as caught:
        call()
    return caught.value


def test_an_unknown_code_is_refused() -> None:
    error = refused(lambda: qec.code("hexagonal", 3))
    assert error.codes == ("QEC_CODE",)
    assert "code 'hexagonal' isn't built in or registered (codes: repetition, surface)" in str(
        error
    )
    assert "qec.register_code" in str(error)
    assert refused(lambda: qec.code(3, 3)).codes == ("QEC_CODE",)  # type: ignore[arg-type]
    assert refused(lambda: qec.memory_experiment("color", 3, qec.Noise(0.0), 1)).codes == (
        "QEC_CODE",
    )


@pytest.mark.parametrize("d", [1, 2, 4, 7, True, 3.0])
def test_an_untested_distance_is_refused(d: Any) -> None:
    error = refused(lambda: qec.code("surface", d))
    assert error.codes == ("QEC_DISTANCE",)
    assert "tested at d = 3 and 5 with rounds = d only" in str(error)
    assert "fix: d=3 or d=5, with rounds = d" in str(error)


@pytest.mark.parametrize("rounds", [1, 4, 6, True, 5.0])
def test_rounds_other_than_d_are_refused(rounds: Any) -> None:
    code = qec.code("repetition", 5)
    error = refused(lambda: code.circuit(qec.Noise(1e-3), rounds))
    assert error.codes == ("QEC_DISTANCE",)
    assert f"repetition at d=5, rounds={rounds!r}" in str(error)


def test_register_code_checks_its_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_codes, "_CODES", dict(_codes._CODES))
    with pytest.raises(TypeError, match="non-empty string"):
        qec.register_code("", lambda d: qec.code("surface", d))
    with pytest.raises(TypeError, match="callable"):
        qec.register_code("mine", 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'surface' is already registered"):
        qec.register_code("surface", lambda d: qec.code("surface", d))
    qec.register_code("mine", lambda d: qec.code("repetition", d))
    assert qec.code("mine", 3).distance == 3


def test_isolating_names_a_herald_no_erasure_writes() -> None:
    code = qec.code("repetition", 3)
    circuit = code.circuit(qec.Noise(1e-3, 0.01), 3)
    with pytest.raises(ValueError, match="no HERALDED_ERASE writes these heralds"):
        isolated(circuit, [qec.Erasure(0, 0, circuit.num_measurements - 1)])


def test_isolating_silences_noisy_measurements() -> None:
    circuit = stim.Circuit(
        """
        R 0 1 2
        HERALDED_ERASE(0.1) 0 2
        DEPOLARIZE1(0.01) 0 2
        CX 0 1 2 1
        MR(0.01) 1
        DETECTOR rec[-1]
        M 0 2
        DETECTOR rec[-1] rec[-2] rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    )
    erasures = [qec.Erasure(0, 0, 0), qec.Erasure(2, 0, 1)]
    alone = isolated(circuit, erasures)
    assert len(alone) == 2
    text = str(alone[0])
    assert "MR 1" in text
    assert "MR(" not in text
    assert "HERALDED_ERASE(0.5) 0" in text
    assert "HERALDED_ERASE(0) 2" in text
    assert "DEPOLARIZE1(0) 0 2" in text
    assert np.all([c.num_measurements == circuit.num_measurements for c in alone])
