"""A test-only reference simulator for one or two atoms (plan §2 item 14, M9): the plan §3
Hamiltonian, exactly as written, integrated with exact matrix exponentials.

    H/ħ = Σ_i Ω/2 (e^{iφ}|r_i⟩⟨g_i| + e^{-iφ}|g_i⟩⟨r_i|) - Σ_i (Δ + c_i δ) n_i
          + Σ_{i<j} C6 / |r_i - r_j|^6 n_i n_j

Every interval between two breakpoints (of any channel) is cut into steps of at most `dt`,
and each step uses the Hamiltonian at its midpoint, exponentiated exactly (numpy's eigh: the
matrix is Hermitian, so no scipy is needed). Piecewise-constant parts are therefore exact,
and ramps are second-order accurate in dt. Basis: atom 0 is the most significant bit, 0 = g.

numpy only; nothing in cosmiq uses it.
"""

import itertools
import math
from typing import Any

import numpy as np
import numpy.typing as npt

from cosmiq._wire import ChannelData, ScheduleData

Complex = npt.NDArray[np.complex128]
Floats = npt.NDArray[np.float64]


def _value(channel: ChannelData, t: float, row: int) -> float:
    times = np.asarray(channel.times)
    values = np.asarray(channel.values)[row]
    if channel.kind == "pwl":
        return float(np.interp(t, times, values))
    k = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(values) - 1))
    return float(values[k])


def hamiltonian(data: ScheduleData, t: float, c6: float, row: int = 0) -> Complex:
    """H/ħ at time t, in rad/µs, on 2^N states."""
    count = len(data.labels)
    if count > 2:
        raise ValueError("the reference simulates one or two atoms")
    omega = _value(data.channels["amplitude"], t, row)
    delta = _value(data.channels["detuning"], t, row)
    phi = _value(data.channels["phase"], t, row)
    local = data.channels.get("local_detuning")
    shift = 0.0 if local is None else _value(local, t, row)
    weights = np.zeros(count) if data.local_weights is None else np.asarray(data.local_weights)
    raising = np.array([[0, 0], [1, 0]], dtype=np.complex128)  # |r⟩⟨g|, with g = 0, r = 1
    number = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    eye = np.eye(2, dtype=np.complex128)

    def on(atom: int, op: Complex) -> Complex:
        out = np.ones((1, 1), dtype=np.complex128)
        for i in range(count):
            out = np.asarray(np.kron(out, op if i == atom else eye), dtype=np.complex128)
        return out

    h = np.zeros((2**count, 2**count), dtype=np.complex128)
    for i in range(count):
        drive = omega / 2 * np.exp(1j * phi) * raising
        h += on(i, drive + drive.conj().T)
        h -= (delta + weights[i] * shift) * on(i, number)
    if count == 2:
        distance = float(np.linalg.norm(np.asarray(data.positions)[0] - data.positions[1]))
        h += c6 / distance**6 * (on(0, number) @ on(1, number))
    return h


def evolve(data: ScheduleData, *, c6: float, dt: float = 1e-3, row: int = 0) -> Complex:
    """The final state, from every atom in |g⟩."""
    edges = sorted({float(t) for channel in data.channels.values() for t in channel.times})
    state = np.zeros(2 ** len(data.labels), dtype=np.complex128)
    state[0] = 1.0
    for start, stop in itertools.pairwise(edges):
        steps = max(1, math.ceil((stop - start) / dt - 1e-9))
        step = (stop - start) / steps
        for k in range(steps):
            values, vectors = np.linalg.eigh(hamiltonian(data, start + (k + 0.5) * step, c6, row))
            state = vectors @ (np.exp(-1j * values * step) * (vectors.conj().T @ state))
    return state


def rydberg_probabilities(state: Complex) -> npt.NDArray[np.float64]:
    """[N]: P(atom i in |r⟩)."""
    count = round(math.log2(len(state)))
    probabilities = np.abs(state) ** 2
    out = np.zeros(count)
    for index, p in enumerate(probabilities):
        for atom in range(count):
            if (index >> (count - 1 - atom)) & 1:
                out[atom] += p
    return out


def _series(field: Any, scale: float) -> tuple[Floats, Floats]:
    series = field["time_series"]
    return np.asarray(series["times"]) * 1e6, np.asarray(series["values"]) * scale


def evolve_braket(program: Any, *, c6: float, dt: float = 1e-3) -> Complex:
    """The final state of a Braket AHS program (the IR dict, SI units), under Braket's own
    convention, as its local simulator implements it (tests_upstream/ checks that):

        H/ħ = Σ_k Ω/2 (e^{iφ}|r_k⟩⟨g_k| + h.c.) - Δ Σ_k n_k - Δ_local Σ_k h_k n_k + V

    with φ piecewise constant on its time points. Independent of cosmiq's own conventions,
    so evaluating an export with it tests the export's signs without Braket installed."""
    (drive,) = program["hamiltonian"]["drivingFields"]
    sites = np.asarray(program["setup"]["ahs_register"]["sites"]) * 1e6
    count = len(sites)
    t_amp, amp = _series(drive["amplitude"], 1e-6)
    t_det, det = _series(drive["detuning"], 1e-6)
    t_phase, phase = _series(drive["phase"], 1.0)
    shifts = [
        (*_series(s["magnitude"], 1e-6), np.asarray(s["magnitude"]["pattern"], dtype=float))
        for s in program["hamiltonian"]["localDetuning"]
    ]
    edges = sorted({*t_amp.tolist(), *t_det.tolist(), *t_phase.tolist()})
    for times, _, _ in shifts:
        edges = sorted({*edges, *times.tolist()})
    raising = np.array([[0, 0], [1, 0]], dtype=np.complex128)
    number = np.array([[0, 0], [0, 1]], dtype=np.complex128)

    def on(atom: int, op: Complex) -> Complex:
        out = np.ones((1, 1), dtype=np.complex128)
        for i in range(count):
            out = np.asarray(
                np.kron(out, op if i == atom else np.eye(2, dtype=np.complex128)),
                dtype=np.complex128,
            )
        return out

    def h(t: float) -> Complex:
        k = int(np.clip(np.searchsorted(t_phase, t, side="right") - 1, 0, len(phase) - 1))
        drive_term = float(np.interp(t, t_amp, amp)) / 2 * np.exp(1j * phase[k]) * raising
        total = np.zeros((2**count, 2**count), dtype=np.complex128)
        for i in range(count):
            total += on(i, drive_term + drive_term.conj().T)
            total -= float(np.interp(t, t_det, det)) * on(i, number)
            for times, values, pattern in shifts:
                total -= float(np.interp(t, times, values)) * pattern[i] * on(i, number)
        for i, j in itertools.combinations(range(count), 2):
            distance = float(np.linalg.norm(sites[i] - sites[j]))
            total += c6 / distance**6 * (on(i, number) @ on(j, number))
        return total

    state = np.zeros(2**count, dtype=np.complex128)
    state[0] = 1.0
    for start, stop in itertools.pairwise(edges):
        steps = max(1, math.ceil((stop - start) / dt - 1e-9))
        step = (stop - start) / steps
        for k in range(steps):
            values, vectors = np.linalg.eigh(h(start + (k + 0.5) * step))
            state = vectors @ (np.exp(-1j * values * step) * (vectors.conj().T @ state))
    return state
