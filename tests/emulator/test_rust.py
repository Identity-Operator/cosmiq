"""The `rust` backend (`cosmiq_rs`): the same steps as `torch-kron`, to rounding.

Skipped when the extension isn't installed. Each check compares the native forward run and
reverse sweep with torch-kron's on the same `Steps`: random unitaries uᵢ, a real interaction
diagonal V (from positions), with and without damping, a batch, both schemes."""

import pytest
import torch

from cosmiq.emulator import _adjoint, _rust, _split
from cosmiq.emulator._hamiltonian import interaction_diagonal, occupation_diagonal

pytestmark = pytest.mark.skipif(not _rust.available(), reason="cosmiq_rs is not installed")

C128 = torch.complex128


def _random_u(weights: int, batch: int, cells: int, atoms: int) -> torch.Tensor:
    h = torch.randn(weights, batch, cells, atoms, 2, 2, dtype=C128)
    return torch.linalg.matrix_exp(-1j * (h + h.mH) / 2)


def _runs(atoms: int, scheme: _split.Scheme, n_sub: int, batch: int, damped: bool, seed: int):
    torch.manual_seed(seed)
    u = _random_u(len(scheme.rotation_weights), batch, 3, atoms)
    positions = torch.rand(1, atoms, 2, dtype=torch.float64) * 4 * atoms
    v = interaction_diagonal(positions, 5.4e6) * 1e-2
    damping = occupation_diagonal(torch.rand(atoms)) if damped else None
    psi0 = torch.randn(batch, 1 << atoms, dtype=C128)
    psi0 /= psi0.norm(dim=1, keepdim=True)
    lam = torch.randn(batch, 1 << atoms, dtype=C128)
    out = []
    for backend in (_split.KronBackend(atoms), _rust.RustBackend(atoms)):
        phases = _split.Phases.build(v, 0.01, C128, scheme, damping)
        steps = _split.Steps(backend, u.clone(), phases, n_sub, C128, scheme)
        x = steps.forward(psi0.clone(), 0, steps.count)
        grad_u, pair = _adjoint.adjoint_backward(steps, x.clone(), lam.clone(), True)
        out.append((x, grad_u, pair))
    return out


@pytest.mark.parametrize("atoms", [2, 3, 5, 8, 12, 13, 14, 15])
@pytest.mark.parametrize(
    ("scheme", "n_sub", "batch", "damped"),
    [(_split.STRANG, 1, 1, False), (_split.FOURTH, 2, 2, True)],
)
def test_rust_matches_torch_kron(
    atoms: int, scheme: _split.Scheme, n_sub: int, batch: int, damped: bool
) -> None:
    (xk, gk, pk), (xr, gr, pr) = _runs(atoms, scheme, n_sub, batch, damped, seed=atoms)
    assert (xk - xr).abs().max() < 1e-11
    assert (gk - gr).abs().max() / gk.abs().max() < 1e-10
    assert (pk - pr).abs().max() < 1e-10


def test_rust_partial_ranges_compose() -> None:
    """Steps [0, k) then [k, count) give the whole run (the checkpoint path's marks)."""
    atoms, scheme = 6, _split.FOURTH
    torch.manual_seed(1)
    u = _random_u(len(scheme.rotation_weights), 1, 4, atoms)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 20, 5.4e6) * 1e-2
    steps = _split.Steps(
        _rust.RustBackend(atoms), u, _split.Phases.build(v, 0.01, C128, scheme), 1, C128, scheme
    )
    psi0 = torch.zeros(1, 1 << atoms, dtype=C128)
    psi0[0, 0] = 1.0
    whole = steps.forward(psi0.clone(), 0, steps.count)
    half = steps.forward(steps.forward(psi0.clone(), 0, 7), 7, steps.count)
    assert (whole - half).abs().max() < 1e-13


def test_rust_keeps_no_phase_array() -> None:
    """The native path never materialises the D-sized phase arrays."""
    atoms, scheme = 10, _split.FOURTH
    u = _random_u(len(scheme.rotation_weights), 1, 2, atoms)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 30, 5.4e6) * 1e-2
    phases = _split.Phases.build(v, 0.01, C128, scheme)
    steps = _split.Steps(_rust.RustBackend(atoms), u, phases, 1, C128, scheme)
    psi0 = torch.zeros(1, 1 << atoms, dtype=C128)
    psi0[0, 0] = 1.0
    state = steps.forward(psi0, 0, steps.count)
    _adjoint.adjoint_backward(steps, state.clone(), torch.ones_like(state), True)
    assert phases._arrays is None


# --- the native paths beyond split's steps ---------------------------------------------------


def _problem(atoms: int, grad: bool):  # type: ignore[no-untyped-def]
    import cosmiq as cq
    from cosmiq.devices import get

    det = torch.tensor([-12.0, -3.0, 8.0, 14.0], dtype=torch.float64, requires_grad=grad)
    drive = cq.GlobalDrive(
        cq.pwl([0.0, 0.1, 0.4, 0.5], [0.0, 9.0, 9.0, 0.0]), cq.pwl([0.0, 0.2, 0.3, 0.5], det)
    )
    register = cq.Register.chain(atoms, 6.0)
    return cq.Schedule.from_drive(register, drive), det, get("cosmiq-ref-1")


def _with_and_without(monkeypatch: pytest.MonkeyPatch, run):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("COSMIQ_RUST", "0")
    slow = run()
    monkeypatch.setenv("COSMIQ_RUST", "1")
    fast = run()
    return slow, fast


@pytest.mark.parametrize("atoms", [2, 3, 4])
def test_native_dense_matches_matrix_exp(monkeypatch: pytest.MonkeyPatch, atoms: int) -> None:
    """method="dense" (auto at N <= N_DENSE): eigh + Daleckii-Krein against matrix_exp."""
    import cosmiq as cq
    from cosmiq.emulator import density

    def run():  # type: ignore[no-untyped-def]
        schedule, det, spec = _problem(atoms, True)
        r = cq.Emulator(method="dense").run(schedule, observables=[density()], spec=spec)
        d = r.expectations["density"][0]
        d.sum().backward()
        return d.detach(), det.grad

    (d0, g0), (d1, g1) = _with_and_without(monkeypatch, run)
    assert (d0 - d1).abs().max() < 1e-12
    assert (g0 - g1).abs().max() < 1e-11 * max(1.0, float(g0.abs().max()))


@pytest.mark.parametrize("atoms", [3, 6])
def test_native_density_matrix_matches(monkeypatch: pytest.MonkeyPatch, atoms: int) -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    def run():  # type: ignore[no-untyped-def]
        schedule, _, spec = _problem(atoms, False)
        emulator = cq.Emulator(method="density_matrix")
        r = emulator.run(schedule, observables=[density()], spec=spec, noise="device", seed=3)
        return r.expectations["density"][0]

    slow, fast = _with_and_without(monkeypatch, run)
    assert (slow - fast).abs().max() < 1e-11


@pytest.mark.parametrize("noise", ["device", "hardware"])
def test_native_noisy_split_matches(monkeypatch: pytest.MonkeyPatch, noise: str) -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    def run():  # type: ignore[no-untyped-def]
        schedule, _, spec = _problem(5, False)
        r = cq.Emulator().run(
            schedule, observables=[density()], spec=spec, noise=noise, trajectories=8, seed=2
        )
        return r.expectations["density"][0]

    slow, fast = _with_and_without(monkeypatch, run)
    assert (slow - fast).abs().max() < 1e-11


def test_native_u_is_bitwise_the_closed_form() -> None:
    torch.manual_seed(0)
    omega = torch.randn(2, 5, 3, dtype=torch.float64) * 20
    detuning = torch.randn(2, 5, 3, dtype=torch.float64) * 20
    phase = torch.randn(2, 5, dtype=torch.float64)
    detuning[0, 0] = 0.0
    omega[0, 0] = 0.0
    taus = [0.002 * w for w in _split.FOURTH.rotation_weights]
    reference = _split._u_piece(omega, phase, detuning, 0.002, _split.FOURTH)
    assert torch.equal(_rust.scheme_u(omega, phase, detuning, taus), reference)
    inputs = [t.clone().requires_grad_() for t in (omega, phase, detuning)]
    g = torch.randn_like(reference)
    want = torch.autograd.grad(
        (_split._u_piece(*inputs, 0.002, _split.FOURTH) * g.conj()).real.sum(), inputs
    )
    inputs2 = [t.clone().requires_grad_() for t in (omega, phase, detuning)]
    got = torch.autograd.grad((_rust.TrackedU.apply(*inputs2, taus) * g.conj()).real.sum(), inputs2)
    for a, b in zip(want, got, strict=True):
        assert (a - b).abs().max() < 1e-12


def test_reuse_control_reuses_then_validates_again() -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    emulator = cq.Emulator(method="split", reuse_control=2)
    reused = []
    for _ in range(5):
        schedule, _, spec = _problem(5, True)
        r = emulator.run(schedule, observables=[density()], spec=spec)
        r.expectations["density"][0].sum().backward()
        reused.append(any("reuse_control=2" in note for note in r.report.notes))
    # validated, reused twice, validated again, reused
    assert reused == [False, True, True, False, True]
    with pytest.raises(cq.FormatError):
        cq.Emulator(reuse_control=-1)
