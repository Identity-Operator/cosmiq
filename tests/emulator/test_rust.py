"""The `rust` backend (`cosmiq._rs`): the same steps as `torch-kron`, to rounding.

Each check compares the native forward run and reverse sweep with torch-kron's on the same
`Steps`: random unitaries uᵢ, a real interaction diagonal V (from positions), with and without
damping, a batch, both schemes. Then the front end's paths that take the engine (dense,
density_matrix, noise, blockade) against backend="torch-kron", and the boundary's checks."""

from typing import Any

import numpy as np
import pytest
import torch

from cosmiq import _rs
from cosmiq.emulator import _adjoint, _engine, _rust, _split
from cosmiq.emulator._hamiltonian import interaction_diagonal, occupation_diagonal
from emulator import _libm

C128 = torch.complex128


Run = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _random_u(weights: int, batch: int, cells: int, atoms: int) -> torch.Tensor:
    h = torch.randn(weights, batch, cells, atoms, 2, 2, dtype=C128)
    u: torch.Tensor = torch.linalg.matrix_exp(-1j * (h + h.mH) / 2)
    return u


def _runs(
    atoms: int, scheme: _split.Scheme, n_sub: int, batch: int, damped: bool, seed: int
) -> list[Run]:
    torch.manual_seed(seed)
    u = _random_u(len(scheme.rotation_weights), batch, 3, atoms)
    positions = torch.rand(1, atoms, 2, dtype=torch.float64) * 4 * atoms
    v = interaction_diagonal(positions, 5.4e6) * 1e-2
    damping = occupation_diagonal(torch.rand(atoms)) if damped else None
    psi0 = torch.randn(batch, 1 << atoms, dtype=C128)
    psi0 /= psi0.norm(dim=1, keepdim=True)
    lam = torch.randn(batch, 1 << atoms, dtype=C128)
    out: list[Run] = []
    for backend in (_split.KronBackend(atoms), _rust.RustBackend(atoms)):
        phases = _split.Phases.build(v, 0.01, C128, scheme, damping)
        steps = _split.Steps(backend, u.clone(), phases, n_sub, C128, scheme)
        x = steps.forward(psi0.clone(), 0, steps.count)
        grad_u, pair = _adjoint.adjoint_backward(steps, x.clone(), lam.clone(), True)
        assert grad_u is not None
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


def _with_and_without(run: Any) -> tuple[Any, Any]:
    """run(backend) on torch-kron, then on the default (the engine on the CPU)."""
    return run("torch-kron"), run("auto")


def _backend(result: Any) -> str | None:
    info = result.report.infos[0]
    assert info is not None
    return str(info.backend) if info.backend is not None else None


@pytest.mark.parametrize("atoms", [2, 3, 4])
def test_native_dense_matches_matrix_exp(atoms: int) -> None:
    """method="dense" (auto at N <= N_DENSE): eigh + Daleckii-Krein against matrix_exp."""
    import cosmiq as cq
    from cosmiq.emulator import density

    def run(backend: str) -> Any:
        schedule, det, spec = _problem(atoms, True)
        emulator = cq.Emulator(method="dense", backend=backend)  # type: ignore[arg-type]
        r = emulator.run(schedule, observables=[density()], spec=spec)
        assert _backend(r) == ("rust" if backend == "auto" else None)
        d = r.expectations["density"][0]
        d.sum().backward()  # type: ignore[no-untyped-call]
        return d.detach(), det.grad

    (d0, g0), (d1, g1) = _with_and_without(run)
    assert (d0 - d1).abs().max() < 1e-12
    assert (g0 - g1).abs().max() < 1e-11 * max(1.0, float(g0.abs().max()))


@pytest.mark.parametrize("atoms", [3, 6])
def test_native_density_matrix_matches(atoms: int) -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    def run(backend: str) -> Any:
        schedule, _, spec = _problem(atoms, False)
        emulator = cq.Emulator(method="density_matrix", backend=backend)  # type: ignore[arg-type]
        r = emulator.run(schedule, observables=[density()], spec=spec, noise="device", seed=3)
        assert _backend(r) == ("rust" if backend == "auto" else "torch-kron")
        return r.expectations["density"][0]

    slow, fast = _with_and_without(run)
    assert (slow - fast).abs().max() < 1e-11


@pytest.mark.parametrize("noise", ["device", "hardware"])
def test_native_noisy_split_matches(noise: Any) -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    def run(backend: str) -> Any:
        schedule, _, spec = _problem(5, False)
        r = cq.Emulator(method="split", backend=backend).run(  # type: ignore[arg-type]
            schedule, observables=[density()], spec=spec, noise=noise, trajectories=8, seed=2
        )
        assert {i.backend for i in r.report.infos if i is not None} == {
            "rust" if backend == "auto" else "torch-kron"
        }
        return r.expectations["density"][0]

    slow, fast = _with_and_without(run)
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
    native = _rust.scheme_u(omega, phase, detuning, taus)
    # uᵢ's angles: √s (`_cos_sinc`), φ and Δτ/2. Where torch's cos and sin are the C library's
    # there, as the engine's are, uᵢ is the engine's bit for bit; where they aren't (macOS on
    # arm64), its entries (each at most 1) agree to a few roundings.
    roots = [((omega**2 + detuning**2) / 4 * t**2).sqrt() for t in taus]
    angles = torch.cat([a.reshape(-1) for a in [*roots, phase, *(detuning / 2 * t for t in taus)]])
    if _libm.trig_is_libm(angles):
        assert torch.equal(native, reference)
    else:
        assert float((native - reference).abs().max()) <= 8 * torch.finfo(torch.float64).eps
    inputs = [t.clone().requires_grad_() for t in (omega, phase, detuning)]
    g = torch.randn_like(reference)
    want = torch.autograd.grad(
        (
            _split._u_piece(inputs[0], inputs[1], inputs[2], 0.002, _split.FOURTH) * g.conj()
        ).real.sum(),
        inputs,
    )
    inputs2 = [t.clone().requires_grad_() for t in (omega, phase, detuning)]
    tracked = _rust.TrackedU.apply(*inputs2, taus)
    got = torch.autograd.grad((tracked * g.conj()).real.sum(), inputs2)
    for a, b in zip(want, got, strict=True):
        assert (a - b).abs().max() < 1e-12
    # one phase row for every batch row: its cotangent is summed over the batch
    one = [t.clone().requires_grad_() for t in (omega, phase[:1], detuning)]
    (want_ph,) = torch.autograd.grad(
        (_split._u_piece(one[0], one[1], one[2], 0.002, _split.FOURTH) * g.conj()).real.sum(),
        one[1],
    )
    one2 = [t.clone().requires_grad_() for t in (omega, phase[:1], detuning)]
    tracked = _rust.TrackedU.apply(*one2, taus)
    (got_ph,) = torch.autograd.grad((tracked * g.conj()).real.sum(), one2[1])
    assert got_ph.shape == (1, 5)
    assert (want_ph - got_ph).abs().max() < 1e-12


@pytest.mark.parametrize(("atoms", "weighted"), [(7, False), (7, True), (18, True)])
def test_native_blockade_matches_torch(atoms: int, weighted: bool) -> None:
    """The blockade fast mode's cells, forward and gradient, against the torch path (and with
    every cell's input kept, or rebuilt by the exact reverse step); 18 atoms is above blk.rs's
    parallel threshold (2^12 rows)."""
    from cosmiq.emulator import _blockade, _rust_blockade

    pos = np.array([(4.8 * i, 0.0) for i in range(atoms)], dtype=np.float64)
    weights: Any = None
    dloc: Any = None
    if weighted and atoms == 7:
        weights = [1.0, 0.5, 1.0, 0.7, 1.0, 0.9, 1.0]
        dloc = [0.0, -10.0, 0.0, 0.0, -2.0, 0.0, 3.0]
    elif weighted:
        rng = np.random.default_rng(atoms)
        weights, dloc = rng.uniform(0.5, 1.0, atoms), rng.uniform(-10.0, 3.0, atoms)
    geometry = _blockade.Geometry(pos, pos, 4.8, 4.8, 5420158.53, dloc=dloc, weights=weights)
    sub = _blockade.Subspace(geometry)
    assert (sub.d1 >= 1 << 12) == (atoms == 18)
    torch.manual_seed(5)
    om0 = (torch.rand(6, dtype=torch.float64) * 8).requires_grad_()
    de0 = (torch.randn(6, dtype=torch.float64) * 20).requires_grad_()
    g = torch.randn(sub.d1, dtype=C128)
    out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for native in (False, True):
        om, de = om0.detach().clone().requires_grad_(), de0.detach().clone().requires_grad_()
        chi = _blockade.evolve(sub, om, de, 0.02, kicks={2: 0.3}, checkpointed=True, native=native)
        (chi * g.conj()).real.sum().backward()  # type: ignore[no-untyped-call]
        assert om.grad is not None
        assert de.grad is not None
        out.append((chi.detach(), om.grad, de.grad))
    for a, b in zip(out[0], out[1], strict=True):
        assert (a - b).abs().max() < 1e-11 * max(1.0, float(a.abs().max()))
    saved = _rust_blockade.STATES_BYTES
    try:
        _rust_blockade.STATES_BYTES = 0  # rebuilt by the reverse step
        om, de = om0.detach().clone().requires_grad_(), de0.detach().clone().requires_grad_()
        chi = _blockade.evolve(sub, om, de, 0.02, kicks={2: 0.3}, checkpointed=True)
        (chi * g.conj()).real.sum().backward()  # type: ignore[no-untyped-call]
    finally:
        _rust_blockade.STATES_BYTES = saved
    assert om.grad is not None
    assert (om.grad - out[1][1]).abs().max() < 1e-9 * max(1.0, float(out[1][1].abs().max()))


def test_native_blockade_second_order_is_torchs() -> None:
    """A gradient of the gradient (create_graph) through the native cells: their backward runs
    torch's checkpointed path then, so it is differentiable again, with torch's values."""
    from cosmiq.emulator import _blockade

    pos = np.array([(4.8 * i, 0.0) for i in range(5)], dtype=np.float64)
    sub = _blockade.Subspace(_blockade.Geometry(pos, pos, 4.8, 4.8, 5420158.53))
    torch.manual_seed(6)
    om0 = torch.rand(4, dtype=torch.float64) * 8
    de0 = torch.randn(4, dtype=torch.float64) * 20
    g = torch.randn(sub.d1, dtype=C128)
    out = []
    for native in (False, True):
        om, de = om0.clone().requires_grad_(), de0.clone().requires_grad_()
        chi = _blockade.evolve(sub, om, de, 0.02, checkpointed=True, native=native)
        (first,) = torch.autograd.grad((chi * g.conj()).real.sum(), om, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), de)
        out.append((first.detach(), second))
    for a, b in zip(out[0], out[1], strict=True):
        assert (a - b).abs().max() < 1e-11 * max(1.0, float(a.abs().max()))
    # the omega-only gradient: deff's cotangent isn't asked for
    om = om0.clone().requires_grad_()
    chi = _blockade.evolve(sub, om, de0, 0.02, checkpointed=True, native=True)
    (first,) = torch.autograd.grad((chi * g.conj()).real.sum(), om, create_graph=True)
    first = first.detach()
    assert (first - out[0][0]).abs().max() < 1e-11 * max(1.0, float(first.abs().max()))


def test_threads_follow_torch() -> None:
    """The engine's calls run at torch's count: the same split result at 1 and at 4."""
    atoms, scheme = 15, _split.STRANG
    torch.manual_seed(3)
    u = _random_u(len(scheme.rotation_weights), 1, 2, atoms)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 40, 5.4e6) * 1e-2
    psi0 = torch.randn(1, 1 << atoms, dtype=C128)
    lam = torch.randn(1, 1 << atoms, dtype=C128)
    saved = torch.get_num_threads()
    out: list[Run] = []
    try:
        for k in (1, 4):
            torch.set_num_threads(k)
            phases = _split.Phases.build(v, 0.01, C128, scheme)
            steps = _split.Steps(_rust.RustBackend(atoms), u.clone(), phases, 1, C128, scheme)
            x = steps.forward(psi0.clone(), 0, steps.count)
            grad_u, pair = _adjoint.adjoint_backward(steps, x.clone(), lam.clone(), True)
            assert grad_u is not None
            out.append((x, grad_u, pair))
    finally:
        torch.set_num_threads(saved)
    for a, b in zip(out[0], out[1], strict=True):
        assert torch.equal(a, b)


def test_scalar_path_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSMIQ_RUST_SCALAR=1 (the portable kernels) against the CPU's own (AVX-512 or AVX2 where
    it has them), on a forward run and a reverse sweep."""
    runs: list[Run] = []
    for scalar in ("1", "0"):
        monkeypatch.setenv("COSMIQ_RUST_SCALAR", scalar)
        runs.append(_runs(9, _split.FOURTH, 1, 2, True, seed=4)[1])
    assert _rs.isa_name() in ("avx512", "avx2+fma", "scalar")
    for a, b in zip(runs[0], runs[1], strict=True):
        assert (a - b).abs().max() < 1e-12


def test_boundary_checks_every_array() -> None:
    """A wrong length, dtype or layout is refused before the engine runs."""
    n, b = 3, 1
    d = 1 << n
    x = np.zeros(b * d, dtype=np.complex128)
    u = np.zeros(4 * n, dtype=np.complex128)
    j = np.zeros(n * n)
    args = (n, 1, b, 1, [0], [0], 0, 0, 1, u, [0.1], j, 1, None, 0, 1)
    _rs.forward(x, *args)
    with pytest.raises(ValueError, match="x has 7 elements, expected 8"):
        _rs.forward(x[:7], *args)
    with pytest.raises(ValueError, match="not C-contiguous"):
        _rs.forward(np.zeros(2 * b * d, dtype=np.complex128)[::2], *args)
    with pytest.raises(ValueError, match="not C-contiguous"):  # Fortran order: transposed
        _rs.forward(np.zeros((2, b * d // 2), dtype=np.complex128).T, *args)
    with pytest.raises(ValueError, match="not C-contiguous"):  # read-only arguments too
        _rs.forward(x, *args[:9], np.zeros((2 * n, 2), dtype=np.complex128).T, *args[10:])
    with pytest.raises(TypeError):
        _rs.forward(np.zeros(b * d), *args)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of range"):
        _rs.forward(x, n, 1, b, 1, [1], [0], 0, 0, 1, u, [0.1], j, 1, None, 0, 1)
    with pytest.raises(ValueError, match="steps"):
        _rs.forward(x, *args[:-1], 5)
    with pytest.raises(ValueError, match="u has"):
        _rs.forward(x, n, 1, b, 1, [0], [0], 0, 0, 1, u[:-1], [0.1], j, 1, None, 0, 1)


def test_backend_rust_is_cpu_and_double_only() -> None:
    import cosmiq as cq
    from cosmiq.emulator import density

    schedule, _, spec = _problem(3, False)
    with pytest.raises(cq.FormatError, match="complex128 only"):
        cq.Emulator(backend="rust", precision="single").run(
            schedule, observables=[density()], spec=spec
        )
    r = cq.Emulator(method="split", backend="rust").run(
        schedule, observables=[density()], spec=spec
    )
    assert _backend(r) == "rust"
    with pytest.raises(cq.FormatError, match="runs on the CPU"):
        _engine.check_rust_device("rust", torch.device("cuda"))
    _engine.check_rust_device("auto", torch.device("cuda"))


def test_one_atom_split_gradient_takes_torchs_sweep() -> None:
    """A single atom (D = 2) is below the engine's kernels: the rust backend's steps run
    torch's, forward and reverse, with torch-kron's values."""
    import cosmiq as cq
    from cosmiq.emulator import density

    def run(backend: str) -> Any:
        schedule, det, spec = _problem(1, True)
        emulator = cq.Emulator(method="split", backend=backend)  # type: ignore[arg-type]
        r = emulator.run(schedule, observables=[density()], spec=spec)
        d = r.expectations["density"][0]
        d.sum().backward()  # type: ignore[no-untyped-call]
        return d.detach(), det.grad

    (d0, g0), (d1, g1) = _with_and_without(run)
    assert (d0 - d1).abs().max() < 1e-12
    assert g0 is not None
    assert g1 is not None
    assert (g0 - g1).abs().max() < 1e-10


def test_native_forward_takes_a_strided_state() -> None:
    """A non-contiguous state is copied, run, and returned (the caller keeps the result)."""
    atoms, scheme = 4, _split.FOURTH
    torch.manual_seed(2)
    u = _random_u(len(scheme.rotation_weights), 2, 2, atoms)
    v = interaction_diagonal(torch.rand(1, atoms, 2, dtype=torch.float64) * 20, 5.4e6) * 1e-2
    steps = _split.Steps(
        _rust.RustBackend(atoms), u, _split.Phases.build(v, 0.01, C128, scheme), 1, C128, scheme
    )
    psi = torch.randn(1 << atoms, 2, dtype=C128).T  # [2, D], strided
    assert not psi.is_contiguous()
    got = _rust.forward(steps, psi, 0, steps.count)
    want = _rust.forward(steps, psi.contiguous(), 0, steps.count)
    assert torch.equal(got, want)
