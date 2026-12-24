"""`method="density_matrix"` (Stage 6a, contracts §A1): rho(T) of the Lindblad equation for the
cell model, with `Problem.channels` (T2's relaxation and dephasing, and losses during the
sequence) exact, for N ≤ `MAX_ATOMS` atoms (gradients N ≤ `GRADIENT_ATOMS`), in complex128.

**The representation.** rho is held row-major as [R, D²]: a state of 2N "atoms", the N ket bits
(atom 0 the most significant) and then the N bra bits. With row-major vec,
(U ⊗ Ū)·vec(rho) = vec(U·rho·U†), so a rotation layer U = ⊗uᵢ is the 2N-atom product layer
(⊗uᵢ) ⊗ (⊗ūᵢ): u [..., 2N, 2, 2] holds uᵢ for the first N entries and conj(uᵢ) for the last N,
and the existing `KronBackend(2N)` or `RefBackend(2N)` applies it. The interaction phase of
weight c is e^{-icτ·(V(a) - V(b))} on entry (a, b): a [1, D²] array built by `phase_factor`
from the float64 V(a) - V(b). Rows share it, except under T1's position jitter (per-row
positions), when each row is evolved alone with its own.

**The scheme,** per substep of length τ:

    rho ← D(τ/2) ∘ U_Strang(τ) ∘ D(τ/2)

symmetric, so second order. U_Strang is split's Strang step on the 2N-atom state,
P½·layer·P½. D(t) is the exact product over atoms of the single-atom channel (`_contracts`):
on the bit pair (ket i, bra i), rho_rr → e^{-Γ₁t}·rho_rr, rho_gg → rho_gg + (1 - e^{-Γ₁t})·rho_rr,
and rho_gr, rho_rg → e^{-(Γ₁/2 + Γ_φ)t}·rho_gr (`Channel`). Inside a cell the neighbouring
halves merge, D(τ/2)·D(τ/2) = D(τ) (the channel is a semigroup), so a cell is D(τ/2), then
per substep U_Strang(τ) and D(τ), the last one D(τ/2). After a cell's last step come its
losses (`Channels.loss_cell`): K₀ = |g⟩⟨g|, K₁ = |g⟩⟨r| on the atom, in increasing atom
order. Only Strang: order 4 is refused, which keeps the phase memory at one weight (1/2: the
two halves of a substep sit on either side of its rotation layer, between channels, so they
don't merge).

**Error control** is split's (`_split.control`), on the full problem, channels and losses
included: Richardson on the Hilbert-Schmidt norm ‖rho_c - rho_n‖ of every row (`row_norms` of the
flattened rho), with the rounding term of 2N atoms. The trace norm is checked in the tests.

**Gradients** (N ≤ `GRADIENT_ATOMS`): Ω, φ and Δ (through uᵢ) and ψ₀ (through
rho₀ = |ψ₀⟩⟨ψ₀|) are differentiable. On `rust` (`_rust_density`), the engine's adjoint: rho kept
at each cell's start and rho(T), rho run back over each cell beside the exact adjoint of each
step (`gradient_mode` "adjoint"; a second-order gradient takes the torch path); the error
control's probes keep those checkpoints, so the run at the chosen n_sub isn't repeated. On
torch-kron and torch-ref, plain autograd through the same steps, written out of place, each
cell under `torch.utils.checkpoint` (its input rho kept, its steps recomputed in the backward
pass; "autograd").
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from cosmiq._errors import STRICT, Accepted, FormatError, Gate, refuse
from cosmiq.emulator import _kron, _split
from cosmiq.emulator._contracts import EngineInfo, EngineOptions, Problem
from cosmiq.emulator._hamiltonian import interaction_diagonal, phase_factor

if TYPE_CHECKING:
    from cosmiq.emulator._rust_density import Kept

MAX_ATOMS = 12
"""The most atoms a forward run takes: rho is 268 MB a row at 12 (contracts §A1)."""
GRADIENT_ATOMS = 10
"""The most atoms a gradient run takes: rho is 16 MB a row at 10, and the gradient keeps one per
cell (contracts §A1)."""
DTYPE = torch.complex128
"""The only precision: complex64 is untested, so it's refused."""

Factors = list[tuple[int, float, float]]
"""Per atom with a channel: (atom, e^{-Γ₁t}, e^{-(Γ₁/2 + Γ_φ)t}) for one length of time t."""


def check_options(options: EngineOptions) -> None:
    """FormatError for the options `density_matrix` doesn't take (contracts §A1)."""
    if options.method != "density_matrix":
        return
    if options.backend == "triton":
        why = (
            "method='density_matrix' runs on torch: backend='triton' is refused; fix:"
            " backend='auto', 'torch-kron' or 'torch-ref'"
        )
        refuse("DM_OPTIONS", why=why)
    if options.precision == "single":
        refuse("DM_C64")
    if options.order == 4:
        refuse(
            "DM_OPTIONS",
            why="method='density_matrix' steps by Strang only (order 2): order=4 is refused",
        )
    if options.gradient not in ("auto", "none"):
        why = (
            "method='density_matrix' differentiates by its own adjoint (rust) or by autograd,"
            f" checkpointed per cell: gradient={options.gradient!r} is refused; fix:"
            " gradient='auto' or 'none'"
        )
        refuse("DM_OPTIONS", why=why)


def check_problem(problem: Problem, grad: bool, gate: Accepted = STRICT) -> None:
    """FormatError for a problem `density_matrix` refuses: too many atoms (forward or
    gradient, `check_size`, unless `gate` accepts the code), or the state vector's damping and
    callback in place of `channels`."""
    check_size(problem.n_atoms, grad, gate)
    if problem.open:
        raise FormatError(
            "method='density_matrix' takes T2 and losses as Problem.channels, not damping or a"
            " per-cell callback (the state vector's forms)"
        )


def check_size(atoms: int, grad: bool, gate: Gate = STRICT) -> None:
    """FormatError above `MAX_ATOMS`, or above `GRADIENT_ATOMS` with a gradient: the front
    end and `memory_estimate` call it before they size any chunk, so that a run too large
    always meets this error, never a MemoryError (contracts §A1). Each is a `gate.hit`
    (6c-2): under `unverified=` the front end's `Checks` records it, and the engine's `Accepted`
    lets through only what the front end recorded (DM_GRAD_SIZE since 6c-2's follow-up fixed the
    gradient's memory estimate)."""
    if atoms > MAX_ATOMS:
        gate.hit("DM_SIZE", limit=MAX_ATOMS, mib=_matrix_bytes(MAX_ATOMS) / 2**20, atoms=atoms)
    if grad and atoms > GRADIENT_ATOMS:
        why = (
            f"; this problem has {atoms}, with inputs that require grad; fix: run it forward"
            " (torch.no_grad()), or with fewer atoms"
        )
        gate.hit("DM_GRAD_SIZE", limit=GRADIENT_ATOMS, why=why)


def populations(state: torch.Tensor) -> torch.Tensor:
    """diag(rho) of every row, [B, D] float64 (its own memory), from rho(T) [B, D²]: what the
    observables and the shots read, as they read |ψ|²."""
    batch, square = state.shape
    size = 1 << ((square.bit_length() - 1) // 2)
    diagonal = state.reshape(batch, size, size).diagonal(dim1=1, dim2=2)
    return diagonal.real.to(torch.float64).contiguous()


def mark(state: torch.Tensor, info: EngineInfo, mode: str = "autograd") -> torch.Tensor:
    """`state`, unchanged, whose backward pass records `gradient_mode = mode` in `info`
    ("autograd" for a second-order one, which takes the torch path whatever `mode` is)."""
    marked: torch.Tensor = _Mark.apply(state, info, mode)  # type: ignore[no-untyped-call,unused-ignore]
    return marked


class _Mark(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, state: torch.Tensor, info: EngineInfo, mode: str) -> torch.Tensor:  # type: ignore[override,unused-ignore]
        ctx.info, ctx.mode = info, mode
        return state.view_as(state)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # type: ignore[override,unused-ignore]
        ctx.info.gradient_mode = "autograd" if torch.is_grad_enabled() else ctx.mode
        return grad, None, None


class Channel:
    """D(t) on [R, D²], for one t: every atom's decay at once, as one multiplicative table, then
    each relaxing atom's transfer of its rr entries into gg. With mᵢ = (1, c, c, e) on
    (gg, gr, rg, rr) of atom i (e = e^{-Γ₁t}, c = e^{-(Γ₁/2 + Γ_φ)t}), the table is Πᵢ mᵢ, and
    after it the transfer adds (e^{Γ₁t} - 1)·rr to gg, so that each atom gets
    rho_gg + (1 - e)·rho_rr; the atoms' channels commute. The table's smallest entry that a
    transfer reads, rr on every relaxing atom, is Πᵢ eᵢ = e^{-ΣΓ₁t}: atoms are tabled while that
    sum stays within `EXPLICIT`, and the rest are applied one by one instead (`damp_`, `damp`),
    so that no product underflows before its transfer scales it back."""

    def __init__(self, problem: Problem, t: float) -> None:
        atoms = problem.n_atoms
        self.atoms = atoms
        self.explicit: Factors = []
        tabled: list[tuple[int, float, float]] = []  # (atom, log c, log e)
        self.transfers: list[tuple[int, float]] = []
        total = 0.0  # Σ Γ₁t over the tabled atoms: -log of the table's rr…rr entry
        channels = problem.channels
        if channels is not None:
            for i, (relax, dephase) in enumerate(
                zip(channels.relaxation.tolist(), channels.dephasing.tolist(), strict=True)
            ):
                coherence = -(relax / 2 + dephase) * t
                if total + relax * t > EXPLICIT:
                    self.explicit.append((i, math.exp(-relax * t), math.exp(coherence)))
                elif relax > 0 or dephase > 0:
                    tabled.append((i, coherence, -relax * t))
                    total += relax * t
                    if relax > 0:
                        self.transfers.append((i, math.expm1(relax * t)))
        self.mask = None if not tabled else _table(tabled, atoms, problem.omega.device)
        """[1, D²] float64, Πᵢ mᵢ, or None."""

    def apply_(self, x: torch.Tensor) -> None:
        """In place."""
        if self.mask is not None:
            x.mul_(self.mask)
        for i, weight in self.transfers:
            gg, _, _, rr = _views(x, self.atoms, i)
            gg.add_(rr, alpha=weight)
        damp_(x, self.atoms, self.explicit)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Out of place (autograd)."""
        if self.mask is not None:
            x = x * self.mask
        for i, weight in self.transfers:
            y = x.clone()
            _views(y, self.atoms, i)[0].add_(_views(x, self.atoms, i)[3], alpha=weight)
            x = y
        return damp(x, self.atoms, self.explicit)


EXPLICIT = 700.0
"""The most Σ Γ₁t over the tabled atoms (`Channel`): beyond it e^{-ΣΓ₁t} nears float64's
underflow (about e^{-708}), so the atom that would pass it goes atom by atom instead."""


def _table(
    tabled: list[tuple[int, float, float]], atoms: int, device: torch.device
) -> torch.Tensor:
    """Πᵢ mᵢ(aᵢ, bᵢ) over the entries (a, b) of rho, [1, D²] float64: the exponential of
    Σᵢ (aᵢ + bᵢ)·log c + aᵢbᵢ·(log e - 2 log c), one GEMM of the bits."""
    size = 1 << atoms
    index = torch.arange(size, device=device)
    shifts = torch.arange(atoms - 1, -1, -1, device=device)
    bits = ((index[:, None] >> shifts) & 1).to(torch.float64)  # [D, N], atom 0 first
    alpha = torch.zeros(atoms, dtype=torch.float64, device=device)
    beta = torch.zeros(atoms, dtype=torch.float64, device=device)
    for i, log_c, log_e in tabled:
        alpha[i], beta[i] = log_c, log_e - 2 * log_c
    single = bits @ alpha
    logs = (bits * beta) @ bits.T
    logs += single[:, None]
    logs += single[None, :]
    return logs.exp_().reshape(1, -1)


def _views(x: torch.Tensor, atoms: int, i: int) -> tuple[torch.Tensor, ...]:
    """(gg, gr, rg, rr): the entries of [R, D²] with ket bit i and bra bit i as named, each
    [R, A, M, A, M] (A = 2^i, M = 2^(N-1-i))."""
    above, below = 1 << i, 1 << (atoms - 1 - i)
    v = x.view(x.shape[0], above, 2, below, above, 2, below)
    return (
        v[:, :, 0, :, :, 0, :],
        v[:, :, 0, :, :, 1, :],
        v[:, :, 1, :, :, 0, :],
        v[:, :, 1, :, :, 1, :],
    )


def damp_(x: torch.Tensor, atoms: int, channel: Factors) -> None:
    """The channels of `channel` on x [R, D²], atom by atom, in place."""
    for i, keep, coherence in channel:
        gg, gr, rg, rr = _views(x, atoms, i)
        gg.add_(rr, alpha=1.0 - keep)
        rr.mul_(keep)
        gr.mul_(coherence)
        rg.mul_(coherence)


def damp(x: torch.Tensor, atoms: int, channel: Factors) -> torch.Tensor:
    """The channels of `channel` on x [R, D²], atom by atom, out of place (autograd)."""
    rows = x.shape[0]
    for i, keep, coherence in channel:
        gg, gr, rg, rr = _views(x, atoms, i)
        ket_g = torch.stack([gg + (1.0 - keep) * rr, coherence * gr], 4)
        ket_r = torch.stack([coherence * rg, keep * rr], 4)
        x = torch.stack([ket_g, ket_r], 2).reshape(rows, -1)
    return x


def _lost(i: int) -> Factors:
    """The loss channel K₀ = |g⟩⟨g|, K₁ = |g⟩⟨r| on atom i: D with e^{-Γ₁t} = 0 and no
    coherence left."""
    return [(i, 0.0, 0.0)]


def kron_rotate(
    x: torch.Tensor, mats: list[torch.Tensor], plan: list[tuple[int, int]]
) -> torch.Tensor:
    """(⊗_g M_g)·x for x [R, D], out of place: `_kron.Cyclic`'s GEMMs, which autograd
    differentiates."""
    rows, size = x.shape
    for g in range(len(plan) - 1, -1, -1):
        k = 1 << plan[g][1]
        x = torch.bmm(mats[g], x.view(rows, size // k, k).transpose(1, 2)).reshape(rows, size)
    return x


class Density:
    """One problem's rho evolution at any n_sub: forward in place (`run`), or with autograd
    (`tracked`)."""

    def __init__(self, problem: Problem, backend: str, *, grad: bool = False) -> None:
        self.problem = problem
        self.atoms = atoms = problem.n_atoms
        self.backend: _split.Backend = (
            _split.RefBackend(2 * atoms)
            if backend == "torch-ref"
            else _split.KronBackend(2 * atoms)
        )
        self.native = backend == "rust"
        """The `rust` engine runs the forward pass and the gradient's adjoint (and builds uᵢ);
        torch-kron's operands serve a second-order gradient's autograd path."""
        self.gradient_mode = "adjoint" if self.native else "autograd"
        """What a backward pass through `tracked` runs (`mark`)."""
        self.keeps = grad and self.native
        """A gradient run on `rust`: each `run` (an error-control probe) keeps the adjoint's
        checkpoints, in one buffer, so that `tracked` at the last probe's n_sub reuses that run
        instead of repeating it."""
        self.kept: Kept | None = None
        """The last probe's (n_sub, rho(T), checkpoints), when `keeps`."""
        self.v = interaction_diagonal(problem.positions, problem.c6)
        """[P, D] float64: V per row of positions."""
        channels = problem.channels
        lost = None if channels is None else channels.loss_cell
        self.loss_cell = None if lost is None else lost.cpu()
        """[B, N] int64 on the CPU, or None."""

    @property
    def shared(self) -> bool:
        """True when every row has the same positions, so the same phases."""
        return self.v.shape[0] == 1

    def half_phase(self, p: int, tau: float) -> torch.Tensor:
        """e^{-i·(τ/2)·(V(a) - V(b))}, [1, D²] complex128, for positions row p."""
        v = self.v[p]
        difference = (v[:, None] - v[None, :]).reshape(1, -1)
        return phase_factor(difference, 0.5 * tau, DTYPE)

    def u(self, tau: float, *, tracked: bool) -> torch.Tensor:
        """[B, n_t, 2N, 2, 2]: each cell's uᵢ, then conj(uᵢ), for the 2N-atom layer."""
        p = self.problem
        build = _split.tracked_scheme_u if tracked else _split.scheme_u
        u = build(p.omega, p.phase, p.detuning, tau, _split.STRANG, native=self.native)[0]
        return torch.cat([u, u.conj()], 2)

    def initial(self) -> torch.Tensor:
        """rho₀ [B, D²]: |ψ₀⟩⟨ψ₀| of the problem's initial state, or |g…g⟩⟨g…g|."""
        p = self.problem
        size = 1 << self.atoms
        if p.initial is None:
            rho = torch.zeros(p.batch_size, size * size, dtype=DTYPE, device=p.omega.device)
            rho[:, 0] = 1.0
            return rho
        psi = p.initial.to(DTYPE)
        return (psi[:, :, None] * psi.conj()[:, None, :]).reshape(p.batch_size, -1)

    def losses(self, rows: slice, cell: int) -> list[tuple[int, torch.Tensor]]:
        """(atom, local row indices on the problem's device) of the losses at the end of
        `cell` among `rows`, in increasing atom order."""
        if self.loss_cell is None:
            return []
        due = self.loss_cell[rows] == cell
        device = self.problem.omega.device
        return [
            (i, due[:, i].nonzero().flatten().to(device))
            for i in range(self.atoms)
            if bool(due[:, i].any())
        ]

    def _groups(self) -> list[slice]:
        """The rows evolved together: all of them, or one at a time with per-row phases."""
        batch = self.problem.batch_size
        if self.shared:
            return [slice(0, batch)]
        return [slice(r, r + 1) for r in range(batch)]

    def channels(self, n_sub: int) -> tuple[Channel, Channel]:
        """D(τ/2) and D(τ) at n_sub substeps a cell."""
        tau = self.problem.dt / n_sub
        return Channel(self.problem, tau / 2), Channel(self.problem, tau)

    def gradient_note(self, n_sub: int) -> str:
        """The report's note on the gradient's method."""
        if self.native:
            return f"gradient: the engine's adjoint at n_sub {n_sub}, rho kept per cell"
        return f"gradient: autograd at n_sub {n_sub}, checkpointed per cell"

    def run(self, n_sub: int) -> torch.Tensor:
        """rho(T) [B, D²] at n_sub substeps a cell, without autograd."""
        tau = self.problem.dt / n_sub
        with torch.no_grad():
            u = self.u(tau, tracked=False)
            if self.native:
                from cosmiq.emulator import _rust_density

                if self.keeps:
                    keep = None if self.kept is None else self.kept[2]
                    self.kept = None  # the last probe's rho(T), before this one's
                    kept = _rust_density.forward_kept(self, self.initial(), u, n_sub, tau, keep)
                    self.kept = kept
                    return kept[1]
                return _rust_density.forward(self, self.initial(), u, n_sub, tau)
            pair = self.channels(n_sub)
            rho = self.initial()
            if self.shared:  # the runner takes rho₀ itself
                half = self.half_phase(0, tau)
                return self._forward(rho, u, half, pair, self._groups()[0], n_sub)
            for rows in self._groups():
                half = self.half_phase(rows.start, tau)
                rho[rows] = self._forward(rho[rows].clone(), u[rows], half, pair, rows, n_sub)
            return rho

    def _forward(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        half: torch.Tensor,
        pair: tuple[Channel, Channel],
        rows: slice,
        n_sub: int,
    ) -> torch.Tensor:
        ends, inner = pair
        backend, atoms = self.backend, self.atoms
        runner = backend.runner(x)
        cells = u.shape[1]
        block = _split.block_cells(backend, u.shape[0])
        for first in range(0, cells, block):
            ops = backend.ops(u[:, first : first + block], DTYPE)
            for offset, op in enumerate(ops):
                ends.apply_(runner.state)
                for s in range(n_sub):
                    runner.step(op, half, half)
                    (inner if s < n_sub - 1 else ends).apply_(runner.state)
                for i, index in self.losses(rows, first + offset):
                    picked = runner.state.index_select(0, index)
                    damp_(picked, atoms, _lost(i))
                    runner.state.index_copy_(0, index, picked)
        return runner.state

    def tracked(self, n_sub: int) -> torch.Tensor:
        """rho(T) [B, D²] at n_sub substeps a cell, differentiable: by the engine's adjoint
        (`rust`), or by autograd with each cell checkpointed (`autograd`)."""
        tau = self.problem.dt / n_sub
        u = self.u(tau, tracked=True)
        rho = self.initial()
        if self.native:
            from cosmiq.emulator import _rust_density

            kept, self.kept = self.kept, None
            return _rust_density.evolve(self, u, rho, n_sub, tau, kept)
        return self.autograd(u, rho, n_sub)

    def autograd(self, u: torch.Tensor, rho: torch.Tensor, n_sub: int) -> torch.Tensor:
        """rho(T) [B, D²] from u [B, n_t, 2N, 2, 2] (`u`) and rho₀ [B, D²] at n_sub substeps a
        cell, with autograd: each cell checkpointed."""
        # Imported here, not at the top: torch.utils.checkpoint's import pulls in sympy (about
        # 0.6 s on torch 2.5.1), which only a gradient run needs.
        from torch.utils.checkpoint import checkpoint

        tau = self.problem.dt / n_sub
        with torch.no_grad():
            pair = self.channels(n_sub)
        out = []
        for rows in self._groups():
            with torch.no_grad():
                half = self.half_phase(rows.start if not self.shared else 0, tau)
            x = rho[rows]
            for cell in range(u.shape[1]):
                x = checkpoint(
                    self._cell,
                    x,
                    u[rows, cell],
                    half,
                    pair,
                    rows,
                    cell,
                    n_sub,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            out.append(x)
        return out[0] if len(out) == 1 else torch.cat(out)

    def _cell(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        half: torch.Tensor,
        pair: tuple[Channel, Channel],
        rows: slice,
        cell: int,
        n_sub: int,
    ) -> torch.Tensor:
        """One cell out of place: u [R, 2N, 2, 2]."""
        ends, inner = pair
        atoms = self.atoms
        rotate = self._rotation(u)
        x = ends.apply(x)
        for s in range(n_sub):
            x = rotate(x * half) * half
            x = (inner if s < n_sub - 1 else ends).apply(x)
        for i, index in self.losses(rows, cell):
            x = x.index_copy(0, index, damp(x.index_select(0, index), atoms, _lost(i)))
        return x

    def _rotation(self, u: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """The layer (⊗uᵢ)⊗(⊗ūᵢ) out of place, for u [R, 2N, 2, 2]."""
        backend = self.backend
        if isinstance(backend, _split.KronBackend):
            plan = backend.plan
            mats = _kron.kron_factors(u, plan)
            return lambda x: kron_rotate(x, mats, plan)
        return lambda x: _split.ref_rotate(x, u)


def _matrix_bytes(atoms: int) -> int:
    """One row's rho, complex128."""
    return 16 << (2 * atoms)
