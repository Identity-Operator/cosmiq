# cosmiq-rs: cosmiq's CPU engines as native calls

An optional compiled extension (`cosmiq_rs`, Rust + PyO3). With it installed, cosmiq runs its
CPU hot paths natively: `split` (forward and reversible adjoint), uᵢ's closed form and its
gradient, `dense` with a gradient, `density_matrix`'s forward run, the noisy trajectories, and
the blockade fast mode (forward and gradient). The public API and autograd are unchanged:
programs are still `torch.nn.Module`s and `loss.backward()` works as before.

## Use

```bash
pip install maturin
cd rust/cosmiq-rs
maturin build --release
pip install target/wheels/cosmiq_rs-*.whl
```

- It switches on by itself on the CPU in complex128 (the default there). `COSMIQ_RUST=0`
  switches it off; `backend="rust"` asks for it on `split` explicitly.
- New, opt-in: `cq.Emulator(reuse_control=k)` reuses the n_sub and order the last validated
  call chose, with no error control of its own, and validates again every k-th call (and
  whenever dt, the cells or the batch change). It is meant for training loops whose
  parameters move a little per step. Every reusing call says so in its report's notes.
- Anything the native code doesn't cover runs on torch as before: complex64, CUDA, N < 2,
  `split`'s checkpoint fallback, `dense` above 6 atoms, a `density_matrix` gradient, the
  blockade mode in complex64, and second-order gradients (their backward is torch's).
- The build targets x86-64-v3 (AVX2 + FMA, any x86 CPU since about 2015), set in
  `.cargo/config.toml`. Other architectures compile the portable code path.

## What runs natively, and why it is faster

The torch engines are bound by dispatch, not arithmetic. A run is thousands of tiny ops at
about 10 µs each: at N = 2 a split run took 27 ms to move 4 amplitudes, a `density_matrix` run
at N = 4 made 2.3 million op calls on a 256-entry rho, and the blockade mode differentiated
through a checkpointed autograd graph per cell. Every native path makes one call per run.

**`split`** (`src/lib.rs`):
- **Fewer flops.** Each uᵢ is factored as D_l · R(β) · D_r, a real rotation between unit
  diagonals. Every diagonal of a step merges with the interaction phase, so a gate is
  real × complex.
- **No phase arrays.** V(x) = Σ J_ij s_i s_j is a quadratic form, built per chunk from small
  tables.
- **No copies.** The state is turned into AoSoA-4 in place, and gates run as AVX2 FMA streams
  on cache-sized blocks and tiles.
- The kernel runs at 0.21–0.24 ns per amplitude·gate, the AVX2 roofline.

**uᵢ and its gradient** (`src/su.rs`): `single_atom_u` and its vector-Jacobian product in one
loop. The values are bitwise torch's, and no graph is built or rebuilt.

**Blockade fast mode** (`src/blk.rs`):
- Per cell: the SW3 coefficients, the Gershgorin interval and the Chebyshev series, each the
  torch code's formula.
- The drive's flips merge into one CSR with the SW entries, and flips to the sentinel are
  dropped.
- The gradient is reverse-mode through the Chebyshev recurrence, with the coefficients'
  derivatives in (Ω, Δ_eff) carried as dual numbers. There is no autograd graph and no
  checkpointing.
- The states between cells are kept when they fit, and rebuilt by the exact reverse step
  otherwise.

**`dense` with a gradient** (`src/dense.rs`):
- Each cell's eigendecomposition comes from one batched `eigh`.
- The product runs natively, with the exact gradient by Daleckii–Krein: Ū = ȳx^H is rank one,
  so a cell costs O(D³).
- The cells go in `chunk_cells`' chunks, so the memory model holds.
- The run without a gradient makes the same products, so the two agree bit for bit, as
  `test_a_loaded_document_runs_without_gradients` requires.

**`density_matrix` forward** (`src/dm.rs`): every cell runs D(τ/2), then n_sub times
P½ · layer · P½ · D, then the cell's losses, in one call per row group.

**Noisy trajectories:** `noise="device"` batches run through the native `split`. The per-cell
path of `noise="hardware"` makes one native call per cell.

## Results

These were measured on a 2-vCPU Intel Xeon @ 2.1 GHz, torch 2.15.0+cpu, through the public API:
one fresh process per row, a warm call, then the median of the timed calls (`bench/all.py`,
raw rows in `bench/results/all.jsonl`). "torch" is the same code with `COSMIQ_RUST=0`. The
largest difference is the largest |Δ| over each row's first readout values, rust against
torch.

| Path | N | torch | rust | × | Largest difference |
|---|---|---|---|---|---|
| split, forward | 8 | 33.0 ms | 7.8 ms | 4.2 | 1e-13 |
| split, forward | 12 | 253 ms | 69 ms | 3.7 | 2e-13 |
| split, gradient | 4 | 46.3 ms | 15.3 ms | 3.0 | 6e-15 |
| split, gradient | 8 | 102.6 ms | 13.6 ms | 7.6 | 1e-13 |
| split, gradient | 12 | 534 ms | 142 ms | 3.8 | 2e-13 |
| split, gradient, `reuse_control=10` | 8 | 113.6 ms | 8.7 ms | 13.0 | 1e-13 |
| split, gradient, `reuse_control=10` | 12 | 524 ms | 94 ms | 5.6 | 2e-13 |
| dense, gradient | 2 | 17.6 ms | 3.7 ms | 4.8 | 3e-14 |
| dense, gradient | 4 | 37.0 ms | 13.8 ms | 2.7 | 6e-15 |
| `noise="device"`, 20 trajectories | 6 | 192 ms | 49 ms | 3.9 | 3e-13 |
| `noise="hardware"`, 20 trajectories | 6 | 316 ms | 184 ms | 1.7 | 9e-15 |
| `density_matrix`, `noise="device"` | 4 | 2.72 s | 0.91 s | 3.0 | 3e-13 |
| blockade, forward | 8 | 299 ms | 8.3 ms | 36 | 1e-15 |
| blockade, forward | 12 | 522 ms | 42.5 ms | 12.3 | 3e-15 |
| blockade, forward | 16 | 1.74 s | 0.39 s | 4.4 | 4e-16 |
| blockade, gradient | 8 | 3.00 s | 18.3 ms | 164 | 2e-15 |
| blockade, gradient | 12 | 5.12 s | 188 ms | 27 | 8e-15 |
| blockade, gradient | 16 | 14.7 s | 1.97 s | 7.5 | 1e-14 |

Two rows aren't faster:

- **N ≤ 4 without a gradient** (`dense` under `method="auto"`): 8.8 ms against 9.1 ms. The
  native run takes every cell's product as the gradient run does, so that the two agree bit
  for bit. torch's eigh of many 16 × 16 matrices costs what it saves.
- **Blockade forward at large N** (separate runs): N = 20, 12.4 s → 5.3 s; N = 24,
  148 s → 50 s. There the sparse products are bound by memory.

Earlier measurements for large-N `split` (`bench/mem.py`, `pulse(N, 10)`): N = 22 forward
15.5 s → 7.7 s with peak memory 645 → 311 MiB (10.1 → 4.9 states), and gradient 55 s → 22 s
with 827 → 524 MiB.

**Verification.** The emulator, gradients and library suites pass with the extension (1658
tests), and they also pass with `COSMIQ_RUST=0`. The only failures were files the test box
didn't have (`docs/`, `schemas/`). `tests/emulator/test_rust.py` checks every native path
against torch:

- split's steps, cotangents and reverse sweep at N = 2–15, with and without damping and
  batches;
- uᵢ bitwise, and its VJP;
- dense against `matrix_exp`;
- `density_matrix`, and both noise modes;
- `reuse_control`'s schedule of reuse and validation.

**Test changes, and why:**

- `test_engine.py` accepts `rust` as the default CPU backend.
- `misuse_allowlist.py` counts the two `reuse_control` checks.
- `test_blockade_memory.py`'s series-counting test runs the torch path, the one it measures.

## Tried and not shipped

- **complex64 on the CPU.** The auto precision there is double, and the 0.1.0 benchmarks show
  single missing `tol` on most sizes. The f32 kernels would double the code for an opt-in that
  rarely meets the target.
- **Symmetry reduction** (a chain's reflection: an exact 2×). It needs a symmetric-basis
  kernel and symmetry detection on the register, for a niche of programs.
- **GPU.** There was no GPU to test on, and the same ideas need Triton or CUDA, not Rust. They
  are: phases from J instead of arrays (from 9 states to about 4 at 27 atoms, so 28–29 atoms
  on 24 GB), real rotations, several gates per pass, and CUDA Graphs for the ~1 s floor at
  small N.
- **Scaling past two threads** was not measurable here; measure it on the 3950X.
