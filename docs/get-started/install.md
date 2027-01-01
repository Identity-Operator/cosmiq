# Installation

```bash
pip install cosmiq   # cosmiq, with a q
```

cosmiq needs Python 3.11, 3.12 or 3.13, and brings PyTorch, NumPy and pydantic with it.
`cosmic`, with a c, is a different, unrelated package.

**Status: alpha.** The API may still change between minor releases, always with a
deprecation first ([Deprecations](../release/deprecations.md)).

## The extras

Each extra adds one optional part:

| Extra | Install | Adds |
| --- | --- | --- |
| `pennylane` | `pip install "cosmiq[pennylane]"` | laser pulses inside PennyLane circuits: the devices `cosmiq.emulator` and `cosmiq.remote`, and `RydbergEvolution`. See [PennyLane](../pennylane.md) |
| `qiskit` | `pip install "cosmiq[qiskit]"` | Qiskit circuits on a cosmiq device: `SamplerV2`, `EstimatorV2` and `target`, and `cosmiq.library.iqp`. See [Qiskit on cosmiq](../qiskit.md) |
| `qec` | `pip install "cosmiq[qec]"` | error correction that uses atom loss when decoding. See [QEC](../qec.md) |
| `verify` | `pip install "cosmiq[verify]"` | `cq.remote.verify`, which checks the signed receipts of remote jobs. See [Remote jobs](../remote.md) |

Several at once: `pip install "cosmiq[pennylane,qiskit]"`.

Supported versions: Python 3.11–3.13, PyTorch 2.5 or later (2.2 on Intel Macs), PennyLane 0.45
or 0.46, Qiskit 2.6, and Stim 1.12 or later.

## By operating system

**Linux (x86-64).** Everything works. PyTorch from PyPI includes CUDA, so
`cq.Emulator(device="cuda")` runs on an NVIDIA GPU. On a machine without a GPU, PyTorch's CPU
build is smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install cosmiq
```

**macOS on Apple silicon.** Everything works. The emulator runs on the CPU; Apple's GPU
(`"mps"`) isn't supported.

**macOS on Intel.** Use Python 3.11 or 3.12. The core works; the `pennylane`, `qiskit` and `qec`
extras aren't available there.

**Linux (ARM64).** `pip install cosmiq` installs a pre-built wheel. Each release runs a small
program with its gradient on it; the full test suite runs on Linux x86-64 and on macOS on Apple
silicon ([Named limits](../claims/limits.md)).

**Windows (x86-64).** `pip install cosmiq` installs a pre-built wheel. Each release runs a small
program with its gradient on it; the full test suite runs on Linux x86-64 and on macOS on Apple
silicon ([Named limits](../claims/limits.md)).

**Code Studio.** The tutorials' Open in Code Studio buttons open them with cosmiq installed.

## With uv

```bash
uv add cosmiq
uv add "cosmiq[pennylane]"   # with an extra
```

## Next

[Check your install](check-install.md), then [your first program](first-program.md).
