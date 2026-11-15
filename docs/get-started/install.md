# Installation

```bash
pip install cosmiq   # cosmiq, with a q
```

cosmiq needs Python 3.11, 3.12 or 3.13, and brings PyTorch, NumPy and pydantic. `cosmic` (with a
c) on PyPI is a different, unrelated package.

**Status: alpha (v0.1).** The API may still change between minor releases, always with a
deprecation first ([Deprecations](../release/deprecations.md)).

## The extras

Each extra adds one optional part. Its packages are Apache-2.0 or BSD.

| Extra | Install | Adds |
| --- | --- | --- |
| `pennylane` | `pip install "cosmiq[pennylane]"` | the PennyLane devices `cosmiq.emulator` and `cosmiq.remote`, and `RydbergEvolution` (PennyLane 0.45 or 0.46). See [PennyLane](../pennylane.md) |
| `qiskit` | `pip install "cosmiq[qiskit]"` | the digital path's `SamplerV2`, `EstimatorV2` and `target` (Qiskit 2.6), and `cosmiq.library.iqp`. See [Qiskit on cosmiq](../qiskit.md) |
| `qec` | `pip install "cosmiq[qec]"` | QEC with atom loss in decoding (Stim 1.12 or later, networkx 3.0 or later). See [QEC](../qec.md) |
| `verify` | `pip install "cosmiq[verify]"` | `cq.remote.verify`, which checks the virtual QPU's signed receipts (cryptography). See [Remote jobs](../remote.md) |

Several at once: `pip install "cosmiq[pennylane,qiskit]"`.

## By operating system

**Linux (x86-64).** Everything, with PyTorch 2.5 or later from PyPI. PyPI's PyTorch wheel brings
CUDA, so `cq.Emulator(device="cuda")` runs on an NVIDIA GPU. For the CPU only, PyTorch's own CPU
index has a smaller wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install cosmiq
```

**macOS on Apple silicon.** Everything, with PyTorch 2.5 or later. The emulator runs on the CPU:
the `"mps"` device is refused, since it has no complex128.

**macOS on Intel.** PyTorch's last Intel-Mac wheels are 2.2.x, built against NumPy 1, and exist
up to Python 3.12. So use Python 3.11 or 3.12: cosmiq then takes PyTorch 2.2 and NumPy 1.
- The `pennylane`, `qiskit` and `qec` extras install nothing there: PennyLane 0.45, Qiskit 2.6 and
  this extra's Stim need NumPy 2, which PyTorch 2.2 can't use. Their parts of cosmiq can't be
  imported on an Intel Mac.
- The `verify` extra takes cryptography 48 or earlier, its last Intel-Mac wheels.

**Windows.** Not tested: cosmiq's CI runs on Linux and macOS only, so nothing is claimed for
Windows.

**Code Studio.** Identity Quantum Computing's Code Studio runs PyTorch 2.8.0 and pydantic 2.11.4, inside
cosmiq's ranges. The tutorials' "Open in Code Studio" buttons work once cosmiq is live there,
which comes with the website's release.

## With uv

```bash
uv add cosmiq
uv add "cosmiq[pennylane]"   # with an extra
```

## Next

[Your first program](first-program.md), then [check your install](check-install.md).
