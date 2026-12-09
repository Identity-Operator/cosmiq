# Benchmarks: cosmiq 0.1.0

The scripts and raw data behind the numbers on
[identityoperator.com/cosmiq](https://identityoperator.com/en/cosmiq), measured on 7 December 2026
with cosmiq 0.1.0 installed from PyPI. Every figure on that page comes from a row in `data/`.

## What was measured

**GPU: one exact gradient as the atoms grow** (`gpu_stats.py`, section C).
- **The problem:** a 25-step test pulse (4 ns steps, random values, seed 5) on 20, 22 and 24 atoms in a chain 6 µm apart, and 26 atoms in a 2 × 13 grid 5 µm apart. The pulse runs on a benchmark copy of `cosmiq-ref-1` whose minimum step length and slew limits are relaxed to allow it.
- **The loss** is the sum of the odd atoms' Rydberg densities, and `loss.backward()` gives its exact gradient for every pulse value.
- **The setting:** `cq.Emulator(device="cuda", precision="single")` (complex64).
- **What is timed:** the forward run, and the forward and backward passes together. Memory is the peak of `torch.cuda.max_memory_allocated` over the whole call.
- **Runs:** one warm-up at 12 atoms, then 3 runs (2 at 26 atoms).

**CPU: accuracy** (`results-f8/f8_cosmiq.py`, problem P-a in `common.py`).
- **The problem:** a chain of atoms under a 3 µs pulse, in double precision.
- **The reference:** SciPy's DOP853 integrator at rtol 10⁻⁸ and atol 10⁻¹⁰ (`results/numpy.json`, from `sdk_numpy.py`).
- **What is checked:** the largest difference in any atom's final Rydberg density, at three cosmiq settings per size: 2 ns steps at tol 10⁻⁵ and 10⁻⁶, and 1 ns steps at tol 10⁻⁶.
- **The machine:** an AMD EPYC 7502P, 15 threads.

## Results

**GPU,** one NVIDIA RTX 3090 (24 GB), driver 595, PyTorch 2.8.0 with CUDA 12.8:

| Atoms | Layout | Exact gradient (s) | Peak memory (GiB) |
| --- | --- | --- | --- |
| 20 | chain | 0.157 | 0.25 |
| 22 | chain | 0.506 | 0.92 |
| 24 | chain | 2.17 | 3.98 |
| 26 | 2 × 13 grid | 19.8 | 16.98 |

Every row's error estimate and certificate stayed under cosmiq's 10⁻⁴ target. The 26-atom grid needs twice the time steps of the chains, so part of the jump from 24 atoms is the layout.

**CPU,** largest density error against the reference, over the three settings:

| Atoms | Largest error |
| --- | --- |
| 10 | 5.6 × 10⁻⁶ |
| 12 | 5.5 × 10⁻⁶ |
| 14 | 4.3 × 10⁻⁶ |
| 16 | 4.4 × 10⁻⁶ |

Every setting stayed within 10⁻⁵ at every size. Each row's times are in `data/cpu/pa_cosmiq.jsonl`.

The 16-atom run was repeated on an AMD Ryzen 9 3900X with 15 threads, at 2 ns steps and tol 10⁻⁶: 31.6 s, the median of 3 runs, with a largest error of 4.4 × 10⁻⁶ (`data/cpu-3900x/`).

## Limits

- Nothing here was measured on a real quantum computer.
- At 27 atoms, the gradient runs out of memory on a 24 GB card in 0.1.0 (`data/gpu/gpu-rerun-C27.jsonl`). The state is about 1 GiB. What fills the card is the table 0.1.0 builds to read out each atom's density, and its memory check doesn't count that table.

## Run it yourself

Both scripts install cosmiq 0.1.0 from PyPI and check the wheel's sha256 before running.

```bash
bash run_cpu.sh            # Linux, Python 3.12; 10, 12, 14 and 16 atoms
bash run_gpu.sh            # Linux with an NVIDIA GPU
```

Times depend on the machine; the errors should come out the same.

## More benchmarks

- [`../sdk-comparison/`](../sdk-comparison/README.md): cosmiq 0.1.0 next to SciPy, Bloqade, Amazon Braket, Pulser and
  PennyLane on the same problems and the same accuracy target.
- [`../0.1.1/`](../0.1.1/README.md): 0.1.1's memory records, including 26 and 27 atoms with a gradient on one 24 GB GPU.

## Files

| Path | What it is |
| --- | --- |
| `gpu_stats.py`, `run_gpu.sh` | The GPU benchmark |
| `results-f8/`, `run_cpu.sh` | The CPU accuracy check |
| `common.py`, `sdk_numpy.py` | The problem definitions, and the SciPy integrator that made the reference |
| `results/numpy.json` | The reference densities |
| `data/gpu/` | The GPU rows, including the 27-atom run, and the machine |
| `data/cpu/` | The CPU rows and the machine |
| `data/cpu-3900x/` | The 16-atom CPU run on a Ryzen 9 3900X, and the machine |
