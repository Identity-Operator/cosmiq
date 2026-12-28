# Benchmarks

The scripts and raw data behind cosmiq's published numbers, including those on
[identityoperator.com/cosmiq](https://identityoperator.com/en/cosmiq). Every number there is a row
in one of these folders. Nothing here was measured on a real quantum computer.

| Folder | What it measures | Hardware |
| --- | --- | --- |
| [`sdk-comparison/`](sdk-comparison/README.md) | cosmiq 0.1.0 next to SciPy, Bloqade, Amazon Braket, Pulser and PennyLane on the same problems and the same accuracy target: time to a 10⁻⁵ density error, gradient cost at 3, 10 and 30 parameters, batches, and reach in 60 s | AMD Ryzen 9 3950X and 5900XT CPUs; NVIDIA RTX 3090 |
| [`0.3.0/`](0.3.0/README.md) | cosmiq 0.3.0's compiled CPU engine next to the same five SDKs, every SDK measured again on each machine: time to 10⁻⁵, gradient cost, batches, and cosmiq's accuracy on the CPU; cosmiq 0.2.0 on the same machines | Google Cloud c2d-standard-8 (AMD EPYC 7B13) and n2-standard-8 (Intel Xeon, Ice Lake) |
| [`0.1.0/`](0.1.0/README.md) | cosmiq 0.1.0 alone: one exact gradient at 20 to 26 atoms on one GPU, and its accuracy on the CPU at 10 to 16 atoms | NVIDIA RTX 3090; AMD EPYC 7502P and Ryzen 9 3900X CPUs |
| [`0.1.1/`](0.1.1/README.md) | cosmiq 0.1.1's memory records and their scripts, including 26 and 27 atoms with a gradient on one 24 GB GPU | NVIDIA RTX 3090; AMD EPYC CPUs |

## Run it yourself

You need Linux on x86_64 and Python 3.12; the GPU tests also need an NVIDIA GPU. Each folder's
scripts build their own virtual environments from pinned versions and check the cosmiq wheel's
sha256 before they install it.

The gradient test from the cross-SDK comparison, on the CPU:

```bash
git clone https://github.com/Identity-Operator/cosmiq.git
cd cosmiq/benchmarks/sdk-comparison
bash setup.sh cpu
venvs/scipy/bin/python t7_grad.py --device cpu --n 8 --P 3,10,30
```

cosmiq 0.1.0's own checks:

```bash
cd cosmiq/benchmarks/0.1.0
bash run_cpu.sh            # accuracy against the SciPy reference at 10, 12, 14 and 16 atoms
bash run_gpu.sh            # one exact gradient at 20 to 26 atoms, NVIDIA GPU
```

cosmiq 0.1.1's GPU memory probe (26, 27 and 28 atoms with a gradient, NVIDIA GPU):

```bash
cd cosmiq/benchmarks/0.1.1/scripts
bash run_gpu.sh
```

Each folder's README lists every test, the exact commands, the machines and the accuracy rule.
Times depend on the machine; the accuracy columns should come out the same.
