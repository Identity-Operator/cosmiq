"""The runs `test_pinned.py` pins (Stage 5a, D58): `noise="device"` and noiseless runs must
stay bitwise what they were before `noise="hardware"` existed. Their values were computed on
main at cfea9ec (cosmiq 0.1.0.dev4), before any 5a change, with `python -m
tests.emulator._pinned` on each pinned environment."""

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import cosmiq as cq
from cosmiq.emulator import Emulator, correlation, density

F64 = torch.float64


def _pulse(params: Any) -> cq.Drive:
    omega, delta, phi = params["omega"], params["delta"], params["phi"]
    drive = cq.GlobalDrive(
        amplitude=cq.pwl([0.0, 0.052, 0.348, 0.4], [0.0, omega, omega, 0.0]),
        detuning=cq.pwl([0.0, 0.4], [delta, -delta]),
        phase=cq.pwc([0.0, 0.2, 0.4], [0.0, phi]),
    )
    local = cq.LocalDetuning(
        [1.0, 0.0, 0.5], cq.pwl([0.0, 0.052, 0.348, 0.4], [0.0, -6.0, -6.0, 0.0])
    )
    return cq.Drive(drive, local_detuning=local)


def program() -> cq.AnalogProgram:
    """Three atoms on cosmiq-ref-1 with a global drive and a local detuning."""
    return cq.program(
        cq.Register.chain(3, 6.5), _pulse, {"omega": 9.0, "delta": 5.0, "phi": 0.6}
    ).to_target("cosmiq-ref-1")


def digest(values: Any) -> str:
    """sha256 of an array's float64 (or uint8) bytes: bitwise."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:24]


def runs() -> dict[str, Any]:
    """Every pinned value: digests of tensors and shots, and a few floats as hex."""
    out: dict[str, Any] = {}
    model = program()
    with torch.no_grad():
        schedule = model()
    observables = [density(), correlation()]
    ideal = Emulator().run(schedule, observables=observables)
    out["noiseless.density"] = digest(ideal.expectations["density"])
    out["noiseless.correlation"] = digest(ideal.expectations["correlation"])
    out["noiseless.density[0]"] = float(ideal.expectations["density"][0, 0]).hex()
    shots = Emulator().run(schedule, shots=12, seed=3)
    out["noiseless.shots"] = digest(shots.shots[0].labels)  # type: ignore[index]
    noisy = Emulator().run(
        schedule, observables=observables, noise="device", trajectories=6, seed=5
    )
    out["device.density"] = digest(noisy.expectations["density"])
    out["device.correlation"] = digest(noisy.expectations["correlation"])
    out["device.stderr"] = digest(noisy.report.standard_error["density"])
    out["device.density[1]"] = float(noisy.expectations["density"][0, 1]).hex()
    sampled = Emulator().run(schedule, shots=16, noise="device", seed=9)
    row = sampled.shots[0]  # type: ignore[index]
    out["device.labels"] = digest(row.labels)
    out["device.pre"] = digest(row.pre)
    out["device.post"] = digest(row.post)
    only = Emulator(samples_only=True).run(schedule, shots=10, noise="device", seed=4)
    out["samples_only.labels"] = digest(only.shots[0].labels)  # type: ignore[index]
    trained = Emulator(observable=density())
    value = trained.run(model(), observables=[density()], noise="device", trajectories=3, seed=8)
    loss = value.expectations["density"].sum()
    grads = torch.autograd.grad(loss, [p for _, p in model.named_parameters()])
    out["device.gradient"] = digest(torch.stack([g.reshape(()) for g in grads]))
    out["device.gradient[0]"] = float(grads[0]).hex()
    return out


def environment() -> str:
    """Where the pins hold bitwise: the platform, the CPU's vendor on Linux, and torch. The
    vendor because torch's CPU kernels take another path on Intel than on AMD: on CI's runners,
    Intel Xeons give other last bits for `device.correlation` and `device.stderr` than AMD
    EPYCs (with AVX2 or AVX-512 alike), on every Python and NumPy, and AMD's match the gate
    box's pins."""
    vendor = _cpu_vendor()
    machine = f"{platform.machine()}-{vendor}" if vendor else platform.machine()
    return f"{sys.platform}-{machine}-torch{torch.__version__.split('+')[0]}"


def _cpu_vendor() -> str:
    """`vendor_id` from /proc/cpuinfo (GenuineIntel, AuthenticAMD), or "" where there's none."""
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "vendor_id":
            return value.strip()
    return ""


if __name__ == "__main__":
    print(json.dumps({environment(): runs()}, indent=2))
