"""PennyLane qml.pulse (ParametrizedEvolution on default.qubit) with JAX, jitted.

qml.pulse was removed from PennyLane after v0.45, so the newest release that can run this
problem is 0.45.1 (pinned with jax/jaxlib 0.4.38, the newest JAX it runs with; jax[cuda12] on GPU).
Units: PennyLane takes amplitude = Omega/(2 pi) and detuning = Delta/(2 pi) in MHz, times in us,
positions in um, interaction_coeff = 862690 MHz um^6, and multiplies by 2 pi internally.
n_i = qml.Projector([1], i) (1 = Rydberg). jax_enable_x64 is on (complex128 state).
Solver: jax.experimental.ode.odeint (Dormand-Prince); settings atol = rtol (default 1.4e-8)
and dense (PennyLane's default: dense only below 3 wires, i.e. sparse BCSR here; "dense" is
tried as its own variant). The whole QNode is wrapped in jax.jit (the documented fast path);
batches use jax.vmap of the jitted function; gradients jax.value_and_grad, jitted.
Memory guard: PennyLane builds every Hamiltonian term as a dense 2^N x 2^N matrix (also on the
sparse path, before BCSR.fromdense), so a size whose single dense complex128 matrix is larger
than half the memory of the device is not attempted; the row says so (harness guard, not an
SDK refusal).
GPU: jax's default backend; XLA_PYTHON_CLIENT_PREALLOCATE=false (set by the driver) so the BFC
allocator grows on demand and memory_stats()["peak_bytes_in_use"] is the allocator peak.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
import pennylane as qml  # noqa: E402

from adapters import BaseRunner  # noqa: E402
from problems import C6_MHZ, TWO_PI  # noqa: E402

NAME = "pennylane"
DEVICES = ("cpu", "cuda")
PACKAGES = ("pennylane", "jax", "jaxlib", "jax-cuda12-plugin", "numpy", "scipy")
_TOLS = (1e-6, 1e-7, 1.4e-8, 3e-9, 1e-9, 1e-10)


def ladders(device, purpose):
    # BENCH_PL_TIGHTER=1 appends 3e-11 and 1e-11, reached only if 1e-10 misses (N >= 14).
    tols = _TOLS + ((3e-11, 1e-11) if os.environ.get("BENCH_PL_TIGHTER") == "1" else ())
    lad = [("sparse", [{"atol": t, "rtol": t, "dense": False} for t in tols]),
           ("dense", [{"atol": t, "rtol": t, "dense": True} for t in tols])]
    # BENCH_PL_VARIANTS=dense (or sparse) walks one variant per process, so each gets its own cap.
    only = os.environ.get("BENCH_PL_VARIANTS")
    return [v for v in lad if v[0] in only.split(",")] if only else lad


def default_settings(device):
    return {"atol": 1.4e-8, "rtol": 1.4e-8, "dense": None, "note": "PennyLane defaults"}


def _device_mem_bytes(device):
    if device == "cuda":
        try:
            return jax.devices()[0].memory_stats()["bytes_limit"]
        except Exception:  # noqa: BLE001
            return 24 * 2**30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


class GuardSkip(RuntimeError):
    code = "HARNESS_MEMORY_GUARD"


class Runner(BaseRunner):
    BATCH_METHOD = "jax.vmap of the jitted QNode function"
    GRAD_METHOD = "jax.value_and_grad through odeint, jitted"

    def __init__(self, problem, settings, device, grad=False):
        n = problem.n
        need = 16 * 4**n
        # BENCH_PL_NO_GUARD=1 lets the size run so the real out-of-memory error is recorded.
        if need > _device_mem_bytes(device) / 2 and os.environ.get("BENCH_PL_NO_GUARD") != "1":
            raise GuardSkip(f"one dense 2^{n} x 2^{n} complex128 term is {need / 2**30:.1f} GiB, more than half "
                            f"of the {device} memory; PennyLane builds every term densely")
        want = "gpu" if device == "cuda" else "cpu"
        if jax.default_backend() != want:
            raise RuntimeError(f"jax default backend is {jax.default_backend()}, wanted {want}")
        self.s = dict(settings)
        self.T = problem.T
        t_amp = jnp.array(problem.t_amp)
        t_det = jnp.array(problem.t_det)
        wires = list(range(n))
        amp_fn = lambda p, t: jnp.interp(t, t_amp, p)  # noqa: E731
        det_fn = lambda p, t: jnp.interp(t, t_det, p)  # noqa: E731
        H = qml.pulse.rydberg_interaction(problem.positions(), wires, interaction_coeff=C6_MHZ)
        H += qml.pulse.rydberg_drive(amp_fn, 0.0, det_fn, wires)
        odekw = {"atol": self.s["atol"], "rtol": self.s["rtol"]}
        if self.s.get("dense") is not None:
            odekw["dense"] = self.s["dense"]

        @qml.qnode(qml.device("default.qubit", wires=n), interface="jax")
        def circuit(amp, det):  # rad/us in, MHz to PennyLane
            qml.evolve(H, **odekw)([amp / TWO_PI, det / TWO_PI], t=[0.0, self.T])
            return [qml.expval(qml.Projector([1], wires=i)) for i in wires]

        f = lambda amp, det: jnp.stack(circuit(amp, det))  # noqa: E731
        self.f = jax.jit(f)
        self.fb = jax.jit(jax.vmap(f))
        self.wrt = problem.wrt
        if problem.wrt == "det":
            amp0 = jnp.array(problem.amp)
            self.vg = jax.jit(jax.value_and_grad(lambda th: jnp.mean(f(amp0, th))))
        elif problem.wrt == "amp_inner+det":
            k = len(problem.amp) - 2

            def loss(th):
                amp = jnp.concatenate([jnp.zeros(1), th[:k], jnp.zeros(1)])
                return jnp.mean(f(amp, th[k:]))

            self.vg = jax.jit(jax.value_and_grad(loss))

    def forward(self, problem):
        out = self.f(jnp.array(problem.amp), jnp.array(problem.det))
        return np.asarray(out.block_until_ready())

    def forward_batch(self, problems):
        amp = jnp.array([p.amp for p in problems])
        det = jnp.array([p.det for p in problems])
        return np.asarray(self.fb(amp, det).block_until_ready())

    def value_and_grad(self, problem):
        f, g = self.vg(jnp.array(problem.theta()))
        g = g.block_until_ready()
        return float(f), np.asarray(g)

    def gpu_peak_gib(self):
        if jax.default_backend() == "gpu":
            try:
                return jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
            except Exception:  # noqa: BLE001
                return None
        return None

    def info(self):
        return {"jax_backend": jax.default_backend(), "jax_devices": [str(d) for d in jax.devices()],
                "solver": "jax odeint (Dormand-Prince)", "jit": True,
                "gpu_peak_note": "JAX has no peak reset: process-wide peak_bytes_in_use"}
