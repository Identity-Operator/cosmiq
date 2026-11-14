"""Qiskit on the digital path (Stage 8.1a; docs/qiskit.md): a `Target` for a device's digital
profile on a register, and local `SamplerV2` and `EstimatorV2` primitives. Needs the extra,
`pip install "cosmiq[qiskit]"`.

    from qiskit import transpile
    from cosmiq.qiskit import target, SamplerV2, EstimatorV2

    tgt = target("cosmiq-ref-1", reg)
    qc_t = transpile(qc, target=tgt, optimization_level=2)
    SamplerV2(device="cosmiq-ref-1", register=reg, noise=True, seed=7).run([qc_t]).result()

`import cosmiq` never imports this package (or Qiskit).
"""

from cosmiq.qiskit._estimator import EstimatorV2
from cosmiq.qiskit._sampler import SamplerV2
from cosmiq.qiskit._target import target

__all__ = ["EstimatorV2", "SamplerV2", "target"]
