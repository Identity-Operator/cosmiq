"""Quantum error correction with atom loss in decoding (Stage 8.4; docs/qec.md): Stim's surface
and repetition memory circuits, loss as a heralded erasure, and our own matching decoder,
loss-blind or loss-aware, with plug-in seams for other codes and decoders. Needs the extra,
`pip install "cosmiq[qec]"` (Stim and networkx).

    from cosmiq import qec

    r = qec.memory_experiment("surface", d=5, noise=qec.Noise(p=1e-3, p_loss=0.01),
                              shots=20_000, decoder="loss_aware", seed=1)
    r.logical_error_rate, r.sigma, r.heralds_per_shot

`import cosmiq` never imports this package (or Stim).
"""

from cosmiq.qec._codes import StimCode, code, register_code
from cosmiq.qec._decode import (
    DecodingGraph,
    MatchingDecoder,
    Problem,
    decoder,
    decoding_graph,
    register_decoder,
)
from cosmiq.qec._experiment import Result, Samples, memory_experiment, sample
from cosmiq.qec._noise import DEVICE_MAPPING, Noise, noise_from_device
from cosmiq.qec._protocols import Code, Decoder, Erasure

__all__ = [
    "DEVICE_MAPPING",
    "Code",
    "Decoder",
    "DecodingGraph",
    "Erasure",
    "MatchingDecoder",
    "Noise",
    "Problem",
    "Result",
    "Samples",
    "StimCode",
    "code",
    "decoder",
    "decoding_graph",
    "memory_experiment",
    "noise_from_device",
    "register_code",
    "register_decoder",
    "sample",
]
