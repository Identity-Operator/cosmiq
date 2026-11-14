"""The algorithm library (Stage 8.3, docs/library.md): textbook methods on cosmiq's programs.

    from cosmiq.library import graphs, iqp, mis, reservoir

    reg, g = graphs.kings(3, 4, filling=mask, device="cosmiq-ref-1")
    res = cq.Emulator().run(mis.program(reg)(), shots=1000, seed=1)
    rep = mis.report(mis.postprocess(res, g), g)
    F = reservoir.Reservoir(reg, "cosmiq-ref-1", window=4, segment=0.5).features(U)
    K = iqp.kernel(X1, X2, feature_map=iqp.zz_map(reg, reps=2))

- `graphs`: `Graph`, the kings, square and triangular lattices and given positions, refused
  unless their unit-disk graph is clean (`LIB_MARGIN`);
- `mis`: the sweep, the post-processing, exact answers up to 24 vertices, a report;
- `reservoir`: windowed detuning segments, their exact or sampled features, a ridge readout,
  polynomial baselines and NARMA2;
- `iqp`: Qiskit's IQP and ZZ maps on the register's CZ graph, their distribution on the
  digital path's simulator, and the fidelity kernel. It needs the qiskit extra, and is loaded on
  first use.

No quantum benefit is claimed for any of them."""

from typing import TYPE_CHECKING

from cosmiq.library import _graphs as graphs
from cosmiq.library import _mis as mis
from cosmiq.library import _reservoir as reservoir
from cosmiq.library._graphs import Graph

if TYPE_CHECKING:
    from cosmiq.library import _iqp as iqp

__all__ = ["Graph", "graphs", "iqp", "mis", "reservoir"]


def __getattr__(name: str) -> object:
    if name == "iqp":  # Qiskit only when asked for
        import importlib

        return importlib.import_module("cosmiq.library._iqp")
    raise AttributeError(f"module 'cosmiq.library' has no attribute {name!r}")
