"""Exit E10 (Stage 8.2, contracts B5): TeNPy's two-site TDVP (physics-tenpy 1.1.1, Apache-2.0,
test-only) against space="tensor" at N = 32, on `sweep` and the held-out draws h1 and h2.

TeNPy runs at χ = 64 with its `TwoSiteTDVPEngine`, the model rebuilt per 20 ns cell from the
same couplings (every pair, r_c = N - 1 by the lead's rule R1; Vᵢⱼ = C6/|rᵢ - rⱼ|⁶ from
Register.chain(32, 4.8)),
H at each cell's midpoint, the same substeps; ours at χ = 32. Densities and correlations
agree within 1e-4 (pass rule fixed before any run).

Heavy (tens of minutes a program), and opt-in with COSMIQ_E10=1: in 8.2's exits N = 32 was
refused first (the truncation guard, R4), so E10 wasn't run and backs no claim.
COSMIQ_E10_OUT appends each program's numbers, unrounded, as one JSON line. COSMIQ_E10_OURS
names the exit harness's chi = 32 records (a JSON of {program: {"density", "correlation"}}) to
use instead of running ours again."""

import json
import os
import time

import numpy as np
import pytest
import torch

from cosmiq import Register
from cosmiq.emulator import _tensor, _tensor_mpo, _tensor_tdvp
from cosmiq.emulator import _tensor_cells as cells

N, CHI_TENPY, RULE = 32, 64, 1e-4
PROGRAMS = {"sweep": cells.SWEEP, "h1": cells.held_out(828001), "h2": cells.held_out(828002)}


def tenpy_run(theta: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    tenpy = pytest.importorskip("tenpy")
    from tenpy.algorithms.tdvp import TwoSiteTDVPEngine
    from tenpy.linalg import np_conserved as npc
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import Site

    assert tenpy.__version__ == "1.1.1"
    positions = Register.chain(N, cells.SPACING).positions
    v = _tensor_mpo.couplings(np.asarray(positions, dtype=np.float64), cells.C6)
    site = Site(
        npc.LegCharge.from_trivial(2),
        ["g", "r"],
        N=np.diag([0.0, 1.0]),
        X=np.array([[0.0, 1.0], [1.0, 0.0]]),
    )
    lattice = Chain(N, site, bc="open", bc_MPS="finite")

    class Rydberg(CouplingModel, MPOModel):  # type: ignore[misc]
        def __init__(self, omega: float, delta: float) -> None:
            CouplingModel.__init__(self, lattice)
            for i in range(N):
                self.add_onsite_term(omega / 2, i, "X")
                self.add_onsite_term(-delta, i, "N")
                for j in range(i + 1, min(N, i + cells.reach(N) + 1)):
                    self.add_coupling_term(float(v[i, j]), i, j, "N", "N")
            MPOModel.__init__(self, lattice, self.calc_H_MPO())

    psi = MPS.from_product_state(lattice.mps_sites(), ["g"] * N, bc="finite")
    options = {
        "trunc_params": {"chi_max": CHI_TENPY, "svd_min": 1e-10, "trunc_cut": None},
        "lanczos_params": {"N_max": 40, "P_tol": 1e-14},
    }
    omega, delta = cells.drive(theta)
    start, error = time.perf_counter(), 0.0
    for om, de in zip(omega.tolist(), delta.tolist(), strict=True):
        engine = TwoSiteTDVPEngine(psi, Rydberg(om, de), options)
        error += engine.evolve(_tensor_tdvp.N_SUB, cells.DT / _tensor_tdvp.N_SUB).eps
    dens = np.asarray(psi.expectation_value("N"), dtype=np.float64)
    corr = np.asarray(psi.correlation_function("N", "N"), dtype=np.float64).real
    info = {"seconds": time.perf_counter() - start, "trunc_eps": error, "chi": max(psi.chi)}
    return dens, corr, info


def ours(name: str, theta: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    path = os.environ.get("COSMIQ_E10_OURS")
    if path:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)[name]
        return np.asarray(record["density"]), np.asarray(record["correlation"])
    positions = np.asarray(Register.chain(N, cells.SPACING).positions, dtype=np.float64)
    mpo = _tensor_mpo.static(positions, cells.C6, cells.reach(N))
    omega, delta = cells.drive(theta)
    with torch.no_grad():
        mps, _, _ = _tensor_tdvp.evolve(
            mpo, omega, delta, dt=cells.DT, chi=cells.BOND_DIM, checkpointed=False
        )
        dens, corr = _tensor.measure(mps, True)
    assert corr is not None
    return dens.numpy(), corr.numpy()


@pytest.mark.skipif(
    os.environ.get("COSMIQ_E10") != "1",
    reason="E10 is opt-in (COSMIQ_E10=1): N = 32 was refused before it ran (its chi = 32 run "
    "tripped the truncation guard, R4), so this check backs no claim",
)
@pytest.mark.filterwarnings("ignore:unit_cell_width:UserWarning")  # TeNPy 1.1.1's own notice
@pytest.mark.parametrize("name", list(PROGRAMS))
def test_tenpy_agrees_at_32(name: str) -> None:
    theta = PROGRAMS[name]
    t_dens, t_corr, info = tenpy_run(theta)
    o_dens, o_corr = ours(name, theta)
    gaps = {
        "density": float(np.abs(t_dens - o_dens).max()),
        "correlation": float(np.abs(t_corr - o_corr).max()),
    }
    out = os.environ.get("COSMIQ_E10_OUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"program": name, "theta": theta, **gaps, **info}) + "\n")
    assert max(gaps.values()) <= RULE, gaps
