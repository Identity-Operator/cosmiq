"""Which expectation of test_dm_size_runs_every_observable_and_shots is non-finite, on this tree.

    python dm13.py <repo>/tests [seed]
"""
import json, sys, warnings
sys.path.insert(0, sys.argv[1])  # the tree's tests/
import torch
import cosmiq
from emulator.test_unverified_full import REASON, REF, brief
from cosmiq.emulator import Emulator, correlation, density, probabilities
warnings.simplefilter("ignore")
e = Emulator(method="density_matrix", unverified=REASON)
r = e.run(brief(13), spec=REF, noise="device", trajectories=1, shots=100, seed=int(sys.argv[2]) if len(sys.argv) > 2 else None,
          observables=[density(), correlation(), probabilities()])
out = {k: {"finite": bool(torch.isfinite(v).all()), "nan": int(torch.isnan(v).sum()), "inf": int(torch.isinf(v).sum()),
           "min": float(v[torch.isfinite(v)].min()) if torch.isfinite(v).any() else None} for k, v in r.expectations.items()}
print(json.dumps({"torch": torch.__version__, "cosmiq": cosmiq.__file__, "out": out, "notes": list(r.report.notes)[:12]}))
