# How to cite cosmiq

If cosmiq helps your work, please cite the software, with `VERSION` replaced by the version you
used (`cosmiq.__version__`):

```bibtex
@software{cosmiq,
  author  = {{Identity Quantum Computing}},
  title   = {cosmiq: hybrid quantum-classical algorithms on neutral atoms},
  url     = {https://github.com/Identity-Operator/cosmiq},
  version = {VERSION},
  year    = {2026},
  license = {Apache-2.0}
}
```

cosmiq has no paper and no DOI yet. When you report a number cosmiq produced, give the version,
the device and precision it ran on, and whether the call was verified
(`result.report.verified`): a result that bypassed a refusal carries no accuracy claim
([Claims and limits](../claims/index.md)).

Methods cosmiq implements from the literature cite their sources in their guides, for example
[the algorithm library](../library.md#where-the-methods-come-from) and
[QEC](../qec.md#decoders).
