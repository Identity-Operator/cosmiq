# Release notes

Every change to cosmiq comes with a release note, written with
[reno](https://docs.openstack.org/reno/) in the repository's `releasenotes/notes/`. This page is
generated from them at each build, newest version first. 0.1.0 is the first release; 0.1.1 fixes
what its measurements found; 0.2.0 adds a fourth-order cell model and a per-call CPU thread
count; 0.2.1 adds the algorithm tutorials; 0.2.2 fixes `method="dense"` gradients where Ω is 0;
0.3.0 runs the CPU engine in Rust; 0.3.1 places each `noise="hardware"` quantum jump at the
nearer cell boundary.

```{eval-rst}
.. cosmiq-release-notes::
```
