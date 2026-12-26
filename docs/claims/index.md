---
orphan: true
---

# Claims and limits

cosmiq claims only what its tests show, and refuses the rest by name. This section lists what
was tested and what came out, what cosmiq doesn't do, and the refusal codes. The guides describe
what each part does and link here for the details. The measurements behind each claim, with the
machine, the versions and the date, are in the repository's
[evidence/ folder](https://github.com/Identity-Operator/cosmiq/tree/main/evidence).

- **Every claim names the test behind it,** with its numbers copied as recorded. Anything not
  measured (another size, machine or device) is not claimed.
- **"Agrees with" means checked against other code:** cosmiq's own exact references, other
  open-source simulators, and Stim. Nothing is validated against hardware, and no claim is made
  about any real QPU.
- **What isn't tested is refused,** with a code that names the limit and the fix. You can bypass
  a refusal for a study of your own (`unverified=`); no accuracy claim then applies to that
  result.

```{toctree}
:maxdepth: 1

tested
limits
refusals
```
