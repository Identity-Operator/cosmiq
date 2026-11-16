# Claims and limits

cosmiq claims only what its tests show, and refuses the rest by name.

- **Every claim names the test or exit behind it.** An exit is a test with pass rules written
  before it ran; its numbers are copied here as recorded, never rounded, next to their rule.
- **Every claim is a dated record:** the cosmiq version, the machine, the precision and the
  date are in the guide section each row links to. Anything else (another size, machine,
  thread count or device) is not measured, and not claimed.
- **"Agrees with" means code against code.** cosmiq's emulators are checked against cosmiq's
  own exact references, other open-source simulators, and Stim; nothing is validated against
  hardware, and no claim is made about any real QPU.
- **What isn't tested is refused,** with a code that names the limit and the fix. A refusal for
  lack of evidence can be bypassed for a study of your own (`unverified=`); no accuracy claim
  then applies to that result.

```{toctree}
:maxdepth: 1

tested
limits
refusals
```
