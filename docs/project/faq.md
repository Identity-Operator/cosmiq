# FAQ and troubleshooting

## My request was refused with a code. Is it wrong?

A refusal for lack of evidence (an UNTESTED or FAILED code) means "not shown to be accurate",
not "wrong". The message names the limit and, for the other kinds, the fix; every code is in
[Refusal codes](../claims/refusals.md). To run an UNTESTED or FAILED case anyway, for a study of
your own, say so on the emulator: `cq.Emulator(..., unverified="your reason")`. The result then
reports `verified=False`, and no accuracy claim applies to it
([Unverified mode](../emulator.md#unverified-mode-stages-6c-1-and-6c-2)).

## `ConstraintError` when I target a device

The program breaks one of the device's limits. The error names the parameter and prints a fix
line with the numbers that would pass ([Quickstart](../quickstart.md#when-a-program-breaks-a-rule)).
To keep a trainable value inside a limit while training, use `cq.bounded(..., mode="clamp")`
([Keeping a parameter inside the device's limits](../quickstart.md#keeping-a-parameter-inside-the-devices-limits)).

## The PennyLane, Qiskit or QEC extra won't install on my Mac

On an Intel Mac, PyTorch stops at 2.2, built against NumPy 1, and these extras need NumPy 2, so
they install nothing there ([Installation](../get-started/install.md)). On Apple silicon they
install as usual.

## Does cosmiq run on Windows?

It has never been tested there, so nothing is claimed ([Named limits](../claims/limits.md)).

## Does cosmiq model a real quantum computer?

No. `cosmiq-ref-1` is a bundled reference device, and no claim is made about any real QPU.
Accuracy figures compare cosmiq's code with exact references and other simulators
([Claims and limits](../claims/index.md)).

## Is a GPU run reproducible bit for bit?

On the CPU, a resumed run continues bitwise identical to an uninterrupted one, on the same
machine, thread count and versions, with the seeds set. On CUDA, nothing like that is claimed
([The runtime](../runtime.md#what-is-claimed-and-what-was-measured)).

## How big can my register be?

It depends on the emulator, and each one runs only at the sizes it was tested at. The full space
holds $2^N$ amplitudes and checks the memory before running; the density matrix goes to 12 atoms
(10 with gradients); the blockade and tensor spaces run on their allowed cells
([The emulator](../emulator.md)). The digital path takes up to 16 qubits
([The digital path](../digital.md)).

## Does cosmiq show a quantum advantage?

No such claim is made, for any method ([Named limits](../claims/limits.md)).

## Where do I report a bug or a security issue?

Bugs: the repository's issues. Security issues: privately, as [Security](security.md) says.
