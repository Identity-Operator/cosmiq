# The runtime: a whole training loop, with checkpoints

`cosmiq.runtime` runs a whole training function as one unit, shipped as source, with checkpoints
that a stop, a crash or a killed process can resume from. This release has the local half:
`train.local(cfg)` packs your function's source exactly as a remote run will ship it and runs it
in a fresh process on this machine. Remote runs on your own box (`train.submit`), and rehearsal
against the virtual QPU, come in later releases; until then nothing here talks to the network.

```python
import torch
import cosmiq as cq
from cosmiq.runtime import log, runtime, steps


@runtime(target="emu:gpu", max_minutes=60, include=["mymodels"])
def train(cfg):
    program, head = build(cfg)  # your code: ordinary torch modules
    opt = torch.optim.Adam([*program.parameters(), *head.parameters()], lr=cfg["lr"])
    emulator = cq.Emulator(precision="double", gradient="adjoint")
    for step in steps(
        cfg["steps"], state={"program": program, "head": head, "opt": opt}, save_every=100
    ):
        opt.zero_grad()
        loss = loss_fn(
            head(emulator.run(program(x), observables=[density()]).expectations["density"])
        )
        loss.backward()
        opt.step()
        log(step=step, loss=loss.item())
    return {"loss": loss.item()}


if __name__ == "__main__":
    run = train.local({"lr": 0.02, "steps": 2000})
    print(run.status, run.result)
    if run.status in ("stopped", "lost"):
        run = train.local({"lr": 0.02, "steps": 2000}, resume_from=run.run_dir)
```

- `train(cfg)` is still your plain function: `steps()` is then `range(total)` and saves nothing.
- `@cq.runtime(...)` works too. Type checkers see `cq.runtime` as a module, so typed code uses
  `from cosmiq.runtime import runtime`.
- Guard the call with `if __name__ == "__main__":`. The run imports your module again in a fresh
  process, and a `train.local` there is refused (`ALREADY_ON_A_BOX`).
- **Seed all three global generators** at the start of the function, as the tests' exit model
  does, if you want a resumed run to continue exactly as an uninterrupted one would (the CPU claim
  below rests on it):

  ```python
  import random

  import numpy as np
  import torch

  random.seed(7)
  np.random.seed(7)
  torch.manual_seed(7)
  ```
- `cosmiq.runtime` also exports `Runtime` (what the decorator returns), `LocalRun` and
  `Checkpoint`, for type annotations.

## What runs, and where

`train.local(cfg, *, run_dir=None, resume_from=None)`:

1. checks `cfg`: JSON, at most 64 KiB (`NOT_JSON`, `TOO_LARGE`);
2. packs the source (below) and prints the file list and what was excluded to stderr;
3. unpacks it into `<run_dir>/code/` (default `run_dir`: a new temporary `cosmiq-run-…`
   directory) and writes `cfg.json`;
4. runs `python -P -m cosmiq.runtime._entry module:function` there (`-P`: the package isn't on
   `sys.path` while cosmiq and torch import, so a packed `random.py` can't shadow theirs), puts
   `<run_dir>/code` first on `sys.path`, and waits.

**The child's environment** is yours, less every name containing `TOKEN`, `KEY`, `SECRET`,
`PASSWORD`, `PASSWD`, `AUTH`, `CREDENTIAL`, `COOKIE`, `PRIVATE` or a `PASS` word (any case), less
every variable whose value holds a URL with credentials (`scheme://user:password@...`, or a token
as the user), and less `PYTHONPATH`, so it imports your code only from the package.

**The run directory** holds `code/`, `cfg.json`, `events.jsonl` (the events, one JSON object per
line; anything the child's interpreter printed to stdout before the entry took it over, a
`sitecustomize` say, is copied as is and left out of `LocalRun.events`), `log.txt` (everything the
function printed, its warnings and tracebacks), `.ckpt/` (the checkpoints), `result.json` and
`status.json`.

**`LocalRun`**: `status`, `exit_code`, `result`, `run_dir`, `events`, `unverified`, and
`checkpoint()` (the latest committed checkpoint, decoded on the CPU, or None).

| The function | Exit code | `status` |
| --- | --- | --- |
| returned | 0 | `completed` |
| returned after a stop was asked for (it caught `Stopped`) | 130 | `stopped` |
| raised `Stopped` or KeyboardInterrupt | 130 | `stopped` |
| raised a `RefusedError` (its code is in the `status` event) | 2 | `failed` |
| raised anything else | 1 | `failed` |
| the process was killed, or ended without a `status` event | the signal, negated | `lost` |

`max_minutes` is recorded for remote runs; `train.local` doesn't enforce it.

## The package: source, never pickle

The root is the directory your function's top-level package (or module) is in. The package takes:

- the function's own file;
- the `.py` files under each directory in `include`, and the files `include` names (any
  extension), relative to the root.

**Excluded, and listed as such** (`EXCLUDED_DENYLIST`): any path with a component (file or
directory, any case) named `.env*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.ppk`, `*.jks`,
`*.keystore`, `*.tfvars`, `id_rsa*`, `id_dsa*`, `id_ecdsa*`, `id_ed25519*`, `credentials*`,
`service-account*.json`, `token.json`, `local_settings.py`, `secrets.py`, `*_keys.py`, `.netrc`, `.pypirc`,
`.npmrc`, `.pgpass`, `.htpasswd`, `.git-credentials`, `.git`, `.ssh`, `.aws`, `.kube`, `.docker` or
`.gnupg`, so naming a file inside `.git` doesn't ship it either;
`__pycache__` and `*.pyc` (`EXCLUDED_PYCACHE`); and, when `git` is installed and the root is in a
work tree, what git ignores (`EXCLUDED_GITIGNORE`; tracked files are never ignored).

**Refused, by name:**

| Code | When |
| --- | --- |
| `NOT_A_MODULE` | the function is defined inside another, isn't its module's attribute, or isn't in a `.py` file (a notebook, the REPL) |
| `NOT_REGULAR` | any symlink (to a file or a directory), FIFO, socket or device the walk meets |
| `BAD_PATH` | an `include` path outside the root or absolute, a name that isn't UTF-8, a component over 255 bytes |
| `PACK_TOO_MANY_FILES` | more than 2,000 files |
| `PACK_TOO_LARGE` | more than 64 MiB unpacked or 16 MiB compressed |
| `PACK_SYNTAX` | a `.py` file that doesn't parse (`path:line`) |
| `NOT_IN_PACKAGE` | a relative import that resolves to no file of the package; an excluded entry file; an import, at any depth, of a module whose file was excluded (`import secrets` with a local `secrets.py`, `from pkg import credentials`), unless it's guarded |
| `NOT_IN_IMAGE` | an import found neither in the package nor in the image |
| `VERSION_SKEW` | this cosmiq isn't the image's |

**The import scan** reads each file with `ast`; nothing runs. Imports under `try` with an
`ImportError` or `ModuleNotFoundError` handler, and under `if TYPE_CHECKING:`, are optional and
never refused. Dynamic imports (`importlib.import_module`, `__import__`) aren't seen. `from .
import name` passes when `name` is a module of the package or the package has an `__init__.py`
(the name may be defined there, which only running it shows).

**The image** is the interpreter's own for `train.local`: `ImageManifest.local()` accepts
anything installed on your machine, so `submit` can refuse an import that `train.local` took.
User packages aren't installed in v1 (`deps=` is `NO_DEPS_IN_V1`).

**The tarball is reproducible**: `.cosmiq/package.json` (the file list with sizes and sha256,
the exclusions, the imports) first, then the files sorted; mode 0644, owner 0, time 0; gzip level
9 with no name and time 0. The same tree gives the same bytes, whatever its files' times.

## `steps()`, saves and stops

`steps(total, *, state, save_every)` yields 0 to `total` - 1. Inside a run:

- **Saves.** At the boundary after step s (the next `next()`), it saves when (s + 1) is a multiple
  of `save_every`, after the last step, and at a stop. A save changes no generator state or
  value (tested); on the CPU, a resumed run continues bitwise identical to an uninterrupted run started with the same seeds (Python, NumPy, torch), on the same machine, thread count and versions (the claim below).
- **What a checkpoint holds.** `state` maps names to modules, optimizers and LR schedulers (their
  `state_dict()`), CPU `torch.Generator`s, numpy `Generator`s (PCG64, PCG64DXSM, MT19937, Philox,
  SFC64), and dicts, lists, tensors and numpy arrays (restored in place: a dict or list is
  emptied and refilled with the decoded values, so **tensors inside a dict or list come back on
  the CPU**; a tensor given directly is copied into, and keeps its device). Python's, NumPy's
  legacy and torch's global generators are always saved, and each CUDA device's once CUDA is in
  use. Anything else (an int on its own, a tuple, a CUDA generator, a sparse tensor, an object
  array, more than 32 dimensions, nesting past 64 levels) is `CHECKPOINT_TYPE`, and a state past
  32 MiB is `CHECKPOINT_TOO_LARGE`: both are checked by a trial save when `steps()` is called,
  before the first step. A state that grows (an optimizer's) can still pass 32 MiB later, at a
  save.
- **Committed.** The training thread writes `<step>.ckpt` whole (a temporary file, synced,
  renamed) and moves on. A separate committer re-reads it, checks its sha256 and writes a
  `<step>.commit` marker; only committed checkpoints count, and the latest 3 are kept.
- **A stop.** The first Ctrl+C (SIGINT) inside the loop asks for a stop: the step in progress
  finishes, the boundary saves, waits up to 100 s for the commit and raises `Stopped` (a
  KeyboardInterrupt with `step`, `committed` and `sha256`). A second Ctrl+C stops at once. A stop
  takes effect at the next step boundary, so its delay is the rest of the current step plus the
  save. Measured on the exit model below (10 of 10 stops, each signalled as its step began, 13
  runs sharing the box): signal to committed checkpoint at most 2.64 s, save plus commit at most
  0.031 s. With longer steps the first number grows with the step. If the commit doesn't come
  within 100 s, `Stopped.committed` is False. Outside the loop, from the child's start to its end,
  Ctrl+C asks the run to stop too: while your code runs it's Python's KeyboardInterrupt, and the
  run is `stopped` with whatever it had committed.
- **A slow step.** A step longer than 60 s gets one `slow_step` event: a remote run's deadline stop
  waits for the step in progress, so with steps that long it may reach the hard kill and fall
  back to the last periodic save.
- **In the parent.** While `train.local` waits, the first Ctrl+C gives the run 110 s to stop at
  its boundary (the child, in the same process group, gets the same Ctrl+C), then kills it
  (`lost`); a second is passed on to the child. A supervisor that stops a run should **signal the
  process group, not the parent's PID**: a SIGINT to the parent alone never reaches the child,
  which is killed after the 110 s and falls back to its last periodic save.
- `steps()` runs once per run (`STEPS_ONCE`).

`log(**fields)` records JSON values for the step: inside a run, a `log` event (written at most
once a second); outside, a line on the "cosmiq.runtime" logger. A value JSON can't hold (a tensor,
NaN) is `NOT_JSON`; an event over 4 KiB is `TOO_LARGE`.

## Resuming

`train.local(cfg, resume_from=<a stopped or lost run's directory>)` picks the newest committed
checkpoint of that run whose bytes match its marker and that decodes. One that doesn't is skipped,
and the new run's events start with a `checkpoint_fallback` naming it and why. A run with no
committed checkpoint of its own (stopped before its first save) passes on to the run it resumed
from, and so on. The new run restores the state and every generator before its first step, then
goes on from the saved step + 1.

- A `completed` run isn't resumed (`RESUME_COMPLETED`).
- Nothing that verifies in the lineage is `CHECKPOINT_NONE`.
- A state whose names or kinds differ from the checkpoint's is `RESUME_MISMATCH`.

## Checkpoints: `cosmiq.checkpoint/1`

`cq.runtime.load_checkpoint(path | bytes)` decodes one on the CPU: `.header` (the step, the
cosmiq, torch, numpy and Python versions, the determinism flags, the unverified label), `.state`
and `.rng`. The file is a magic, a version, a JSON header and one raw little-endian blob, with a
sha256 over the whole; there's no pickle anywhere in the runtime (a test checks it). Every leaf
is typed: tensors (dense; bool to complex128, bfloat16 included), numpy arrays (the same dtypes less
bfloat16, plus uint32 and uint64; little-endian, no objects or records), generators, and JSON values, with NaN and infinities and integers past 2⁵³
tagged so they come back bitwise. At most 32 MiB (`CHECKPOINT_TOO_LARGE`, checked before
reading). A damaged file is refused by the first rule it breaks, in this order:
`CHECKPOINT_TRUNCATED`, `CHECKPOINT_MAGIC`, `CHECKPOINT_VERSION`, `CHECKPOINT_SHA256`,
`CHECKPOINT_HEADER` (including nesting past 64 levels), `CHECKPOINT_TRUNCATED` (against the
header's size), `CHECKPOINT_LEAF`. A checkpoint with CUDA generator states for another number of
devices is `CHECKPOINT_RNG_DEVICES`.

## What is claimed, and what was measured

**Continuing bitwise after a resume.** A resume restores the saved state bitwise (tested every
time). Whether the continued run then ends bitwise equal to one never stopped depends on the
device:

| Device | Claim |
| --- | --- |
| CPU | A resumed run continues bitwise identical to an uninterrupted run started with the same seeds (Python, NumPy, torch), on the same machine, thread count and versions. Tested on the exit model, 10 Nov 2026, 2 threads a run, torch 2.14.1+cpu: two fresh runs of 200 steps and one stopped at step 99 and resumed, all bitwise equal in state, generators and result (an AMD Ryzen 7 3700X box); and the 2,000-step stops (SIGINT at steps 963, 608 and 1108), kills (SIGKILL after the commits at 699, 899 and 999, after a failed commit at 1099, and with a byte flipped in the newest checkpoint) and the plain run against `train.local`, every continued run bitwise equal to the uninterrupted one in state, generators and result (an AMD EPYC 7V12 box). Seed all three yourself (above): without that, the model's state still matched in the 200-step test, but the generators' states didn't |
| CUDA | No claim: not tested yet. It is tested when the remote runtime first runs on a real GPU box |

**Step times, measured** (so you can size a run; not a promise for your model):

- the exit model of these tests (a 12-atom chain, 0.32 µs, 16 cells of 0.02 µs, batch 8, adjoint
  gradients, complex128): 0.627 s a step on the CPU (the mean of steps 2-20 of one run alone, 2
  threads, an AMD Ryzen 7 3700X box, torch 2.14.1+cpu, 10 Nov 2026). It isn't a program
  cosmiq-ref-1 would take: its 9 knots are 0.04 µs apart, under the device's 0.052 µs minimum
  segment, so it isn't targeted at the device and runs with `spec=cosmiq-ref-1` (its C6) and
  `dt=0.02`;
- the same model over 4 µs (1,000 cells of the 4 ns clock): 19.31 s a step on a CPU box (EPYC 7402,
  15 threads) and 10.05 s on an RTX 3090 (torch 2.8.0, cosmiq main 376ebce, 10 Nov 2026). At small
  sizes the emulator's cost is per call and per cell, so long pulses train slowly.

## Inside a run

- `cq.remote.session("emu:…")` is refused (`RUNTIME_LOCAL_ONLY`): the emulator runs in the run's
  own process (`cq.Emulator(device=...)`).
- `train.local` is refused (`ALREADY_ON_A_BOX`).
- When an emulator call in the run bypasses a refusal, its checkpoints, its `status` event and
  `LocalRun.unverified` say so, and an `unverified` event marks the first time.

## Events

One JSON object per line, at most 4 KiB, `{"seq", "t", "type", ...}`, in order: `start`, `log`
(`{"fields": {...}}`), `checkpoint_saved` (`step`, `sha256`, `bytes`, and the digests of the state
and generators it holds), `checkpoint_committed`, `checkpoint_fallback`, `unverified`,
`slow_step`, and `status` last (`status`, `exit_code`, `code`, `message`, `last_save`,
`final_commit`, `committed`, `unverified`, `deterministic`, `events_dropped`). After 20,000 events
the rest are dropped, with one `events_dropped`; the `status` event is written whenever the
process lives to write it (not when it's killed).
