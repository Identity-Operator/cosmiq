# The runtime: a whole training loop, with checkpoints

`cosmiq.runtime` runs a whole training function as one unit, shipped as source, with checkpoints
that a stop, a crash or a killed process can resume from. `train.local(cfg)` packs your function's
source exactly as a remote run ships it and runs it in a fresh process on this machine;
`train.submit(cfg)` runs it on your own GPU box, through the site (below, "Remote runs").
`train.local(cfg, rehearse="vqpu:cosmiq-ref-1")` rehearses a loop that uses the virtual QPU,
here (below, "Rehearsal"). `train.local` itself never talks to the network, except for a
rehearsal's one `GET /v1/targets`, in the parent, when it fetches its snapshot; what your function
does in the run (a real `cq.remote.session`, say) is its own.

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

`train.local(cfg, *, run_dir=None, resume_from=None, rehearse=None, rehearse_seed=None,
rehearse_snapshot=None)` (the last three: "Rehearsal", below):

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
as the user), and less `PYTHONPATH`, so it imports your code only from the package. That drops,
on purpose, `SSH_AUTH_SOCK` and `XAUTHORITY` (they contain `AUTH`) and any proxy variable that
carries credentials (`HTTPS_PROXY=http://user:password@host:3128`): behind such a proxy, the run
has no network through it.

**The run directory** holds `code/`, `cfg.json`, `events.jsonl` (the events, one JSON object per
line; anything the child's interpreter printed to stdout before the entry took it over, a
`sitecustomize` say, is copied as is and left out of `LocalRun.events`), `log.txt` (everything the
function printed, its warnings and tracebacks), `.ckpt/` (the checkpoints), `result.json` and
`status.json`; a rehearsal's also `rehearsal-snapshot.json`, `rehearsal-jobs.jsonl` and
`rehearsal.json`.

**`LocalRun`**: `status`, `exit_code`, `result`, `run_dir`, `events`, `unverified`, `rehearsal`
(a rehearsal's report, else None), and `checkpoint()` (the latest committed checkpoint, decoded on
the CPU, or None).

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
work tree, what git ignores (`EXCLUDED_GITIGNORE`; tracked files are never ignored). Matching is
by name only, so **a hard link isn't caught**: a file named `notes.txt` that is a hard link to
`~/.ssh/id_rsa` ships. The file list printed before every run is the check.

An import of an excluded module is refused (below). An excluded directory counts as a module only
when it holds an `__init__.py`: a gitignored `wandb/`, `venv/` or `build/` without one is at most
a namespace portion, which the installed module of that name wins over at import, so `import
wandb` isn't refused for it.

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
bfloat16, plus uint32 and uint64; little-endian, no objects or records), generators, and JSON values, with NaN and infinities and integers past $2^{53}$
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
| CUDA | No claim. Pending exit E1f on a real GPU box (two fresh 200-step runs and one stopped at step 99 and resumed in the same session, all bitwise equal); until it passes, nothing is claimed about a CUDA run continuing after a resume |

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
- `train.local` is refused (`ALREADY_ON_A_BOX`); so are `submit` and `run.resume()`, there and in
  any run on a box (`COSMIQ_ON_BOX=1`, which the box sets for every run it starts, Code Studio's
  too), with no request sent.
- When an emulator call in the run bypasses a refusal, its checkpoints, its `status` event and
  `LocalRun.unverified` say so, and an `unverified` event marks the first time.
- In a rehearsal, `cq.remote.session(<its target>)` is a rehearsed session (below), and another
  `vqpu:*` target is `REHEARSAL_TARGET`.

## Events

One JSON object per line, at most 4 KiB, `{"seq", "t", "type", ...}`, in order: `start`, `log`
(`{"fields": {...}}`), `checkpoint_saved` (`step`, `sha256`, `bytes`, and the digests of the state
and generators it holds), `checkpoint_committed`, `checkpoint_fallback`, `rehearsal` (right after
`start` in a rehearsal: `target`, `snapshot_id`, `seed`), `unverified`,
`slow_step`, and `status` last (`status`, `exit_code`, `code`, `message`, `last_save`,
`final_commit`, `committed`, `unverified`, `deterministic`, `events_dropped`). After 20,000 events
the rest are dropped, with one `events_dropped`; the `status` event is written whenever the
process lives to write it (not when it's killed).

## Rehearsal: a virtual QPU loop, here

`train.local(cfg, rehearse="vqpu:cosmiq-ref-1")` runs the function as above, and every
`cq.remote.session("vqpu:cosmiq-ref-1")` in it is a rehearsed session: each job is checked
against the site's modelled rules (below: the job's own rules, the site's caps on rows and on
shots $\times$ rows, and the target's atom cap), booked with the site's projected seconds, and run at
once on this machine, along
the virtual QPU's own path (the pool box's `execute`, with a lease). **No job leaves this
machine, and nothing is priced.** It tells you, before you queue a loop on the virtual QPU, how
many jobs and shots it sends and how long the site would project them to take.

```python
run = train.local({"steps": 20}, rehearse="vqpu:cosmiq-ref-1")
print(run.rehearsal.jobs, run.rehearsal.shots, run.rehearsal.projected_seconds)
again = train.local(
    {"steps": 20},
    rehearse="vqpu:cosmiq-ref-1",
    rehearse_seed=int(run.rehearsal.seed),
    rehearse_snapshot=run.run_dir / "rehearsal-snapshot.json",
)
```

- `rehearse`: any of `vqpu:cosmiq-ref-1`, `vqpu:cosmiq-ref-1-ideal` and `vqpu:cosmiq-ref-1-future`.
- `rehearse_snapshot`, the target's numbers the rehearsal runs under:
  - None (the default) fetches them: one `GET /v1/targets` in the parent, with your key, its
    errors raised as `cq.remote.session` raises them;
  - a `cq.remote.TargetStatus` (yours, say from an earlier `session.status()`);
  - or a snapshot file, a run's `rehearsal-snapshot.json`, for an offline, repeatable rehearsal.
    It's checked whole: exactly its keys at both levels, their types, and its `snapshot_id` the
    digest of its values (a file whose numbers were edited is refused). Only its six values are
    kept.

  Each source's values are checked as the site's columns are: the target is the one rehearsed,
  a known status, `shot_rate_hz` a finite number $> 0$, `job_overhead_s` a finite number $\ge 0$ and
  `max_atoms` a whole number from 1 to 64 (`REHEARSAL_SNAPSHOT` otherwise). The snapshot keeps
  `target`, `status`, `calibration_id`, `shot_rate_hz`, `job_overhead_s` and `max_atoms`, and no
  queue, window or key: a rehearsal makes no queue, window or receipt claim.
- `rehearse_seed`: the root of the jobs' shots, an int in $[0, 2^{63})$. Default: drawn, printed and
  recorded in the report, so passing it back repeats the run.

The parent prints one line to stderr, "rehearsing <target> under <snapshot_id> (seed <n>): no job
leaves this machine, and nothing is priced", and the run emits a `rehearsal` event after `start`.

**A rehearsed session** takes what a real vQPU session takes (`shots`, `clock`), and refuses the
rest with the same error and text, `session()`'s keywords and a bad `url=` included. Each job, in
order:

1. a closed session refuses it (`session_closed`), as a real one does;
2. any bypass so far in the run refuses it (`REHEARSAL_UNVERIFIED`, below);
3. the job's own rules, as the client and the box check them;
4. the site's request caps on a vQPU job: more than 256 rows, or more than 100,000 shots $\times$ rows,
   is a `RemoteError` with code `invalid_job` and the site's text;
5. the target's atom cap: more atoms than the snapshot's `max_atoms` is a `RemoteError` with code
   `invalid_job`, the site's answer. A job refused at steps 1-5 isn't booked;
6. it's booked: `projected_seconds = job_overhead_s + shots × rows / shot_rate_hz`, the site's
   formula in the same float64 operations, and its booking line goes to `rehearsal-jobs.jsonl`:
   `k` (the job's number in the run, from 0), `session`, `target`, `clock`, `rows`, `shots`,
   `shots_total`, `projected_seconds`, `lease_seed`, `job_digest` and `outcome` "booked";
7. it runs at once, whatever its clock: a `clock="realistic"` job is recorded, never waited on.
   The global generators (Python's, NumPy's, torch's) are saved before it and set back after, so
   your random streams continue as they would after a real remote job;
8. its outcome line: `k`, `job_digest`, `outcome` ("completed" or the job's error code), and the
   result's `shots_total` and `calibration_id`.

A failed job raises as a real one does and stays booked: the site books at submit. So does a job
cut short while it runs (a kill, or a second Ctrl+C): it's in the totals with outcome "booked",
among `jobs_failed`. Its
`status()` is the snapshot, with no network. A submitted job's `receipt()` and `cancel()` are
`REHEARSAL_NO_SITE`: no site saw it, and no queue holds it.

**The report**, `run.rehearsal` (a `cq.runtime.Rehearsal`) and `rehearsal.json`
(`cosmiq.rehearsal/1`): `target`, `snapshot`, `cosmiq`, `seed`, `seed_source` ("given" or
"drawn"), `status`, `code`, `jobs` (the jobs booked), `jobs_completed`, `jobs_failed` (every other
outcome), `shots` (shots $\times$ rows, over the jobs), `projected_seconds` (summed exactly, `math.fsum`), `executed_calibration_ids` (shown,
not checked against the snapshot's), `priced` (always false), `path_dependent` (always true: when
the loop's jobs depend on its results, the totals cover this run's path only) and `log`.

| `status` | When |
| --- | --- |
| `complete` | the run completed |
| `partial` | it was stopped, failed or lost (the totals cover the jobs booked; a last log line a kill cut short is dropped) |
| `refused` | an emulator call bypassed a refusal (`code` `REHEARSAL_UNVERIFIED`) |

The totals are always numbers: they count the jobs booked up to the end, or up to the refusal.

**Any bypass refuses the rehearsal.** An emulator call that bypassed a refusal (`unverified=`)
anywhere in the run makes the next rehearsed job `REHEARSAL_UNVERIFIED`, before it's booked, and
the run's end checks once more, so a bypass after the last job counts too, and so does a refusal
the function caught. The run ends `failed`, exit 2, code `REHEARSAL_UNVERIFIED`, with the
`unverified` event; the report is `refused`, its totals over the jobs booked before. A
`result.json` the function wrote stays. A run with no bypass is never affected.

**What is claimed.** Rehearsal's totals are the site's formula applied to the jobs this run sent
(tested), and they equal the vQPU pool's stored totals for the same loop (exit E4, passed on 15
Nov 2026, cosmiq a44cb62 with the site at cdfbfe1). E4 ran a fixed loop of
`cq.remote.session("vqpu:cosmiq-ref-1")` jobs twice: once rehearsed (the snapshot fetched from
the site, nothing sent), once on the site's local stack, where the real vQPU pool ran them. Both
gave 18 jobs, 636 shots and $\sum$ `projected_seconds` 354.0: a relative difference of 0.0, against
the bound 1e-9. The check ran against the site's local stack, not the production site.

- **The same run, again:** the same seed, snapshot and single-threaded order of jobs give a
  byte-identical job log on the CPU, on the same machine, thread count and versions (tested: two
  runs, seed 11, the same supplied snapshot; a third with seed 12 gives other lease seeds).
  Jobs sent from several threads are booked one at a time, in no promised order.
- **A process your function starts** (multiprocessing, a subprocess) inherits the rehearsal and
  runs its own: its job numbers start at 0 again, so its lease seeds repeat the main process's,
  its lines go to the same log, and its bypass count is its own. Rehearse from one process.
- **CUDA is untested.** The virtual QPU's path runs on `cuda:0` whenever CUDA is available, so on
  a GPU machine a rehearsal's jobs run on CUDA, where nothing is claimed, the same run again
  included.
- The generators' restore also rewinds torch's global generator for any other thread that drew
  from it during a job, and CUDA's generators are saved only if CUDA was initialised before the
  job.
- A rehearsal's shots are never the virtual QPU's: the pool draws its own seed on the site.

**Not modelled, so not claimed:**

- of the site's submit rules, exactly these are modelled: the job's own rules, the caps of 256
  rows and of 100,000 shots $\times$ rows a job, and the atom cap;
- not modelled: `no_target`, the per-key queued cap, the realistic clock's per-user backlog cap
  (`backlog_full`) and the daily cap;
- queue waits, maintenance windows and the target's status;
- credentials and plan limits;
- the pool box's wall-time limit;
- CUDA (above);
- any money figure;
- cancellation.

`cq.remote.local()` inside a rehearsed run isn't hooked and isn't counted.

| Code | When |
| --- | --- |
| `REHEARSAL_TARGET` | `rehearse` isn't a `vqpu:*` target; or, in the run, a session opens another `vqpu:*` target |
| `REHEARSAL_SNAPSHOT` | the snapshot fails its checks, or its file can't be read, has a key too many or too few, a wrong type or a stale `snapshot_id`; in the run, the snapshot file is gone |
| `REHEARSAL_UNVERIFIED` | any bypass in the run: at a rehearsed job, or at the run's end |
| `REHEARSAL_NO_SITE` | a rehearsed job's `receipt()` or `cancel()` |
| `REHEARSAL_DIGITAL` | a digital job in a rehearsed session (rehearsing digital jobs is deferred) |
| `NOT_IN_V1` | `rehearse=` with `resume_from=` (the job counter and seeds aren't in checkpoints); `submit(rehearse=)`; a session's vQPU caps (`max_vqpu_seconds=`, `max_shots=`, `max_jobs=`: caps aren't rehearsed) |
| `RUNTIME_LOCAL_ONLY` | an `emu:*` session in a rehearsal, as in any run |
| `FormatError` | a target `session()` doesn't know, as anywhere; `rehearse_seed` not an int in $[0, 2^{63})$ (or a bool); `rehearse_seed` or `rehearse_snapshot` without `rehearse` |
| `RemoteError` `invalid_job` | a job with more than 256 rows, more than 100,000 shots $\times$ rows (a real session refuses these two before sending, with the same error: [remote.md](remote.md#the-sites-request-caps)), or more atoms than the snapshot's `max_atoms` |
| `RemoteError` `session_closed` | a job on a closed rehearsed session |

## Remote runs, on your own GPU box

`train.submit(cfg)` runs the same packed function on a GPU box of yours, through the site:

```python
run = train.submit({"lr": 0.02, "steps": 2000})  # returns at once; prints the run's id
for event in run.events():  # Ctrl+C detaches: the run goes on
    if event["type"] == "log":
        print(event["fields"])
print(run.result())  # waits; the function's return value

run = cq.runtime.attach("<run id>")  # from any process, later
run.stop()  # stop at the next step boundary
again = run.resume()  # the same code and cfg, from its checkpoint
```

**Remote runs are GPU-only** in this release: `target="emu:gpu"`, on a box the site rents for
you. CPU-only remote runs come later. The emulator runs in the run's own process, on the device
you name (`cq.Emulator(device="cuda:0")`, or `"cpu"` on the GPU box). **The box starts your
run with one torch thread** (`OMP_NUM_THREADS=1`): call `torch.set_num_threads(n)` in your
function for more, and note that the CPU claim names the thread count.

### What `submit` does

`train.submit(cfg, *, session=None, tier=None, idempotency_key=None, api_key=None, url=None)`:

1. on a box it's refused (`ALREADY_ON_A_BOX`), and `rehearse=` and `resume_from=` are
   `NOT_IN_V1` (`run.resume()` resumes); `cfg` is checked: a JSON object (a dict; anything else
   is `NOT_JSON`, as the site would answer), at most 64 KiB (`TOO_LARGE`);
2. it asks the site for the box's pinned image and its manifest (`IMAGE_UNPINNED` when the site
   has none: no run starts on an unidentified image);
3. it packs the source against **that image's** manifest, not your machine's, so an import
   `train.local` took can be refused here (`NOT_IN_IMAGE`), and prints the file list;
4. it refuses what the box would refuse only after it's billed: more than 1,997 files
   (`PACK_TOO_MANY_FILES`; the box's 2,000 less the package's manifest, the entry file and
   `cfg.json`), a file over 16 MiB or more than 64 MiB unpacked with the package's manifest
   (`PACK_TOO_LARGE`), a path whose name starts or ends with whitespace, and a path over 1,024
   bytes in UTF-8 (`BAD_PATH`: the box would unpack it, then fail at the start);
5. it uploads the package (a signed URL; the site never reads the bytes) and creates the run. A
   Ctrl+C while the create is in flight is held until the run's id is printed. If the create's
   answer is lost, the run may exist: `cq.runtime.list(active=True)` lists your runs that haven't
   ended.

**Sessions.** With no `session=`, the site opens a session for the run (on `tier=`, or your
plan's default) and ends it when the run ends. With `session=` (a
`cq.remote.session("emu:gpu", max_minutes=..., keep=True)` of yours) the run runs there and never
ends it: your `with` block or `close()` does. Only that way does a resume land on the same box,
which the CPU claim needs.

**`idempotency_key=`** (8-128 characters of `[A-Za-z0-9_-]`): the same call with the same key,
after a crash say, gives the same run, whether the crash came before the upload, after it, or
after the create. **Within limits:** only for 1 day (the site keeps a key's record that long),
and only while the upload exists (an upload no run took is swept after 2 hours). After a day the
same key gets `IDEMPOTENCY_MISMATCH` (a `cq.remote.RemoteError`), or a fresh run. A resubmit more
than 2 hours after a crash between the upload and the create, but within the day, gets 409
`UPLOAD_MISSING` (a `cq.remote.RemoteError`): submit again with a new key.

### `RemoteRun`

`id`, `lineage_id`, `status` (`queued`, `starting`, `running`, then `completed`, `failed`,
`stopped` or `lost`), `code` and `message` (why it ended: `STOPPED`, `DEADLINE`,
`RESULT_MISSING`, `USER_ERROR`, `LEASE_EXPIRED`, `SLOT_TIMEOUT` (`failed`: the box's single run
slot stayed taken until the deadline less 120 s), ...), `final_commit`, `events_refused` (events
the site refused, which the box dropped and `log.txt` names), `session_id`, `session_opened`,
`image_id`, `box_seconds` (a float) and `box_minutes` (`box_seconds / 60`, unrounded; billing
itself counts started minutes), `unverified`, `unverified_bypass_count`, `resume_from`,
`resume_step`, `entry`, `max_minutes`, and the times. Only the site sets the status. `refresh()`
asks again.

- `events(after=0)`: the run's events, as the box wrote them (`{"seq", "t", "type", ...}`), each
  once and in order, by long-polls, until the run ended and every stored event was given; a
  `lost` run ends with `{"seq": None, "type": "status", "status": "lost", "source": "site"}`.
  **Ctrl+C detaches and never stops the run.**
- `stop()`: the box gets a SIGINT within a heartbeat (about 10 s): the run stops at its next
  step boundary, with a saved checkpoint, as on Ctrl+C locally.
- `resume(*, max_minutes=None, session=None, idempotency_key=None)`: a new run of the same code
  and cfg from the lineage's newest committed checkpoint. `RESUME_COMPLETED` for a completed run,
  `LINEAGE_BUSY` while a run of the lineage is live, `NOTHING_TO_RESUME` when the lineage
  committed nothing.
- `result(timeout=None)`: waits for the end; what the function returned (any JSON, `None`
  included). **Only a completed run has a result:** any other end is
  `RUN_ENDED_WITHOUT_RESULT`, naming the status and why.
- `checkpoint(step=None)`: a committed checkpoint the site keeps (the lineage's latest 3, for 7
  days), as a `RemoteCheckpoint` (`step`, `sha256`, `nbytes`, `unverified`); `.load()` downloads
  it, checks its length and sha256 (`CHECKPOINT_SHA256`) and decodes it on the CPU.
- `logs()`: the run's `log.txt` (its last 32 MiB), or None when it wasn't uploaded.

`cq.runtime.attach(run_id)` (`RUN_NOT_FOUND` when no run of yours has that id) and
`cq.runtime.list(active=True)` give runs from any process.

### On the box

The box downloads and checks the package, unpacks it, and starts the run with a token of its
own (in a file only the run's user can read; never in its environment). Before your module is
imported, the run checks every unpacked file against the package's manifest
(`CODE_MISMATCH`), and a resume fetches its checkpoint itself: newest first, its sha256 checked,
falling back to an older one only when one doesn't verify (`checkpoint_fallback`), retrying the
network for up to 120 s (`CHECKPOINT_UNREACHABLE`; never a silent start from step 0), and
`CHECKPOINT_NONE` when none verifies. Then it's the local run above, except:

- **Checkpoints are committed at the site.** Each save is uploaded on a thread of its own:
  create, upload, commit, each retried; "committed" means committed at the site. A newer save
  replaces one still waiting to be uploaded (an `upload_skipped` event), so an outage leaves at
  most two files waiting. A checkpoint the site refuses (over your storage quota, say) is an
  `upload_failed` event, and the run goes on. Every upload request is logged, with no URL or
  token, in the run's `uploads.jsonl` and in `log.txt` (lines starting `cosmiq.uploads `).
- **Events go to the site** from a spool on the box's disk, in batches at least 1 s apart. A
  batch the site refuses is dropped, never retried forever: `log.txt` says how many and which,
  and the `status` event counts them (`events_refused`).
- **The training loop makes no network call;** the uploads and events have their threads.
- **A stop's end is bounded.** The process ends by its first stop + 105 s: the stop's commit
  waits at most 75 s, and the result, the `status` event and `log.txt` share the last 30 s. At
  + 110 s the box kills it. On the box no SIGINT ever interrupts the loop: each one only asks
  for the stop, so the boundary's save always happens.
- **The run starts with SIGINT blocked,** and cosmiq unblocks it once its own handler is in
  place, so a stop sent while Python is still starting is held, never lost or a crash.
- **The deadline is the run's own.** At its deadline less 120 s (`max_minutes`, your plan's
  longest run, or a reused session's time left, whichever ends first) the run asks itself to
  stop, as `stop()` does; at the deadline less 5 s, if it's still alive, it exits. Either way it
  ends `stopped` with the code `DEADLINE` (its `status` event says so when its first stop was the
  deadline's); any other stop is `STOPPED`. So a run never outlives its deadline, even if the
  box's worker is gone.
- **Transfers on the box have total limits** within these budgets: each checkpoint's upload, a
  resume's download and the end's log upload. On your machine, the package's upload, a
  checkpoint's `load()` and `logs()` have only a per-read timeout, so a slow link that keeps
  moving completes.

### Limits, named

- **A site outage at the moment a run ends:** the run waits for the site within its end budget
  (above). Past it, what wasn't delivered is lost with the box: a site outage longer than the
  last 30 s at the end leaves a run that returned `failed` with `RESULT_MISSING`. Resume it from
  its last committed checkpoint.
- **A run that completed waits for its last checkpoint's commit up to its deadline less 45 s:**
  with no stop, its end budget is the deadline less 15 s, less the last 30 s for the result, the
  status and the log. Through a long site outage, or a site that keeps refusing the upload with
  a 5xx, a run that completed early keeps its box, and its billing, until then.
- **Multiprocessing with `spawn`** (a `DataLoader` with `multiprocessing_context="spawn"`,
  `torch.multiprocessing.spawn`): a spawn child runs the run's entry file again, and there it
  does nothing, so the run isn't run twice (tested with a spawn pool). `forkserver` children take
  the same path, but aren't tested.
- **A box that dies is declared `lost` within about 160 s:** its lease (30 s), plus 60 s more,
  plus up to one sweep of the site (60 s). Billing ends at its lease's end.
- **The worker's death ends the session as `lost`:** on a real box nothing restarts it, and the
  run's process dies with it.
- **Labels are self-reported:** a run's `unverified` labels (its checkpoints', its events', its
  status's) say "your run reported bypassing a check". User code can write its own events too.
- **Measured in stage 7c,** the remote runtime's exits ([Tested claims](claims/tested.md#runs-rehearsals-and-remote-runs)):
  on `emu:gpu`, resume is bitwise on the CPU after a stop, a killed process, a corrupted
  checkpoint, or the loss of the whole box with a resume on a fresh one (E1d; it was graded twice
  from one run, as the first grading had a grader bug). A site outage of up to 10 minutes loses
  no remote run (E2(iii): it passes at 45 s, 60 s and 600 s). No remote run starts twice, none
  is orphaned, and a lost box is detected within 160 s (E7, and R22): 50 of 50, passed on its
  6th try (tries 1-5 missed only on faults in the test harness, each recorded), and a lost box
  detected in 124 s. CUDA has no claim (the table above).

### Remote refusals

| Code | When |
| --- | --- |
| `ALREADY_ON_A_BOX` | `submit` or `run.resume()` in a run on a box (no request sent) |
| `NOT_IN_V1` | `submit(rehearse=)`, `submit(resume_from=)`, `list(active=False)`; from the site: a tier with more than one GPU |
| `IMAGE_UNPINNED` | the site has no pinned image |
| `IMAGE_CHANGED` | the site's image changed between the image check and the create |
| `PLAN_LIMIT`, `SESSION_TOO_SHORT`, `QUOTA` | over your plan's longest run, a reused session with too little time left, past your 1 GiB of storage |
| `LINEAGE_BUSY`, `RESUME_COMPLETED`, `NOTHING_TO_RESUME` | a resume while one of the lineage is live, of a completed run, of a lineage with no committed checkpoint |
| `CODE_MISMATCH` | the uploaded or unpacked package isn't the one packed |
| `RUN_NOT_FOUND` | no run of yours has that id |
| `RUN_ENDED_WITHOUT_RESULT` | `result()` on a run that ended any other way than `completed` |
| `RUNTIME_ACCESS` | on the box: the run's access file is missing, not its user's, readable by others, or not one |
| `CHECKPOINT_UNREACHABLE` | on the box: a resume's checkpoint couldn't be fetched within 120 s, or none was listed |

Any other error the site gives is a `cq.remote.RemoteError`, with the site's code and message.

## Sweeps

`cq.runtime.sweep(train, cfgs, boxes=k, key=None)` runs `train` once per cfg, each point as its
own remote run (`train.submit(cfg)`, above), with at most `k` of them at once:

```python
sw = cq.runtime.sweep(train, [{"lr": 1e-3}, {"lr": 3e-3}, {"lr": 1e-2}], boxes=2, key="lr-scan-1")
for i, event in sw.events():
    ...  # tagged with the point's index; Ctrl+C detaches
out = sw.results()  # point order: each the run's result or its error
sw.runs
sw.pending
sw.stop()  # RemoteRun | None per point; unstarted indices; stop started runs
```

It's client-side, over `submit`, `events`, `result` and `stop`: no site change, and no pool of
jobs on shared boxes (D86(3)). It returns at once, with its points starting.

- **Starts** go in point order, one at a time, while fewer than `boxes` of the sweep's runs are
  active. `sw.events()` gives each started point's events as `(i, event)` until every point
  has ended. `sw.results()` waits for that, then gives each point's outcome in point order:
  what its function returned, or its run's error (`RUN_ENDED_WITHOUT_RESULT` for a run that
  ended any other way than `completed`).
- **The key:** point i's idempotency key is derived from `key` and i (a fresh key when `key` is
  None). The same sweep run again with the same key replays the started points' runs and
  starts the rest. A changed request under a used key (an edited function, include or cfg) is
  `SWEEP_CHANGED`, naming the point, and nothing more starts.
- **Your plan's jobs at once:** `PLAN_LIMIT` on a start, while a run of the sweep is active,
  waits for one to end (said once on stderr). With none active, it's raised.
- **Start limits:** a 429 waits out its `Retry-After` (the client's retries; past them, the
  sweep waits a minute and tries again). The site's GPU starts allow 5 per 10 minutes and 20 a
  day per user, so a 16-point sweep can wait 20 minutes or more through 429s, and uses 16 of
  the day's 20 starts.
- **Any other start error** (the network after the client's retries, `CODE_MISMATCH`, `QUOTA`,
  ...) stops the starts, and `events()` and `results()` raise it. The point stays pending.
- **The scheduler lives in your process,** on threads `sweep()` starts. Ctrl+C in `events()` or
  `results()` detaches: the started runs go on, nothing more starts, and `sw.pending` lists the
  points not started. An exit of the process does the same. Run the sweep again with the same
  key to go on. Afterwards, `results()` waits for the started runs, and gives a point that never
  started `RemoteError("not_started")`.
- **`sw.stop()`** starts nothing more and stops each started run that hasn't ended (at its
  next step boundary).

### Sweeps' limits, named

| Limit | Value |
| --- | --- |
| Points | 1 to 16 (`SWEEP_SIZE`) |
| `boxes` | 1 to 3 (`SWEEP_BOXES`), and your plan's jobs at once |
| Target | `emu:gpu` only (`SWEEP_TARGET`); CPU boxes are deferred |
| Boxes | every point boots its own box; `session=` isn't taken (`SWEEP_SESSION`) |
| Results | forward results only |

Each cfg is checked as `submit` checks it (`NOT_JSON`, `TOO_LARGE`, naming the point) before
anything is sent, and a sweep inside a run on a box is `ALREADY_ON_A_BOX`.

**Tested against the in-process fake sites; not run on real boxes.** The exits (Stage 8.5 S1-S5)
cover 7 points on 2 boxes, the plan's jobs at once of 1 and 0, a 429 and dropped creates, a
process killed after 3 starts and the sweep run again with the same key in a new process (and
after an edit), a failing point, and Ctrl+C. Deferred: the job pool and box reuse, CPU boxes,
and a sweep on real boxes.
