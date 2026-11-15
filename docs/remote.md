# Remote jobs

`cosmiq.remote` runs your cosmiq work on **your own** rented box, a CPU or GPU session you open
from code, and returns what `Emulator.run` would have returned on your laptop, gradients
included:

```python
import cosmiq as cq
from cosmiq.emulator import density

with cq.remote.session("emu:gpu", max_minutes=30) as box:  # starts or reuses your box
    result = box.run(program(), observables=[density()])
    loss = -result.expectations["density"][0].mean()
    loss.backward()  # exact: ∂y/∂slots from the box, θ → slots here
```

- **A job is data**: the schedule (`cosmiq.schedule/1`), the observables and the emulator's
  options. Your code never leaves your laptop; it runs on your box only through Code Studio.
- **One request per warm training step**: the values and their derivatives come back in one
  answer to one `POST /v1/jobs`.
- **`cq.remote.local()`** has the same API and runs each job in this process, through the very
  function a box answers with (`cq.remote.execute`). It needs no account: tests and offline
  work use it, and [tutorial 4](tutorials/04_remote_offline.py) runs on it.

Remote jobs are behind a switch on the site and open to staff only until v0.1. The virtual QPU,
a shared, hardware-like target, is [below](#the-virtual-qpu).

## The API key

Make a key on your account page ("API keys"). It's shown once. cosmiq reads it from, in order:

1. `session(..., api_key="cq_...")`;
2. the `COSMIQ_API_KEY` environment variable;
3. `~/.config/cosmiq/credentials`: the key on a line of its own (or `api_key = cq_...`). The
   file must be readable by you alone (`chmod 600`); cosmiq refuses it otherwise.

The key is masked wherever cosmiq shows it (`ApiKey('cq_abcd1234_…')`), never logged, and
never put in an error. cosmiq talks to the site over HTTPS only, with certificate checks always
on, and follows no redirect. `COSMIQ_URL` points it at another site
(default `https://identityoperator.com`).

**A python.org Python on macOS** ships without CA certificates until you run "Install
Certificates.command" in its folder under `/Applications`: cosmiq's error says so, and
`SSL_CERT_FILE` pointing at a CA bundle works too. cosmiq never turns verification off.

## Sessions

```python
box = cq.remote.session(
    "emu:cpu",  # or "emu:gpu"
    max_minutes=60,  # the longest the box may run; your plan's limit caps it
    idle_minutes=10,  # stop it after this long without a job; your plan's idle stop caps it
    tier=None,  # a GPU tier; default: your plan's lowest
    keep=False,  # True: leave the box running when the with block ends
)
```

`session()` starts a box, or reuses your live one of that kind, and waits until it's ready.
The boot marks ("rented", "worker up", ...) go to the `cosmiq.remote` logger, at INFO:
`logging.basicConfig(level=logging.INFO)` shows them. Leaving the `with` block stops the box
unless `keep=True`; `box.close()` does it by hand, and `box.status()` returns a
`SessionStatus` (the site's view: state, marks, times).

A session is a box billed in minutes, like Code Studio's. Jobs have no charges of their own.
**A job that runs again** after its box's worker was lost (a crash, a kill) costs the minutes it
takes again; the site makes sure it's accepted once.

## Running jobs

`box.run(schedule, *, observables=None, shots=None, seed=None, emulator=None, noise=None,
trajectories=None, dt=None, spec=None, gradient="auto")` takes `Emulator.run`'s arguments:

- `schedule`: a program's output (its gradient comes back), or a `ScheduleData`;
- `emulator`: the options to run with (precision, method, backend, gradient, tol, max_memory,
  samples-only mode). Default: `box.emulator`, which you may set. Its torch device means nothing
  remotely: the target decides. `precision="auto"` resolves on the laptop, as the box would:
  double on `emu:cpu`, single on `emu:gpu`;
- `noise`: `None` or `"device"`, the device's calibrated model;
- `spec`: a `DeviceSpec` for a device the box doesn't bundle (it travels with the job).

`box.submit(...)` takes the same arguments and returns a `RemoteJob` at once: `job.id`,
`job.status()`, `job.result(timeout=None)` (an `EmulationResult` detached from any graph) and
`job.cancel()`. Waiting is done with long-polls only.

### Gradients

The box differentiates with respect to the schedule's **slots** (its free values, the
numbers your parameters produced), and your laptop holds $\theta \to \text{slots}$: `drive()` may be any torch
code, and the device's straight-through rounding stays on your graph. `run()` returns
expectations attached to that graph, so `loss.backward()` gives local autograd's gradient.

How $\partial y/\partial\,\text{slots}$ comes back (`gradient=`):

- **`"auto"`** takes **the Jacobian** in the same job while a row has $O \le 64$ scalar outputs
  and $B \cdot O \cdot S \le 524{,}288$ ($B$ rows, $S$ slots). The box takes one reverse pass per output, over every
  row at once (rows are independent), and your backward pass contracts it here.
- Beyond that, it warns once per session and takes **the vjp path**: the backward pass sends
  your cotangents in a second job and gets $\partial L/\partial\,\text{slots}$ back, two requests per step. The forward
  job asks for a vjp of zero cotangents, which the box answers without a reverse pass, so its
  forward is a gradient run: the values are the ones local autograd would differentiate.
  `probabilities()` ($O = 2^N$) and `correlation()` ($O = N^2$) usually take this path. The
  cotangents travel as `ndarray` objects (8 bytes a value, about 11 in base64), so they must be
  finite, and they count towards the job's 1 MiB: before the forward job is sent, the client
  works out the size the backward job will have, and refuses a run whose backward job wouldn't
  fit, naming how many rows would and the largest observable. Nothing is sent, so no box minutes
  are spent on a gradient that couldn't come back.
- `"jacobian"` and `"vjp"` choose; `"none"` asks for no gradient.

No gradient comes back in shot mode, in samples-only mode, from an emulator with
`gradient="none"`, for a `ScheduleData`, or under `torch.no_grad()`: the expectations are then
plain tensors. A run's report carries the box's certificate and gradient mode once the
backward pass ran, as locally.

### What 4a doesn't carry

Each is refused with `NotImplementedError`, naming the argument and what to do locally:

| Not carried | Instead |
| --- | --- |
| `initial=` | run locally, `cq.Emulator().run(schedule, initial=...)` |
| `keep_state=True` | `observables=[cq.emulator.probabilities()]`, or run locally |
| a `NoiseModel` object | `noise="device"` (an empty model is no noise, and is sent as such) |
| `diagonal(fn)` (code) | `diagonal(fn(bits))`, its weights, with `bits` the $[2^N, N]$ basis |
| `diagonal` weights that require grad | `weights.detach()`, or run locally |
| an `Observable` of your own | `density()`, `correlation()`, `probabilities()`, `projector(...)`, `diagonal(weights)` |

`probabilities(allow_large=True)` travels as `probabilities()`: a result that large wouldn't
fit the 8 MiB inline cap anyway.

## PennyLane circuits

`qml.device("cosmiq.remote", wires=4, session=box)` runs `cosmiq.emulator`'s circuits
(single-qubit gates around `RydbergEvolution` blocks) on the session's box, in analytic mode,
with one request per training step: [docs/pennylane.md](pennylane.md#on-your-own-box-cosmiqremote).
Its jobs carry circuits instead of a schedule (below), and the box needs PennyLane to run them.

## SPSA and finite differences: one job

`cq.gradients.estimate(program, loss_fn, method="spsa" | "finite-diff", emulator=box, ...)`
works as with an `Emulator`, using `box.emulator`'s options:

1. The evaluation points depend only on $\theta$, the step and the seed, never on a value, so a
   first pass of the estimator records them.
2. Your laptop evaluates `drive()` at every point, and sends all the schedules in **one job**,
   one row group per point, group k seeded `child_seed(root, "run", k)` as the local estimator
   seeds run k (rows indexed from 0 in each group).
3. The box returns each group's result, and a second pass of the estimator runs on them.

So the estimate equals the local one **bitwise**, in the same image at the same precision.
Across machines (another CPU, a GPU in single precision) they agree statistically. Since remote
runs keep no state, `loss_fn` reads the emulator's observable
(`box.emulator = cq.Emulator(observable=density())`) or the shots (`shots=`).

When `drive()` moves the skeleton (a time or a fixed value that depends on $\theta$), the points go
in one job per skeleton, all sent before any is waited for. A job also holds at most 4,096 rows
and stays inside 1 MiB, so a very large evaluation takes several jobs, sent together too.
`method="adjoint"`, `"checkpoint"` and `"auto"` take one job, through the gradient bridge.

## Errors

- **`ConstraintError`**: the box checked your program against its device and refused it
  (D25), with the violations, as a local check would report them. The box checks the values as
  they came, rounding nothing again: a schedule a cosmiq program discretised passes unchanged.
  A schedule with no device (run with `spec=`) isn't checked, as locally.
- **`RemoteError`** for everything else, with `.code`, `.job_id` and `.status`:
  - a job's codes: `invalid_job` (well formed, but it can't run), `unsupported_field` (a field
    the box's cosmiq doesn't know: upgrade it), `unsupported_capabilities` (the schedule's device
    version isn't the box's), `too_large` (the result would exceed 8 MiB: fewer outputs, or the
    vjp path), `timeout`, `run_error` (anything raised while running: its first line),
    `interrupted` (cancelled), `worker_lost`, `session_ended`, `expired`; `.status` is then the
    job's (`"failed"`, `"cancelled"`, `"expired"`);
  - the site's codes for a refused request (`NO_SESSION`, `RATE_LIMITED`, `PLAN_LIMIT`,
    `NO_CREDITS`, `CPU_OFF`, `UNAUTHORIZED`, ...), with `.status` the HTTP status;
  - the client's own: `network` (no answer after the retries), `tls`, `credentials`, `bad_url`,
    `bad_response` (including a reused session of the other kind), `session_failed` (the box
    failed to boot), `session_closed`, `result_gone` (results are kept 24 hours after they are
    first fetched), `mismatched_result`, and `blockade_local_only` (an
    `Emulator(space="blockade")` given to a session or to the `cosmiq.remote` device: a job
    carries no space, so it runs only through `Emulator.run` in your process).

**Every result is checked against its job**: its `job_digest` must be the sha256 of the job's
bytes as sent (the site serves them byte for byte), and every job view must be the awaited
job's. Anything else raises `mismatched_result`, and its values are never used.

The client retries connection errors, 502, 503 and 429 (waiting `Retry-After`), with a
jittered backoff, up to 9 attempts; an idempotency key still in flight (`409 IN_FLIGHT`) for at
least 75 s, past the site's 60 s window; and a long-poll the site answers `503 BUSY` (its open
waits are full) for up to 5 minutes, after each `Retry-After`. Never 504. Every submit carries
one `Idempotency-Key`, reused on its retries, so a dropped answer never creates a second job: the
replayed creation sends the client on to `GET /v1/jobs/{id}?wait=25`.

**Long-polls never spin**: when one comes back in under a second with nothing new, the next
request waits first, 0.25 s doubling up to 2 s, and anything new resets the wait.

Every request is logged at DEBUG on `cosmiq.remote.http`, as `METHOD path -> status (seconds)`,
without the key or any body: the request log.

## The virtual QPU

`vqpu:cosmiq-ref-1` (and `vqpu:cosmiq-ref-1-ideal`, `vqpu:cosmiq-ref-1-future`) is the
virtual QPU: a shared queue that behaves like hardware. It returns shots only, runs the
device's full calibrated noise (`noise="hardware"`: T0, T1, T2, T3, the ramp filter and loss
during the sequence; [emulator.md](emulator.md#noisehardware-t2-the-ramp-filter-and-loss-during-the-sequence)),
rounds your waveform onto the device's grid, draws a seed you never see, and reports the
device versions it ran.

```python
with cq.remote.session("vqpu:cosmiq-ref-1") as qpu:  # no max_minutes: it starts nothing
    shots = qpu.run(program(), shots=500).shots  # one Shots per row, seed None
    grad = cq.gradients.estimate(program, loss, method="spsa", emulator=qpu, shots=500)
```

- **The session** takes no `max_minutes`, `idle_minutes` or `tier` (a TypeError: it's a queue,
  not a box of yours) and starts and stops nothing; it's still a context manager.
- **A run** takes `shots` (1 to 1,000 per row, each shot its own trajectory) and `clock`:
  `"fast"` (the default) returns when the shots are computed and reports the hardware time
  they would have taken; `"realistic"` holds the result until that time has passed on the
  device's timeline. **The box owns the physics** (the honesty rule, gaps/C §5.10): passing
  observables, a gradient, `initial`, `keep_state`, `noise`, `trajectories`, `dt`, `spec`,
  `emulator` or `seed` raises FormatError before anything is sent. The program must target the
  device (`program.to_target("cosmiq-ref-1")`). The result has shots, no expectations, and a
  report holding only the device, `dt`, `n_cells`, `shots`, `calibration_id` and `wall_seconds`.
- **`cq.gradients.estimate(..., emulator=qpu, shots=n)`** runs SPSA (or finite differences) as
  on any session: every evaluation point in one job, one row group each, with null seeds (the
  site's seed is the only one).
- **`qpu.status()`** returns the target's `TargetStatus` from `GET /v1/targets`: `status`
  (`online`, `calibrating`, `maintenance` or `offline`), `queue_depth`, `next_window` (a
  maintenance window's start and end, or None), `calibration_id`, `shot_rate_hz` and
  `job_overhead_s` (the shot clock: a job's projected time is the overhead plus its shots over
  the rate), `max_atoms` (the most atoms it emulates) and `keys` (the receipt keys).

### Receipts

A vQPU job's view carries the site's **receipt** beside its result, and a signature:

```python
job = qpu.submit(program(), shots=500)
receipt = job.receipt()  # waits for the job, then checks its receipt with the site's keys
keys = qpu.status().keys  # the keys, with their validity dates
cq.remote.verify(view, keys, job=sent)  # the same check on a job view (GET /v1/jobs/{id})
```

The receipt is `{"domain": "cosmiq.vqpu-receipt/1", "key_id", "job_id", "target", "device_id",
"capabilities_version", "calibration_id", "emulator", "job_digest", "result_digest",
"queued_at", "started_at", "released_at", "projected_seconds", "clock"}`; the signature is
ed25519 over the UTF-8 bytes of its RFC 8785 canonical JSON (keys sorted by UTF-16 code units;
an integer beyond $\pm 2^{53}$ or a string that isn't valid Unicode is refused). `verify(view, keys, *,
job=None, job_id=None)` checks, in order: the domain; that the receipt names this job (its
`job_id` is the view's `id`, and `job_id` when given) and, given the job sent, its `target`; that
the key is the site's and was valid when the result was released (from `valid_from`, before
`valid_until`); the signature; that `result_digest` is the sha256 of the view's result
(canonical JSON); and, given the job, its `job_digest`. Two submissions of one document share
their `job_digest`, so it's the site-assigned, signed `job_id` that ties a receipt to its job. It
returns the receipt; any failure, whatever the view or the keys hold, raises
`RemoteError("bad_receipt")`. `job.receipt()` passes its own id and the job it sent, and fetches
the keys from `/v1/targets` once per session, and once more when a receipt names a key it
hasn't seen (after a rotation); `verify=False` returns the receipt unchecked. The signature check needs the optional extra: `pip install
"cosmiq[verify]"` (cryptography); without it, `verify` raises ImportError naming it.

**What a receipt proves:** that the site accepted this result for this job from one of its pool
boxes. It doesn't prove the computation: the pool's boxes run on third-party hosts.

### A vQPU job

A `cosmiq.job/1` for a `vqpu:*` target carries exactly: `session_id: null`; a schedule built
for the target's device (no circuits); `spec: null`; no observables; `gradient: null`; `shots`
from 1 to 1,000; every group's `seed: null`; `emulator` exactly `{"precision": "double",
"method": "split", "backend": "torch-kron", "gradient": "none", "tol": null, "n_sub": null,
"order": null, "samples_only": true, "max_memory": null}`; `run` exactly `{"noise": "hardware",
"trajectories": null, "dt": null}`; and optionally `"vqpu": {"clock": "fast" | "realistic"}`
(refused on `emu:*` targets). Its schedule document holds only the format's own keys
(`format`, `skeleton`, `rows`, `digest`, `metadata`, and `jacobian`, which must be null), and
`limits.max_seconds` is at most 3,600. `format`, `client` (the writer's cosmiq and front end) and
`metadata` (up to 4 KiB, returned in the job view) are allowed too: none of them reaches the
physics. Anything else is refused with `invalid_job`, naming the field and the rule. Its
result's `box` holds only `cosmiq` and `capabilities_version`, its `outputs.shots` carry no
`seed`, its reports keep only the fields above, its `warnings` are empty, and a `vqpu` block
says what ran: `{"device_id", "capabilities_version", "calibration_id", "emulator": "cosmiq
<version>", "shots_total", "run_seconds"}`. Every other result keeps its full box and reports.

`run.noise: "hardware"` works on `emu:*` jobs too (forward only: a gradient with it is refused),
so the same program runs on `emu:cpu` and on the virtual QPU with the same physics.

### The site's request caps

The site takes a vQPU job of at most **256 rows** and at most **100,000 shots in all** (shots $\times$
rows), for analog and digital jobs alike (`validate.ts`). The client keeps to them before
anything is sent (Stage 8.5):

- `run` and `submit` are one job each (one id, one receipt), so a schedule past a cap is refused
  with the site's own code and text: `RemoteError("invalid_job")`, "A job has at most 256 rows;
  this one has N." ("A digital job has …" for a digital one) or "A vQPU job takes at most
  100,000 shots in all (shots × rows).". A rehearsed session refuses the same jobs with the same
  error, through the same check.
- `cq.gradients.estimate(..., emulator=qpu, shots=n)` packs its evaluation points into jobs of
  at most min(256, ⌊100,000 / n⌋) rows on a vQPU session (instead of 4,096), all sent before any
  is waited for. A point is never split: one point past the caps alone is refused as above.
- `SamplerV2` and `EstimatorV2` already send a pub as chunks of min(256, ⌊100,000 / shots⌋)
  rows ([qiskit.md](qiskit.md)).

### Caps

A vQPU session can cap what it sends, in vQPU seconds, shots and jobs. There are no money
units (D54):

```python
with cq.remote.session("vqpu:cosmiq-ref-1", max_vqpu_seconds=300, max_shots=100_000) as qpu:
    qpu.run(program(), shots=500)
    qpu.budget()  # Budget(max_vqpu_seconds, spent_vqpu_seconds, max_shots, spent_shots, max_jobs, jobs)
```

- **The projection** is the site's own: `job_overhead_s + shots_total / shot_rate_hz`, with the
  same float64 operations in the same order (`sdk_vqpu_fixes_2.sql:520`), on the shot clock
  that `status()` reads when the session opens. `shots_total` is shots $\times$ rows: the schedule's
  rows for an analog job, the parameter rows for a digital one.
- **Before each job is sent** (`run`, `submit`, `cq.gradients.estimate`, and `SamplerV2` and
  `EstimatorV2` jobs alike), the job's projection, shots and count are checked against what's
  left. A job that would pass a cap raises `RemoteError("vqpu_budget")`, naming its projection
  and what's left, and nothing is sent. The jobs of one call (an estimate's, a pub's chunks) are
  checked together: all are sent, or none.
- **What's counted** is what the site booked: the job view's `projected_seconds`, once the site
  accepts the job. A capped session sends each job without waiting (`wait=0`), so a job is still
  queued when it's counted. If the shot clock changed after the status read and the booked
  seconds pass the cap, the job is cancelled while queued and `vqpu_budget` is raised. If the
  cancel finds it already running, it stays counted, and the error says so.
- **A post with no answer** (a connection error or timeout) stays counted at its projection:
  the job may exist or not, so the session's budget stays charged, and later jobs may be
  refused early. That errs on the safe side.
- **`budget()`** is a `Budget(max_vqpu_seconds, spent_vqpu_seconds, max_shots, spent_shots,
  max_jobs, jobs)`, the caps None when unset. A session opened without caps has none
  (FormatError).
- The caps take a finite number of seconds $> 0$ and whole numbers $\ge 1$. An `emu:*` session takes
  none of them (a TypeError), and a rehearsal refuses them (`NOT_IN_V1`: caps aren't rehearsed).

**What's claimed, as tested:** the caps hold within one process, across its threads (exit C2:
500 random sequences of analog and digital jobs on 1 to 8 threads), except a job booked above
its projection that was already running when cancelled. They aren't enforced across
processes, or by the site. A projection that changes after the status read is caught when the
job is accepted, and that job is cancelled while queued (exit C3). Tested against the
in-process fake sites; not run on real boxes.

## Limits

| Limit | Value |
| --- | --- |
| A job | 1 MiB of canonical JSON |
| Rows per job | 4,096 |
| A result | 8 MiB inline (`too_large` above) |
| Shots | $10^6$ per row, $10^7$ per job |
| A job's run time (`limits.max_seconds`) | the session's `max_minutes`, at most 24 hours |

## The formats

`cosmiq.formats.dumps` and `loads` read and write both documents as plain dicts, checked
against their models; `formats.schema("job" | "result")` gives the JSON Schemas, committed
as `schemas/job-1.json` and `schemas/result-1.json`.

- **`cosmiq.job/1`** forbids unknown fields: a box that doesn't know one refuses the job,
  since a dropped option could silently change the physics. Seeds are decimal strings
  (JavaScript can't hold integers above $2^{53}$), and `metadata` may hold no integer beyond $\pm 2^{53}$.
  A vjp job's cotangents are nested numbers or `ndarray` objects (`f8`, shaped like their
  values; cosmiq sends ndarrays), finite either way. A newer version is refused with "upgrade
  cosmiq to ≥ X", X being the writer's version.
- **The size caps** (1 MiB for a job, 8 MiB for a result) are checked on the UTF-8 bytes before
  the JSON is parsed: `loads` reads the top-level `"format"` with a cheap scan first.
- **A circuits job** (the remote PennyLane device) has `"payload": {"circuits": [...]}`
  instead of a schedule: up to 64 circuits, each its wires ($N \le 30$), its operations in tape
  order (gates as `{"gate", "wires", "params"}`; blocks as `{"block": <one-row
  cosmiq.schedule/1>, "wires", "dt"}`), up to 64 measurements (`expval` and `var` of an
  observable tree, `probs` of wires or of an observable), and `trainable`, the parameters a
  Jacobian is taken for. It's analytic and noise-free: no groups, shots, observables or `run`
  options, and its gradient is `{"kind": "jacobian"}` (no vjp); with
  `emulator.gradient: "none"`, a trainable parameter in or before a block is refused
  (`invalid_job`: the block would keep no gradient). Its result has `outputs.circuits` (each
  measurement's value) and `derivatives.circuits` (each measurement's Jacobian,
  `[*value_shape, P]`), and one report per block run. A schedule's result has at least one
  report.
- **`cosmiq.result/1`** ignores unknown fields, so an older client reads a newer box's result.
  Large outputs are `ndarray` objects, `{"dtype": "f8" | "u1", "shape": [...], "b64": ...}`, the
  base64 of the raw little-endian C-order buffer: NaN survives, which JSON numbers can't hold.
  Each row's `Shots` carries its labels, `pre` and `post` images, seed and device.

### Reports

A result has one report per row group: the group's `EmulationReport` in JSON types, with
these fields: `device` (the device ref), `torch_device`, `dt`, `n_cells`, `batch_size`,
`trajectories`, `shots`, `shots_per_trajectory`, `effective_sample_size`, `noise_used`,
`noise_unused`, `calibration_id`, `seed` (a decimal string, or null), `chunks`,
`checkpointed`, `wall_seconds`, `notes`, and `engines`, one per chunk: its `EngineInfo` as
`method`, `backend`, `precision` (the dtype, "complex128" or "complex64"), `order`, `n_sub`,
`error_estimate`, `re_estimated`, `estimate_seconds`, `wall_seconds`, `peak_memory`,
`certificate`, `gradient_mode` and `notes`. The standard errors are in the outputs.

The client builds one `EmulationReport` from them:

- **one group**: that group's report, the standard errors from the outputs;
- **several groups**: the first group's report, except that `batch_size`, `chunks` and
  `wall_seconds` are summed over the groups, `checkpointed` is true if any group's was, the
  engines are every group's in order, the standard errors are the whole result's, and the notes
  are the first group's, then for each later group one note, "rows a-b ran as their own group:
  seed S, C chunk(s), T s", followed by its own notes that the first group didn't have.

Remote `estimate` reads each group as its own run, with its own report.

## On the box

- **`cosmiq.remote.execute(job, *, lease=None)`** is the pure function behind a box's answer. It takes the
  job (a dict, or its JSON text) and returns the result, or `{"error": {"code", "message",
  "details"}}`; it never raises for a bad job or a failed run. `local()` calls it directly.
  `unsupported_field` details name the `field` and the box's `cosmiq` version; `constraint`
  details hold the rule ids (`rules`) and the violations.
- **A vQPU job** runs only with the site's `lease = {"seed": "<decimal 63-bit>", "max_atoms":
  n}` (`invalid_job` without one, or with more atoms than it allows). Group k is seeded
  `child_seed(int(lease["seed"]), "group", k)`. The box `discretize`s the schedule (rounds it
  onto the device's grid, then checks it: a refusal is `constraint`), so a change inside one
  grid cell gives bitwise the same shots, then runs each group with `noise="hardware"`,
  samples-only, one trajectory per shot, in complex128 on `torch-kron` (on `cuda:0` when the box
  has CUDA). Other jobs ignore a lease.
- **A circuits job** needs PennyLane on the box (`cosmiq[pennylane]`); a box without it
  refuses one with `unsupported_field`. Each block is device-checked as it came, as a schedule
  is, and runs as the local device runs it; the values come from a run without gradients, and
  a Jacobian from a second, gradient run, in which only the trainable parameters require grad
  (an emulator run chooses its steps by whether a gradient is taken, so this is what the local
  device's own runs do). A result's `reports` hold one per block of the value runs (none for
  gates alone), in circuit then op order.
- **The job process** is `python -m cosmiq.remote._worker [--target emu:cpu | emu:gpu]`, one
  long-lived child per box, needing only cosmiq's own install (torch, numpy, pydantic). It
  speaks newline-delimited JSON: stdin carries `{"type": "job", "job_id", "job"}`, stdout the
  protocol only (anything else written there lands on stderr, with the logs). It writes
  `{"type": "ready", "cosmiq", "torch", "device"}` first, then one `{"type": "result",
  "job_id", "result"}` or `{"type": "error", "job_id", "code", "message", "details"}` per job.
  A job runs on `cuda:0` when CUDA is available and its target is `emu:gpu`, else on the CPU;
  the ready line's device says the same for the box's `--target` (without one, whenever CUDA is
  available). SIGINT answers `interrupted` for the job in hand and ends the process with 130;
  between jobs it ends it with 130 and nothing more. Each line goes out whole: a SIGINT that
  arrives meanwhile waits until it's written. A line that isn't a job (not JSON, nested too
  deeply, too long) is answered `invalid_job`. Between jobs, the process gives CUDA's cached
  memory back to the box. The parent starts a new process after a signal, and enforces the
  lease's time limit. A job line may carry the site's `"lease": {"seed", "max_atoms"}`, which
  goes to `execute`. **`--once`** answers one line and exits with 0 (EOF before a job: 0 too),
  so each vQPU job gets a fresh process; **`--prespawn`** is `--once` with a tiny warm-up run
  (the emulator's imports and first calls) before the ready line, so the parent can start it
  while it waits for a lease. A SIGINT before the ready line (while torch is still being
  imported) also ends the process with 130, in every mode.

## Against a local stack

Tests against the site's local Docker stack may use plain HTTP:
`COSMIQ_INSECURE_HTTP_FOR_TESTS=1` with `COSMIQ_URL=http://localhost:3000` (or a private
address, such as a compose service name). Anywhere else, plain HTTP is refused.
