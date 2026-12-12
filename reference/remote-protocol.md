# The remote protocol

How [remote jobs](../docs/remote.md) travel: the job and result formats, the virtual QPU's jobs and
receipts, the client's retries, and the worker process on a box. You need this page only to
build a box, a site or another client; the guide covers using them.

## The client

### Where the gradient comes from

The box differentiates with respect to the schedule's **slots** (its free values, the numbers
your parameters produced), and your laptop holds $\theta \to \text{slots}$: `drive()` may be any
torch code, and the device's straight-through rounding stays on your graph.

How $\partial y/\partial\,\text{slots}$ comes back (`gradient=`):

- **`"auto"`** takes **the Jacobian** in the same job while a row has $O \le 64$ scalar outputs
  and $B \cdot O \cdot S \le 524{,}288$ ($B$ rows, $S$ slots). The box takes one reverse pass
  per output, over every row at once, and your backward pass contracts it locally.
- Beyond that, it warns once per session and takes **the vjp path**: the backward pass sends
  your cotangents in a second job and gets $\partial L/\partial\,\text{slots}$ back, two
  requests per step. The forward job asks for a vjp of zero cotangents, which the box answers
  without a reverse pass, so its forward is a gradient run: the values are the ones local
  autograd would differentiate. `probabilities()` ($O = 2^N$) and `correlation()` ($O = N^2$)
  usually take this path. The cotangents travel as `ndarray` objects (8 bytes a value, about 11
  in base64), so they must be finite, and they count towards the job's size cap: before the
  forward job is sent, the client works out the size the backward job will have, and refuses a
  run whose backward job wouldn't fit, naming how many rows would and the largest observable.
- `"jacobian"` and `"vjp"` choose; `"none"` asks for no gradient.

No gradient comes back in shot mode, in samples-only mode, from an emulator with
`gradient="none"`, for a `ScheduleData`, or under `torch.no_grad()`. A run's report carries the
box's certificate and gradient mode once the backward pass ran, as locally.
`probabilities(allow_large=True)` travels as `probabilities()`.

### SPSA and finite differences

`cq.gradients.estimate(..., emulator=box)`:

1. The evaluation points depend only on $\theta$, the step and the seed, never on a value, so a
   first pass of the estimator records them.
2. Your laptop evaluates `drive()` at every point, and sends all the schedules in one job, one
   row group per point, group k seeded `child_seed(root, "run", k)` as the local estimator
   seeds run k (rows indexed from 0 in each group).
3. The box returns each group's result, and a second pass of the estimator runs on them.

So the estimate equals the local one bitwise, in the same image at the same precision. Across
machines (another CPU, a GPU in single precision) they agree statistically. When `drive()`
moves the skeleton (a time or a fixed value that depends on $\theta$), the points go in one job
per skeleton, all sent before any is waited for. A very large evaluation that passes a job's
row or size cap takes several jobs, sent together too. `method="adjoint"`, `"checkpoint"` and
`"auto"` take one job, through the gradient bridge. Remote `estimate` reads each group as its
own run, with its own report.

### Checking results

Every result is checked against its job: its `job_digest` must be the sha256 of the job's bytes
as sent (the site serves them byte for byte), and every job view must be the awaited job's.
Anything else raises `mismatched_result`, and its values are never used.

### Retries and long-polls

The client retries connection errors, 502, 503 and 429 (waiting `Retry-After`), with a jittered
backoff, up to 9 attempts; an idempotency key still in flight (`409 IN_FLIGHT`) for at least
75 s, past the site's 60 s window; and a long-poll the site answers `503 BUSY` (its open waits
are full) for up to 5 minutes, after each `Retry-After`. Never 504. Every submit carries one
`Idempotency-Key`, reused on its retries, so a dropped answer never creates a second job: the
replayed creation sends the client on to `GET /v1/jobs/{id}?wait=25`. Waiting is done with
long-polls only.

**Long-polls never spin**: when one comes back in under a second with nothing new, the next
request waits first, 0.25 s doubling up to 2 s, and anything new resets the wait.

Every request is logged at DEBUG on `cosmiq.remote.http`, as `METHOD path -> status (seconds)`,
without the key or any body. cosmiq follows no redirect, and `COSMIQ_URL` points it at another
site (default `https://identityoperator.com`).

### Every error code

- **A job's codes:** `invalid_job` (well formed, but it can't run), `unsupported_field` (a field
  the box's cosmiq doesn't know: upgrade it), `unsupported_capabilities` (the schedule's device
  version isn't the box's), `too_large` (the result would exceed its cap: fewer outputs, or the
  vjp path), `timeout`, `run_error` (anything raised while running: its first line),
  `interrupted` (cancelled), `worker_lost`, `session_ended`, `expired`; `.status` is then the
  job's (`"failed"`, `"cancelled"`, `"expired"`).
- **The site's codes** for a refused request (`NO_SESSION`, `RATE_LIMITED`, `PLAN_LIMIT`,
  `NO_CREDITS`, `CPU_OFF`, `UNAUTHORIZED`, ...), with `.status` the HTTP status.
- **The client's own:** `network` (no answer after the retries), `tls`, `credentials`,
  `bad_url`, `bad_response` (including a reused session of the other kind), `session_failed`
  (the box failed to boot), `session_closed`, `result_gone` (results are kept 24 hours after
  they are first fetched), `mismatched_result`, `blockade_local_only` (an
  `Emulator(space="blockade")` given to a session or to the `cosmiq.remote` device),
  `cells_local_only` (an `Emulator(cells="cf4")` given to a session or to the `cosmiq.remote`
  device),
  `vqpu_budget` and `bad_receipt`.

A `ConstraintError` from the box is the device check: the box checks the values as they came,
rounding nothing again, so a schedule a cosmiq program discretised passes unchanged. A schedule
with no device (run with `spec=`) isn't checked, as locally.

## The virtual QPU

### Sessions and runs

- **The session** takes no `max_minutes`, `idle_minutes` or `tier` (a TypeError: it's a queue,
  not a box of yours) and starts and stops nothing; it's still a context manager.
- **A run** takes `shots` (1 to 1,000 per row, each shot its own trajectory) and `clock`.
  Passing observables, a gradient, `initial`, `keep_state`, `noise`, `trajectories`, `dt`,
  `spec`, `emulator` or `seed` raises FormatError before anything is sent. The result has
  shots, no expectations, and a report holding only the device, `dt`, `n_cells`, `shots`,
  `calibration_id` and `wall_seconds`.
- **`cq.gradients.estimate(..., emulator=qpu, shots=n)`** puts every evaluation point in one
  job, one row group each, with null seeds (the site's seed is the only one).
- **`qpu.status()`** returns the target's `TargetStatus` from `GET /v1/targets`: `status`
  (`online`, `calibrating`, `maintenance` or `offline`), `queue_depth`, `next_window` (a
  maintenance window's start and end, or None), `calibration_id`, `shot_rate_hz` and
  `job_overhead_s` (the shot clock: a job's projected time is the overhead plus its shots over
  the rate), `max_atoms` (the most atoms it emulates) and `keys` (the receipt keys).

### Request caps

The site takes a vQPU job of at most **256 rows** and at most **100,000 shots in all** (shots
$\times$ rows), for analog and digital jobs alike. The client keeps to them before anything is
sent:

- `run` and `submit` are one job each (one id, one receipt), so a schedule past a cap is refused
  with the site's own code and text: `RemoteError("invalid_job")`, "A job has at most 256 rows;
  this one has N." ("A digital job has …" for a digital one) or "A vQPU job takes at most
  100,000 shots in all (shots × rows).". A rehearsed session refuses the same jobs with the
  same error, through the same check.
- `cq.gradients.estimate(..., emulator=qpu, shots=n)` packs its evaluation points into jobs of
  at most min(256, ⌊100,000 / n⌋) rows on a vQPU session (instead of 4,096), all sent before
  any is waited for. A point is never split: one point past the caps alone is refused as above.
- `SamplerV2` and `EstimatorV2` send a pub as chunks of min(256, ⌊100,000 / shots⌋) rows.

### Session caps

- **The projection** is the site's own: `job_overhead_s + shots_total / shot_rate_hz`, with the
  same float64 operations in the same order, on the shot clock that `status()` reads when the
  session opens. `shots_total` is shots $\times$ rows: the schedule's rows for an analog job, the
  parameter rows for a digital one.
- **Before each job is sent** (`run`, `submit`, `cq.gradients.estimate`, and `SamplerV2` and
  `EstimatorV2` jobs alike), the job's projection, shots and count are checked against what's
  left. A job that would pass a cap raises `RemoteError("vqpu_budget")`, naming its projection
  and what's left, and nothing is sent. The jobs of one call (an estimate's, a pub's chunks)
  are checked together: all are sent, or none.
- **What's counted** is what the site booked: the job view's `projected_seconds`, once the site
  accepts the job. A capped session sends each job without waiting (`wait=0`), so a job is
  still queued when it's counted. If the shot clock changed after the status read and the
  booked seconds pass the cap, the job is cancelled while queued and `vqpu_budget` is raised.
  If the cancel finds it already running, it stays counted, and the error says so.
- **A post with no answer** (a connection error or timeout) stays counted at its projection:
  the job may exist or not, so later jobs may be refused early. That errs on the safe side.
- **`budget()`** is a `Budget(max_vqpu_seconds, spent_vqpu_seconds, max_shots, spent_shots,
  max_jobs, jobs)`, the caps None when unset. A session opened without caps has none
  (FormatError).
- The caps take a finite number of seconds $> 0$ and whole numbers $\ge 1$. An `emu:*` session
  takes none of them (a TypeError), and a rehearsal refuses them (`NOT_IN_V1`).

### Receipts

The receipt is `{"domain": "cosmiq.vqpu-receipt/1", "key_id", "job_id", "target", "device_id",
"capabilities_version", "calibration_id", "emulator", "job_digest", "result_digest",
"queued_at", "started_at", "released_at", "projected_seconds", "clock"}`; the signature is
ed25519 over the UTF-8 bytes of its RFC 8785 canonical JSON (keys sorted by UTF-16 code units;
an integer beyond $\pm 2^{53}$ or a string that isn't valid Unicode is refused).

```python
keys = qpu.status().keys  # the keys, with their validity dates
cq.remote.verify(view, keys, job=sent)  # the check on a job view (GET /v1/jobs/{id})
```

`verify(view, keys, *, job=None, job_id=None)` checks, in order: the domain; that the receipt
names this job (its `job_id` is the view's `id`, and `job_id` when given) and, given the job
sent, its `target`; that the key is the site's and was valid when the result was released
(from `valid_from`, before `valid_until`); the signature; that `result_digest` is the sha256 of
the view's result (canonical JSON); and, given the job, its `job_digest`. Two submissions of
one document share their `job_digest`, so it's the site-assigned, signed `job_id` that ties a
receipt to its job. It returns the receipt; any failure, whatever the view or the keys hold,
raises `RemoteError("bad_receipt")`. `job.receipt()` passes its own id and the job it sent,
and fetches the keys from `/v1/targets` once per session, and once more when a receipt names a
key it hasn't seen (after a rotation); `verify=False` returns the receipt unchecked. Without
the `verify` extra (cryptography), `verify` raises ImportError naming it.

### A vQPU job

A `cosmiq.job/1` for a `vqpu:*` target carries exactly: `session_id: null`; a schedule built
for the target's device (no circuits); `spec: null`; no observables; `gradient: null`; `shots`
from 1 to 1,000; every group's `seed: null`; `emulator` exactly `{"precision": "double",
"method": "split", "backend": "torch-kron", "gradient": "none", "tol": null, "n_sub": null,
"order": null, "samples_only": true, "max_memory": null}`; `run` exactly `{"noise":
"hardware", "trajectories": null, "dt": null}`; and optionally `"vqpu": {"clock": "fast" |
"realistic"}` (refused on `emu:*` targets). Its schedule document holds only the format's own
keys (`format`, `skeleton`, `rows`, `digest`, `metadata`, and `jacobian`, which must be null),
and `limits.max_seconds` is at most 3,600. `format`, `client` (the writer's cosmiq and front
end) and `metadata` (up to 4 KiB, returned in the job view) are allowed too: none of them
reaches the physics. Anything else is refused with `invalid_job`, naming the field and the
rule. Its result's `box` holds only `cosmiq` and `capabilities_version`, its `outputs.shots`
carry no `seed`, its reports keep only the fields above, its `warnings` are empty, and a
`vqpu` block says what ran: `{"device_id", "capabilities_version", "calibration_id",
"emulator": "cosmiq <version>", "shots_total", "run_seconds"}`. Every other result keeps its
full box and reports.

`run.noise: "hardware"` works on `emu:*` jobs too (forward only: a gradient with it is
refused).

## The formats

`cosmiq.formats.dumps` and `loads` read and write both documents as plain dicts, checked
against their models; `formats.schema("job" | "result")` gives the JSON Schemas, committed as
`schemas/job-1.json` and `schemas/result-1.json`.

- **`cosmiq.job/1`** forbids unknown fields: a box that doesn't know one refuses the job, since
  a dropped option could silently change the physics. Seeds are decimal strings (JavaScript
  can't hold integers above $2^{53}$), and `metadata` may hold no integer beyond $\pm 2^{53}$. A
  vjp job's cotangents are nested numbers or `ndarray` objects (`f8`, shaped like their values;
  cosmiq sends ndarrays), finite either way. A newer version is refused with "upgrade cosmiq to
  ≥ X", X being the writer's version.
- **The size caps** ([Named limits](../docs/claims/limits.md#runs-and-remote-jobs)) are checked on
  the UTF-8 bytes before the JSON is parsed: `loads` reads the top-level `"format"` with a
  cheap scan first.
- **A circuits job** (the remote PennyLane device) has `"payload": {"circuits": [...]}` instead
  of a schedule: up to 64 circuits, each its wires ($N \le 30$), its operations in tape order
  (gates as `{"gate", "wires", "params"}`; blocks as `{"block": <one-row cosmiq.schedule/1>,
  "wires", "dt"}`), up to 64 measurements (`expval` and `var` of an observable tree, `probs`
  of wires or of an observable), and `trainable`, the parameters a Jacobian is taken for. It's
  analytic and noise-free: no groups, shots, observables or `run` options, and its gradient is
  `{"kind": "jacobian"}` (no vjp); with `emulator.gradient: "none"`, a trainable parameter in
  or before a block is refused (`invalid_job`: the block would keep no gradient). Its result
  has `outputs.circuits` (each measurement's value) and `derivatives.circuits` (each
  measurement's Jacobian, `[*value_shape, P]`), and one report per block run. A schedule's
  result has at least one report.
- **`cosmiq.result/1`** ignores unknown fields, so an older client reads a newer box's result.
  Large outputs are `ndarray` objects, `{"dtype": "f8" | "u1", "shape": [...], "b64": ...}`,
  the base64 of the raw little-endian C-order buffer: NaN survives, which JSON numbers can't
  hold. Each row's `Shots` carries its labels, `pre` and `post` images, seed and device.

### Reports

A result has one report per row group: the group's `EmulationReport` in JSON types, with these
fields: `device` (the device ref), `torch_device`, `dt`, `n_cells`, `batch_size`,
`trajectories`, `shots`, `shots_per_trajectory`, `effective_sample_size`, `noise_used`,
`noise_unused`, `calibration_id`, `seed` (a decimal string, or null), `chunks`, `checkpointed`,
`wall_seconds`, `notes`, and `engines`, one per chunk: its `EngineInfo` as `method`, `backend`,
`precision` (the dtype, "complex128" or "complex64"), `order`, `n_sub`, `error_estimate`,
`re_estimated`, `estimate_seconds`, `wall_seconds`, `peak_memory`, `certificate`,
`gradient_mode` and `notes`. The standard errors are in the outputs.

The client builds one `EmulationReport` from them:

- **one group**: that group's report, the standard errors from the outputs;
- **several groups**: the first group's report, except that `batch_size`, `chunks` and
  `wall_seconds` are summed over the groups, `checkpointed` is true if any group's was, the
  engines are every group's in order, the standard errors are the whole result's, and the notes
  are the first group's, then for each later group one note, "rows a-b ran as their own group:
  seed S, C chunk(s), T s", followed by its own notes that the first group didn't have.

## On the box

- **`cosmiq.remote.execute(job, *, lease=None)`** is the pure function behind a box's answer.
  It takes the job (a dict, or its JSON text) and returns the result, or `{"error": {"code",
  "message", "details"}}`; it never raises for a bad job or a failed run. `local()` calls it
  directly. `unsupported_field` details name the `field` and the box's `cosmiq` version;
  `constraint` details hold the rule ids (`rules`) and the violations.
- **A vQPU job** runs only with the site's `lease = {"seed": "<decimal 63-bit>", "max_atoms":
  n}` (`invalid_job` without one, or with more atoms than it allows). Group k is seeded
  `child_seed(int(lease["seed"]), "group", k)`. The box `discretize`s the schedule (rounds it
  onto the device's grid, then checks it: a refusal is `constraint`), so a change inside one
  grid cell gives bitwise the same shots, then runs each group with `noise="hardware"`,
  samples-only, one trajectory per shot, in complex128 on `torch-kron` (on `cuda:0` when the
  box has CUDA). Other jobs ignore a lease.
- **A circuits job** needs PennyLane on the box (`cosmiq[pennylane]`); a box without it refuses
  one with `unsupported_field`. Each block is device-checked as it came, as a schedule is, and
  runs as the local device runs it; the values come from a run without gradients, and a
  Jacobian from a second, gradient run, in which only the trainable parameters require grad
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

Tests against a local Docker stack of the site may use plain HTTP:
`COSMIQ_INSECURE_HTTP_FOR_TESTS=1` with `COSMIQ_URL=http://localhost:3000` (or a private
address, such as a compose service name). Anywhere else, plain HTTP is refused.
