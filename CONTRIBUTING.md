# Contributing to cosmiq

## Sign your commits (DCO)

cosmiq uses the [Developer Certificate of Origin](https://developercertificate.org/) instead
of a contributor licence agreement. By signing off a commit, you state that you wrote it, or
otherwise have the right to submit it under the project's licence (Apache-2.0).

```bash
git commit -s -m "Explain the change"
```

`-s` adds a `Signed-off-by: Your Name <you@example.com>` line, which must match the commit's
author. CI checks every commit in a pull request. To fix a commit you forgot to sign:
`git commit --amend -s` for the last one, or `git rebase --signoff main` for several.

## Run the checks

```bash
uv sync               # the dev environment
tools/check_all.sh    # everything CI runs: format, lint, types, tests, coverage, API, build
```

- **Tests** never use the network (`pytest-socket`), and every warning is an error.
- **Coverage** must be 100% for every file, lines and branches (`tools/check_coverage.py`).
- **Heavy cells:** the two N = 13 memory cells of 6c-2's exit M (about 6.4 GB each) run only with
  `COSMIQ_EXIT_M=1`. The merge gate's box sets it, so every gate still runs them.
- **Types**: `mypy --strict`.
- **Style**: `ruff format` and `ruff check`.

## Release notes

Every change to `src/` comes with a release note, written with
[reno](https://docs.openstack.org/reno/):

```bash
uv run reno new short-slug-of-the-change
```

Fill in the sections that apply (features, upgrade, deprecations, fixes, security). Pull
requests that don't need one (a typo, an internal refactor) get the `no-release-note` label.

## Versions and deprecations

cosmiq follows [semantic versioning](https://semver.org/). Before 1.0, a minor release
(0.x → 0.x+1) may change the API, but never without warning:

1. **Deprecate first.** Mark the name with `cosmiq._deprecation.deprecated` (or warn with
   `CosmiqDeprecationWarning`), add a line to `api/deprecated.txt`, and write a
   `deprecations` release note saying what to use instead.
2. **Wait at least one minor release.**
3. **Then remove it**, with an `upgrade` release note.

CI enforces this. `api/public_api.txt` lists every public name, and every member, field and
parameter (its name, its kind, and whether it has a default). A pull request fails on a
change that breaks users' code (a removal; a removed, moved or newly required parameter; a new
required field; a change of kind) unless `api/deprecated.txt` shows it was deprecated in an
earlier release and its removal version has arrived. Its keys are `cosmiq.module.name`,
`cosmiq.module.Class.member` and `cosmiq.module.Class.method(arg)`. After 1.0, removals happen
only in major releases.

When the public API changes on purpose, regenerate the snapshot in the one pinned environment
(Linux, Python 3.12, with the pennylane extra) and commit it with the change:

```bash
tools/linux.sh uv run python -m tools.api_snapshot --update
```

On Linux or Apple silicon with `uv sync --extra pennylane`, `uv run python -m
tools.api_snapshot --update` is the same environment.

## Code we accept

- Only code you wrote, or code under a licence compatible with Apache-2.0 (Apache-2.0, BSD,
  MIT), with its notices kept.
- No `pickle` for anything that crosses a process or network boundary: use JSON or arrays.
- Never turn off TLS certificate checks.
