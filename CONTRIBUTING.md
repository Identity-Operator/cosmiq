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

CI enforces this. `api/public_api.txt` lists every public name. A pull request that removes
a name fails unless `api/deprecated.txt` shows it was deprecated in an earlier release and
its removal version has arrived. After 1.0, removals happen only in major releases.

When the public API changes on purpose, regenerate the snapshot and commit it with the
change:

```bash
uv run python -m tools.api_snapshot --update
```

## Code we accept

- Only code you wrote, or code under a licence compatible with Apache-2.0 (Apache-2.0, BSD,
  MIT), with its notices kept.
- No `pickle` for anything that crosses a process or network boundary: use JSON or arrays.
- Never turn off TLS certificate checks.
