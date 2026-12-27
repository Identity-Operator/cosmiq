# Contributing to cosmiq

Thanks for helping. Bugs, ideas and documentation fixes start as an
[issue](https://github.com/Identity-Operator/cosmiq/issues/new/choose); code comes as a pull
request, which the template walks you through. Everyone taking part follows the
[Code of Conduct](https://github.com/Identity-Operator/cosmiq/blob/main/CODE_OF_CONDUCT.md).

## Set up

cosmiq uses [uv](https://docs.astral.sh/uv/). From a clone:

```bash
uv sync                                            # the dev environment
uv sync --extra pennylane --extra qiskit --extra qec   # with the extras, to test them too
```

## Run the checks

```bash
tools/check_all.sh    # everything CI runs: format, lint, types, tests, coverage, API, build
```

- **Tests** never use the network (`pytest-socket`), and every warning is an error.
- **Coverage** must be 100% for every file, lines and branches (`tools/check_coverage.py`).
- **Heavy cells:** two N = 13 memory tests (about 6.4 GB each) run only with
  `COSMIQ_EXIT_M=1`, which `tools/check_all.sh` sets. On Linux, pytest asks you to choose:
  `COSMIQ_EXIT_M=1` runs them, `COSMIQ_EXIT_M=0` skips them.
- **Types**: `mypy --strict`. **Style**: `ruff format` and `ruff check`.
- **The docs site**: `uv sync --extra pennylane --extra qiskit --extra qec --group docs`, then
  the commands in `docs/conf.py`'s docstring. The build runs every tutorial.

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

## Releasing (maintainers)

PyPI gets exactly the files that were built and tested, never a rebuild. cosmiq has a compiled
engine (`cosmiq._rs`, in `rust/`), so a release is one abi3 wheel per platform (CPython 3.11
and later: Linux x86_64 and aarch64, macOS x86_64 and arm64, Windows x64) plus the sdist. The
`Wheels` workflow (`.github/workflows/wheels.yml`) builds them from the tag with maturin and
tests each wheel on its own platform. The `Release` workflow (`.github/workflows/release.yml`)
publishes them by trusted publishing after a maintainer approves the `pypi` environment. (Set
up once: that environment, with required reviewers, and the PyPI project's trusted publisher
for this repository, `release.yml` and `pypi`.)

1. In a reviewed pull request, set `version` in `pyproject.toml` and `rust/Cargo.toml` (no
   `.dev`), add the release notes' prelude (`uv run reno new release-X-Y-Z`), and check
   `uv run reno report`. Merge it once CI, the `rust` job included, passes.
2. On the merged commit, pass `tools/check_all.sh` on Linux. Tag the commit,
   `git tag -a vX.Y.Z -m "cosmiq X.Y.Z"`, and push the tag.
3. **Actions → Wheels → Run workflow** with the tag. Each platform's job builds its wheel,
   installs it in a clean venv and runs a small program with a gradient on the engine. The
   `sums` job writes `SHA256SUMS` over every wheel and the sdist and prints SHA256SUMS's own
   sha256 in the run's summary. Download the run's `dist` artifact.
4. Publish a GitHub Release for the tag with every file of `dist` attached, `SHA256SUMS`
   included, and nothing else.
5. **Actions → Release → Run workflow** from `main`, with the tag and SHA256SUMS's sha256. The
   workflow refuses the release unless SHA256SUMS has that sha256, every file matches it, and
   the Release holds exactly the files it lists, and it refuses wheels whose files aren't the
   tag's `src/cosmiq/` or whose version isn't the tag's. It runs `twine check --strict` and
   installs the Linux x86_64 wheel and the sdist in clean venvs, then waits for approval.
6. After it publishes: build and publish the docs site for the release, copy the build's
   `notebooks/*.ipynb` to the `notebooks` branch (Colab reads them there), and open the next
   development version (`X.Y+1.0.dev0`).

## Security

Report vulnerabilities privately, as `SECURITY.md` says, never in a public issue.
