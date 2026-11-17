## What this changes

<!-- What the change does and why. Link the issue it fixes, if any: "Fixes #123". -->

## Checklist

- [ ] Every commit is signed off (`git commit -s`, the DCO in [CONTRIBUTING.md](../CONTRIBUTING.md)).
- [ ] `tools/check_all.sh` passes: format, lint, types, tests and 100% coverage.
- [ ] A release note (`uv run reno new <slug>`) for any change to `src/`, or the `no-release-note` label.
- [ ] Docs and tutorials updated, if the change is visible to users.
- [ ] Deprecations, not removals, for any public name (`api/deprecated.txt`).
