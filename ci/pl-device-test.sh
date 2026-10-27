#!/usr/bin/env bash
# PennyLane's own device suite against cosmiq.emulator, analytically and at 10,000 shots
# (docs/dev/stage-3.md, plan M6). CI's `pennylane` job runs it after
# `ci/setup.sh 3.12 --extra pennylane --group plugin-test`; locally, `tools/linux.sh bash
# ci/pl-device-test.sh`.
#
# --skip-ops skips the tests that hit what the device refuses with "not supported"
# (multi-qubit gates, other observables, state()) under the suite's skip marker. The few that
# do so outside it are deselected by id, each with its reason, in
# ci/pl-device-test-deselect.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
deselect=()
while IFS= read -r line; do
  id="${line%%#*}"            # drop the reason
  id="${id//[[:space:]]/}"    # and the padding
  [[ -n "$id" ]] && deselect+=(--deselect "$id")
done < ci/pl-device-test-deselect.txt
echo "deselecting $(( ${#deselect[@]} / 2 )) test ids (ci/pl-device-test-deselect.txt)"
for shots in None 10000; do
  echo "pl-device-test: cosmiq.emulator, shots=$shots"
  uv run pl-device-test --device cosmiq.emulator --shots "$shots" --skip-ops \
    -p no:cacheprovider -q -rfE "${deselect[@]}"
done
