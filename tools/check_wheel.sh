#!/usr/bin/env bash
# The built wheel and sdist, installed from PyPI into clean virtual environments, without and
# with the pennylane extra. CI's `wheel` job runs it, and release.yml runs it on the very files
# it publishes. It needs the network, so it's a script, not a unit test (docs/dev/stage-3.md).
#
#   bash tools/check_wheel.sh                 # builds both here, then tests them
#   bash tools/check_wheel.sh dist            # tests the wheel and the sdist in dist/
#   tools/linux.sh bash tools/check_wheel.sh  # in Linux, with the extra's PennyLane
#
# Each of the wheel and the sdist (built from source by pip, as a user without a wheel would)
# goes into its own venv without the extra: cosmiq imports, a bundled device loads, a tiny
# program runs on the emulator with its gradient, and `import cosmiq` loads no PennyLane. When
# the checkout has the plugin (src/cosmiq/pennylane/), its TOML must be in the wheel and in
# what each install put on disk, and, with the extra installed from the wheel,
# `qml.device("cosmiq.emulator", wires=2)` and `qml.device("cosmiq.remote", wires=2,
# session=cosmiq.remote.local())` must load through their entry points. Intel macOS gets
# an empty extra (PennyLane needs NumPy 2, torch 2.2 NumPy 1), so the device part is skipped
# there, and says so.
set -euo pipefail
given=""
if [ "$#" -ge 1 ]; then
  given=$(cd "$1" && pwd)
fi
cd "$(dirname "$0")/.."
python=${COSMIQ_WHEEL_PYTHON:-3.12}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ -n "$given" ]; then
  dist=$given
else
  uv build --python "$python" --out-dir "$work/dist" >/dev/null
  dist=$work/dist
fi
one() {  # the one file in $dist matching a pattern
  local found=("$dist"/$1)
  if [ "${#found[@]}" -ne 1 ] || [ ! -f "${found[0]}" ]; then
    echo "expected one $1 in $dist, found: ${found[*]}" >&2
    exit 1
  fi
  echo "${found[0]}"
}
wheel=$(one "cosmiq-*.whl")
sdist=$(one "cosmiq-*.tar.gz")
echo "testing $(basename "$wheel") and $(basename "$sdist")"

plugin=0
[ -d src/cosmiq/pennylane ] && plugin=1
if [ "$plugin" -eq 1 ]; then
  # A wheel is a zip: the plugin's device description must ship inside it.
  python3 - "$wheel" <<'EOF'
import sys
import zipfile

names = zipfile.ZipFile(sys.argv[1]).namelist()
tomls = [n for n in names if n.startswith("cosmiq/pennylane/") and n.endswith(".toml")]
if not tomls:
    sys.exit("the wheel has no cosmiq/pennylane/*.toml: PennyLane can't read the device")
print("in the wheel:", ", ".join(tomls))
EOF
else
  echo "no src/cosmiq/pennylane/ in this checkout: the plugin checks are skipped"
fi

# A clean venv, with torch from PyTorch's CPU index on Linux (PyPI's brings GBs of CUDA).
venv() {
  uv venv --quiet --python "$python" "$1"
  if [ "$(uname -s)" = "Linux" ]; then
    uv pip install --quiet --python "$1/bin/python" torch \
      --index-url https://download.pytorch.org/whl/cpu
  fi
}

# cosmiq imports and runs; with the plugin in the checkout, its TOML is where it installed.
smoke() {
  (cd "$work" && "$1/bin/python" -I -W error - "$plugin" <<'EOF'
import importlib.util
import pathlib
import sys

import cosmiq as cq
from cosmiq.emulator import density

assert "pennylane" not in sys.modules, "import cosmiq loaded PennyLane"
spec = cq.devices.get("cosmiq-ref-1")  # bundled data, read from the install
program = cq.program(
    cq.Register.chain(2, spacing=6.1),
    lambda p: cq.GlobalDrive(
        cq.pwl([0.0, 0.1, 0.3, 0.4], [0.0, p["w"], p["w"], 0.0]), cq.constant(0.4, 0.0)
    ),
    {"w": 6.0},
).to_target(spec)
result = cq.Emulator().run(program(), observables=[density()])
result.expectations["density"].sum().backward()
assert program.params["w"].grad is not None
if sys.argv[1] == "1":
    origin = importlib.util.find_spec("cosmiq").origin
    tomls = sorted((pathlib.Path(origin).parent / "pennylane").glob("*.toml"))
    assert tomls, "the install has no cosmiq/pennylane/*.toml"
print("cosmiq", cq.__version__, "imports and runs; gradients flow")
EOF
  )
}

echo "--- the wheel, without the extra"
venv "$work/wheel"
uv pip install --quiet --python "$work/wheel/bin/python" "$wheel"
smoke "$work/wheel"

echo "--- the sdist, built and installed from source, without the extra"
venv "$work/sdist"
uv pip install --quiet --no-binary cosmiq --python "$work/sdist/bin/python" "$sdist"
smoke "$work/sdist"

if [ "$plugin" -eq 0 ]; then
  echo "wheel check passed (without the plugin)"
  exit 0
fi

echo "--- the wheel, with the extra"
venv "$work/extra"
uv pip install --quiet --python "$work/extra/bin/python" "cosmiq[pennylane] @ file://$wheel"
if ! "$work/extra/bin/python" -c "import pennylane" 2>/dev/null; then
  if [ "$(uname -s)-$(uname -m)" = "Darwin-x86_64" ]; then
    echo "Intel macOS: the extra is empty here, so the device check is skipped"
    echo "wheel check passed (without the device)"
    exit 0
  fi
  echo "the pennylane extra didn't install PennyLane" >&2
  exit 1
fi
(cd "$work" && extra/bin/python -I -W error - <<'EOF'
import pennylane as qml

import cosmiq

device = qml.device("cosmiq.emulator", wires=2)
print("PennyLane", qml.__version__, "loads", type(device).__name__, "for 'cosmiq.emulator'")
remote = qml.device("cosmiq.remote", wires=2, session=cosmiq.remote.local())
print("PennyLane", qml.__version__, "loads", type(remote).__name__, "for 'cosmiq.remote'")
EOF
)
echo "wheel check passed"
