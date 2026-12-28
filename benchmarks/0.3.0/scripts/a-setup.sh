#!/bin/bash
# a-* (bench agent "a", step 5's cross-SDK re-measurement), box side: the other SDKs' venvs from
# sdk-0.1's locks (requirements/<sdk>.txt, the exact pins behind the published numbers), and two
# venv folders for sdk-0.1's driver, one per cosmiq version:
#   ~/h/venvs-030/cosmiq -> ~/w/.venv        (cosmiq 0.3.0, rust-core 50eabf4, built by dev.sh setup)
#   ~/h/venvs-020/cosmiq -> ~/g/v020/.venv   (cosmiq 0.2.0, tag v0.2.0, built by dev.sh setup)
# and every other SDK -> ~/h/venvs/<sdk> in both. Run after `gce.sh job setup` has started (it
# installs uv); waits for uv. Logs: ~/sb/out/a/logs/steps.txt, venv-<sdk>.log; freezes: ~/sb/out/a/freeze.
#   bash ~/sb/box/a-setup.sh
set -u
O=~/sb/out/a; mkdir -p $O/logs $O/freeze
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/logs/steps.txt; }
for _ in $(seq 120); do command -v uv > /dev/null && break; sleep 5; done
command -v uv > /dev/null || { stamp "a-setup: no uv after 10 min"; exit 1; }
cd ~/h || exit 1
stamp "a-setup start: uv $(uv --version)"
build() {  # build <sdk> <probe python code>
  local v=$1 probe=$2 log=$O/logs/venv-$1.log
  {
    uv venv -q -p 3.12 ~/h/venvs/$v && VIRTUAL_ENV=~/h/venvs/$v uv pip install -r requirements/$v.txt
    echo "=== install rc=$?"
    VIRTUAL_ENV=~/h/venvs/$v uv pip freeze > $O/freeze/$v.txt
  } > $log 2>&1
  stamp "venv $v: $(grep '=== install' $log) probe: $(~/h/venvs/$v/bin/python -c "$probe" 2>&1 | tail -1)"
}
build scipy 'import sys, numpy, scipy; print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__)' &
build bloqade 'import importlib.metadata as m; import bloqade.analog; print("bloqade-analog", m.version("bloqade-analog"), "numpy", m.version("numpy"), "scipy", m.version("scipy"))' &
build braket 'import importlib.metadata as m; import braket.devices; print("braket", m.version("amazon-braket-sdk"), m.version("amazon-braket-default-simulator"), "scipy", m.version("scipy"))' &
build pulser 'import importlib.metadata as m; import pulser_simulation; from pulser_simulation import QutipBackendV2; print("pulser", m.version("pulser-core"), "qutip", m.version("qutip"), "scipy", m.version("scipy"))' &
build pennylane 'import jax, pennylane as qml; print("pennylane", qml.__version__, "jax", jax.__version__, jax.default_backend(), hasattr(qml, "pulse"))' &
wait
for ver in 030 020; do
  mkdir -p ~/h/venvs-$ver
  for s in scipy bloqade braket pulser pennylane; do ln -sfn ~/h/venvs/$s ~/h/venvs-$ver/$s; done
done
ln -sfn ~/w/.venv ~/h/venvs-030/cosmiq
ln -sfn ~/g/v020/.venv ~/h/venvs-020/cosmiq
stamp "a-setup done; disk $(df -h ~ | tail -1 | awk '{print $3 " used, " $4 " free"}')"
touch $O/setup.done
