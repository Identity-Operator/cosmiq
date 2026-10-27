# A Linux environment for what an Intel Mac can't run: the pennylane extra needs numpy >= 2,
# and the Intel Mac's torch 2.2 needs numpy < 2. tools/linux.sh builds and runs it, with the
# checkout mounted at /work and the environment in a docker volume (docs/dev/stage-3.md).
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.9.27 /uv /uvx /usr/local/bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'
# The project environment lives outside the mounted checkout, so the Mac's own .venv is left
# alone. As in CI, nothing syncs implicitly and the lock is never rewritten. Bytecode goes to a
# cache of its own: the Mac's __pycache__ files in the shared checkout carry Mac paths. So does
# mypy's: a cache shared with the Mac's mypy crashes it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_LOCKED=1 \
    UV_NO_SYNC=1 \
    PYTHONPYCACHEPREFIX=/tmp/pycache \
    MYPY_CACHE_DIR=/tmp/mypy-cache
WORKDIR /work
