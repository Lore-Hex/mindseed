# SPDX-License-Identifier: Apache-2.0
# uv 0.13.4 and python:3.12-slim-bookworm, respectively.
FROM ghcr.io/astral-sh/uv@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv
FROM python@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
WORKDIR /opt/mindseed
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock LICENSE NOTICE ./
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
RUN uv sync --locked --no-dev --extra train --extra slot --no-install-project
COPY src/ src/
RUN uv sync --locked --no-dev --extra train --extra slot --no-editable
COPY examples/base/ /opt/ms-734k/
LABEL tee.launch_policy.allow_env_override="MINDSEED_KEY_SHA256"
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64 HOME=/dev/shm TMPDIR=/dev/shm
EXPOSE 8443
ENTRYPOINT ["/opt/mindseed/.venv/bin/python", "-I", "-B", "-m", "mindseed.slot_worker"]
