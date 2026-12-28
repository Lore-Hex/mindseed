# syntax=docker/dockerfile:1.7.1@sha256:a57df69d0ea827fb7266491f2813635de6f17269be881f696fbfdf2d83dda33e
# SPDX-License-Identifier: Apache-2.0
# Local amd64 builder only. Never push these layers; they include the corpus.
FROM ghcr.io/astral-sh/uv@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv
FROM ubuntu@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS tools
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3 busybox-static cpio squashfs-tools gdisk e2fsprogs \
    iproute2 kmod libnuma1 libgomp1 openssl && apt-get clean

FROM tools AS runtime
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/mindseed
COPY pyproject.toml uv.lock LICENSE NOTICE ./
RUN UV_PYTHON_DOWNLOADS=never uv sync --locked --no-dev --extra train --extra slot \
    --no-install-project --no-cache --python /usr/bin/python3

FROM tools AS drivers
ADD https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda.deb
RUN printf '%s  %s\n' d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba /tmp/cuda.deb | sha256sum -c - \
    && dpkg -i /tmp/cuda.deb && apt-get update && apt-get install -y --no-install-recommends \
    linux-image-virtual-hwe-24.04 linux-headers-virtual-hwe-24.04 \
    build-essential dkms nvidia-driver-pinning-595.112.13 nvattest=2.1.0.1795211591-1
RUN apt-get install -y --no-install-recommends nvidia-headless-open=595.112.13-1ubuntu1 \
    nvidia-fabricmanager=595.112.13-1ubuntu1 nvidia-persistenced=595.112.13-1ubuntu1 \
    && apt-get clean
RUN set -eu; k="$(ls /lib/modules)"; dkms autoinstall -k "$k"; depmod "$k"; \
    modinfo -k "$k" -F version nvidia; modinfo -k "$k" -F version nvidia-uvm; nvattest version
ADD https://github.com/virtee/snpguest/releases/download/v0.10.0/snpguest /usr/local/bin/snpguest
RUN printf '%s  %s\n' 70e700465e3523e67dd5104583dc36cd11eef630c6f04c5b9ccafd6ba2e76ca0 /usr/local/bin/snpguest | sha256sum -c - \
    && chmod 0755 /usr/local/bin/snpguest && snpguest --version
RUN apt-get install -y --no-install-recommends genisoimage nvidia-modprobe && apt-get clean
RUN set -eu; k="$(ls /lib/modules)"; command -v nvidia-smi; command -v isoinfo; \
    modprobe -S "$k" --show-depends sev-guest; nvattest attest --help

# Pre-shuffle the fixed Education inputs off the rental. The output, not
# the unpartitioned training corpus, goes in the measured filesystem.
FROM runtime AS preload
COPY src/ src/
COPY scripts/bench_8gpu.py scripts/prepare_ranks.py scripts/
RUN --network=none --mount=type=bind,source=.local/ms-50m-1b,target=/input \
    .venv/bin/python -I -B scripts/prepare_ranks.py /input /ranks

FROM drivers AS guest
WORKDIR /opt/mindseed
COPY --from=runtime /opt/mindseed/ /opt/mindseed/
COPY src/ src/
COPY scripts/bench_8gpu.py scripts/fused_qk.py scripts/launch_8gpu.py scripts/verda_evidence.py scripts/
COPY verda/guest.py verda/operator_auth.py verda/session.py verda/init verda/
COPY .local/verda-issuer/issuer.crt ./
COPY .local/kernels/loss-sm103.cubin .local/kernels/qk-sm103.cubin kernels/
COPY --from=preload /ranks/ mix/
RUN --network=none .venv/bin/python -I -B -c 'import sys; sys.path.insert(0,"scripts"); import bench_8gpu as b; from pathlib import Path; b.check_preload_kernels(Path("kernels")); import fused_qk'
RUN --network=none .venv/bin/python -I -B -c 'import sys; sys.path.insert(0,"verda"); import operator_auth; from pathlib import Path; operator_auth.issuer(Path("issuer.crt").read_bytes())'

FROM tools AS assemble
RUN apt-get install -y --no-install-recommends zstd
COPY --from=guest / /guest/
COPY verda/image.py /image.py
RUN --network=none python3 -I -B /image.py
FROM scratch AS boot
COPY --from=assemble /out/ /
