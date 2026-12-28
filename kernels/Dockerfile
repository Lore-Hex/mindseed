# SPDX-License-Identifier: Apache-2.0
# Build on a CPU host. Only the cubins go into the private worker image.
FROM python@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS compiler
RUN pip install --disable-pip-version-check --no-cache-dir --no-deps \
    'https://files.pythonhosted.org/packages/1e/39/c58835ec8392a91b8d7bad83760eafc3085f64788b722ec2b44a27b3ca3e/nvidia_cuda_nvrtc-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl#sha256=8111c5130e967b78222ea2124145f8efe9ce201b752b2579a2513100a53be1c5'
WORKDIR /build
COPY compile.py loss.cu qk.cu ./
RUN --network=none python -I compile.py
FROM scratch
COPY --from=compiler /build/out/ /
