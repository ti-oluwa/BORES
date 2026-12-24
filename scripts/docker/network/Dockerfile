# One image for the file server and the two clients of the network tests (see run.sh).
FROM debian:12-slim

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        nfs-kernel-server nfs-common cifs-utils samba sshfs openssh-server openssh-client \
        python3 python3-venv curl ca-certificates procps kmod \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /repo
