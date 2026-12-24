#!/bin/bash
# Mounts the network file systems on two clients and runs `pytest -m network` on the first, which
# reaches the second over ssh. Loads kernel modules on the host (nfsd, cifs),
# which it leaves loaded, and removes its own containers, volumes, network and image at the end.
#
#   scripts/docker/network/run.sh [pytest arguments]
set -euo pipefail
cd "$(dirname "$0")"

COMPOSE="docker compose -p bores-network"
cleanup() { $COMPOSE down --volumes --rmi local --remove-orphans; }
trap cleanup EXIT

$COMPOSE up --build --detach
sleep 10  # the servers need a moment

mount_all() {
  local client="$1"
  $COMPOSE exec -T "$client" bash -euc '
    mkdir -p /mnt/nfs4 /mnt/nfs3 /mnt/nfs3-nolock /mnt/smb /mnt/smb-nobrl /mnt/sshfs
    mount -t nfs  -o vers=4.2                server:/export/nfs4 /mnt/nfs4
    mount -t nfs  -o vers=3                  server:/export/nfs3 /mnt/nfs3
    mkdir -p /mnt/nfs3/nolock && mount -t nfs -o vers=3,nolock server:/export/nfs3/nolock /mnt/nfs3-nolock
    mount -t cifs -o guest,vers=3.1.1        //server/share /mnt/smb
    mkdir -p /mnt/smb/nobrl && mount -t cifs -o guest,vers=3.1.1,nobrl //server/share/nobrl /mnt/smb-nobrl
  '
}
mount_all client1
mount_all client2

# The first client reaches the second over ssh to start the processes of "the other machine"
$COMPOSE exec -T client1 bash -euc 'mkdir -p /root/.ssh && ssh-keygen -q -t ed25519 -N "" -f /root/.ssh/id_ed25519'
PUBLIC_KEY="$($COMPOSE exec -T client1 cat /root/.ssh/id_ed25519.pub)"
$COMPOSE exec -T client2 bash -euc "
  mkdir -p /root/.ssh /run/sshd && echo '$PUBLIC_KEY' > /root/.ssh/authorized_keys
  chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys
  /usr/sbin/sshd
"

DIRECTORIES="/mnt/nfs4:shared,/mnt/nfs3:shared,/mnt/nfs3-nolock:local,/mnt/smb:shared,/mnt/smb-nobrl:local"
$COMPOSE exec -T client1 env \
  BORES_NETWORK_DIRECTORIES="$DIRECTORIES" \
  BORES_NETWORK_PEER="ssh -o StrictHostKeyChecking=no -o LogLevel=ERROR client2" \
  bash -euc 'cd /repo && uv run --frozen pytest -m network tests/filesystem "$@"' -- "$@"
