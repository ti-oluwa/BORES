#!/bin/bash
# Starts the NFS and Samba servers of the network tests. Runs in a privileged container, since the
# kernel NFS server needs its modules and a real (not overlay) file system for its exports.
set -euo pipefail

mkdir -p /export/nfs3 /export/nfs4 /export/smb
chmod 777 /export/nfs3 /export/nfs4 /export/smb

cat > /etc/exports <<EXPORTS
/export/nfs3 *(rw,sync,no_subtree_check,no_root_squash,insecure)
/export/nfs4 *(rw,sync,no_subtree_check,no_root_squash,insecure)
EXPORTS

cat > /etc/samba/smb.conf <<SAMBA
[global]
  server min protocol = SMB3
  map to guest = Bad User
[share]
  path = /export/smb
  read only = no
  guest ok = yes
  force user = root
SAMBA

mount -t nfsd nfsd /proc/fs/nfsd 2>/dev/null || true
# The grace period of 90 s would make the first lock request of NFS 4 wait that long
echo 5 > /proc/fs/nfsd/nfsv4gracetime 2>/dev/null || true
rpcbind
rpc.nfsd 8
rpc.mountd
exportfs -ra
smbd --foreground --no-process-group
