#!/usr/bin/env bash
set -euo pipefail
machine=$1
scratch=$2
port=$3
test -d "$scratch"
repo=$(pwd)
remote_home=/home/boxd/independent-audit/rust-ssh
ip=$(ip -o -4 route get 1.1.1.1 | sed -E 's/.* src ([^ ]+).*/\1/' | head -1)
set -x
boxd machine exec "$machine" -- "umask 077 && mkdir '$remote_home'"
ssh-keygen -q -t ed25519 -f "$scratch/client" -N ''
boxd machine cp "$scratch/client.pub" "$machine:$remote_home/client.pub"
boxd machine cp "$repo/audit/evidence/rust/remote_sshd.sh" "$machine:$remote_home/remote_sshd.sh"
boxd machine exec "$machine" -- "bash '$remote_home/remote_sshd.sh' '$ip' '$port'"
boxd machine cp "$machine:$remote_home/host.pub" "$scratch/host.pub"
boxd machine cp "$machine:$remote_home/network" "$scratch/network"
read -r peer device < "$scratch/network"
printf '[%s]:%s %s\n' "$peer" "$port" "$(cut -d ' ' -f1,2 "$scratch/host.pub")" > "$scratch/known_hosts"
ssh -p "$port" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$scratch/known_hosts" -o GlobalKnownHostsFile=/dev/null -o BatchMode=yes -i "$scratch/client" "boxd@$peer" 'uname -m && nproc'
