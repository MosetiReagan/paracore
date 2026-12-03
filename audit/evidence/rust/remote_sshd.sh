#!/usr/bin/env bash
set -euo pipefail
remote_home=/home/boxd/independent-audit/rust-ssh
client_ip=$1
port=$2
local_dev=$(ip -o -4 route get "$client_ip" | sed -E 's/.* dev ([^ ]+).*/\1/' | head -1)
local_ip=$(ip -o -4 route get "$client_ip" | sed -E 's/.* src ([^ ]+).*/\1/' | head -1)
mkdir -p "$remote_home/workspace"
chmod 700 "$remote_home"
ssh-keygen -q -t ed25519 -f "$remote_home/host" -N ''
printf 'restrict,from="%s" %s\n' "$client_ip" "$(cat "$remote_home/client.pub")" > "$remote_home/allowed"
chmod 600 "$remote_home/allowed"
cat > "$remote_home/sshd.conf" <<CONF
Port $port
ListenAddress $local_ip
HostKey $remote_home/host
PidFile $remote_home/sshd.pid
AuthorizedKeysFile $remote_home/allowed
AllowUsers boxd@$client_ip
AuthenticationMethods publickey
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
PermitTTY no
AllowAgentForwarding no
AllowTcpForwarding no
X11Forwarding no
UsePAM yes
PrintMotd no
LogLevel ERROR
CONF
sudo install -d -m755 /run/sshd
sudo /usr/sbin/sshd -t -f "$remote_home/sshd.conf"
sudo /usr/sbin/sshd -f "$remote_home/sshd.conf" -E "$remote_home/sshd.log"
printf '%s %s\n' "$local_ip" "$local_dev" > "$remote_home/network"
printf 'Peer: %s\nPort: %s\nInterface: %s\n' "$local_ip" "$port" "$local_dev"
ssh-keygen -lf "$remote_home/host.pub"
