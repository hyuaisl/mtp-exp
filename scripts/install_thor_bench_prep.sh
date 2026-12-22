#!/bin/bash
# One-time setup on each Thor, run by the machine owner (asks for the sudo password once; nothing is stored):
#     sudo bash scripts/install_thor_bench_prep.sh [user]          (default user: the one who called sudo)
# Installs thor-bench-prep as /usr/local/sbin/thor-bench-prep (root:root 0755) and a sudoers rule that lets <user> run exactly that file
# without a password. run_sweep.sh then calls `sudo -n /usr/local/sbin/thor-bench-prep` and stops if it fails.
set -e
U=${1:-${SUDO_USER:-$USER}}; D=$(cd "$(dirname "$0")" && pwd)
test "$(id -u)" -eq 0 || { echo "run with sudo"; exit 1; }
install -o root -g root -m 0755 "$D/thor-bench-prep" /usr/local/sbin/thor-bench-prep
R=/etc/sudoers.d/thor-bench-prep; T=$(mktemp)
echo "$U ALL=(root) NOPASSWD: /usr/local/sbin/thor-bench-prep" > "$T"
visudo -cf "$T" && install -o root -g root -m 0440 "$T" "$R"; rm -f "$T"
echo "installed /usr/local/sbin/thor-bench-prep and $R"
sudo -u "$U" sudo -n /usr/local/sbin/thor-bench-prep && echo "check: $U can run it without a password"
