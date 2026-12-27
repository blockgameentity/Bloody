#!/usr/bin/env bash
# push-aur.sh <tool> <dir>: pushes the staged <tool>-bin PKGBUILD and .SRCINFO (rendered and
# tested by stage-aur.sh in a job without secrets) to the AUR with AUR_SSH_PRIVATE_KEY.
. "$(dirname "$0")/lib.sh"

tool=$1 dir=$2
package=$tool-bin
files=(PKGBUILD .SRCINFO)
: "${AUR_SSH_PRIVATE_KEY:?Set AUR_SSH_PRIVATE_KEY to the AUR SSH private key}"
for file in "${files[@]}"; do [ -f "$dir/$file" ] || die "The staged package lacks $file."; done
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$AUR_SSH_PRIVATE_KEY" > "$temporary/key")
# aur.archlinux.org's published ED25519 host key.
echo 'aur.archlinux.org ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEuBKrPzbawxA/k2g6NcyV5jmqwJ2s+zpgZGZ7tpLIcN' > "$temporary/known_hosts"
export GIT_SSH_COMMAND="ssh -i $temporary/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$temporary/known_hosts -o StrictHostKeyChecking=yes"
version=$(sed -n 's/^pkgver=//p' "$dir/PKGBUILD")
# A package that does not exist yet clones empty; the first push creates it.
git clone -q "ssh://aur@aur.archlinux.org/$package.git" "$temporary/aur"
for file in "${files[@]}"; do cp "$dir/$file" "$temporary/aur/$file"; done
cd "$temporary/aur"
git add "${files[@]}"
if git diff --cached --quiet; then
  echo "The AUR already has $package $version." >&2
  exit 0
fi
git -c user.name='Anomaly release' -c user.email='releases@anoma.ly' commit -qm "Update to $version"
git push -q origin HEAD:master
echo "https://aur.archlinux.org/packages/$package"