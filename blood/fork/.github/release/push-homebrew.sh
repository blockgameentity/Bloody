#!/usr/bin/env bash
# push-homebrew.sh <tool> <formula> <version>: pushes the rendered formula (checked with brew in a
# job without secrets) to anomalyco/homebrew-tap as <tool>.rb with HOMEBREW_TAP_DEPLOY_KEY. A
# formula that already matches is left alone, so reruns are no-ops.
. "$(dirname "$0")/lib.sh"

tool=$1 formula=$2 version=$3
: "${HOMEBREW_TAP_DEPLOY_KEY:?Set HOMEBREW_TAP_DEPLOY_KEY to the tap deploy key}"
grep -q "^  version \"$version\"$" "$formula" || die "The formula is not version $version."
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$HOMEBREW_TAP_DEPLOY_KEY" > "$temporary/key")
# github.com's published ED25519 host key.
echo 'github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl' > "$temporary/known_hosts"
export GIT_SSH_COMMAND="ssh -i $temporary/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$temporary/known_hosts -o StrictHostKeyChecking=yes"
git clone -q --depth 1 git@github.com:anomalyco/homebrew-tap.git "$temporary/tap"
cp "$formula" "$temporary/tap/$tool.rb"
cd "$temporary/tap"
git add "$tool.rb"
if git diff --cached --quiet; then
  echo "anomalyco/tap/$tool already serves $version." >&2
  exit 0
fi
git -c user.name='Anomaly release' -c user.email='releases@anoma.ly' commit -qm "$tool $version"
# Another tool's release may push the tap at the same time: rebase onto it and retry.
export GIT_COMMITTER_NAME='Anomaly release' GIT_COMMITTER_EMAIL='releases@anoma.ly'
for attempt in 1 2 3 4 5; do
  git push -q origin HEAD && break
  [ "$attempt" -lt 5 ] || die "Could not push to anomalyco/homebrew-tap."
  git pull -q --rebase --depth 50 origin HEAD
done
echo "https://github.com/anomalyco/homebrew-tap/blob/$(git rev-parse HEAD)/$tool.rb"