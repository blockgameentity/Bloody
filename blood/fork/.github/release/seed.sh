#!/usr/bin/env bash
# seed.sh <platform>: fetches the Blood seed pinned in .github/release/seed.json for <platform>,
# checks its SHA-256 and puts `blood` on PATH. Build jobs only, plus contributors bootstrapping
# from source.
#
# The archive is a GitHub Release asset. Sources, tried in order:
#   1. $BLOOD_RELEASE_REPO when set; otherwise this repository ($GITHUB_REPOSITORY) and then the
#      public anomalyco/blood.
#   2. For each, plain unauthenticated `curl` first, so fork pull requests and contributors
#      without `gh` or a token can bootstrap. When that fails and GH_TOKEN (or GITHUB_TOKEN) is
#      set, `gh release download` covers a repository whose releases are private.
# Whatever the source, the archive must match the SHA-256 in seed.json before it is unpacked.
#
# In Actions the seed lands in $RUNNER_TEMP/seed and its directory is appended to $GITHUB_PATH.
# Elsewhere it lands in ${TMPDIR:-/tmp}/seed (or $BLOOD_SEED_DIR) and the PATH line is printed.
. "$(dirname "$0")/lib.sh"

[ $# -eq 1 ] || die "usage: seed.sh <platform>"
platform=$1
[[ "$platform" =~ ^[a-z0-9_-]+$ ]] || die "Invalid seed platform: $platform"

manifest=$(seed_manifest_path)
validate_seed_manifest "$manifest"
tag=$(jq -er '.tag' "$manifest")
sha256=$(jq -er --arg p "$platform" '.sha256[$p]' "$manifest") ||
  die "$manifest has no sha256 for $platform."
[[ "$sha256" =~ ^[0-9a-f]{64}$ ]] || die "Invalid sha256 for $platform in $manifest."

archive="blood-${tag#v}-$platform.tar.gz"
dir="${BLOOD_SEED_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/seed}"
token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"

if [ -n "${BLOOD_RELEASE_REPO:-}" ]; then
  repos=("$BLOOD_RELEASE_REPO")
else
  repos=()
  if [ -n "${GITHUB_REPOSITORY:-}" ]; then repos+=("$GITHUB_REPOSITORY"); fi
  if [ "${GITHUB_REPOSITORY:-}" != anomalyco/blood ]; then repos+=(anomalyco/blood); fi
fi

mkdir -p "$dir"
cd "$dir"
rm -f "$archive"
from=
for repo in "${repos[@]}"; do
  url="https://github.com/$repo/releases/download/$tag/$archive"
  if curl -fsSL --retry 3 --retry-delay 2 -o "$archive" "$url"; then
    from=$url
    break
  fi
  if [ -n "$token" ] && command -v gh > /dev/null 2>&1 &&
    GH_TOKEN=$token gh release download "$tag" -R "$repo" -p "$archive" --clobber; then
    from="gh release download $tag -R $repo"
    break
  fi
done
[ -n "$from" ] || die "Could not fetch $archive from the $tag release of: ${repos[*]}."

actual=$(sha256_of "$archive")
if [ "$actual" != "$sha256" ]; then
  rm -f "$archive"
  die "$archive from $from has SHA-256 $actual, expected $sha256."
fi
echo "$archive ($tag): SHA-256 OK ($from)"
if [ -d std-store ] && [ ! -L std-store ]; then
  chmod -R u+rwX std-store
fi
rm -rf std-store blood blood-dev
tar -xzf "$archive"
# Restore owner write/traverse on disposable CI seeds so re-extraction and cleanup succeed
# without a manual chmod; chmod changes mode/ctime only, keeping proof mtime stamps intact.
if [ -d std-store ] && [ ! -L std-store ]; then
  chmod -R u+rwX std-store
fi
[ -f blood ] && [ ! -L blood ] || die "$archive did not unpack a regular blood binary."
chmod +x blood
if [ -f blood-dev ] && [ ! -L blood-dev ]; then
  chmod +x blood-dev
fi

if [ -n "${GITHUB_PATH:-}" ]; then
  echo "$dir" >> "$GITHUB_PATH"
else
  echo "export PATH=\"$dir:\$PATH\""
fi
