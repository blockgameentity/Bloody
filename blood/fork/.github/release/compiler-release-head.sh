#!/usr/bin/env bash
# compiler-release-head.sh <repo> <tag>: mirror the verified release archives of an already
# published GitHub release tag on anomalyco/blood to Anomaly Releases' stable or dev channel.
set -euo pipefail

export LC_ALL=C

. "$(dirname "$0")/lib.sh"

[ $# -eq 2 ] || die "usage: compiler-release-head.sh <repo> <tag>"
repo=$1
tag=$2
channel=${CHANNEL:-stable}
[ "$repo" = "anomalyco/blood" ] || die "Refusing to publish compiler head from '$repo': only anomalyco/blood is allowed."
case "$channel" in
  stable|dev) ;;
  *) die "Unsupported compiler release channel '$channel': only 'stable' or 'dev' is allowed." ;;
esac
[[ "$tag" == v* ]] || die "Tag '$tag' must start with 'v'."
version=${tag#v}
is_semver "$version" || die "Invalid version '$version' from tag '$tag'."
[ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required."

command -v curl > /dev/null 2>&1 || die "curl is required."
command -v jq > /dev/null 2>&1 || die "jq is required."
command -v gh > /dev/null 2>&1 || die "gh is required."

tmp=$(mktemp -d) || die "mktemp failed."
trap 'rm -rf "$tmp"' EXIT

gh api "repos/$repo" > "$tmp/repo.json" ||
  die "Could not read repository $repo."
jq -e '.private == false and .visibility == "public" and .full_name == "anomalyco/blood"' "$tmp/repo.json" > /dev/null || \
  die "Repository '$repo' is not public anomalyco/blood (refusing to publish)."

gh api "repos/$repo/releases/tags/$tag" > "$tmp/rel.json" ||
  die "Could not read release $tag in $repo."
if [ "$channel" = "stable" ]; then
  jq -e --arg tag "$tag" '.draft == false and .prerelease == false and .tag_name == $tag' "$tmp/rel.json" > /dev/null ||
    die "Release $tag in $repo is not a published non-prerelease with tag_name '$tag' (channel '$channel')."
else
  jq -e --arg tag "$tag" '.draft == false and .tag_name == $tag' "$tmp/rel.json" > /dev/null ||
    die "Release $tag in $repo is not a published release with tag_name '$tag' (channel '$channel')."
fi

linux_name="blood-${version}-linux-x86_64.tar.gz"
linux_arm64_name="blood-${version}-linux-arm64.tar.gz"
macos_name="blood-${version}-macos-arm64.tar.gz"
windows_name="blood-${version}-windows-x86_64.zip"

count_asset() {
  jq --arg n "$1" '(.assets // []) | [.[] | select(.name == $n)] | length' "$tmp/rel.json"
}

shared_count=$(count_asset "SHA256SUMS.txt") ||
  die "Could not inspect release assets for $tag in $repo."
[ "$shared_count" -eq 1 ] || die "Release $tag in $repo must have exactly one SHA256SUMS.txt asset, found $shared_count."
linux_count=$(count_asset "$linux_name") ||
  die "Could not inspect release assets for $tag in $repo."
[ "$linux_count" -eq 1 ] || die "Release $tag in $repo must have exactly one $linux_name asset, found $linux_count."
macos_count=$(count_asset "$macos_name") ||
  die "Could not inspect release assets for $tag in $repo."
[ "$macos_count" -eq 1 ] || die "Release $tag in $repo must have exactly one $macos_name asset, found $macos_count."
linux_arm64_count=$(count_asset "$linux_arm64_name") ||
  die "Could not inspect release assets for $tag in $repo."
[ "$linux_arm64_count" -le 1 ] || die "Release $tag in $repo has duplicate $linux_arm64_name assets ($linux_arm64_count)."
has_linux_arm64=false
if [ "$linux_arm64_count" -eq 1 ]; then
  has_linux_arm64=true
fi
windows_count=$(count_asset "$windows_name") ||
  die "Could not inspect release assets for $tag in $repo."
[ "$windows_count" -le 1 ] || die "Release $tag in $repo has duplicate $windows_name assets ($windows_count)."
has_windows=false
if [ "$windows_count" -eq 1 ]; then
  has_windows=true
fi

require_uploaded() {
  jq -e --arg n "$1" '(.assets // []) | any(.name == $n and .state == "uploaded")' "$tmp/rel.json" > /dev/null ||
    die "Release $tag in $repo has $1 in state other than 'uploaded'."
}
require_uploaded "SHA256SUMS.txt"
require_uploaded "$linux_name"
if [ "$has_linux_arm64" = true ]; then
  require_uploaded "$linux_arm64_name"
fi
require_uploaded "$macos_name"
if [ "$has_windows" = true ]; then
  require_uploaded "$windows_name"
fi

# verify_asset_metadata <rel_json> <dir> <name>: verify live release asset metadata against the
# downloaded file's size and SHA-256 digest.
verify_asset_metadata() {
  local rel_json=$1 dir=$2 name=$3 actual_sha actual_size
  actual_sha=$(sha256_of "$dir/$name")
  actual_size=$(file_size "$dir/$name")
  jq -e --arg n "$name" --arg sha "sha256:$actual_sha" --arg size "$actual_size" '
    [.assets[] | select(.name == $n)] as $m |
    ($m | length == 1) and
    ($m[0].state == "uploaded") and
    (($m[0].digest // "") == $sha) and
    ($m[0].size == ($size | tonumber))
  ' "$rel_json" > /dev/null || \
    die "Asset metadata mismatch for $name in release $tag (downloaded size=$actual_size digest=sha256:$actual_sha)."
}

assets=("SHA256SUMS.txt" "$linux_name" "$macos_name")
if [ "$has_linux_arm64" = true ]; then
  assets+=("$linux_arm64_name")
fi
if [ "$has_windows" = true ]; then
  assets+=("$windows_name")
fi

mkdir -p "$tmp/dl" || die "Could not create download directory."
dl_args=()
for name in "${assets[@]}"; do
  dl_args+=(-p "$name")
done
gh release download "$tag" -R "$repo" -D "$tmp/dl" --clobber "${dl_args[@]}" ||
  die "Could not download release assets for $tag in $repo."

for name in "${assets[@]}"; do
  [ -f "$tmp/dl/$name" ] && [ ! -L "$tmp/dl/$name" ] ||
    die "Downloaded asset $name is missing or not a regular file."
  verify_asset_metadata "$tmp/rel.json" "$tmp/dl" "$name"
done

# validate_sums_file <sums>: fail-closed SHA256SUMS.txt format, blank-line, and duplicate check.
validate_sums_file() {
  local sums=$1 line_re line digest rest dup
  [ -f "$sums" ] && [ ! -L "$sums" ] || die "Missing SHA256SUMS.txt."
  [ -s "$sums" ] || die "SHA256SUMS.txt is empty."
  line_re=$'^[0-9a-f]{64}  [^ \t\r\n][^\r\n]*$'
  while IFS= read -r line || [ -n "$line" ]; do
    [[ "$line" =~ $line_re ]] || die "Malformed or blank line in SHA256SUMS.txt: $line"
    digest=${line:0:64}
    rest=${line:66}
    is_sha256 "$digest" || die "Invalid SHA-256 digest in SHA256SUMS.txt for $rest."
  done < "$sums"
  dup=$(awk 'substr($0, 67) in seen { print substr($0, 67); exit } { seen[substr($0, 67)] = 1 }' "$sums")
  [ -z "$dup" ] || die "Duplicate SHA256SUMS.txt entry for $dup."
}

sums_lists_name() {
  local sums=$1 name=$2
  awk -v n="$name" 'substr($0, 67) == n { found = 1 } END { exit found ? 0 : 1 }' "$sums"
}

# verify_archive_sum <sums> <dir> <name>: fail-closed SHA256SUMS.txt validation and archive check.
verify_archive_sum() {
  local sums=$1 dir=$2 name=$3 line digest rest expected="" count=0 actual
  while IFS= read -r line || [ -n "$line" ]; do
    digest=${line:0:64}
    rest=${line:66}
    if [ "$rest" = "$name" ]; then
      count=$((count + 1))
      [ "$count" -eq 1 ] || die "Duplicate SHA256SUMS.txt entry for $name."
      expected=$digest
    fi
  done < "$sums"
  [ "$count" -eq 1 ] || die "Expected exactly one SHA256SUMS.txt entry for $name, found $count."
  is_sha256 "$expected" || die "Invalid SHA-256 digest for $name in SHA256SUMS.txt."
  [ -f "$dir/$name" ] && [ ! -L "$dir/$name" ] ||
    die "Archive $name is missing or not a regular file."
  actual=$(sha256_of "$dir/$name")
  [ "$actual" = "$expected" ] ||
    die "SHA-256 mismatch for $name: expected $expected, got $actual."
}

validate_sums_file "$tmp/dl/SHA256SUMS.txt"
if [ "$has_linux_arm64" = false ] && sums_lists_name "$tmp/dl/SHA256SUMS.txt" "$linux_arm64_name"; then
  die "SHA256SUMS.txt lists $linux_arm64_name but release $tag omits that asset."
fi
if [ "$has_windows" = false ] && sums_lists_name "$tmp/dl/SHA256SUMS.txt" "$windows_name"; then
  die "SHA256SUMS.txt lists $windows_name but release $tag omits that asset."
fi
verify_archive_sum "$tmp/dl/SHA256SUMS.txt" "$tmp/dl" "$linux_name"
if [ "$has_linux_arm64" = true ]; then
  verify_archive_sum "$tmp/dl/SHA256SUMS.txt" "$tmp/dl" "$linux_arm64_name"
fi
verify_archive_sum "$tmp/dl/SHA256SUMS.txt" "$tmp/dl" "$macos_name"
if [ "$has_windows" = true ]; then
  verify_archive_sum "$tmp/dl/SHA256SUMS.txt" "$tmp/dl" "$windows_name"
fi

jq -n --arg channel "$channel" --arg version "$version" \
  --arg notes_url "https://github.com/anomalyco/blood/releases/tag/v${version}" \
  '{channel: $channel, version: $version, notes_url: $notes_url, distributions: [{kind: "direct"}]}' \
  > "$tmp/release.json" || die "Could not write release.json."

args=(--target "linux-x64=$tmp/dl/$linux_name" --target "macos-arm64=$tmp/dl/$macos_name")
if [ "$has_linux_arm64" = true ]; then
  args+=(--target "linux-arm64=$tmp/dl/$linux_arm64_name")
fi
if [ "$has_windows" = true ]; then
  args+=(--target "windows-x64=$tmp/dl/$windows_name")
fi

# Monotonic promotion guard: refuse downgrading a live channel, allow equal (idempotent retry;
# release-client.sh verifies digests), upgrades, and HTTP 404 (brand-new channel), and fail closed
# on any other HTTP status, transport error, or invalid manifest payload.
live_url="https://anoma.ly/release/blood/cli/${channel}.json"
live_json="$tmp/live.json"
curl_rc=0
http_code=$(curl -sS --connect-timeout 20 --max-time 60 --retry 3 \
  -o "$live_json" -w '%{http_code}' "$live_url") || curl_rc=$?
if [ "$curl_rc" -ne 0 ]; then
  die "Could not query live manifest $live_url (curl exit $curl_rc)."
fi
case "$http_code" in
  404)
    echo "No live manifest on channel '$channel' (HTTP 404); allowing initial promotion of $version."
    ;;
  200)
    # Validate the raw JSON string inside jq with \A...\z (not ^...$, since Oniguruma's $
    # matches before a trailing newline) before command substitution strips trailing newlines.
    live_version=$(jq -er '.release.version | if type == "string" and test("\\A(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\z") then . else error("invalid version") end' "$live_json") ||
      die "Could not parse valid canonical semver .release.version from live manifest $live_url."
    is_semver "$live_version" ||
      die "Invalid live version '$live_version' in live manifest $live_url."
    cmp_v=$(semver_cmp "$version" "$live_version") ||
      die "Could not compare candidate version '$version' against live version '$live_version'."
    if [ "$cmp_v" -lt 0 ]; then
      die "Refusing non-monotonic promotion on channel '$channel': candidate $version < live $live_version."
    elif [ "$cmp_v" -eq 0 ]; then
      echo "Candidate version $version matches live version on channel '$channel'; allowing idempotent retry (release-client.sh verifies digests)."
    else
      echo "Promoting channel '$channel' from $live_version to $version."
    fi
    ;;
  *)
    die "Could not read live manifest $live_url (HTTP ${http_code:-unknown})."
    ;;
esac

bash "$(dirname "$0")/release-client.sh" publish \
  --app blood --artifact cli --release "$tmp/release.json" --verify-downloads "${args[@]}"
