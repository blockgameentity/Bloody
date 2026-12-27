#!/usr/bin/env bash
# compiler-publish.sh <staged-dir>: publishes an immutable GitHub release from the verified
# blood-compiler-release artifact. Runs only in the `release` environment on refs/heads/main with
# a sparse checkout of .github/release/. Never extracts or executes artifacts, and never deletes,
# moves, or overwrites an existing tag or release.
#
# Sequence (safe under GitHub Immutable Releases and concurrent races):
#   1. Verify the staged directory contains only the expected regular files (6 base files plus
#      optional Linux arm64 and Windows x86_64 archives when INCLUDE_LINUX_ARM64 / INCLUDE_WINDOWS
#      are true) and matches the manifest and per-archive digests reported upstream,
#      including UPGRADE.md, api-diff.txt and api-sigs.tar.gz and their digests.
#   2. Re-check that neither refs/tags/<tag> nor any release (draft or published) exists.
#   3. Create a draft release at TARGET_SHA and upload all staged files (no tag created yet).
#   4. Verify the uploaded draft contains those exact assets with matching sizes and digests.
#   5. Atomically create refs/tags/<tag> at TARGET_SHA via POST /git/refs (422 if already taken).
#   6. Flip the draft to published (draft=false, make_latest=true) and re-verify tag + release.
. "$(dirname "$0")/lib.sh"

# normalize_crlf <in> <out>: replace CRLF with LF only, preserving standalone CR bytes and the
# exact presence or absence of a trailing newline.
normalize_crlf() {
  local line
  while IFS= read -r line; do
    printf '%s\n' "${line%$'\r'}"
  done < "$1" > "$2"
  if [ -n "$line" ]; then
    printf '%s' "$line" >> "$2"
  fi
}

[ $# -eq 1 ] || die "usage: compiler-publish.sh <staged-dir>"
staged=$1

repo=${GH_REPO:?GH_REPO is required}
ref=${GITHUB_REF:-}
version=${VERSION:?VERSION is required}
tag=${TAG:?TAG is required}
input_tag=${INPUT_TAG:-}
input_release_sha=${INPUT_RELEASE_SHA:-}
target_sha=${TARGET_SHA:?TARGET_SHA is required}
combined_digest=${COMBINED_DIGEST:?COMBINED_DIGEST is required}
linux_sha=${LINUX_SHA256:?LINUX_SHA256 is required}
macos_sha=${MACOS_SHA256:?MACOS_SHA256 is required}
upgrade_sha=${UPGRADE_SHA256:-}
api_diff_sha=${API_DIFF_SHA256:-}
api_sigs_sha=${API_SIGS_SHA256:-}
include_linux_arm64=${INCLUDE_LINUX_ARM64:-false}
input_include_linux_arm64=${INPUT_INCLUDE_LINUX_ARM64:-}
linux_arm64_sha=${LINUX_ARM64_SHA256:-}
include_windows=${INCLUDE_WINDOWS:-false}
input_include_windows=${INPUT_INCLUDE_WINDOWS:-}
windows_sha=${WINDOWS_SHA256:-}
run_url=${RUN_URL:-}
[ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required."

[ "$ref" = refs/heads/dev ] || [ "$ref" = refs/heads/production ] || die "Publishing is only allowed on refs/heads/dev or refs/heads/production (got '$ref')."
[[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "Invalid GH_REPO: '$repo'."
is_semver "$version" || die "Invalid VERSION: '$version'."
[ "$tag" = "v$version" ] || die "TAG '$tag' does not match v$version."
[ "$input_tag" = "$tag" ] || die "INPUT_TAG '$input_tag' does not match $tag."
[[ "$target_sha" =~ ^[0-9a-f]{40}$ ]] || die "Invalid TARGET_SHA: '$target_sha'."
is_sha256 "$combined_digest" || die "Invalid COMBINED_DIGEST."
is_sha256 "$linux_sha" || die "Invalid LINUX_SHA256."
is_sha256 "$macos_sha" || die "Invalid MACOS_SHA256."
[ -n "$upgrade_sha" ] || die "UPGRADE_SHA256 is required."
[ -n "$api_diff_sha" ] || die "API_DIFF_SHA256 is required."
[ -n "$api_sigs_sha" ] || die "API_SIGS_SHA256 is required."
is_sha256 "$upgrade_sha" || die "Invalid UPGRADE_SHA256."
is_sha256 "$api_diff_sha" || die "Invalid API_DIFF_SHA256."
is_sha256 "$api_sigs_sha" || die "Invalid API_SIGS_SHA256."
case "$include_linux_arm64" in
  true | false) ;;
  *) die "Invalid INCLUDE_LINUX_ARM64: '$include_linux_arm64' (expected true or false)." ;;
esac
if [ -n "$input_include_linux_arm64" ] && [ "$input_include_linux_arm64" != "$include_linux_arm64" ]; then
  die "INPUT_INCLUDE_LINUX_ARM64 '$input_include_linux_arm64' does not match INCLUDE_LINUX_ARM64 '$include_linux_arm64'."
fi
if [ "$include_linux_arm64" = true ]; then
  [ -n "$linux_arm64_sha" ] || die "LINUX_ARM64_SHA256 is required when INCLUDE_LINUX_ARM64=true."
  is_sha256 "$linux_arm64_sha" || die "Invalid LINUX_ARM64_SHA256."
else
  [ -z "$linux_arm64_sha" ] || die "LINUX_ARM64_SHA256 must be empty when INCLUDE_LINUX_ARM64=false."
fi
case "$include_windows" in
  true | false) ;;
  *) die "Invalid INCLUDE_WINDOWS: '$include_windows' (expected true or false)." ;;
esac
if [ -n "$input_include_windows" ] && [ "$input_include_windows" != "$include_windows" ]; then
  die "INPUT_INCLUDE_WINDOWS '$input_include_windows' does not match INCLUDE_WINDOWS '$include_windows'."
fi
if [ "$include_windows" = true ]; then
  [ -n "$windows_sha" ] || die "WINDOWS_SHA256 is required when INCLUDE_WINDOWS=true."
  is_sha256 "$windows_sha" || die "Invalid WINDOWS_SHA256."
else
  [ -z "$windows_sha" ] || die "WINDOWS_SHA256 must be empty when INCLUDE_WINDOWS=false."
fi

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
base_sha=${GITHUB_SHA:-}
if git -C "$repo_root" rev-parse --verify HEAD > /dev/null 2>&1; then
  head_sha=$(git -C "$repo_root" rev-parse --verify HEAD)
  if [ -n "$base_sha" ]; then
    [ "$head_sha" = "$base_sha" ] ||
      die "Checked-out HEAD ($head_sha) does not match GITHUB_SHA ($base_sha)."
  else
    base_sha=$head_sha
  fi
fi
is_git_sha "$base_sha" || die "Could not resolve workflow base SHA ('$base_sha')."
if [ -n "$input_release_sha" ]; then
  is_git_sha "$input_release_sha" || die "Invalid INPUT_RELEASE_SHA: '$input_release_sha'."
  [ "$target_sha" = "$input_release_sha" ] ||
    die "TARGET_SHA '$target_sha' does not match INPUT_RELEASE_SHA '$input_release_sha'."
else
  [ "$target_sha" = "$base_sha" ] ||
    die "TARGET_SHA '$target_sha' does not match GITHUB_SHA '$base_sha' (no release_sha input supplied)."
fi
if [ "$target_sha" != "$base_sha" ]; then
  verify_commit_ancestor "$repo" "$target_sha" "$base_sha"
  pinned_ver=$(compiler_version_at_ref "$repo" "$target_sha")
  [ "$pinned_ver" = "$version" ] ||
    die "compiler/ir/version.blood at $target_sha is '$pinned_ver', expected '$version'."
fi
verify_workflows_match_main "$repo" "$target_sha"

linux_name="blood-${version}-linux-x86_64.tar.gz"
linux_arm64_name="blood-${version}-linux-arm64.tar.gz"
macos_name="blood-${version}-macos-arm64.tar.gz"
windows_name="blood-${version}-windows-x86_64.zip"
upgrade_name="UPGRADE.md"
api_diff_name="api-diff.txt"
api_sigs_name="api-sigs.tar.gz"
sums_name="SHA256SUMS.txt"
linux="$staged/$linux_name"
linux_arm64="$staged/$linux_arm64_name"
macos="$staged/$macos_name"
windows="$staged/$windows_name"
upgrade="$staged/$upgrade_name"
api_diff="$staged/$api_diff_name"
api_sigs="$staged/$api_sigs_name"
sums="$staged/$sums_name"

[ -d "$staged" ] || die "Missing staged directory: $staged."
expected_names=("$sums_name" "$linux_name" "$macos_name" "$upgrade_name" "$api_diff_name" "$api_sigs_name")
staged_files=("$linux")
if [ "$include_linux_arm64" = true ]; then
  [ -f "$linux_arm64" ] && [ ! -L "$linux_arm64" ] ||
    die "INCLUDE_LINUX_ARM64=true but required $linux_arm64_name is missing from staged artifact."
  expected_names+=("$linux_arm64_name")
  staged_files+=("$linux_arm64")
fi
staged_files+=("$macos")
if [ "$include_windows" = true ]; then
  [ -f "$windows" ] && [ ! -L "$windows" ] ||
    die "INCLUDE_WINDOWS=true but required $windows_name is missing from staged artifact."
  expected_names+=("$windows_name")
  staged_files+=("$windows")
fi
staged_files+=("$upgrade" "$api_diff" "$api_sigs" "$sums")
expected_list=$(printf '%s\n' "${expected_names[@]}" | LC_ALL=C sort)
actual_list=$(cd "$staged" && find . -mindepth 1 | sed 's|^\./||' | LC_ALL=C sort)
[ "$actual_list" = "$expected_list" ] ||
  die "Unexpected files in staged artifact: $(tr '\n' ' ' <<< "$actual_list")."
for f in "${staged_files[@]}"; do
  [ -f "$f" ] && [ ! -L "$f" ] || die "Staged file is not a regular file: $f."
done

got_combined=$(sha256_of "$sums")
[ "$got_combined" = "$combined_digest" ] ||
  die "SHA256SUMS.txt digest mismatch: got $got_combined, expected $combined_digest."
expected_sums=$(printf '%s  %s\n' "$linux_sha" "$linux_name")
if [ "$include_linux_arm64" = true ]; then
  expected_sums=$(printf '%s\n%s  %s\n' "$expected_sums" "$linux_arm64_sha" "$linux_arm64_name")
fi
expected_sums=$(printf '%s\n%s  %s\n' "$expected_sums" "$macos_sha" "$macos_name")
if [ "$include_windows" = true ]; then
  expected_sums=$(printf '%s\n%s  %s\n' "$expected_sums" "$windows_sha" "$windows_name")
fi
expected_sums=$(printf '%s\n%s  %s\n%s  %s\n%s  %s\n' "$expected_sums" \
  "$upgrade_sha" "$upgrade_name" \
  "$api_diff_sha" "$api_diff_name" \
  "$api_sigs_sha" "$api_sigs_name")
if ! printf '%s\n' "$expected_sums" | cmp -s "$sums" -; then
  die "SHA256SUMS.txt does not match the upstream archive and release metadata digests."
fi
[ "$(sha256_of "$linux")" = "$linux_sha" ] || die "$linux_name digest mismatch."
[ "$(sha256_of "$macos")" = "$macos_sha" ] || die "$macos_name digest mismatch."
[ "$(sha256_of "$upgrade")" = "$upgrade_sha" ] || die "$upgrade_name digest mismatch."
[ "$(sha256_of "$api_diff")" = "$api_diff_sha" ] || die "$api_diff_name digest mismatch."
[ "$(sha256_of "$api_sigs")" = "$api_sigs_sha" ] || die "$api_sigs_name digest mismatch."
linux_arm64_size=0
if [ "$include_linux_arm64" = true ]; then
  [ "$(sha256_of "$linux_arm64")" = "$linux_arm64_sha" ] || die "$linux_arm64_name digest mismatch."
  linux_arm64_size=$(file_size "$linux_arm64")
fi
windows_size=0
if [ "$include_windows" = true ]; then
  [ "$(sha256_of "$windows")" = "$windows_sha" ] || die "$windows_name digest mismatch."
  windows_size=$(file_size "$windows")
fi
(cd "$staged" && sha256_check "$sums_name") || die "Staged SHA256SUMS.txt check failed."

linux_size=$(file_size "$linux")
macos_size=$(file_size "$macos")
upgrade_size=$(file_size "$upgrade")
[ "$upgrade_size" -gt 0 ] || die "$upgrade_name is empty."
[ "$upgrade_size" -le 4096 ] || die "$upgrade_name is $upgrade_size bytes; limit is 4096 bytes."
LC_ALL=C tr -d '\000' < "$upgrade" | cmp -s - "$upgrade" || die "$upgrade_name contains NUL bytes."
api_diff_size=$(file_size "$api_diff")
api_sigs_size=$(file_size "$api_sigs")
sums_size=$(file_size "$sums")

check_tag_and_release_absent "$repo" "$tag"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pending_path="releases/pending/$tag.md"
if ! fetch_repo_regular_file "$repo" "$target_sha" "$pending_path" \
  "$tmp/pending.md" "$tmp/pending.err" > /dev/null; then
  die "Could not read $pending_path at $target_sha in $repo: $(cat "$tmp/pending.err")"
fi
pending_size=$(file_size "$tmp/pending.md")
[ "$pending_size" -gt 0 ] || die "$pending_path at $target_sha is empty."
[ "$pending_size" -le 4096 ] ||
  die "$pending_path at $target_sha is $pending_size bytes; limit is 4096 bytes."
LC_ALL=C tr -d '\000' < "$tmp/pending.md" | cmp -s - "$tmp/pending.md" ||
  die "$pending_path at $target_sha contains NUL bytes."
cmp -s "$staged/$upgrade_name" "$tmp/pending.md" ||
  die "Staged $upgrade_name does not match $pending_path at $target_sha; rebuild the release artifact from that commit."

notes="$tmp/notes.md"
{
  cat "$staged/$upgrade_name"
  if [ -n "$(LC_ALL=C tail -c 1 "$staged/$upgrade_name" | tr -d '\n')" ]; then
    printf '\n'
  fi
  printf '\n---\n\n'
  printf 'Blood `%s` compiler release archives built from `%s`' "$version" "$target_sha"
  if [ -n "$run_url" ]; then
    printf ' ([workflow run](%s))' "$run_url"
  fi
  printf '.\n\n### Assets\n'
  printf -- '- `%s` (SHA-256 `%s`)\n' "$linux_name" "$linux_sha"
  if [ "$include_linux_arm64" = true ]; then
    printf -- '- `%s` (SHA-256 `%s`)\n' "$linux_arm64_name" "$linux_arm64_sha"
  fi
  printf -- '- `%s` (SHA-256 `%s`)\n' "$macos_name" "$macos_sha"
  if [ "$include_windows" = true ]; then
    printf -- '- `%s` (experimental in 0.x; SHA-256 `%s`)\n' "$windows_name" "$windows_sha"
  fi
  printf -- '- `%s` (SHA-256 `%s`)\n' "$upgrade_name" "$upgrade_sha"
  printf -- '- `%s` (SHA-256 `%s`)\n' "$api_diff_name" "$api_diff_sha"
  printf -- '- `%s` (SHA-256 `%s`)\n' "$api_sigs_name" "$api_sigs_sha"
  printf -- '- `%s` (SHA-256 `%s`)\n' "$sums_name" "$combined_digest"
  if [ "$include_windows" = true ]; then
    printf '\n*(Windows x86_64 is experimental in 0.x and was built and verified via `.github/workflows/windows.yml` cold-bootstrap in this release run.)*\n'
  else
    printf '\n*(Windows x86_64 is experimental in 0.x and was omitted from this release via `include_windows=false`.)*\n'
  fi
} > "$notes"

normalize_crlf "$notes" "$tmp/notes.norm"
mv -f "$tmp/notes.norm" "$notes"
notes_tail=$(LC_ALL=C tail -c 2 "$notes"; printf x)
case "$notes_tail" in
  *$'\n'x) ;;
  *) die "Release notes $notes must end with a newline." ;;
esac
[ "${notes_tail%x}" != $'\n\n' ] || die "Release notes $notes end with a doubled newline."
body_sha=$(sha256_of "$notes")

release_title="$tag"

expected_assets=$(jq -cn \
  --arg ln "$linux_name" --argjson ls "$linux_size" --arg ld "sha256:$linux_sha" \
  --arg lan "$linux_arm64_name" --argjson las "$linux_arm64_size" --arg lad "sha256:$linux_arm64_sha" \
  --argjson inc_arm64 "$include_linux_arm64" \
  --arg mn "$macos_name" --argjson ms "$macos_size" --arg md "sha256:$macos_sha" \
  --arg wn "$windows_name" --argjson ws "$windows_size" --arg wd "sha256:$windows_sha" \
  --argjson inc "$include_windows" \
  --arg un "$upgrade_name" --argjson us "$upgrade_size" --arg ud "sha256:$upgrade_sha" \
  --arg dn "$api_diff_name" --argjson ds "$api_diff_size" --arg dd "sha256:$api_diff_sha" \
  --arg gn "$api_sigs_name" --argjson gs "$api_sigs_size" --arg gd "sha256:$api_sigs_sha" \
  --arg sn "$sums_name" --argjson ss "$sums_size" --arg sd "sha256:$combined_digest" \
  '[
    {name: $ln, size: $ls, digest: $ld}
  ] + (if $inc_arm64 then [{name: $lan, size: $las, digest: $lad}] else [] end) + [
    {name: $mn, size: $ms, digest: $md}
  ] + (if $inc then [{name: $wn, size: $ws, digest: $wd}] else [] end) + [
    {name: $un, size: $us, digest: $ud},
    {name: $dn, size: $ds, digest: $dd},
    {name: $gn, size: $gs, digest: $gd},
    {name: $sn, size: $ss, digest: $sd}
  ]')

verify_assets_match() {
  local rel_json=$1 want_draft=$2
  jq -e --arg t "$tag" --argjson wd "$want_draft" --argjson exp "$expected_assets" '
    .tag_name == $t and
    .draft == $wd and
    (.assets | length) == ($exp | length) and
    ((.assets | map({key: .name, value: {state: .state, size: .size, digest: (.digest // "")}}) | from_entries) as $rem |
      all($exp[]; $rem[.name].state == "uploaded" and $rem[.name].size == .size and $rem[.name].digest == .digest))
  ' <<< "$rel_json" > /dev/null
}

# check_release_body <release-json> <label> <prefix>: extract .body without adding a newline,
# reject NUL bytes, normalize CRLF, and require an exact match against the staged release notes.
check_release_body() {
  local rel_json=$1 label=$2 prefix=$3
  jq -j '.body // ""' <<< "$rel_json" > "${prefix}.raw" ||
    { echo "::error::Could not extract the $label body." >&2; return 1; }
  LC_ALL=C tr -d '\000' < "${prefix}.raw" | cmp -s - "${prefix}.raw" ||
    { echo "::error::$label body contains NUL bytes." >&2; return 1; }
  normalize_crlf "${prefix}.raw" "${prefix}.norm"
  cmp -s "${prefix}.norm" "$notes" ||
    { echo "::error::$label body does not match the staged release notes." >&2; return 1; }
}

gh release create "$tag" "${staged_files[@]}" \
  -R "$repo" \
  --draft \
  --latest=false \
  --target "$target_sha" \
  --title "$release_title" \
  --notes-file "$notes"

draft_matches=$(gh api --paginate "repos/$repo/releases?per_page=100" |
  jq -s --arg t "$tag" 'add // [] | map(select(.tag_name == $t))') ||
  die "Could not query draft release for $tag after upload."
draft_count=$(jq 'length' <<< "$draft_matches")
[ "$draft_count" -eq 1 ] ||
  die "Expected 1 draft release for $tag, found $draft_count."
draft_json=$(jq '.[0]' <<< "$draft_matches")
draft_id=$(jq -er '.id' <<< "$draft_json")
draft_target=$(jq -er '.target_commitish' <<< "$draft_json")
[ "$draft_target" = "$target_sha" ] ||
  die "Draft release $draft_id targets '$draft_target', expected '$target_sha'. Refusing to publish; inspect and remove untagged draft $draft_id before retrying."
verify_assets_match "$draft_json" true ||
  die "Draft release $draft_id uploaded assets do not match staged digests/sizes. Refusing to publish; inspect and remove untagged draft $draft_id before retrying."
check_release_body "$draft_json" "Draft release $draft_id" "$tmp/draft.body" ||
  die "Draft release $draft_id body does not match the staged release notes. Refusing to publish; inspect and remove untagged draft $draft_id before retrying."

# Re-verify live main's .github/workflows immediately before POST /git/refs to narrow the
# upload window, and create the tag only after all draft assets are uploaded and verified.
# POST /git/refs fails with HTTP 422 if the tag was created concurrently.
verify_workflows_match_main "$repo" "$target_sha"
gh api -X POST "repos/$repo/git/refs" \
  -f "ref=refs/tags/$tag" \
  -f "sha=$target_sha" > /dev/null ||
  die "Failed to create tag $tag at $target_sha (draft release $draft_id remains unpublished)."

gh api -X PATCH "repos/$repo/releases/$draft_id" \
  -F draft=false \
  -f make_latest=true > /dev/null ||
  die "Tag $tag was created at $target_sha, but publishing draft release $draft_id failed. Inspect draft $draft_id; do not delete or move $tag."

rel_json=$(gh api "repos/$repo/releases/tags/$tag") ||
  die "Published release $tag could not be read back."
verify_assets_match "$rel_json" false ||
  die "Post-publish verification failed: release $tag assets do not match staged digests/sizes."
check_release_body "$rel_json" "Published release $tag" "$tmp/rel.body" ||
  die "Post-publish verification failed: release $tag body does not match the staged release notes."

refs=$(gh api "repos/$repo/git/matching-refs/tags/$tag") ||
  die "Could not verify created tag $tag."
jq -e --arg r "refs/tags/$tag" --arg s "$target_sha" \
  'any(.[]; .ref == $r and .object.sha == $s)' <<< "$refs" > /dev/null ||
  die "Post-publish verification failed: refs/tags/$tag does not point to $target_sha."

release_url=$(jq -er '.html_url' <<< "$rel_json")
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "release_url=$release_url" >> "$GITHUB_OUTPUT"
  echo "release_body_sha256=$body_sha" >> "$GITHUB_OUTPUT"
fi
echo "Published immutable release $tag: $release_url"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### Published compiler release \`$tag\`"
    echo "- Release: $release_url"
    echo "- Commit: \`$target_sha\`"
    echo "- \`$linux_name\`: \`$linux_sha\`"
    if [ "$include_linux_arm64" = true ]; then
      echo "- \`$linux_arm64_name\`: \`$linux_arm64_sha\`"
    fi
    echo "- \`$macos_name\`: \`$macos_sha\`"
    if [ "$include_windows" = true ]; then
      echo "- \`$windows_name\` (experimental in 0.x): \`$windows_sha\`"
    fi
    echo "- \`$upgrade_name\`: \`$upgrade_sha\`"
    echo "- \`$api_diff_name\`: \`$api_diff_sha\`"
    echo "- \`$api_sigs_name\`: \`$api_sigs_sha\`"
    echo "- \`$sums_name\`: \`$combined_digest\`"
  } >> "$GITHUB_STEP_SUMMARY"
fi
