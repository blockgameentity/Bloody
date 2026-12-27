#!/usr/bin/env bash
# compiler-plan.sh: validates compiler release inputs, release scripts and seed.json, reads
# BLOOD_VERSION from compiler/ir/version.blood, and fails fast if a publish run names the wrong
# tag, runs outside refs/heads/dev or refs/heads/production, or targets an existing tag or release.
. "$(dirname "$0")/lib.sh"

dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../.." && pwd)
plan_tmp=$(mktemp -d)
trap 'rm -rf "$plan_tmp"' EXIT

for f in "$dir"/*.sh; do
  bash -n "$f" || die "Shell syntax check failed: $f."
done
validate_seed_manifest "$dir/seed.json"

if [ -n "${GITHUB_SHA:-}" ]; then
  head_sha=$(git -C "$root" rev-parse --verify HEAD) || die "Could not resolve HEAD."
  [ "$head_sha" = "$GITHUB_SHA" ] ||
    die "Checked-out HEAD ($head_sha) does not match GITHUB_SHA ($GITHUB_SHA)."
fi

event=${GITHUB_EVENT_NAME:-workflow_dispatch}
ref=${GITHUB_REF:-}
publish=${INPUT_PUBLISH:-false}
input_tag=${INPUT_TAG:-}
open_seed_pr=${INPUT_OPEN_SEED_PR:-true}
include_linux_arm64=${INPUT_INCLUDE_LINUX_ARM64:-true}
include_windows=${INPUT_INCLUDE_WINDOWS:-true}
input_release_sha=${INPUT_RELEASE_SHA:-}
event_repo_private=${EVENT_REPO_PRIVATE:-false}
initial_release=${INITIAL_RELEASE:-false}

case "$publish" in
  true | false) ;;
  *) die "Invalid publish input: '$publish' (expected true or false)." ;;
esac
case "$open_seed_pr" in
  true | false) ;;
  *) die "Invalid open_seed_pr input: '$open_seed_pr' (expected true or false)." ;;
esac
case "$include_linux_arm64" in
  true | false) ;;
  *) die "Invalid include_linux_arm64 input: '$include_linux_arm64' (expected true or false)." ;;
esac
case "$include_windows" in
  true | false) ;;
  *) die "Invalid include_windows input: '$include_windows' (expected true or false)." ;;
esac
case "$event_repo_private" in
  true | false) ;;
  *) die "Invalid EVENT_REPO_PRIVATE: '$event_repo_private' (expected true or false)." ;;
esac
case "$initial_release" in
  true | false) ;;
  *) die "Invalid INITIAL_RELEASE: '$initial_release' (expected true or false)." ;;
esac
if [ "$initial_release" = true ] && [ "$publish" = true ]; then
  die "INITIAL_RELEASE=true is only valid when publish=false."
fi

if [ -n "$input_release_sha" ]; then
  [ "$event" = workflow_dispatch ] ||
    die "release_sha requires workflow_dispatch (got '$event')."
  is_git_sha "$input_release_sha" ||
    die "Invalid release_sha: '$input_release_sha' (expected 40 lowercase hex chars)."
fi

base_sha=${GITHUB_SHA:-$(git -C "$root" rev-parse --verify HEAD 2>/dev/null || true)}
is_git_sha "$base_sha" || die "Could not resolve base commit SHA ('$base_sha')."
target_sha=${input_release_sha:-$base_sha}

if [ "$publish" = true ] || [ "$target_sha" != "$base_sha" ]; then
  repo=${GITHUB_REPOSITORY:-}
  [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] ||
    die "Invalid or missing GITHUB_REPOSITORY: '$repo'."
  [ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required when publish=true or release_sha is set."
fi

if [ "$target_sha" != "$base_sha" ]; then
  verify_commit_ancestor "$repo" "$target_sha" "$base_sha"
  version=$(compiler_version_at_ref "$repo" "$target_sha")
else
  version=$(compiler_version "$root")
fi
expected_tag="v$version"

if [ "$target_sha" != "$base_sha" ]; then
  if ! fetch_repo_regular_file "$repo" "$target_sha" ".github/release/seed.json" \
    "$plan_tmp/seed.json" "$plan_tmp/seed.err" > /dev/null; then
    die "Could not read .github/release/seed.json at $target_sha in $repo: $(cat "$plan_tmp/seed.err")"
  fi
  validate_seed_manifest "$plan_tmp/seed.json"
  seed_file="$plan_tmp/seed.json"
  seed_tag=$(jq -er '.tag' "$seed_file") ||
    die "Could not read .tag from .github/release/seed.json at $target_sha in $repo."
  skill_file="$plan_tmp/SKILL.md"
  if ! fetch_repo_regular_file "$repo" "$target_sha" "skills/blood/SKILL.md" \
    "$skill_file" "$plan_tmp/skill.err" > /dev/null; then
    die "Could not read skills/blood/SKILL.md at $target_sha in $repo: $(cat "$plan_tmp/skill.err")"
  fi
  if ! fetch_repo_regular_file "$repo" "$target_sha" ".github/release/lib.sh" \
    "$plan_tmp/target-lib.sh" "$plan_tmp/lib.err" > /dev/null; then
    die "Could not read .github/release/lib.sh at $target_sha in $repo: $(cat "$plan_tmp/lib.err")"
  fi
  LC_ALL=C grep -qE '^[[:space:]]*check_release_metadata_parity[[:space:]]*\(\)[[:space:]]*\{' "$plan_tmp/target-lib.sh" ||
    die ".github/release/lib.sh at $target_sha does not define check_release_metadata_parity; release_sha must include the release metadata parity helpers."
else
  seed_file="$dir/seed.json"
  seed_tag=$(jq -er '.tag' "$seed_file") ||
    die "Could not read .tag from $dir/seed.json."
  [ ! -L "$root/skills" ] && [ ! -L "$root/skills/blood" ] ||
    die "$root/skills/blood must be a real directory (symlink found)."
  skill_file="$root/skills/blood/SKILL.md"
fi

parity_args=(--allow-older-seed --version "$version" --seed "$seed_file" --skill "$skill_file")
if [ "${GITHUB_REPOSITORY:-}" = "anomalyco/blood" ] && [ "$event_repo_private" != true ] && [ "$initial_release" != true ]; then
  archived_path="releases/$seed_tag.md"
  if [ "$target_sha" != "$base_sha" ]; then
    if fetch_repo_regular_file "$repo" "$target_sha" "$archived_path" \
      "$plan_tmp/archived.md" "$plan_tmp/archived.err" > /dev/null; then
      archived_rc=0
    else
      archived_rc=$?
    fi
    if [ "$archived_rc" -eq 1 ]; then
      die "Missing archived release notes $archived_path at $target_sha in $repo."
    elif [ "$archived_rc" -ne 0 ]; then
      die "Could not read $archived_path at $target_sha in $repo: $(cat "$plan_tmp/archived.err")"
    fi
    parity_args+=(--notes "$plan_tmp/archived.md")
  else
    [ ! -L "$root/releases" ] || die "$root/releases must be a real directory (symlink found)."
    parity_args+=(--notes "$root/$archived_path")
  fi
fi
check_release_metadata_parity "${parity_args[@]}"

if [ "$publish" = true ]; then
  [ "$event" = workflow_dispatch ] ||
    die "Publishing requires workflow_dispatch (got '$event')."
  [ "$ref" = refs/heads/dev ] || [ "$ref" = refs/heads/production ] ||
    die "Publishing is only allowed from refs/heads/dev or refs/heads/production (got '$ref')."
  verify_workflows_match_main "$repo" "$target_sha"
  [ -n "$input_tag" ] ||
    die "Set the 'tag' input to '$expected_tag' when publish=true (must match v<BLOOD_VERSION> in compiler/ir/version.blood)."
  [ "$input_tag" = "$expected_tag" ] ||
    die "Input tag '$input_tag' does not match v<BLOOD_VERSION> ('$expected_tag' from compiler/ir/version.blood)."
  check_tag_and_release_absent "$repo" "$expected_tag"

  pending_path="releases/pending/$expected_tag.md"
  if [ "$target_sha" != "$base_sha" ]; then
    if fetch_repo_regular_file "$repo" "$target_sha" "$pending_path" \
      "$plan_tmp/pending.md" "$plan_tmp/pending.err" > /dev/null; then
      pending_rc=0
    else
      pending_rc=$?
    fi
    if [ "$pending_rc" -eq 1 ]; then
      die "Publish requires $pending_path at $target_sha in $repo. Generate it with \`sh tools/release-diff.sh\` and commit it first."
    elif [ "$pending_rc" -ne 0 ]; then
      die "Could not read $pending_path at $target_sha in $repo: $(cat "$plan_tmp/pending.err")"
    fi
  else
    [ ! -L "$root/releases" ] ||
      die "Publish requires $root/releases to be a real directory (symlink found)."
    [ ! -L "$root/releases/pending" ] ||
      die "Publish requires $root/releases/pending to be a real directory (symlink found)."
    pending="$root/$pending_path"
    [ -f "$pending" ] && [ ! -L "$pending" ] ||
      die "Publish requires $pending_path to be a regular non-symlink file (missing or symlink). Generate it with \`sh tools/release-diff.sh\` and commit it first."
    cp -- "$pending" "$plan_tmp/pending.md" || die "Could not read $pending."
  fi
  pending_size=$(file_size "$plan_tmp/pending.md")
  [ "$pending_size" -gt 0 ] ||
    die "$pending_path is empty. Generate a non-empty upgrade guide with \`sh tools/release-diff.sh\`."
  [ "$pending_size" -le 4096 ] ||
    die "$pending_path is $pending_size bytes (limit 4096). Shorten it and regenerate with \`sh tools/release-diff.sh\`."
  LC_ALL=C tr -d '\000' < "$plan_tmp/pending.md" | cmp -s -- - "$plan_tmp/pending.md" ||
    die "$pending_path contains NUL bytes. Regenerate it with \`sh tools/release-diff.sh\`."
else
  if [ -n "$input_tag" ]; then
    die "The 'tag' input ('$input_tag') is only valid when publish=true; leave it empty for a check run."
  fi
  open_seed_pr=false
fi

# Resolve API-diff baseline tag independently from seed_tag: pick the highest published
# non-draft, non-prerelease stable vX.Y.Z GitHub Release strictly < $version, falling back
# to seed_tag only when offline (no GH_TOKEN), on initial_release, or when no older stable
# release exists yet. Fail closed if GH_TOKEN is set and the GitHub Releases API errors.
prev_tag=$seed_tag
if [ "$initial_release" != true ] && [ -n "${GH_TOKEN:-}" ]; then
  api_repo=${GITHUB_REPOSITORY:-}
  if [ -n "$api_repo" ] || [ "${GITHUB_ACTIONS:-}" = true ]; then
    [[ "$api_repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] ||
      die "Invalid or missing GITHUB_REPOSITORY: '$api_repo'."
    releases_json=$(gh api --paginate "repos/$api_repo/releases?per_page=100" 2>"$plan_tmp/releases.err") ||
      die "Could not query releases for $api_repo: $(cat "$plan_tmp/releases.err")"
    stable_tags=$(jq -r -s '
      if length == 0 or (all(type == "array") | not) then
        error("expected JSON array pages from releases API")
      else
        add
      end
      | map(select(
          type == "object"
          and .draft == false
          and .prerelease == false
          and (.tag_name | type == "string")
          and (.tag_name | test("\\Av(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\z"))
        ))
      | .[].tag_name
    ' <<< "$releases_json" 2>"$plan_tmp/releases-jq.err") ||
      die "Could not parse releases response for $api_repo: $(cat "$plan_tmp/releases-jq.err")"
    best_prev_tag=""
    best_prev_ver=""
    while IFS= read -r cand_tag; do
      [ -n "$cand_tag" ] || continue
      cand_ver=${cand_tag#v}
      cmp_target=$(semver_cmp "$cand_ver" "$version") ||
        die "Could not compare release tag '$cand_tag' against version '$version'."
      if [ "$cmp_target" -lt 0 ]; then
        if [ -z "$best_prev_ver" ]; then
          best_prev_tag=$cand_tag
          best_prev_ver=$cand_ver
        else
          cmp_best=$(semver_cmp "$cand_ver" "$best_prev_ver") ||
            die "Could not compare release tag '$cand_tag' against '$best_prev_tag'."
          if [ "$cmp_best" -gt 0 ]; then
            best_prev_tag=$cand_tag
            best_prev_ver=$cand_ver
          fi
        fi
      fi
    done <<< "$stable_tags"
    if [ -n "$best_prev_tag" ]; then
      prev_tag=$best_prev_tag
    fi
  fi
fi

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  {
    echo "version=$version"
    echo "tag=$expected_tag"
    echo "prev_tag=$prev_tag"
    echo "release_sha=$target_sha"
    echo "publish=$publish"
    echo "open_seed_pr=$open_seed_pr"
    echo "include_linux_arm64=$include_linux_arm64"
    echo "include_windows=$include_windows"
  } >> "$GITHUB_OUTPUT"
fi

echo "plan: version=$version tag=$expected_tag seed_tag=$seed_tag prev_tag=$prev_tag release_sha=$target_sha publish=$publish open_seed_pr=$open_seed_pr include_linux_arm64=$include_linux_arm64 include_windows=$include_windows"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### Compiler release plan"
    echo "- Version: \`$version\` (\`$expected_tag\`)"
    echo "- Seed: \`$seed_tag\`"
    echo "- Previous release (API diff): \`$prev_tag\`"
    echo "- Release commit: \`$target_sha\`"
    echo "- Mode: \`$([ "$publish" = true ] && echo publish || echo check)\`"
    echo "- Open seed-bump PR: \`$open_seed_pr\`"
    echo "- Linux arm64: \`$include_linux_arm64\`"
    echo "- Windows x86_64 (experimental in 0.x): \`$include_windows\`"
  } >> "$GITHUB_STEP_SUMMARY"
fi
