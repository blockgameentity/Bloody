#!/usr/bin/env bash
# compiler-seed-pr.sh: creates branch ci/seed-<tag> with verified commits updating
# .github/release/seed.json and the pinned-seed install lines in skills/blood/SKILL.md,
# archives the published release notes and removes the pending notes file,
# and opens a pull request against main for /.github/ CODEOWNERS review. Verifies the published
# GitHub release assets against the expected SHA-256 digests first, and never force-pushes or
# overwrites an existing branch with different content.
. "$(dirname "$0")/lib.sh"

export LC_ALL=C

# Pinned-seed lines, as EREs with three leading groups (before, X.Y.Z, after). Only group 2 is
# rewritten, and only on these lines, so older version notes elsewhere in the docs are never
# touched. compiler/drive/skill_drift_tests.blood asserts the SKILL.md ones.
v='[0-9]+\.[0-9]+\.[0-9]+'
ver_line='^([[:space:]]*ver=)('"$v"')([[:space:]]*)$'
skill_pins=(
  '^(\*\(Note: `v)('"$v"')(` archives are pending publication.*)$'
  "$ver_line"
  '^(.*The `v)('"$v"')(` snapshot matches the syntax below.*)$'
  '^(.*from source if no `v)('"$v"')(` archive is published yet.*)$'
)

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

# rewrite_pins <ver> <in> <out> <ere>...: copy <in> to <out> byte for byte, except that on each
# line matching one of the EREs, its group 2 becomes <ver>. Trailing CR is stripped only while
# matching, so unmatched lines (and CRLF endings on matched lines) are preserved exactly.
rewrite_pins() {
  local ver=$1 in=$2 out=$3 line eol re stripped had_cr cr
  shift 3
  cr=$'\r'
  while :; do
    if IFS= read -r line; then
      eol=$'\n'
    elif [ -n "$line" ]; then
      eol=
    else
      break
    fi
    stripped=$line
    had_cr=
    if [[ "$stripped" == *"$cr" ]]; then
      stripped=${stripped%"$cr"}
      had_cr=$cr
    fi
    for re in "$@"; do
      if [[ $stripped =~ $re ]]; then
        line=${BASH_REMATCH[1]}$ver${BASH_REMATCH[3]}$had_cr
        break
      fi
    done
    printf '%s%s' "$line" "$eol"
    [ -n "$eol" ] || break
  done < "$in" > "$out"
}

# stamp_doc_file <readme|skill> <X.Y.Z> <in> <out>: atomically rewrite SKILL.md's pinned-seed lines,
# or copy readme byte-for-byte unchanged (README.md carries no version pins).
stamp_doc_file() {
  local kind=$1 ver=$2 in=$3 out=$4 out_dir prefix rem comp host_is_darwin
  case "$kind" in
    readme | skill) ;;
    *) die "Unknown stamp-doc kind: '$kind' (expected readme or skill)." ;;
  esac
  [ -n "$ver" ] && [[ "$ver" != *$'\n'* && "$ver" != *$'\r'* ]] ||
    die "Invalid version for stamp-doc: '$ver'."
  is_semver "$ver" || die "Invalid version for stamp-doc: '$ver'."
  [ -n "$in" ] && [ -n "$out" ] || die "stamp-doc requires non-empty input and output paths."
  case "$in" in *$'\n'* | *$'\r'*) die "Invalid input path for stamp-doc." ;; esac
  case "$out" in *$'\n'* | *$'\r'*) die "Invalid output path for stamp-doc." ;; esac
  case "$out" in */) die "Refusing directory path for output: $out" ;; esac
  [ ! -d "$out" ] || die "Refusing directory path for output: $out."
  [ ! -L "$out" ] || die "Refusing to overwrite symlink: $out."
  [ -f "$in" ] && [ ! -L "$in" ] ||
    die "stamp-doc input is not a regular non-symlink file: $in."
  LC_ALL=C tr -d '\000' < "$in" | cmp -s - "$in" ||
    die "stamp-doc input contains NUL bytes: $in."
  out_dir=$(dirname -- "$out")
  host_is_darwin=false
  [ "$(uname -s)" = Darwin ] && host_is_darwin=true
  case "$out_dir" in
    /*)
      prefix=
      rem=${out_dir#/}
      while [ -n "$rem" ]; do
        comp=${rem%%/*}
        if [ "$comp" = "$rem" ]; then rem=; else rem=${rem#*/}; fi
        [ -n "$comp" ] || continue
        prefix="$prefix/$comp"
        [ -e "$prefix" ] || [ -L "$prefix" ] || break
        if [ -L "$prefix" ]; then
          if [ "$host_is_darwin" = true ]; then
            case "$prefix" in
              /tmp | /var | /etc) continue ;;
            esac
          fi
          die "Refusing to write into symlinked directory: $prefix."
        fi
      done
      ;;
    *)
      prefix=
      rem=$out_dir
      while [ -n "$rem" ]; do
        comp=${rem%%/*}
        if [ "$comp" = "$rem" ]; then rem=; else rem=${rem#*/}; fi
        [ -n "$comp" ] || continue
        if [ -n "$prefix" ]; then prefix="$prefix/$comp"; else prefix=$comp; fi
        [ -e "$prefix" ] || [ -L "$prefix" ] || break
        if [ -L "$prefix" ]; then
          die "Refusing to write into symlinked directory: $prefix."
        fi
      done
      ;;
  esac
  mkdir -p -- "$out_dir" || die "Could not create directory for $out."
  tmp_out=$(mktemp "${out_dir}/.stamp-doc.XXXXXX") ||
    die "Could not create temporary file in $out_dir."
  stamp_doc_tmp=$tmp_out
  if [ "$kind" = skill ]; then
    rewrite_pins "$ver" "$in" "$tmp_out" "${skill_pins[@]}"
    check_skill_ver_lines "$tmp_out" "$ver"
  else
    cat < "$in" > "$tmp_out" || die "Could not copy $in to $out."
  fi
  chmod 0644 "$tmp_out" || die "Could not set permissions on $out."
  mv -f -- "$tmp_out" "$out" || die "Could not write $out."
  stamp_doc_tmp=
}

stamp_doc_tmp=
if [ "${1:-}" = "--stamp-doc" ]; then
  trap 'if [ -n "${stamp_doc_tmp:-}" ]; then rm -f -- "$stamp_doc_tmp"; fi' EXIT
  shift
  [ $# -eq 4 ] || die "usage: compiler-seed-pr.sh --stamp-doc <readme|skill> <X.Y.Z> <in> <out>"
  stamp_doc_file "$1" "$2" "$3" "$4"
  exit 0
fi

repo=${GH_REPO:?GH_REPO is required}
ref=${GITHUB_REF:-}
version=${VERSION:?VERSION is required}
tag=${TAG:?TAG is required}
linux_sha=${LINUX_SHA256:?LINUX_SHA256 is required}
include_linux_arm64=${INCLUDE_LINUX_ARM64:-false}
linux_arm64_sha=${LINUX_ARM64_SHA256:-}
macos_sha=${MACOS_SHA256:?MACOS_SHA256 is required}
release_body_sha=${RELEASE_BODY_SHA256:?RELEASE_BODY_SHA256 is required}
run_url=${RUN_URL:-}
[ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required."

[ "$ref" = refs/heads/dev ] || [ "$ref" = refs/heads/production ] || die "seed-pr is only allowed on refs/heads/dev or refs/heads/production (got '$ref')."
[[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "Invalid GH_REPO: '$repo'."
is_semver "$version" || die "Invalid VERSION: '$version'."
[ "$tag" = "v$version" ] || die "TAG '$tag' does not match v$version."
is_sha256 "$linux_sha" || die "Invalid LINUX_SHA256."
case "$include_linux_arm64" in
  true | false) ;;
  *) die "Invalid INCLUDE_LINUX_ARM64: '$include_linux_arm64' (expected true or false)." ;;
esac
if [ "$include_linux_arm64" = true ]; then
  [ -n "$linux_arm64_sha" ] || die "LINUX_ARM64_SHA256 is required when INCLUDE_LINUX_ARM64=true."
  is_sha256 "$linux_arm64_sha" || die "Invalid LINUX_ARM64_SHA256."
else
  [ -z "$linux_arm64_sha" ] || die "LINUX_ARM64_SHA256 must be empty when INCLUDE_LINUX_ARM64=false."
fi
is_sha256 "$macos_sha" || die "Invalid MACOS_SHA256."
is_sha256 "$release_body_sha" || die "Invalid RELEASE_BODY_SHA256."

linux_name="blood-${version}-linux-x86_64.tar.gz"
linux_arm64_name="blood-${version}-linux-arm64.tar.gz"
macos_name="blood-${version}-macos-arm64.tar.gz"

# Confirm the published release exists and serves the exact digests we are about to pin.
rel_json=$(gh api "repos/$repo/releases/tags/$tag") ||
  die "Published release $tag not found in $repo."
jq -e \
  --arg ln "$linux_name" --arg ld "sha256:$linux_sha" \
  --arg lan "$linux_arm64_name" --arg lad "sha256:$linux_arm64_sha" \
  --argjson inc_arm64 "$include_linux_arm64" \
  --arg mn "$macos_name" --arg md "sha256:$macos_sha" '
  .draft == false and
  any(.assets[]; .name == $ln and .state == "uploaded" and (.digest // "") == $ld) and
  (($inc_arm64 | not) or any(.assets[]; .name == $lan and .state == "uploaded" and (.digest // "") == $lad)) and
  any(.assets[]; .name == $mn and .state == "uploaded" and (.digest // "") == $md)
' <<< "$rel_json" > /dev/null ||
  die "Published release $tag does not match the expected Linux/macOS asset digests."
release_url=$(jq -er '.html_url' <<< "$rel_json")

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"; if [ -n "${stamp_doc_tmp:-}" ]; then rm -f -- "$stamp_doc_tmp"; fi' EXIT

# The files a seed bump touches, by index: the manifest first, then the doc that pins its version.
seed_path=.github/release/seed.json
paths=("$seed_path" skills/blood/SKILL.md)

# fetch_file <path> <ref> <out>: write <path>'s exact bytes at <ref> to <out>; print its blob SHA.
fetch_file() {
  fetch_repo_regular_file "$repo" "$2" "$1" "$3" "$tmp/fetch.err"
}

# fetch_file_opt <path> <ref> <out>: like fetch_file, but returns 1 when the file is confirmed
# absent, 2 on any other API, symlink/non-regular, or decode error, and 0 when present.
# On absence or error, diagnostics stay in $tmp/opt.err for the caller.
fetch_file_opt() {
  fetch_repo_regular_file "$repo" "$2" "$1" "$3" "$tmp/opt.err"
}

# install_versions <file>: the distinct values of its `ver=` install lines.
install_versions() {
  sed -nE 's/^[[:space:]]*ver=([^[:space:]]*)[[:space:]]*$/\1/p' "$1" | sort -u
}

if [ "$include_linux_arm64" = true ]; then
  jq -n --arg tag "$tag" --arg linux_arm64 "$linux_arm64_sha" --arg linux "$linux_sha" --arg macos "$macos_sha" \
    '{tag: $tag, sha256: {"linux-arm64": $linux_arm64, "linux-x86_64": $linux, "macos-arm64": $macos}}' > "$tmp/want.0"
else
  jq -n --arg tag "$tag" --arg linux "$linux_sha" --arg macos "$macos_sha" \
    '{tag: $tag, sha256: {"linux-x86_64": $linux, "macos-arm64": $macos}}' > "$tmp/want.0"
fi
validate_seed_manifest "$tmp/want.0"

main_sha=$(gh api "repos/$repo/git/matching-refs/heads/dev" |
  jq -er '.[] | select(.ref == "refs/heads/dev") | .object.sha') ||
  die "Could not resolve refs/heads/dev."
[[ "$main_sha" =~ ^[0-9a-f]{40}$ ]] || die "Invalid main SHA: '$main_sha'."

main_blob=()
for i in "${!paths[@]}"; do
  main_blob[i]=$(fetch_file "${paths[i]}" "$main_sha" "$tmp/main.$i") ||
    die "Could not read ${paths[i]} at $main_sha: $(cat "$tmp/fetch.err")"
done
cur_tag=$(jq -er '.tag' "$tmp/main.0") || die "Could not read the tag of $seed_path at $main_sha."
[[ "$cur_tag" == v* ]] && is_semver "${cur_tag#v}" || die "Invalid tag '$cur_tag' in $seed_path at $main_sha."
cur_version=${cur_tag#v}
seed_same=false
if cmp -s "$tmp/main.0" "$tmp/want.0"; then
  seed_same=true
fi

cmp_v=$(semver_cmp "$version" "$cur_version")
if [ "$cmp_v" -lt 0 ]; then
  die "Refusing to regress $seed_path from $cur_tag to $tag."
fi
if [ "$cmp_v" -eq 0 ] && [ "$seed_same" != true ]; then
  die "Refusing to overwrite $seed_path digests for existing $tag."
fi

# When bumping seed.json, install lines must already name the current pin (or the new one). When
# seed.json already matches $tag, allow repairing stale semver pins left behind on main (while still
# refusing non-semver drift).
found=$(install_versions "$tmp/main.1")
[ -n "$found" ] || die "${paths[1]} at $main_sha has no ver= install line."
while IFS= read -r got; do
  if [ "$seed_same" = true ]; then
    is_semver "$got" ||
      die "${paths[1]} at $main_sha pins non-semver ver=$got while $seed_path is already at $tag; fix it by hand first."
  else
    [ "$got" = "$cur_version" ] || [ "$got" = "$version" ] ||
      die "${paths[1]} at $main_sha pins ver=$got, neither $cur_version ($cur_tag in $seed_path) nor $version; fix it by hand first."
  fi
done <<< "$found"

stamp_doc_file skill "$version" "$tmp/main.1" "$tmp/want.1"

repo_private=$(gh api "repos/$repo" --jq '.private') ||
  die "Could not query repository metadata for $repo."
case "$repo_private" in
  true | false) ;;
  *) die "Unexpected repository visibility for $repo: '$repo_private' (expected true or false)." ;;
esac
if [ "$repo" = "anomalyco/blood" ] && [ "$repo_private" = "false" ]; then
  notes_path="releases/${tag}.md"
else
  notes_path="releases/private/${tag}.md"
fi
pending_path="releases/pending/${tag}.md"

jq -j '.body // ""' <<< "$rel_json" > "$tmp/raw.notes"
LC_ALL=C tr -d '\000' < "$tmp/raw.notes" | cmp -s -- - "$tmp/raw.notes" ||
  die "Published release $tag body contains NUL bytes."
normalize_crlf "$tmp/raw.notes" "$tmp/want.notes"
[ -s "$tmp/want.notes" ] && grep -q -- '[^[:space:]]' "$tmp/want.notes" ||
  die "Published release $tag has an empty body; cannot archive release notes to $notes_path."
got_body_sha=$(sha256_of "$tmp/want.notes")
[ "$got_body_sha" = "$release_body_sha" ] ||
  die "Published release $tag body digest mismatch: got $got_body_sha, expected $release_body_sha."

# The same lines skill_drift_tests.blood checks, so the PR never opens with a doc it would reject.
(check_release_metadata_parity \
  --version "$version" \
  --seed "$tmp/want.0" \
  --skill "$tmp/want.1" \
  --notes "$tmp/want.notes") ||
  die "Staged seed PR metadata for $tag failed parity check (if skills/blood/SKILL.md at $main_sha does not have the pinned-seed lines this script rewrites, update it to $tag by hand)."

set +e
main_notes_blob=$(fetch_file_opt "$notes_path" "$main_sha" "$tmp/main.notes")
main_notes_rc=$?
set -e
notes_op=add
if [ "$main_notes_rc" -eq 0 ]; then
  cmp -s "$tmp/main.notes" "$tmp/want.notes" ||
    die "$notes_path already exists on main with different content; published release notes are immutable."
  notes_op=none
elif [ "$main_notes_rc" -ne 1 ]; then
  die "Could not query $notes_path at $main_sha in $repo: $(cat "$tmp/opt.err")"
fi

set +e
main_pending_blob=$(fetch_file_opt "$pending_path" "$main_sha" "$tmp/main.pending")
main_pending_rc=$?
set -e
pending_op=none
if [ "$main_pending_rc" -eq 0 ]; then
  upgrade_digest=$(jq -er '[.assets[] | select(.name == "UPGRADE.md" and .state == "uploaded")] | if length == 1 then (.[0].digest // empty) else empty end' <<< "$rel_json") ||
    die "Published release $tag does not have exactly one uploaded UPGRADE.md asset with a digest; refusing to delete $pending_path."
  [[ "$upgrade_digest" =~ ^sha256:[0-9a-f]{64}$ ]] ||
    die "Published release $tag UPGRADE.md asset digest is missing or invalid: '$upgrade_digest'; refusing to delete $pending_path."
  main_pending_sha="sha256:$(sha256_of "$tmp/main.pending")"
  if [ "$main_pending_sha" != "$upgrade_digest" ]; then
    die "Refusing to delete $pending_path on main ($main_pending_sha) because it differs from the published UPGRADE.md asset ($upgrade_digest); inspect and remove it manually."
  fi
  pending_op=delete
elif [ "$main_pending_rc" -ne 1 ]; then
  die "Could not query $pending_path at $main_sha in $repo: $(cat "$tmp/opt.err")"
fi

changed=()
for i in "${!paths[@]}"; do
  cmp -s "$tmp/main.$i" "$tmp/want.$i" || changed+=("$i")
done

ops_lines=''
if [ "${#changed[@]}" -gt 0 ]; then
  for i in "${changed[@]}"; do
    ops_lines+="${paths[i]}"$'\t'"modified"$'\n'
  done
fi
if [ "$notes_op" = add ]; then
  ops_lines+="$notes_path"$'\t'"added"$'\n'
fi
if [ "$pending_op" = delete ]; then
  ops_lines+="$pending_path"$'\t'"removed"$'\n'
fi
if [ -z "$ops_lines" ]; then
  echo "$seed_path, SKILL.md, and release notes on main already match $tag."
  exit 0
fi
allowed_ops_json=$(printf '%s' "$ops_lines" | jq -Rsc '
  split("\n") | map(select(length > 0) | split("\t") | {path: .[0], status: .[1]})
')

branch="ci/seed-$tag"
if [ "$seed_same" = true ]; then
  if [ "$notes_op" != none ] || [ "$pending_op" != none ]; then
    title="ci(seed): sync SKILL.md and release notes for $tag"
  else
    title="ci(seed): sync SKILL.md to $tag"
  fi
else
  title="ci(seed): bump pinned bootstrap seed to $tag"
fi
allow_rename=false
if [ "$notes_op" = add ] && [ "$pending_op" = delete ]; then
  allow_rename=true
fi
branch_reused=false
pending_removed_in_branch=false
refs=$(gh api "repos/$repo/git/matching-refs/heads/$branch") ||
  die "Could not query branch $branch."
if jq -e --arg r "refs/heads/$branch" 'any(.[]; .ref == $r)' <<< "$refs" > /dev/null; then
  compare_json=$(gh api "repos/$repo/compare/$main_sha...$branch") ||
    die "Could not compare existing branch $branch against main."
  if jq -e '.ahead_by == 0' <<< "$compare_json" > /dev/null; then
    # Nothing of its own: fast-forward it to main (never forced) so every file starts from main.
    if ! jq -e '.behind_by == 0' <<< "$compare_json" > /dev/null; then
      jq -n --arg sha "$main_sha" '{sha: $sha, force: false}' |
        gh api -X PATCH "repos/$repo/git/refs/heads/$branch" --input - > /dev/null ||
        die "Could not fast-forward existing branch $branch to main."
    fi
    echo "Existing branch $branch has no commits ahead of main; committing the seed update."
  else
    branch_reused=true
    if jq -e --arg p "$pending_path" --arg n "$notes_path" 'any((.files // [])[]; (.filename == $p and .status == "removed") or (.status == "renamed" and .previous_filename == $p and .filename == $n))' <<< "$compare_json" > /dev/null; then
      pending_removed_in_branch=true
    fi
    if jq -e --argjson allowed "$allowed_ops_json" \
      --arg notes "$notes_path" --arg pending "$pending_path" \
      --argjson allow_rename "$allow_rename" '
      (.files // []) | length > 0 and all(
        .filename as $f | .status as $s | .previous_filename as $prev |
        any($allowed[]; .path == $f and .status == $s) or
        ($allow_rename and $s == "renamed" and $prev == $pending and $f == $notes)
      )
    ' <<< "$compare_json" > /dev/null; then
      echo "Reusing existing branch $branch; checking its files against $tag."
    else
      changed_files=$(jq -c '.files // [] | map("\(.filename) (\(.status))")' <<< "$compare_json")
      die "Branch $branch changes files outside the $tag seed update $allowed_ops_json: $changed_files."
    fi
  fi
else
  gh api -X POST "repos/$repo/git/refs" \
    -f "ref=refs/heads/$branch" \
    -f "sha=$main_sha" > /dev/null ||
    die "Could not create branch $branch."
fi

# Fail before pushing any partial commit when a reused branch is missing the pending notes file
# without recording its removal/rename in the compare (a divergent branch the delete step rejects).
if [ "$pending_op" = delete ] && [ "$branch_reused" = true ]; then
  if branch_pending_pre=$(fetch_file_opt "$pending_path" "$branch" "$tmp/branch.pending.pre"); then
    pending_pre_rc=0
  else
    pending_pre_rc=$?
  fi
  if [ "$pending_pre_rc" -eq 0 ]; then
    [ "$branch_pending_pre" = "$main_pending_blob" ] ||
      die "Branch $branch already modified $pending_path; inspect it instead of overwriting."
  elif [ "$pending_pre_rc" -eq 1 ]; then
    [ "$pending_removed_in_branch" = true ] ||
      die "Branch $branch does not contain $pending_path, yet $pending_path is not listed as removed or renamed in $main_sha...$branch (divergent branch); delete or rebase $branch before retrying."
  else
    die "Could not query $pending_path on branch $branch in $repo: $(cat "$tmp/opt.err")"
  fi
fi

# One verified commit per changed file. A file the branch already holds at the new content is
# skipped (a re-run resumes); one holding anything but main's content is never overwritten.
if [ "${#changed[@]}" -gt 0 ]; then
  for i in "${changed[@]}"; do
    path=${paths[i]}
    branch_blob=$(fetch_file "$path" "$branch" "$tmp/branch.$i") ||
      die "Could not read $path on branch $branch: $(cat "$tmp/fetch.err")"
    if cmp -s "$tmp/branch.$i" "$tmp/want.$i"; then
      echo "$path on branch $branch already matches $tag."
      continue
    fi
    [ "$branch_blob" = "${main_blob[i]}" ] ||
      die "Branch $branch already exists with different $path content; inspect it instead of overwriting."
    if [ "$i" = 0 ]; then msg=$title; else msg="ci(seed): sync $path to $tag"; fi
    base64 < "$tmp/want.$i" | tr -d '\n\r' > "$tmp/b64.$i"
    jq -n \
      --arg msg "$msg" \
      --rawfile content "$tmp/b64.$i" \
      --arg sha "$branch_blob" \
      --arg branch "$branch" \
      '{message: $msg, content: $content, sha: $sha, branch: $branch}' |
      gh api -X PUT "repos/$repo/contents/$path" --input - > /dev/null ||
      die "Could not commit $path to $branch."
    echo "Committed $path ($cur_tag -> $tag) on branch $branch."
  done
fi

if [ "$notes_op" = add ]; then
  set +e
  branch_notes_blob=$(fetch_file_opt "$notes_path" "$branch" "$tmp/branch.notes")
  branch_notes_rc=$?
  set -e
  if [ "$branch_notes_rc" -eq 0 ]; then
    cmp -s "$tmp/branch.notes" "$tmp/want.notes" ||
      die "Branch $branch already exists with different $notes_path content; inspect it instead of overwriting."
    echo "$notes_path on branch $branch already matches $tag."
  elif [ "$branch_notes_rc" -eq 1 ]; then
    base64 < "$tmp/want.notes" | tr -d '\n\r' > "$tmp/b64.notes"
    jq -n \
      --arg msg "ci(seed): archive release notes for $tag" \
      --rawfile content "$tmp/b64.notes" \
      --arg branch "$branch" \
      '{message: $msg, content: $content, branch: $branch}' |
      gh api -X PUT "repos/$repo/contents/$notes_path" --input - > /dev/null ||
      die "Could not commit $notes_path to $branch."
    echo "Committed $notes_path on branch $branch."
  else
    die "Could not query $notes_path on branch $branch in $repo: $(cat "$tmp/opt.err")"
  fi
fi

if [ "$pending_op" = delete ]; then
  set +e
  branch_pending_blob=$(fetch_file_opt "$pending_path" "$branch" "$tmp/branch.pending")
  branch_pending_rc=$?
  set -e
  if [ "$branch_pending_rc" -eq 0 ]; then
    [ "$branch_pending_blob" = "$main_pending_blob" ] ||
      die "Branch $branch already modified $pending_path; inspect it instead of overwriting."
    jq -n \
      --arg msg "ci(seed): remove released pending notes $pending_path" \
      --arg sha "$branch_pending_blob" \
      --arg branch "$branch" \
      '{message: $msg, sha: $sha, branch: $branch}' |
      gh api -X DELETE "repos/$repo/contents/$pending_path" --input - > /dev/null ||
      die "Could not delete $pending_path from $branch."
    echo "Removed $pending_path on branch $branch."
  elif [ "$branch_pending_rc" -eq 1 ]; then
    if [ "$branch_reused" = true ] && [ "$pending_removed_in_branch" != true ]; then
      die "Branch $branch does not contain $pending_path, yet $pending_path is not listed as removed or renamed in $main_sha...$branch (divergent branch); delete or rebase $branch before retrying."
    fi
    echo "$pending_path is already absent on branch $branch."
  else
    die "Could not query $pending_path on branch $branch in $repo: $(cat "$tmp/opt.err")"
  fi
fi

owner=${repo%%/*}
existing_pr=$(gh api "repos/$repo/pulls?state=open&head=${owner}:${branch}&base=dev" --jq '.[0].html_url // empty') ||
  die "Could not check for an existing pull request for $branch."
if [ -n "$existing_pr" ]; then
  echo "Seed-bump PR already open: $existing_pr"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "- Seed-bump PR: $existing_pr" >> "$GITHUB_STEP_SUMMARY"
  fi
  exit 0
fi

{
  echo "## Summary"
  printf 'Bumps the pinned bootstrap seed in `%s` from `%s` to **`%s`** ([release](%s)' "$seed_path" "$cur_tag" "$tag" "$release_url"
  if [ -n "$run_url" ]; then
    printf ', [workflow run](%s)' "$run_url"
  fi
  echo '; previous release tags and assets are untouched), and moves the pinned-seed install lines in SKILL.md with it.'
  echo
  echo "### Files"
  while IFS=$'\t' read -r path status; do
    [ -n "$path" ] || continue
    case "$status" in
      added) printf -- '- `%s` (added)\n' "$path" ;;
      removed) printf -- '- `%s` (removed)\n' "$path" ;;
      *) printf -- '- `%s`\n' "$path" ;;
    esac
  done <<< "$ops_lines"
  echo
  echo "> **Note:** Touches \`/.github/\`, so requires CODEOWNERS approval (\`@thdxr\` or \`@kitlangton\`). If \`pull_request\` checks did not auto-start because this PR was opened with \`GITHUB_TOKEN\`, close and reopen the PR (or push an update) to trigger CI before merging."
  echo
  echo "### Verified SHA-256 Digests"
  echo "| Asset | SHA-256 |"
  echo "|---|---|"
  printf '| `%s` | `%s` |\n' "$linux_name" "$linux_sha"
  if [ "$include_linux_arm64" = true ]; then
    printf '| `%s` | `%s` |\n' "$linux_arm64_name" "$linux_arm64_sha"
  fi
  printf '| `%s` | `%s` |\n' "$macos_name" "$macos_sha"
} > "$tmp/body.md"
set +e
pr_out=$(gh pr create -R "$repo" \
  --base dev \
  --head "$branch" \
  --title "$title" \
  --body-file "$tmp/body.md" 2>&1)
pr_rc=$?
set -e

if [ "$pr_rc" -eq 0 ]; then
  echo "Opened seed-bump PR: $pr_out"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "- Seed-bump PR: $pr_out" >> "$GITHUB_STEP_SUMMARY"
  fi
elif grep -qi 'not permitted to create or approve pull requests' <<< "$pr_out"; then
  echo "::warning::Branch $branch is ready, but GitHub Actions is not permitted to create pull requests in $repo. Enable it in Settings -> Actions -> General -> Workflow permissions, or run: gh pr create -R $repo --base dev --head $branch --title \"$title\""
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
      echo "### Seed-bump PR not auto-opened"
      echo "Branch \`$branch\` was created with the updated seed pin, but GitHub Actions is not permitted to create pull requests in \`$repo\`."
      echo '```sh'
      echo "gh pr create -R $repo --base dev --head $branch --title \"$title\""
      echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
  fi
else
  echo "$pr_out" >&2
  die "Failed to open seed-bump PR for $branch."
fi
