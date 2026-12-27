# shellcheck shell=bash
# Shared helpers for the release scripts. Sourced, never executed.
#
# .github/release/ and the release workflows (release-tool.yml, compiler-release.yml) are the
# release boundary. Jobs that
# hold a secret or an OIDC token check out only this directory and run only these scripts, on
# artifacts they treat as data: they never build or run repository code or the artifacts.

set -euo pipefail

die() {
  echo "::error::$*" >&2
  exit 1
}

# tool_field <tool> <field>: one field of the tool's entry in tools.json.
tool_field() {
  jq -er --arg t "$1" --arg f "$2" '.[$t][$f]' "$(dirname "${BASH_SOURCE[0]}")/tools.json" ||
    die "tools.json has no $2 for $1."
}

# app_of <tool>: directory name under apps/ holding <tool> (tools.json `app`, else <tool>).
app_of() {
  local app
  app=$(jq -er --arg t "$1" '
    if has($t) and (.[$t] | has("app")) then
      (.[$t].app | if type == "string" and length > 0 then . else error("app must be a non-empty string") end)
    else
      $t
    end
  ' "$(dirname "${BASH_SOURCE[0]}")/tools.json") ||
    die "tools.json has an invalid app field for $1."
  [[ "$app" =~ ^[a-z0-9]([a-z0-9-]*[a-z0-9])?$ ]] ||
    die "tools.json has an invalid app directory name '$app' for $1."
  printf '%s\n' "$app"
}

# version_of <tool>: the X.Y.Z apps/<app> declares as its VERSION or VERSION_TRIPLE const. The
# build checks every binary prints exactly `<tool> <version>`, so a stale source fails there.
version_of() {
  local app found
  app=$(app_of "$1")
  found=$(find "apps/$app" -name '*.blood' ! -name '*_tests.blood' -exec \
    sed -nE 's/^(pub |priv )?const VERSION(_TRIPLE)?: str = "([0-9]+\.[0-9]+\.[0-9]+)";?$/\3/p' {} + | sort -u)
  [ -n "$found" ] && [ "$(wc -l <<< "$found")" -eq 1 ] || die "apps/$app must declare exactly one VERSION or VERSION_TRIPLE, found: ${found:-none}."
  printf '%s\n' "$found"
}

# manifest <tool> <channel> <version>: the channel's published manifest, checked to be <version>.
manifest() {
  local m
  m=$(curl -fsS "https://anoma.ly/release/$1/cli/$2.json") || die "Could not read the $2 manifest of $1."
  [ "$(jq -r .release.version <<< "$m")" = "$3" ] || die "The $2 channel of $1 does not serve $3."
  printf '%s' "$m"
}

# sha256_of <file>: lowercase hex SHA-256 (Linux sha256sum or macOS shasum).
sha256_of() {
  if command -v sha256sum > /dev/null 2>&1; then
    sha256sum "$1" | awk '{ print $1 }'
  else
    shasum -a 256 "$1" | awk '{ print $1 }'
  fi
}

# seed_manifest_path: path to .github/release/seed.json beside this file.
seed_manifest_path() {
  printf '%s/seed.json\n' "$(dirname "${BASH_SOURCE[0]}")"
}

# validate_seed_manifest [path]: verify seed.json has a vX.Y.Z tag and 64-hex SHA-256 digests.
validate_seed_manifest() {
  local path="${1:-$(seed_manifest_path)}"
  command -v jq > /dev/null 2>&1 || die "jq is required to read $path."
  [ -f "$path" ] || die "Missing seed manifest: $path."
  jq -e '
    type == "object" and
    (keys | sort == ["sha256", "tag"]) and
    (.tag | type == "string" and test("\\Av(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\z")) and
    (.sha256 | type == "object") and
    (.sha256 | to_entries | length >= 2 and all(
      (.key | test("\\A[a-z0-9_-]+\\z")) and
      (.value | type == "string" and test("\\A[0-9a-f]{64}\\z"))
    )) and
    (.sha256 | has("linux-x86_64") and has("macos-arm64"))
  ' "$path" > /dev/null || die "Invalid seed manifest: $path."
}

# sha256_check <sums-file>: verify a SHA256SUMS file in the current directory.
sha256_check() {
  if command -v sha256sum > /dev/null 2>&1; then
    sha256sum -c "$1" > /dev/null
  else
    shasum -a 256 -c "$1" > /dev/null
  fi
}

# file_size <file>: byte length of a file.
file_size() {
  wc -c < "$1" | tr -d '[:space:]'
}

# is_semver <value>: true for canonical X.Y.Z without leading zeros or suffixes.
is_semver() {
  [[ "$1" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]
}

# semver_cmp <a> <b>: compare two canonical X.Y.Z strings, printing -1, 0 or 1.
semver_cmp() {
  local -a a b
  local i x y LC_ALL=C
  [ $# -eq 2 ] || die "usage: semver_cmp <a> <b>"
  is_semver "$1" || die "Invalid semver '$1'."
  is_semver "$2" || die "Invalid semver '$2'."
  IFS=. read -r -a a <<< "$1"
  IFS=. read -r -a b <<< "$2"
  for i in 0 1 2; do
    x=${a[i]}
    y=${b[i]}
    if [ "$x" = "$y" ]; then
      continue
    fi
    if [ "${#x}" -lt "${#y}" ]; then
      printf '%s\n' -1
      return 0
    fi
    if [ "${#x}" -gt "${#y}" ]; then
      printf '%s\n' 1
      return 0
    fi
    if [[ "$x" < "$y" ]]; then
      printf '%s\n' -1
      return 0
    fi
    printf '%s\n' 1
    return 0
  done
  printf '%s\n' 0
}

# is_git_sha <value>: true for 40 lowercase hex characters.
is_git_sha() {
  [[ "$1" =~ ^[0-9a-f]{40}$ ]]
}

# is_sha256 <value>: true for 64 lowercase hex characters.
is_sha256() {
  [[ "$1" =~ ^[0-9a-f]{64}$ ]]
}

# verify_commit_ancestor <repo> <ancestor-sha> <head-sha>: require ancestor-sha to be equal to or
# an ancestor of head-sha in <repo> using GitHub's compare API (no full git history fetch needed).
verify_commit_ancestor() {
  local repo=$1 ancestor=$2 head=$3 cmp summary
  [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] ||
    die "Invalid repository '$repo'."
  is_git_sha "$ancestor" || die "Invalid release_sha '$ancestor' (expected 40 lowercase hex chars)."
  is_git_sha "$head" || die "Invalid head SHA '$head' (expected 40 lowercase hex chars)."
  if [ "$ancestor" = "$head" ]; then
    return 0
  fi
  command -v jq > /dev/null 2>&1 || die "jq is required to verify commit ancestry."
  [ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required to verify commit ancestry for $ancestor."
  cmp=$(gh api "repos/$repo/compare/${ancestor}...${head}") ||
    die "Could not compare $ancestor...$head in $repo."
  if ! jq -e --arg anc "$ancestor" '
    (.status == "ahead" or .status == "identical") and
    .behind_by == 0 and
    (.merge_base_commit.sha // "") == $anc
  ' <<< "$cmp" > /dev/null; then
    summary=$(jq -r '"status=\(.status // "") behind_by=\(.behind_by // "") merge_base=\(.merge_base_commit.sha // "")"' <<< "$cmp" 2>/dev/null || true)
    die "Commit $ancestor is not an ancestor of $head in $repo ($summary)."
  fi
}

# verify_workflows_unchanged <repo> <target-sha> <base-sha>: require .github/workflows/ tree SHA
# at target-sha to match base-sha. GITHUB_TOKEN (contents: write without workflows scope) rejects
# creating a tag/release targeting a commit whose workflow files differ from the default branch.
verify_workflows_unchanged() {
  local repo=$1 target=$2 base=$3 t_tree b_tree
  is_git_sha "$target" || die "Invalid target SHA '$target'."
  is_git_sha "$base" || die "Invalid base SHA '$base'."
  if [ "$target" = "$base" ]; then
    return 0
  fi
  [ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required to verify .github/workflows at $target."
  t_tree=$(gh api "repos/$repo/git/trees/${target}:.github/workflows" --jq '.sha // empty') ||
    die "Could not read .github/workflows tree at $target in $repo."
  b_tree=$(gh api "repos/$repo/git/trees/${base}:.github/workflows" --jq '.sha // empty') ||
    die "Could not read .github/workflows tree at $base in $repo."
  is_git_sha "$t_tree" && is_git_sha "$b_tree" ||
    die "Unexpected .github/workflows tree SHA (target='${t_tree:-none}', base='${b_tree:-none}')."
  [ "$t_tree" = "$b_tree" ] ||
    die ".github/workflows differs between release_sha $target ($t_tree) and default branch HEAD $base ($b_tree); GITHUB_TOKEN cannot tag or release an ancestor with differing workflow files without workflow-write scope. Use a release_sha whose .github/workflows matches the default branch (normal merges that do not edit .github/workflows remain compatible)."
}

# verify_workflows_match_main <repo> <target-sha>: resolve the repository's live default branch
# and require target-sha's .github/workflows tree to match it (guards against workflow edits
# landing during the build or release-environment approval window).
verify_workflows_match_main() {
  local repo=$1 target=$2 default_branch live_main
  [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] \
    && [[ "${repo%%/*}" != "." && "${repo%%/*}" != ".." ]] \
    && [[ "${repo#*/}" != "." && "${repo#*/}" != ".." ]] \
    || die "Invalid repository '$repo'."
  is_git_sha "$target" || die "Invalid target SHA '$target'."
  [ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required to resolve the live default branch."
  default_branch=$(gh api "repos/$repo" --jq '.default_branch // empty') || die "Could not resolve default branch for $repo."
  if [ -z "$default_branch" ] \
    || ! [[ "$default_branch" =~ ^[A-Za-z0-9._/-]+$ ]] \
    || [[ "$default_branch" == *..* ]] \
    || [[ "$default_branch" == .* ]] \
    || [[ "$default_branch" == */.* ]] \
    || [[ "$default_branch" == *. ]] \
    || [[ "$default_branch" == /* ]] \
    || [[ "$default_branch" == */ ]] \
    || [[ "$default_branch" == *//* ]] \
    || [[ "$default_branch" == *.lock ]] \
    || [[ "$default_branch" == *.lock/* ]]; then
    die "Invalid default branch '$default_branch' for $repo."
  fi
  live_main=$(gh api "repos/$repo/git/ref/heads/$default_branch" --jq '.object.sha // empty') || die "Could not resolve live refs/heads/$default_branch in $repo."
  is_git_sha "$live_main" || die "Unexpected live refs/heads/$default_branch SHA '${live_main:-none}'."
  verify_workflows_unchanged "$repo" "$target" "$live_main"
}

# _frf_report <err-file> <message>: write a diagnostic to <err-file> when non-empty, else stderr.
_frf_report() {
  local ef=$1
  shift
  if [ -n "$ef" ]; then
    printf '%s\n' "$*" > "$ef"
  else
    printf '%s\n' "$*" >&2
  fi
}

# fetch_repo_regular_file <repo> <ref> <path> <out> [err-file]:
# Walk <path> from <ref>'s Git tree via GitHub's Git Trees API, requiring every ancestor entry to
# be a real directory (mode 040000, type tree) and the final entry to be a regular file (mode
# 100644 or 100755, type blob — rejecting symlinks 120000, gitlinks 160000, and directories), then
# fetch that verified blob via the Git Blobs API, base64-decode it to <out>, and print its 40-hex
# blob SHA. Exit codes: 0 = fetched, 1 = confirmed absent, 2 = error (API, invalid input, symlink/
# non-regular entry, truncated tree, or decode/write failure).
fetch_repo_regular_file() {
  local repo=${1:-} ref=${2:-} path=${3:-} out=${4:-} err_file=${5:-}
  if [ -n "$err_file" ]; then
    : > "$err_file" 2>/dev/null || return 2
  fi
  if [ $# -ne 4 ] && [ $# -ne 5 ]; then
    _frf_report "$err_file" "usage: fetch_repo_regular_file <repo> <ref> <path> <out> [err-file]"
    return 2
  fi
  if ! [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] \
    || [ "${repo%%/*}" = "." ] || [ "${repo%%/*}" = ".." ] \
    || [ "${repo#*/}" = "." ] || [ "${repo#*/}" = ".." ]; then
    _frf_report "$err_file" "Invalid repository '$repo'."
    return 2
  fi
  if [ -z "$ref" ] \
    || ! [[ "$ref" =~ ^[A-Za-z0-9._/-]+$ ]] \
    || [[ "$ref" == -* ]] \
    || [[ "$ref" == /* ]] || [[ "$ref" == */ ]] \
    || [[ "$ref" == *//* ]] || [[ "$ref" == *..* ]] \
    || [[ "$ref" == .* ]] || [[ "$ref" == */.* ]] \
    || [[ "$ref" == *. ]]; then
    _frf_report "$err_file" "Invalid ref '$ref'."
    return 2
  fi
  case "$path" in
    "" | /* | */ | *//* | *$'\n'* | *$'\r'*)
      _frf_report "$err_file" "Invalid repository path '$path'."
      return 2
      ;;
  esac
  if [ -z "$out" ]; then
    _frf_report "$err_file" "Output path must be non-empty."
    return 2
  fi
  case "$out" in
    */ | *$'\n'* | *$'\r'*)
      _frf_report "$err_file" "Invalid output path '$out'."
      return 2
      ;;
  esac
  if [ -d "$out" ] || [ -L "$out" ]; then
    _frf_report "$err_file" "Refusing directory or symlink output path '$out'."
    return 2
  fi
  if ! command -v jq > /dev/null 2>&1; then
    _frf_report "$err_file" "jq is required to read $path at $ref in $repo."
    return 2
  fi
  if [ -z "${GH_TOKEN:-}" ]; then
    _frf_report "$err_file" "GH_TOKEN is required to read $path at $ref in $repo."
    return 2
  fi
  local -a parts
  local comp
  IFS=/ read -r -a parts <<< "$path"
  if [ "${#parts[@]}" -lt 1 ]; then
    _frf_report "$err_file" "Invalid repository path '$path'."
    return 2
  fi
  for comp in "${parts[@]}"; do
    if [ -z "$comp" ] || [ "$comp" = "." ] || [ "$comp" = ".." ]; then
      _frf_report "$err_file" "Invalid path component '$comp' in '$path'."
      return 2
    fi
  done
  (
    set +e
    set +o pipefail
    frf_tmp=$(mktemp -d) || {
      _frf_report "$err_file" "mktemp failed while reading $path at $ref in $repo."
      exit 2
    }
    trap 'rm -rf -- "$frf_tmp"' EXIT

    cur_tree=$ref
    last_idx=$(( ${#parts[@]} - 1 ))
    prefix=""
    blob_sha=""
    for i in "${!parts[@]}"; do
      comp=${parts[i]}
      if [ -n "$prefix" ]; then
        prefix="$prefix/$comp"
      else
        prefix="$comp"
      fi

      if ! gh api "repos/$repo/git/trees/$cur_tree" > "$frf_tmp/tree.json" 2> "$frf_tmp/gh.err"; then
        _frf_report "$err_file" "Could not read Git tree '$cur_tree' for $path at $ref in $repo: $(cat "$frf_tmp/gh.err")"
        exit 2
      fi
      if ! jq -e 'type == "object" and .truncated == false and (.tree | type == "array")' \
        "$frf_tmp/tree.json" > /dev/null 2>&1; then
        _frf_report "$err_file" "Invalid or truncated Git tree '$cur_tree' while resolving $path at $ref in $repo."
        exit 2
      fi
      match_count=$(jq -r --arg name "$comp" '[.tree[] | select(.path == $name)] | length' \
        "$frf_tmp/tree.json" 2>/dev/null)
      if [ -z "$match_count" ] || ! [[ "$match_count" =~ ^[0-9]+$ ]]; then
        _frf_report "$err_file" "Could not parse Git tree '$cur_tree' while resolving $path at $ref in $repo."
        exit 2
      fi
      if [ "$match_count" -eq 0 ]; then
        _frf_report "$err_file" "Path $path not found at $ref in $repo (missing '$prefix')."
        exit 1
      fi
      if [ "$match_count" -ne 1 ]; then
        _frf_report "$err_file" "Ambiguous Git tree entry '$prefix' ($match_count matches) at $ref in $repo."
        exit 2
      fi

      entry_mode=$(jq -r --arg name "$comp" '[.tree[] | select(.path == $name)][0].mode // empty' \
        "$frf_tmp/tree.json" 2>/dev/null)
      entry_type=$(jq -r --arg name "$comp" '[.tree[] | select(.path == $name)][0].type // empty' \
        "$frf_tmp/tree.json" 2>/dev/null)
      entry_sha=$(jq -r --arg name "$comp" '[.tree[] | select(.path == $name)][0].sha // empty' \
        "$frf_tmp/tree.json" 2>/dev/null)
      if ! is_git_sha "$entry_sha"; then
        _frf_report "$err_file" "Invalid Git object SHA '${entry_sha:-none}' for '$prefix' at $ref in $repo."
        exit 2
      fi

      if [ "$i" -lt "$last_idx" ]; then
        if [ "$entry_mode" != "040000" ] || [ "$entry_type" != "tree" ]; then
          _frf_report "$err_file" "Refusing $path at $ref in $repo: ancestor '$prefix' is not a directory (mode=${entry_mode:-none}, type=${entry_type:-none})."
          exit 2
        fi
        cur_tree=$entry_sha
      else
        if { [ "$entry_mode" != "100644" ] && [ "$entry_mode" != "100755" ]; } || [ "$entry_type" != "blob" ]; then
          _frf_report "$err_file" "Refusing $path at $ref in $repo: not a regular file (mode=${entry_mode:-none}, type=${entry_type:-none})."
          exit 2
        fi
        blob_sha=$entry_sha
      fi
    done

    if ! gh api "repos/$repo/git/blobs/$blob_sha" > "$frf_tmp/blob.json" 2> "$frf_tmp/gh.err"; then
      _frf_report "$err_file" "Could not read Git blob $blob_sha for $path at $ref in $repo: $(cat "$frf_tmp/gh.err")"
      exit 2
    fi
    if ! jq -e --arg sha "$blob_sha" \
      'type == "object" and .sha == $sha and .encoding == "base64" and (.content | type == "string")' \
      "$frf_tmp/blob.json" > /dev/null 2>&1; then
      _frf_report "$err_file" "Invalid Git blob response for $path ($blob_sha) at $ref in $repo."
      exit 2
    fi
    if ! jq -j '.content' "$frf_tmp/blob.json" > "$frf_tmp/b64.raw" 2>/dev/null; then
      _frf_report "$err_file" "Could not extract base64 content for $path at $ref in $repo."
      exit 2
    fi
    if ! tr -d '\n\r' < "$frf_tmp/b64.raw" > "$frf_tmp/b64.clean" 2>/dev/null \
      || ! base64 -d < "$frf_tmp/b64.clean" > "$frf_tmp/decoded" 2>/dev/null; then
      _frf_report "$err_file" "Could not decode base64 blob for $path at $ref in $repo."
      exit 2
    fi
    decoded_size=$(file_size "$frf_tmp/decoded" 2>/dev/null)
    if ! [[ "$decoded_size" =~ ^[0-9]+$ ]] \
      || ! jq -e --argjson sz "$decoded_size" \
        'if has("size") and .size != null then (.size | type == "number") and .size == $sz else true end' \
        "$frf_tmp/blob.json" > /dev/null 2>&1; then
      _frf_report "$err_file" "Decoded size mismatch for Git blob $blob_sha ($path) at $ref in $repo."
      exit 2
    fi
    if ! cp -- "$frf_tmp/decoded" "$out" 2>/dev/null; then
      _frf_report "$err_file" "Could not write decoded $path to $out."
      exit 2
    fi
    printf '%s\n' "$blob_sha"
    exit 0
  )
}

# compiler_version_at_ref <repo> <sha>: read BLOOD_VERSION from compiler/ir/version.blood at <sha>.
compiler_version_at_ref() {
  local repo=$1 sha=$2
  is_git_sha "$sha" || die "Invalid commit SHA '$sha'."
  [ -n "${GH_TOKEN:-}" ] || die "GH_TOKEN is required to read compiler/ir/version.blood at $sha."
  (
    set -euo pipefail
    tmp=$(mktemp -d) || die "mktemp failed while reading compiler/ir/version.blood at $sha."
    trap 'rm -rf "$tmp"' EXIT
    mkdir -p "$tmp/compiler/ir" || die "mkdir failed while reading compiler/ir/version.blood at $sha."
    if ! fetch_repo_regular_file "$repo" "$sha" "compiler/ir/version.blood" \
      "$tmp/compiler/ir/version.blood" "$tmp/ver.err" > /dev/null; then
      die "Could not read compiler/ir/version.blood at $sha in $repo: $(cat "$tmp/ver.err")"
    fi
    compiler_version "$tmp"
  )
}

# compiler_version <root>: exact X.Y.Z from <root>/compiler/ir/version.blood.
compiler_version() {
  local file="$1/compiler/ir/version.blood" major minor patch ver
  [ -f "$file" ] || die "Missing $file."
  _blood_ver_part() {
    awk -v part="$1" '
      $1 == "pub" && $2 == "const" && $3 == "BLOOD_VERSION_" part ":" {
        v = $6; sub(/\r$/, "", v); sub(/u16$/, "", v); print v; found++
      }
      END { exit found == 1 ? 0 : 1 }
    ' "$file"
  }
  major=$(_blood_ver_part MAJOR) || die "$file must declare exactly one BLOOD_VERSION_MAJOR."
  minor=$(_blood_ver_part MINOR) || die "$file must declare exactly one BLOOD_VERSION_MINOR."
  patch=$(_blood_ver_part PATCH) || die "$file must declare exactly one BLOOD_VERSION_PATCH."
  ver="$major.$minor.$patch"
  is_semver "$ver" || die "Invalid BLOOD_VERSION '$ver' in $file."
  printf '%s\n' "$ver"
}

# check_skill_ver_lines <file> <X.Y.Z> [--require-tag-ref]: require <file> to be a regular
# non-symlink file with no NUL bytes, at least one `ver=` line, and every `ver=` line equal to
# `ver=<X.Y.Z>` (ignoring surrounding spaces, tabs, and CR). With --require-tag-ref, also require
# at least one literal `` `v<X.Y.Z>` `` reference.
check_skill_ver_lines() {
  local file ver require_tag=false
  [ $# -eq 2 ] || [ $# -eq 3 ] ||
    die "usage: check_skill_ver_lines <file> <X.Y.Z> [--require-tag-ref]"
  file=$1
  ver=$2
  is_semver "$ver" || die "Invalid version '$ver' for skill check."
  if [ $# -eq 3 ]; then
    [ "$3" = "--require-tag-ref" ] || die "Unknown option '$3' for check_skill_ver_lines."
    require_tag=true
  fi
  [ -f "$file" ] && [ ! -L "$file" ] ||
    die "Skill file is missing or not a regular non-symlink file: $file."
  LC_ALL=C tr -d '\000' < "$file" | cmp -s -- - "$file" ||
    die "Skill file contains NUL bytes: $file."
  awk -v want="ver=$ver" '
    {
      line = $0
      sub(/^[ \t\r]+/, "", line)
      sub(/[ \t\r]+$/, "", line)
      if (line ~ /^ver=/) {
        count++
        if (line != want) bad = 1
      }
    }
    END { if (count < 1 || bad) exit 1 }
  ' < "$file" ||
    die "$file does not pin ver=$ver on every ver= line."
  if [ "$require_tag" = true ]; then
    LC_ALL=C grep -qF -- "\`v$ver\`" "$file" ||
      die "$file does not reference \`v$ver\`."
  fi
}

# check_release_metadata_parity [options]: verify release version parity across
# compiler/ir/version.blood (or --version), seed.json (or --seed), optional repo SKILL.md
# (--skill, matched against the seed version), optional staged SKILL.md (--staged-skill, matched
# against the compiler version), and optional archived release notes (--notes).
# By default requires seed.json's tag to equal v<compiler_version>; pass --allow-older-seed
# while cutting a new release (seed.json <= compiler_version, still rejecting seed > compiler).
check_release_metadata_parity() {
  local root="." version="" seed="" skill="" staged_skill="" notes="" allow_older_seed=false
  local seed_tag seed_ver cmp_v
  while [ $# -gt 0 ]; do
    case "$1" in
      --root) [ $# -ge 2 ] && [ -n "$2" ] || die "--root requires a non-empty value."; root=$2; shift 2 ;;
      --version) [ $# -ge 2 ] && [ -n "$2" ] || die "--version requires a non-empty value."; version=$2; shift 2 ;;
      --seed) [ $# -ge 2 ] && [ -n "$2" ] || die "--seed requires a non-empty value."; seed=$2; shift 2 ;;
      --skill) [ $# -ge 2 ] && [ -n "$2" ] || die "--skill requires a non-empty value."; skill=$2; shift 2 ;;
      --staged-skill) [ $# -ge 2 ] && [ -n "$2" ] || die "--staged-skill requires a non-empty value."; staged_skill=$2; shift 2 ;;
      --notes) [ $# -ge 2 ] && [ -n "$2" ] || die "--notes requires a non-empty value."; notes=$2; shift 2 ;;
      --allow-older-seed) allow_older_seed=true; shift ;;
      *) die "Unknown option for check_release_metadata_parity: '$1'." ;;
    esac
  done
  if [ -n "$version" ]; then
    is_semver "$version" || die "Invalid compiler version '$version'."
  else
    version=$(compiler_version "$root") || exit 1
  fi
  if [ -z "$seed" ]; then
    seed="$root/.github/release/seed.json"
  fi
  [ ! -L "$seed" ] || die "Seed manifest must not be a symlink: $seed."
  validate_seed_manifest "$seed"
  seed_tag=$(jq -er '.tag' "$seed" | tr -d '\r') || die "Could not read .tag from $seed."
  seed_ver=${seed_tag#v}
  cmp_v=$(semver_cmp "$seed_ver" "$version") || exit 1
  if [ "$cmp_v" -gt 0 ]; then
    die "Seed manifest $seed ($seed_tag) is newer than compiler version v$version."
  fi
  if [ "$allow_older_seed" != true ] && [ "$cmp_v" -ne 0 ]; then
    die "Seed manifest $seed ($seed_tag) does not match compiler version v$version."
  fi
  if [ -n "$skill" ]; then
    check_skill_ver_lines "$skill" "$seed_ver" --require-tag-ref
  fi
  if [ -n "$staged_skill" ]; then
    check_skill_ver_lines "$staged_skill" "$version" --require-tag-ref
  fi
  if [ -n "$notes" ]; then
    [ -f "$notes" ] && [ ! -L "$notes" ] ||
      die "Archived release notes missing or not a regular non-symlink file: $notes."
    [ -s "$notes" ] && LC_ALL=C grep -q -- '[^[:space:]]' "$notes" ||
      die "Archived release notes are empty: $notes."
    LC_ALL=C tr -d '\000' < "$notes" | cmp -s -- - "$notes" ||
      die "Archived release notes contain NUL bytes: $notes."
  fi
}

# check_tag_and_release_absent <repo> <tag>: fails closed if <tag> already exists as a git tag
# or GitHub release (including drafts when the token has contents: write), or on API error.
check_tag_and_release_absent() {
  local repo=$1 tag=$2 refs releases
  refs=$(gh api "repos/$repo/git/matching-refs/tags/$tag") ||
    die "Could not query tags for $repo."
  if jq -e --arg r "refs/tags/$tag" 'any(.[]; .ref == $r)' <<< "$refs" > /dev/null; then
    die "Tag $tag already exists in $repo; compiler release tags are immutable. Bump compiler/ir/version.blood for a new release."
  fi
  releases=$(gh api --paginate "repos/$repo/releases?per_page=100" | jq -s 'add // []') ||
    die "Could not query releases for $repo."
  if jq -e --arg t "$tag" 'any(.[]; .tag_name == $t)' <<< "$releases" > /dev/null; then
    die "Release $tag already exists in $repo (draft or published); compiler releases are immutable. Bump compiler/ir/version.blood for a new release."
  fi
}
