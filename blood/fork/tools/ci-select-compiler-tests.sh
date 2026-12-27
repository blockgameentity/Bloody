#!/bin/sh
# tools/ci-select-compiler-tests.sh - the compiler, std, verify, crypto/TLS, and pkg/ui* test files a change touches.
#
#   tools/ci-select-compiler-tests.sh [--os linux|macos|windows|any] BASE [HEAD]
#
# Prints, sorted and one per line, the .blood test files under compiler/, std/, pkg/verify/,
# pkg/tls/, pkg/http/tls/, and pkg/ui/ selected for edits between BASE and HEAD (default HEAD):
#   - Every edited .blood test file itself (`*_tests.blood`, `*_test.blood`, `*_spec.blood`,
#     `tests.blood`), plus exact siblings of edited/deleted .blood sources
#     (dir/foo.blood -> dir/foo_{tests,test,spec}.blood) and, outside the full-package
#     expansion prefixes below, package-root suites in the same directory
#     (dir/foo.blood -> dir/<basename>_{tests,test,spec}.blood and dir/tests.blood), plus
#     folded prefix-family suites along plain-subfolder ancestors (stopping before a nested
#     `package.blood`/`workspace.blood` manifest or a non-package root `pkg`/`apps`).
#   - Full-package expansion for any .blood edit under std/crypto/, pkg/tls/,
#     pkg/http/tls/, compiler/own/, or compiler/prove/, and for any non-test .blood edit
#     under pkg/verify/.
#   - Named test exceptions for std/os/ktls* (std/os/ktls_tests.blood), std/sys/*tls_roots*
#     (std/sys/tls_roots_tests.blood, std/sys/darwin_tls_roots_tests.blood, std/sys/pal/win/tls_roots_tests.blood), non-test
#     .blood edits under std/sync/ (pkg/verify/sync_linear_tests.blood), and
#     std/tape/shrink.blood (pkg/verify/ shrinker suites: shrink_cursor_tests, verify_tests,
#     internal_tests, walk_tests, and pbt_tests).
#   - compiler/codegen/hot_sizes_tests.blood for any non-test .blood edit under compiler/, std/,
#     or pkg/core/.
#   - compiler/emit/cache_key_prop_tests.blood for non-test .blood edits to emitter cache-key and
#     digest modules, and compiler/drive/build/{ref_swap,incremental_diff}_tests.blood for non-test
#     .blood edits to incremental shard, object-cache, build-product, checkout, close, or test
#     verdict-cache modules (scanned separately so existing per-file `case` arms stay unshadowed).
#   - Host-input manifest entries from `tools/ci-host-test-inputs.tsv` (read from HEAD, format
#     `test<TAB>required_os<TAB>input_roots`): selected when any changed, added, deleted, or
#     renamed path (including non-.blood files) matches one of `input_roots`, or when
#     `tools/ci-host-test-inputs.tsv` itself changes. Pass `--os <os>` to filter manifest-selected
#     rows to `any` or `<os>`; the default is `any` (deterministic across hosts, matching the rest
#     of this selector). Direct edits to a `.blood` test file are always emitted regardless of `--os`.
# Non-.blood changes (e.g. READMEs) are ignored unless matched by `tools/ci-host-test-inputs.tsv`,
# and only paths present in HEAD's scoped roots are printed. Missing manifest tests warn to stderr
# and are skipped so deletions do not fail selection. Prints nothing and exits 0 when nothing is selected.
#
# Also checks that every `.blood` test file in HEAD's scoped roots that invokes `drive_copy_std(`
# or `copy_std_sources(` (ignoring `fn` definitions, comments, ordinary/raw/byte/C/triple-quoted
# string literals, and char literals) has a row in `tools/ci-host-test-inputs.tsv`, and that the
# manifest is well-formed; exits 2 on error.
#
# Left out for inferred suites (source -> sibling, package-root test, or manifest-triggered host
# test), because another ci.yml step already runs them; directly edited test files are always
# emitted so PR-touched runs them with `--all-reaching` and exercises downstream callers of shared
# test helpers: the focused set in compiler-tests (compiler/query/, compiler/store_v2/,
# compiler/dev_arm64/, query_v2_tests, strict_tests, std/core_tests), the Linux x64 stack
# compiler-build runs with the PR's own binary because the seed cannot (compiler/dev_x64/,
# compiler/asm/, emit/dev_x64_tests, emit/dev_routes_tests, drive/test_plan_k2_cohort_x64_tests),
# and compiler/drive/skill_drift_tests.blood, which the skill-drift job runs whenever it changes.
#
# The change starts at the merge base of BASE and HEAD. A shallow CI checkout has none, so there
# BASE must be one of HEAD's recorded parents (the base side of a PR merge commit); otherwise the
# two trees are compared and a warning says so. A .blood path with a byte outside [A-Za-z0-9._/-]
# is refused (exit 2) rather than passed to `blood test`.
set -eu
LC_ALL=C; export LC_ALL

usage() { awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die() { printf 'tools/ci-select-compiler-tests.sh: %s\n' "$*" >&2; exit 2; }
is_test_file() {
  case $1 in
    *_tests.blood|*_test.blood|*_spec.blood|*/tests.blood|*_tests.blood\"|*_test.blood\"|*_spec.blood\"|*/tests.blood\") return 0 ;;
    *) return 1 ;;
  esac
}
warn() { printf 'tools/ci-select-compiler-tests.sh: warning: %s\n' "$*" >&2; }

target_os=any
emit_host_eres=0
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --os)
      [ $# -ge 2 ] || die "--os requires an argument"
      target_os=$2
      shift 2
      ;;
    --os=*)
      target_os=${1#--os=}
      shift
      ;;
    --host-input-eres)
      emit_host_eres=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      usage >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

case $target_os in
  any|linux|macos|windows) ;;
  *) die "invalid --os value: $target_os (expected any, linux, macos, or windows)" ;;
esac

manifest_path=tools/ci-host-test-inputs.tsv

# Single validator + glob_to_ere implementation for tools/ci-host-test-inputs.tsv, shared by
# both blobless `--host-input-eres` (used by CI `scope`) and full selector runs.
host_manifest_awk() {
  _hma_mode=$1
  shift
  case $_hma_mode in
    validate)
      _hma_raw=$1; _hma_label=$2; _hma_out_rows=$3; _hma_out_tests=$4
      awk -v path="$_hma_label" -v out_rows="$_hma_out_rows" -v out_tests="$_hma_out_tests" '
        function fail(msg) {
          printf "tools/ci-select-compiler-tests.sh: %s:%d: %s\n", path, NR, msg > "/dev/stderr"
          bad = 1
          exit 1
        }
        function bad_relpath(p,   n) {
          n = length(p)
          if (n == 0 || substr(p, 1, 1) == "/" || substr(p, n, 1) == "/") return 1
          if (index(p, "//") > 0) return 1
          if (p == "." || p == "..") return 1
          if ((n >= 2 && substr(p, 1, 2) == "./") || (n >= 3 && substr(p, 1, 3) == "../")) return 1
          if ((n >= 2 && substr(p, n - 1, 2) == "/.") || (n >= 3 && substr(p, n - 2, 3) == "/..")) return 1
          if (index(p, "/./") > 0 || index(p, "/../") > 0) return 1
          return 0
        }
        BEGIN { FS = "\t"; bad = 0 }
        {
          if (index($0, "\r") > 0) fail("CR byte (CRLF) is not allowed")
          if ($0 ~ /^[ \t]*$/ || $0 ~ /^[ \t]*#/) next
          if (NF != 3) fail("expected exactly 3 tab-separated columns (test, required_os, input_roots)")
          t = $1; os = $2; roots = $3
          if (t == "" || t ~ /[^A-Za-z0-9._\/-]/ || bad_relpath(t)) {
            fail("invalid test path: " t)
          }
          if (t !~ /\.blood$/) fail("test path must end in .blood: " t)
          if (t in seen) fail("duplicate test entry: " t)
          seen[t] = 1
          if (os != "any" && os != "linux" && os != "macos" && os != "windows") {
            fail("invalid required_os: " os " (expected any, linux, macos, or windows)")
          }
          if (roots == "" || roots ~ /[^A-Za-z0-9._\/*,-]/) {
            fail("invalid input_roots: " roots)
          }
          nr = split(roots, arr, ",")
          for (i = 1; i <= nr; i++) {
            if (bad_relpath(arr[i])) fail("invalid input root in input_roots: " arr[i])
          }
          printf "%s\t%s\t%s\n", t, os, roots > out_rows
          printf "%s\n", t > out_tests
        }
        END { if (bad) exit 1 }
      ' "$_hma_raw"
      ;;
    eres|match)
      _hma_rows=$1; _hma_os=$2; _hma_changed=${3:-}
      awk -v mode="$_hma_mode" -v target_os="$_hma_os" -v changed_file="$_hma_changed" '
        function glob_to_ere(g,   n, i, c, re) {
          n = length(g)
          i = 1
          re = "^"
          while (i <= n) {
            if (substr(g, i, 3) == "**/") {
              re = re "(.*/)?"
              i += 3
            } else if (substr(g, i, 2) == "**") {
              re = re ".*"
              i += 2
            } else {
              c = substr(g, i, 1)
              if (c == "*") {
                re = re "[^/]*"
              } else if (index(".+()[]{}^$|\\", c) > 0) {
                re = re "\\" c
              } else {
                re = re c
              }
              i++
            }
          }
          return re "$"
        }
        BEGIN { FS = "\t"; nc = 0 }
        mode == "match" && FILENAME == changed_file {
          p = $0
          if (length(p) >= 2 && substr(p, 1, 1) == "\"" && substr(p, length(p), 1) == "\"") {
            p = substr(p, 2, length(p) - 2)
          }
          changed[++nc] = p
          next
        }
        {
          if (target_os != "any" && $2 != "any" && $2 != target_os) next
          nr = split($3, roots, ",")
          for (r = 1; r <= nr; r++) {
            re = glob_to_ere(roots[r])
            if (mode == "eres") {
              if (!(re in seen_re)) {
                seen_re[re] = 1
                print re
              }
            } else {
              for (i = 1; i <= nc; i++) {
                if (changed[i] ~ re) {
                  print $1
                  next
                }
              }
            }
          }
        }
      ' ${_hma_changed:+"$_hma_changed"} "$_hma_rows"
      ;;
  esac
}

if [ "$emit_host_eres" -eq 1 ]; then
  [ $# -le 1 ] || die "--host-input-eres takes at most one manifest path"
  if [ $# -eq 1 ]; then
    [ -n "$1" ] || die "--host-input-eres manifest path must not be empty"
    manifest_file=$1
  else
    manifest_file=$manifest_path
  fi
  [ -f "$manifest_file" ] && [ ! -L "$manifest_file" ] || die "missing or non-regular manifest: $manifest_file"
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/ci-select.XXXXXX")
  trap 'rm -rf "$tmp"' EXIT
  : > "$tmp/manifest"
  : > "$tmp/manifest_tests"
  host_manifest_awk validate "$manifest_file" "$manifest_file" "$tmp/manifest" "$tmp/manifest_tests" || exit 2
  if [ -s "$tmp/manifest" ]; then
    host_manifest_awk eres "$tmp/manifest" "$target_os"
  fi
  exit 0
fi

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=tools/workspace-manifest.sh
. "$script_dir/workspace-manifest.sh"

[ $# -ge 1 ] && [ -n "$1" ] || { usage >&2; exit 2; }
[ $# -le 2 ] || die "too many arguments"
if [ $# -eq 2 ] && [ -z "$2" ]; then
  die "unknown head "
fi
if [ "$(git rev-parse --is-inside-work-tree 2>/dev/null || printf false)" = true ]; then
  if [ -n "${GIT_DIR:-}" ]; then
    GIT_DIR=$(git rev-parse --absolute-git-dir)
    export GIT_DIR
  fi
  repo_root=$(git rev-parse --show-toplevel) || die "cannot determine git repository root"
  CDPATH='' cd -- "$repo_root" || die "cannot enter repository root $repo_root"
fi
base=$(git rev-parse --verify -q "$1^{commit}") || die "unknown base $1 (fetch it first)"
head=$(git rev-parse --verify -q "${2:-HEAD}^{commit}") || die "unknown head ${2:-HEAD}"

if from=$(git merge-base "$base" "$head" 2>/dev/null); then
  :
elif git cat-file commit "$head" | sed -n '/^$/q; s/^parent //p' | grep -qx "$base"; then
  from=$base
else
  warn "no merge base of $base and $head; comparing trees"
  from=$base
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ci-select.XXXXXX")
cleanup() {
  trap '' HUP INT TERM
  trap - EXIT
  rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
# --no-renames: a rename is a deletion plus an addition, so both names' siblings are looked up.
# core.quotePath quotes any path with a control or non-ASCII byte, which the charset check refuses.
set -- compiler std pkg/verify pkg/tls pkg/http/tls \
  pkg/ui
git -c core.quotePath=true diff --name-only --no-renames "$from" "$head" -- "$@" > "$tmp/changed"
git -c core.quotePath=true diff --name-only --no-renames "$from" "$head" > "$tmp/all_changed"
git -c core.quotePath=true ls-tree -r --name-only "$head" -- "$@" > "$tmp/tree"
: > "$tmp/picked"
: > "$tmp/manifest"
: > "$tmp/manifest_tests"

has_manifest=0
if manifest_type=$(git cat-file -t "$head:$manifest_path" 2>/dev/null); then
  [ "$manifest_type" = blob ] || die "$manifest_path in HEAD is not a regular file"
  git cat-file blob "$head:$manifest_path" > "$tmp/manifest.raw"
  has_manifest=1
  if ! host_manifest_awk validate "$tmp/manifest.raw" "$manifest_path" "$tmp/manifest" "$tmp/manifest_tests"; then
    exit 2
  fi
  while IFS= read -r mt; do
    if ! grep -qxF -e "$mt" "$tmp/tree"; then
      warn "$manifest_path lists test not in selected roots of HEAD (skipping): $mt"
    fi
  done < "$tmp/manifest_tests"
fi

# Verify no scoped .blood test invokes drive_copy_std( or copy_std_sources( without a manifest row.
grep_rc=0
git -c core.quotePath=true grep -lI -w --full-name -e "drive_copy_std" -e "copy_std_sources" "$head" -- "$@" > "$tmp/host_cands" 2>/dev/null || grep_rc=$?
[ "$grep_rc" -le 1 ] || die "git grep failed while scanning for drive_copy_std/copy_std_sources (exit $grep_rc)"
if [ -s "$tmp/host_cands" ]; then
  cat > "$tmp/scan_host.awk" <<'AWK'
function is_word(c) { return c ~ /[A-Za-z0-9_]/ }
function is_ws(c) { return c == " " || c == "\t" || c == "\r" }
function is_host_helper(w) { return w == "drive_copy_std" || w == "copy_std_sources" }
# Stack modes: 0=code (sp==0), 1="...", 2="""...""", 3=${...} hole, 4=r#*"..."#* or r"""+..."""+, 5=/*...*/.
BEGIN {
  sp = 0
  prev_word = ""
  expect_paren = 0
  found = 0
}
{
  line = $0
  n = length(line)
  i = 1
  while (i <= n && !found) {
    c = substr(line, i, 1)
    d = (i < n) ? substr(line, i + 1, 1) : ""
    mode = (sp > 0) ? st_mode[sp] : 0
    if (mode == 5) {
      if (c == "/" && d == "*") { st_brace[sp]++; i += 2; continue }
      if (c == "*" && d == "/") {
        st_brace[sp]--
        if (st_brace[sp] == 0) sp--
        i += 2
        continue
      }
      i++; continue
    }
    if (mode == 4) {
      if (c == "\"") {
        if (st_quotes[sp] >= 3) {
          q = i
          while (q <= n && substr(line, q, 1) == "\"") q++
          if (q - i == st_quotes[sp]) sp--
          i = q
          continue
        }
        k = 0
        while (k < st_hash[sp] && i + 1 + k <= n && substr(line, i + 1 + k, 1) == "#") k++
        if (k == st_hash[sp]) sp--
        i = i + 1 + k
        continue
      }
      i++; continue
    }
    if (mode == 1 || mode == 2) {
      if (c == "\\") { i += 2; continue }
      if (st_interp[sp] && c == "$") {
        if (d == "$") { i += 2; continue }
        if (d == "{") {
          sp++
          st_mode[sp] = 3
          st_brace[sp] = 0
          expect_paren = 0
          prev_word = ""
          i += 2
          continue
        }
        i++; continue
      }
      if (mode == 2 && c == "\"" && i + 2 <= n && substr(line, i, 3) == "\"\"\"") {
        sp--; i += 3; continue
      }
      if (mode == 1 && c == "\"") {
        sp--; i++; continue
      }
      i++; continue
    }
    if (mode == 3) {
      if (c == "{") { st_brace[sp]++; expect_paren = 0; prev_word = ""; i++; continue }
      if (c == "}") {
        if (st_brace[sp] == 0) sp--
        else st_brace[sp]--
        expect_paren = 0
        prev_word = ""
        i++; continue
      }
    }
    if (mode == 0 && c == "/" && d == "/") break
    if (mode == 0 && c == "/" && d == "*") {
      sp++; st_mode[sp] = 5; st_brace[sp] = 1; i += 2; continue
    }
    if (c == "\"") {
      expect_paren = 0
      prev_word = ""
      sp++
      st_interp[sp] = 1
      if (i + 2 <= n && substr(line, i, 3) == "\"\"\"") {
        st_mode[sp] = 2; i += 3; continue
      }
      st_mode[sp] = 1; i++; continue
    }
    if (c == "\047") {
      expect_paren = 0
      prev_word = ""
      if (d == "\\") {
        i += 3
        while (i <= n) {
          if (substr(line, i, 1) == "\047") { i++; break }
          i++
        }
        continue
      }
      if (i + 2 <= n && substr(line, i + 2, 1) == "\047") {
        i += 3
        continue
      }
      i++; continue
    }
    if (is_ws(c)) { i++; continue }
    if (c ~ /[A-Za-z_]/) {
      at_start = (i == 1 || !is_word(substr(line, i - 1, 1)))
      if (at_start && c == "r") {
        j = i + 1
        while (j <= n && substr(line, j, 1) == "#") j++
        if (j <= n && substr(line, j, 1) == "\"") {
          expect_paren = 0
          prev_word = ""
          nh = j - i - 1
          if (nh == 0) {
            q = j
            while (q <= n && substr(line, q, 1) == "\"") q++
            if (q - j == 2) { i = q; continue }
            if (q - j >= 3) {
              sp++
              st_mode[sp] = 4
              st_hash[sp] = 0
              st_quotes[sp] = q - j
              i = q
              continue
            }
          }
          sp++
          st_mode[sp] = 4
          st_hash[sp] = nh
          st_quotes[sp] = 1
          i = j + 1
          continue
        }
        if (j == i + 2 && j <= n && substr(line, j, 1) ~ /[A-Za-z_]/) {
          m = j + 1
          while (m <= n && is_word(substr(line, m, 1))) m++
          w = substr(line, j, m - j)
          expect_paren = (is_host_helper(w) && prev_word != "fn") ? 1 : 0
          prev_word = "r#" w
          i = m
          continue
        }
      }
      if (at_start && (c == "b" || c == "c") && d == "\"") {
        expect_paren = 0
        prev_word = ""
        sp++
        st_mode[sp] = 1
        st_interp[sp] = 0
        i += 2
        continue
      }
      j = i + 1
      while (j <= n && is_word(substr(line, j, 1))) j++
      w = substr(line, i, j - i)
      expect_paren = (is_host_helper(w) && prev_word != "fn") ? 1 : 0
      prev_word = w
      i = j
      continue
    }
    if (c == "(" && expect_paren) {
      found = 1
      exit 0
    }
    expect_paren = 0
    prev_word = ""
    i++
  }
}
END { exit(found ? 0 : 1) }
AWK
  : > "$tmp/undeclared"
  while IFS= read -r line; do
    f=${line#"$head:"}
    if ! is_test_file "$f"; then continue; fi
    case $f in
      *[!A-Za-z0-9._/-]*) die "refusing a path with unsupported characters: $f" ;;
    esac
    if grep -qxF -e "$f" "$tmp/manifest_tests"; then
      continue
    fi
    git cat-file blob "$head:$f" > "$tmp/cand.blood"
    scan_rc=0
    awk -f "$tmp/scan_host.awk" "$tmp/cand.blood" || scan_rc=$?
    [ "$scan_rc" -le 1 ] || die "awk scanner failed on $f (exit $scan_rc)"
    if [ "$scan_rc" -eq 0 ]; then
      printf '%s\n' "$f" >> "$tmp/undeclared"
    fi
  done < "$tmp/host_cands"
  if [ -s "$tmp/undeclared" ]; then
    if [ "$has_manifest" -eq 0 ]; then
      printf 'tools/ci-select-compiler-tests.sh: undeclared drive_copy_std/copy_std_sources caller(s) missing from %s (manifest absent in HEAD):\n' "$manifest_path" >&2
    else
      printf 'tools/ci-select-compiler-tests.sh: undeclared drive_copy_std/copy_std_sources caller(s) missing from %s:\n' "$manifest_path" >&2
    fi
    sort -u "$tmp/undeclared" | sed 's/^/  /' >&2
    printf 'Add a row (<test><TAB><required_os><TAB><input_roots>) to %s for each test.\n' "$manifest_path" >&2
    exit 2
  fi
fi

covered() {
  case $1 in
    compiler/query/*|compiler/store_v2/*|compiler/dev_arm64/*) return 0 ;;
    compiler/drive/query_v2_tests.blood|compiler/own/strict_tests.blood|std/core_tests.blood) return 0 ;;
    compiler/dev_x64/*|compiler/asm/*) return 0 ;;
    compiler/emit/dev_x64_tests.blood|compiler/emit/dev_routes_tests.blood|compiler/drive/test_plan_k2_cohort_x64_tests.blood) return 0 ;;
    compiler/drive/skill_drift_tests.blood) return 0 ;;
  esac
  return 1
}
is_git_workspace_manifest() {
  _mode=$(git ls-tree "$head" -- "$1" 2>/dev/null | awk 'NR == 1 { print $1 }')
  case $_mode in
    100644 | 100755) ;;
    *) return 1 ;;
  esac
  git cat-file blob "$head:$1" 2>/dev/null | is_workspace_manifest_stream
}

nl='
'
pkg_manifest_dirs=$(awk '/\/package\.blood$/ { sub(/\/package\.blood$/, ""); print }' "$tmp/tree")
ws_manifest_dirs=$(awk '/\/workspace\.blood$/ { sub(/\/workspace\.blood$/, ""); print }' "$tmp/tree")

: > "$tmp/cand_pick"
: > "$tmp/cand_direct"
: > "$tmp/std_pfx"
: > "$tmp/prefixes"

pick() {
  printf '%s\n' "$1" >> "$tmp/cand_pick"
}
pick_direct() {
  printf '%s\n' "$1" >> "$tmp/cand_direct"
}
pick_stem() {
  for _s in _tests _test _spec; do
    if is_test_file "$1$_s.blood"; then pick "$1$_s.blood"; fi
  done
}
pick_dir_stem() {
  pick_stem "$1/$2"
  pick_stem "$1/tests/$2"
}
pick_std_tests_prefix() {
  printf '%s\n' "$1" >> "$tmp/std_pfx"
}

# Match U+1FA78 alias paths (raw and core.quotePath=true octal) so they fall through to the
# unsupported-character refusal below instead of being skipped as non-Blood files.
alias_ext=$(printf '.\360\237\251\270')
while IFS= read -r f; do
  case $f in
    *.blood|*.blood\"|*"$alias_ext"|*"$alias_ext"\"|*'.\360\237\251\270"') ;;
    *) continue ;;
  esac
  case $f in
    *[!A-Za-z0-9._/-]*) die "refusing a path with unsupported characters: $f" ;;
  esac
  expanded=0
  case $f in
    std/crypto/*) printf 'std/crypto/\n' >> "$tmp/prefixes"; expanded=1 ;;
    std/os/ktls*) pick "std/os/ktls_tests.blood" ;;
    std/sync/*)
      if ! is_test_file "$f"; then
        pick "pkg/verify/sync_linear_tests.blood"
      fi
      ;;
    std/tape/shrink.blood)
      pick "pkg/verify/shrink_cursor_tests.blood"
      pick "pkg/verify/verify_tests.blood"
      pick "pkg/verify/internal_tests.blood"
      pick "pkg/verify/walk_tests.blood"
      pick "pkg/verify/pbt_tests.blood"
      ;;
    std/sys/*tls_roots*) pick "std/sys/tls_roots_tests.blood"; pick "std/sys/darwin_tls_roots_tests.blood"; pick "std/sys/pal/win/tls_roots_tests.blood" ;;
    std/sys/pal/win/host.blood) pick "std/sys/pal/win/host/random_tests.blood" ;;
    std/sys/pal/win/fs/*.blood)
      if ! is_test_file "$f"; then
        pick "std/sys/pal/win/io_tests.blood"
      fi
      ;;
    std/sys/win_process.blood|std/sys/win_process/*)
      if ! is_test_file "$f"; then
        printf 'std/sys/win_process/\n' >> "$tmp/prefixes"
      fi
      ;;
    std/sys/process.blood) pick "std/sys_host_tests.blood" ;;
    std/json/schema.blood) pick "std/json/derive_runtime_tests.blood" ;;
    std/meta.blood) pick "compiler/eval/derive_meta_tests.blood"; pick "compiler/eval/reflect_tests.blood" ;;
    std/meta/builder.blood) pick "compiler/eval/interp_host_tests.blood" ;;
    pkg/tls/*) printf 'pkg/tls/\n' >> "$tmp/prefixes"; expanded=1 ;;
    pkg/http/tls/*) printf 'pkg/http/tls/\n' >> "$tmp/prefixes"; expanded=1 ;;
    compiler/own/types/placement.blood)
      printf 'compiler/own/\n' >> "$tmp/prefixes"
      expanded=1
      pick "compiler/cfg/emit_bir_lendable_tests.blood"
      pick "compiler/check/call_tests.blood"
      pick "compiler/check/sig_node_tests.blood"
      ;;
    compiler/own/*) printf 'compiler/own/\n' >> "$tmp/prefixes"; expanded=1 ;;
    compiler/prove/*) printf 'compiler/prove/\n' >> "$tmp/prefixes"; expanded=1 ;;
    compiler/drive/session/resident.blood) pick "compiler/drive/daemon/state_tests.blood"; pick "compiler/drive/daemon/daemon_tests.blood" ;;
    compiler/drive/session/execute.blood) pick "compiler/drive/run_tests.blood"; pick "compiler/drive/qv2/frozen_ordinary_tests.blood"; pick "compiler/drive/qv2/scoped_borrow_tests.blood"; pick "compiler/drive/qv2/staged_tests.blood" ;;
    compiler/query/stage/entry_needs.blood|compiler/drive/profile/query_prove.blood|compiler/drive/lint/config.blood)
      pick "compiler/drive/session/prepare_readonly_tests.blood"
      ;;
    compiler/drive/test_plan_k2.blood) pick "compiler/drive/test_run/plan_tests.blood" ;; # drop once test_plan_k2.blood moves to test_run/plan.blood
    compiler/drive/test_run/exec/entry.blood|compiler/drive/test_run/exec/lock.blood) pick "compiler/drive/test_run/concurrent_tests.blood"; pick "compiler/drive/test_run/plan_tests.blood" ;;
    compiler/drive/test_run/exec/run.blood|compiler/drive/test_run/exec/batch.blood) pick "compiler/drive/test_run/concurrent_tests.blood" ;;
    compiler/drive/test_run/exec/core.blood) pick "compiler/drive/scalpel_tests.blood"; pick "compiler/drive/test_run/concurrent_tests.blood" ;;
    compiler/drive/test_run/replay.blood) pick "compiler/drive/qv2/staged_tests.blood"; pick "compiler/drive/test_run/concurrent_tests.blood"; pick "compiler/drive/test_run/verdicts_tests.blood" ;;
    compiler/drive/cli_guide.blood) pick "compiler/drive/cli/eval_dx_tests.blood"; pick "compiler/drive/cli/new_tests.blood"; pick "compiler/drive/cli_tests.blood"; pick "compiler/drive/read/query_tests.blood"; pick "compiler/drive/scalpel_tests.blood" ;;
    compiler/drive/guide_data.blood) pick "compiler/drive/cli_parse_tests.blood"; pick "compiler/drive/cli_tests.blood" ;;
    compiler/drive/packages/catalog_data.blood) pick "compiler/drive/packages/search_tests.blood" ;;
    compiler/drive/scalpel_cli.blood|compiler/drive/terminal.blood|compiler/drive/cli/views.blood|compiler/drive/test_run/receipt.blood|compiler/drive/packages/cli/authority.blood|compiler/drive/lint/cache.blood|compiler/drive/qv2/evidence.blood) pick "compiler/drive/scalpel_tests.blood" ;;
    compiler/drive/lint/select.blood) pick "compiler/lint/text_push_tests.blood" ;;
    # link_exec_tests.blood exercises link_objects_with end-to-end across direct_ld, musl,
    # link_toolchain, lld, and link_policy (stem matching only picks each file's own *_tests).
    compiler/drive_core/link_policy.blood|compiler/drive_core/toolchain/direct_ld.blood)
      pick "compiler/drive_core/toolchain/link_exec_tests.blood"
      ;;
    compiler/drive_core/toolchain/link_toolchain.blood|compiler/drive_core/toolchain/lld.blood)
      pick "compiler/drive_core/toolchain/link_exec_tests.blood"
      ;;
    compiler/drive_core/toolchain/musl.blood)
      pick "compiler/drive_core/toolchain/direct_ld_tests.blood"
      pick "compiler/drive_core/toolchain/link_exec_tests.blood"
      ;;
    compiler/drive/cli/rewrite.blood|compiler/drive/cli/rewrite/*.blood)
      if ! is_test_file "$f"; then
        pick "compiler/drive/cli/rewrite/hints_tests.blood"
        pick "compiler/drive/cli/rewrite/release_tests.blood"
        pick "compiler/drive/rewrite_tests.blood"
      fi
      ;;
    compiler/drive_core/toolchain/clang_config.blood)
      for _tt in direct_ld link_toolchain lld win_lld link_exec; do
        pick "compiler/drive_core/toolchain/${_tt}_tests.blood"
      done
      pick "compiler/emit/cc/toolcache_tests.blood"
      pick "compiler/emit/link_proof_tests.blood"
      pick "compiler/emit/darwin_shim_tests.blood"
      ;;
    compiler/drive_core/workspace/locked_cache.blood)
      pick "compiler/drive_core/workspace/lock_tests.blood"
      pick "compiler/drive_core/workspace/pkg_manifest_tests.blood"
      pick "compiler/drive_core/workspace/ws_sibling_tests.blood"
      pick "compiler/drive/packages/fetch_tests.blood"
      pick "compiler/drive/packages/cli_tests.blood"
      ;;
    compiler/drive_core/terminal_text.blood)
      pick "compiler/diag/scalpel_tests.blood"
      pick "compiler/diag/span_tests.blood"
      pick "compiler/drive_core/snippet_tests.blood"
      pick "compiler/emit/direct/receipt/verify_tests.blood"
      ;;
    compiler/emit/dev/selection.blood|compiler/emit/dev/projection.blood)
      pick "compiler/emit/dev/index_tests.blood"
      pick "compiler/emit/dev_incremental_tests.blood"
      ;;
    compiler/emit/cc_digest.blood)
      pick "compiler/emit/cc_tests.blood"
      ;;
    compiler/emit/native/probe/paths.blood)
      pick "compiler/emit/darwin_shim_tests.blood"
      ;;
    compiler/codec/expr/read_work.blood) pick "compiler/codec/tests/codec_expr_read_stack_tests.blood" ;;
    compiler/link/nominal_instances.blood|compiler/link/nominal.blood) pick "compiler/link/nominal_tests.blood"; pick "compiler/link/nominal_handoff_tests.blood"; pick "compiler/link/nominal_pipeline_tests.blood"; pick "compiler/drive/generic_recursive_e2e_tests.blood"; pick "compiler/emit/cdylib_header_tests.blood" ;;
    compiler/link/plan_unit/refs_types.blood) pick "compiler/link/plan_unit_tests.blood"; pick "compiler/link/plan_nominal_tests.blood"; pick "compiler/link/nominal_tests.blood"; pick "compiler/drive/generic_recursive_e2e_tests.blood"; pick "compiler/emit/cdylib_header_tests.blood" ;;
    compiler/link/types.blood) pick "compiler/link/types_tests.blood"; pick "compiler/link/nominal_tests.blood"; pick "compiler/link/const_handoff_tests.blood"; pick "compiler/drive/generic_recursive_e2e_tests.blood"; pick "compiler/emit/cdylib_header_tests.blood" ;;
    compiler/eval/plan.blood|compiler/query/stage/sig.blood|compiler/query/stage/expand.blood) pick "compiler/drive/derive_phantom_discard_e2e_tests.blood" ;;
    compiler/eval/plan/types.blood) pick "compiler/drive/derive_phantom_discard_e2e_tests.blood"; pick "compiler/eval/plan_type_tests.blood" ;;
    compiler/eval/plan/effects.blood) pick "compiler/eval/plan_effect_tests.blood" ;;
    compiler/eval/plan/nodes.blood) pick "compiler/eval/plan_nodes_more_tests.blood" ;;
    compiler/eval/consts.blood) pick "compiler/eval/consts_nominal_dag_tests.blood"; pick "compiler/eval/consts_bake_tests.blood" ;;
    compiler/eval/scalar.blood) pick "compiler/eval/interp_scalar_tests.blood"; pick "compiler/check/scalar_tests.blood" ;;
    compiler/check/expr/scalar.blood) pick "compiler/check/untyped_lit_hint_tests.blood"; pick "compiler/check/untyped_lit_use_tests.blood" ;;
    compiler/check/expr/collection.blood) pick "compiler/check/array_tests.blood"; pick "compiler/check/list_tests.blood" ;;
    compiler/check/expr/for.blood) pick "compiler/check/scalar_tests.blood" ;;
    compiler/check/sig/type_wf.blood) pick "compiler/check/default_generic_args_tests.blood" ;;
    compiler/check/check/flow.blood|compiler/check/contracts/requires.blood|compiler/check/pattern/refutable.blood|compiler/check/provide/assert.blood|compiler/check/types/obligations/finish.blood) pick "compiler/check/pattern_guard_tests.blood" ;;
    compiler/check/call/materialize.blood|compiler/check/types/generic.blood|compiler/check/types/infer.blood|compiler/check/types/traits/evidence.blood) pick "compiler/check/aggregate_tests.blood" ;;
    compiler/resolve/pat.blood) pick "compiler/check/pattern_bare_tests.blood"; pick "compiler/resolve/pat_bare_tests.blood" ;;
    compiler/check/pattern.blood) pick "compiler/check/pattern_bare_tests.blood" ;;
    compiler/syntax/parse/control.blood)
      for _pt in parse_pat parse_let_mut parse_if_chain parse_while parse_empty_body parse_words; do
        pick "compiler/syntax/${_pt}_tests.blood"
      done
      pick "compiler/resolve/pat_bare_tests.blood"
      ;;
    compiler/find/replace/*)
      if ! is_test_file "$f"; then
        pick "compiler/find/find_tests.blood"
        pick "compiler/find/gt_index_tests.blood"
      fi
      ;;
    compiler/bir/symbol_id.blood) pick "compiler/llvm/llvm_preamble_tests.blood" ;;
    compiler/cfg/emit_bir.blood) pick "compiler/check/scalar_tests.blood" ;;
    compiler/cfg/emit_bir/blocks.blood|compiler/cfg/layer_call.blood|compiler/cfg/expand_cfg/splice.blood|compiler/cfg/lower_bir.blood|compiler/cfg/lower_bir/*)
      if ! is_test_file "$f"; then
        pick "compiler/cfg/lower_bir_bounds_tests.blood"
      fi
      ;;
    compiler/cfg/place_overlap.blood)
      pick "compiler/lint/perf_rules_tests.blood"
      pick "compiler/own/place_overlap_tests.blood"
      pick "compiler/own/plan_hole_tests.blood"
      pick "compiler/own/plan_tests.blood"
      ;;
    compiler/dev/worker.blood) pick "compiler/dev/channel_tests.blood"; pick "compiler/dev/cases_tests.blood" ;;
    compiler/dev/cases.blood) pick "compiler/dev/channel_tests.blood" ;;
    compiler/diag/render/highlight.blood|compiler/diag/render/human.blood|compiler/diag/render/human_views.blood) pick "compiler/diag/scalpel_tests.blood" ;;
    compiler/ir/codes.blood|compiler/ir/diag.blood) pick "compiler/derive/ir_tests.blood" ;;
    compiler/ir/intrinsics.blood) pick "compiler/cfg/cfg_tests.blood" ;;
    compiler/derive/walk.blood)
      pick "compiler/check/cfg_passes_tests.blood"
      pick "compiler/drive/cli/eval_dx_tests.blood"
      pick "compiler/lint/landmines_tests.blood"
      pick "compiler/lint/lint_tests.blood"
      pick "compiler/lint/test_quality_tests.blood"
      ;;
    compiler/eval/schema/attrs.blood) pick "compiler/eval/schema_attr_key_tests.blood" ;;
    # compiler/eval/ has no eval_tests.blood or value_tests.blood, so value.blood and
    # value/*.blood edits otherwise select zero eval suites and miss regressions such as
    # interp_seq_tests.blood; nested test edits skip this extra eval mapping.
    compiler/eval/value.blood|compiler/eval/value/*.blood)
      if ! is_test_file "$f"; then
        for _et in audit_soundness_vm budget buf_write derive_meta interp interp_edges interp_host interp_place interp_rt_cells interp_seq interp_seq_bytes interp_seq_place value_gc value_str value_view vm_fibers; do
          pick "compiler/eval/${_et}_tests.blood"
        done
        pick "compiler/eval/value/clone_tests.blood"
        pick "compiler/drive/vm_chars_const_e2e_tests.blood"
      fi
      ;;
    compiler/eval/interp_seq.blood)
      for _et in budget consts interp interp_rt_cells interp_scalar interp_seq_bytes interp_seq_place value_gc value_str vm_exec; do
        pick "compiler/eval/${_et}_tests.blood"
      done
      pick "compiler/eval/value/clone_tests.blood"
      pick "compiler/drive/vm_chars_const_e2e_tests.blood"
      ;;
    compiler/eval/interp.blood) pick "compiler/eval/budget_tests.blood"; pick "compiler/eval/interp_edges_tests.blood"; pick "compiler/eval/interp_rt_cells_tests.blood"; pick "compiler/eval/value_gc_tests.blood" ;;
    compiler/eval/vm_exec.blood) pick "compiler/eval/audit_soundness_vm_tests.blood"; pick "compiler/eval/value_gc_tests.blood" ;;
    compiler/eval/vm_fibers.blood|compiler/eval/vm_fibers/tape.blood) pick "compiler/eval/value_gc_tests.blood" ;;
    # Keep meta_adapt_tests.blood and meta_adapt_guard_tests.blood selected for
    # meta_adapt.blood and meta_adapt/*.blood (stem matching omits
    # meta_adapt_guard_tests.blood); nested test edits skip this mapping.
    compiler/eval/meta_adapt.blood|compiler/eval/meta_adapt/*.blood)
      if ! is_test_file "$f"; then
        pick "compiler/eval/meta_adapt_tests.blood"
        pick "compiler/eval/meta_adapt_guard_tests.blood"
      fi
      ;;
    # compiler/llvm/ keeps its *_tests.blood at the package root after subfolder moves;
    # map non-identical stems back to those root suites (specific paths before folder globs,
    # test-file arms excluded above so nested test edits stay direct-only).
    compiler/llvm/*_tests.blood|compiler/llvm/*_test.blood|compiler/llvm/*_spec.blood|compiler/llvm/*/tests.blood|compiler/llvm/tests.blood) ;;
    compiler/llvm/crypto/sha256.blood) pick "compiler/llvm/llvm_simd_tests.blood"; pick "compiler/llvm/sha256_avx2_tests.blood" ;;
    compiler/llvm/crypto/probes.blood)
      for _ct in aes_gcm cpu_features crc32 sha1 sha256_avx2 sha512; do
        pick "compiler/llvm/${_ct}_tests.blood"
      done
      pick "compiler/llvm/llvm_simd_tests.blood"
      ;;
    compiler/llvm/loop_idioms.blood|compiler/llvm/loop_idioms/*) pick "compiler/llvm/llvm_loop_idiom_tests.blood" ;;
    compiler/llvm/buf.blood|compiler/llvm/buf/*)
      pick "compiler/llvm/llvm_buf_check_tests.blood"
      pick "compiler/llvm/llvm_buf_emplace_tests.blood"
      pick "compiler/llvm/llvm_buf_fill_tests.blood"
      pick "compiler/llvm/buf_separate_storage_tests.blood"
      ;;
    compiler/llvm/objc/block.blood) pick "compiler/llvm/objc_ir_tests.blood"; pick "compiler/llvm/ffi_callback_tests.blood" ;;
    compiler/llvm/objc/*) pick "compiler/llvm/objc_ir_tests.blood" ;;
    compiler/llvm/glue/ownership.blood) pick "compiler/llvm/llvm_rc_tests.blood"; pick "compiler/llvm/llvm_enum_drop_tests.blood"; pick "compiler/llvm/llvm_type_glue_tests.blood"; pick "compiler/llvm/llvm_glue_index_tests.blood" ;;
    compiler/llvm/glue/tags.blood) pick "compiler/llvm/llvm_type_glue_tests.blood"; pick "compiler/llvm/llvm_unit_rt_tests.blood"; pick "compiler/llvm/llvm_unit_keys_tests.blood" ;;
    compiler/llvm/llvm_type_glue/enums_closures_runtime.blood) pick "compiler/llvm/llvm_type_glue_tests.blood"; pick "compiler/llvm/llvm_drop_drain_tests.blood"; pick "compiler/llvm/llvm_frame_bounds_tests.blood"; pick "compiler/llvm/llvm_sanitizer_tests.blood" ;;
    compiler/llvm/glue/*) pick "compiler/llvm/llvm_type_glue_tests.blood" ;;
    compiler/llvm/ffi/cresults.blood) pick "compiler/llvm/llvm_cargs_tests.blood" ;;
    compiler/llvm/ffi/trampoline_emit.blood|compiler/codegen/c_ffi.blood) pick "compiler/llvm/llvm_trampoline_tests.blood"; pick "compiler/llvm/ffi_callback_tests.blood" ;;
    compiler/llvm/ffi/trampoline.blood|compiler/llvm/unit/export.blood) pick "compiler/llvm/ffi_callback_tests.blood" ;;
    compiler/llvm/ffi/cdylib_embed.blood) pick "compiler/llvm/cdylib_trap_abi_tests.blood"; pick "compiler/llvm/library_trap_firewall_tests.blood" ;;
    compiler/llvm/body/ops.blood) pick "compiler/llvm/llvm_fn_emit_tests.blood" ;;
    compiler/llvm/body/place_ops.blood) pick "compiler/llvm/cp2_backend_tests.blood" ;;
    compiler/llvm/body/wide_mul.blood) pick "compiler/llvm/mul_wide_tests.blood" ;;
    # Cross-package paths verified by compiler/llvm/llvm_frame_bounds_tests.blood (expanded stays 0;
    # enums_closures_runtime.blood also picks it above).
    compiler/codegen/layout.blood|compiler/check/sig/type.blood|compiler/asm/native/abi.blood|compiler/asm/native/frame.blood|compiler/asm/native/ffi.blood|compiler/llvm/body/fn_emit.blood|compiler/llvm/body/values.blood) pick "compiler/llvm/llvm_frame_bounds_tests.blood" ;;
    compiler/llvm/ir/unit_consts.blood) pick "compiler/llvm/llvm_consts_tests.blood"; pick "compiler/llvm/llvm_unit_rt_tests.blood" ;;
    compiler/llvm/llvm_rt_prelude.blood|compiler/llvm/runtime/trap_sites.blood) pick "compiler/llvm/llvm_traps_tests.blood"; pick "compiler/llvm/llvm_fn_emit_tests.blood"; pick "compiler/llvm/llvm_unit_rt_tests.blood"; pick "compiler/llvm/llvm_rt_region_tests.blood"; pick "compiler/llvm/llvm_sanitizer_tests.blood" ;;
    compiler/llvm/runtime/sigs.blood|compiler/llvm/runtime/needs.blood) pick "compiler/llvm/llvm_rt_sigs_tests.blood"; pick "compiler/llvm/llvm_r2_ssot_tests.blood"; pick "compiler/llvm/llvm_sanitizer_tests.blood" ;;
    compiler/codegen/runtime_sigs.blood)
      pick "compiler/check/sig_node_tests.blood"
      pick "compiler/llvm/ffi_callback_tests.blood"
      pick "compiler/llvm/llvm_r2_ssot_tests.blood"
      pick "compiler/llvm/llvm_rt_sigs_tests.blood"
      pick "compiler/llvm/llvm_sanitizer_tests.blood"
      pick "compiler/llvm/llvm_unit_tests.blood"
      pick "compiler/resolve/items_more_tests.blood"
      ;;
    compiler/bir/layout_hash.blood|compiler/bir/layout_hash/*)
      if ! is_test_file "$f"; then
        pick "compiler/bir/symbol_id_tests.blood"
        pick "compiler/emit/cache_key_prop_tests.blood"
        pick "compiler/link/repr_layout_tests.blood"
        pick "compiler/llvm/repr_layout_tests.blood"
      fi
      ;;
    compiler/llvm/llvm_rt_glue.blood) pick "compiler/llvm/llvm_type_glue_tests.blood"; pick "compiler/llvm/llvm_rt_views_tests.blood"; pick "compiler/llvm/llvm_str_byte_tests.blood"; pick "compiler/llvm/llvm_str_push_tests.blood" ;;
    compiler/llvm/llvm_rt_views.blood) pick "compiler/llvm/llvm_rt_views_tests.blood"; pick "compiler/llvm/llvm_str_byte_tests.blood"; pick "compiler/llvm/llvm_str_push_tests.blood"; pick "compiler/llvm/llvm_rt_region_tests.blood" ;;
    compiler/llvm/llvm_crash_unwind.blood|compiler/llvm/runtime/symbolize.blood|compiler/llvm/runtime/export_frame.blood) pick "compiler/llvm/llvm_unit_unwind_tests.blood"; pick "compiler/llvm/llvm_unit_rt_tests.blood"; pick "compiler/llvm/crash_trace_tests.blood"; pick "compiler/llvm/stack_cap_unwind_tests.blood"; pick "compiler/llvm/llvm_hot_unwind_tests.blood"; pick "compiler/llvm/llvm_mutex_unwind_tests.blood"; pick "compiler/llvm/llvm_sanitizer_tests.blood" ;;
    compiler/llvm/llvm_unit_rt.blood|compiler/llvm/llvm_unit.blood|compiler/llvm/llvm_body.blood|compiler/llvm/llvm_unit/decls.blood|compiler/llvm/llvm_unit_input.blood|compiler/codegen/sanitizer.blood) pick "compiler/llvm/llvm_sanitizer_tests.blood" ;;
    compiler/codegen/unit_input.blood) pick "compiler/llvm/llvm_sanitizer_tests.blood"; pick "compiler/llvm/llvm_unit_input_tests.blood"; pick "compiler/llvm/llvm_unit_keys_tests.blood"; pick "compiler/llvm/llvm_consts_tests.blood"; pick "compiler/llvm/llvm_unit_rt_tests.blood"; pick "compiler/llvm/llvm_rt_sigs_tests.blood"; pick "compiler/llvm/llvm_r2_ssot_tests.blood"; pick "compiler/llvm/llvm_unit_tests.blood"; pick "compiler/llvm/clmul_x86_tests.blood"; pick "compiler/prove/verify_bir_unit_leaves_tests.blood" ;;
    compiler/drive/qv2/import.blood) pick "compiler/drive/qv2/import_source_tests.blood" ;;
    compiler/llvm/body/wasm.blood|compiler/llvm/runtime/freestanding.blood|compiler/llvm/runtime/wasm.blood|compiler/llvm/runtime/wasm_math.blood) pick "compiler/llvm/llvm_wasm_rt_tests.blood"; pick "compiler/llvm/llvm_wasm32_tests.blood"; pick "compiler/llvm/llvm_wasm32_gep_tests.blood" ;;
    compiler/llvm/runtime/libc.blood) pick "compiler/llvm/llvm_runtime_c_tests.blood" ;;
    compiler/llvm/llvm_unit_input/verify.blood) pick "compiler/llvm/llvm_unit_keys_tests.blood" ;;
    compiler/llvm/variables.blood) pick "compiler/llvm/llvm_metadata_tests.blood" ;;
    compiler/lint/*_tests.blood|compiler/lint/*_test.blood|compiler/lint/*_spec.blood|compiler/lint/*/tests.blood|compiler/lint/tests.blood) ;;
    compiler/lint/rules/*) pick "compiler/lint/lint_tests.blood"; pick "compiler/drive/cli/eval_dx_tests.blood" ;;
    compiler/lint/*) pick "compiler/drive/cli/eval_dx_tests.blood" ;;
    # pkg/verify/ suites do not all match module stems (e.g. shrink_cursor_tests,
    # sweep_tests, walk_tests, conc_models_tests); expand any
    # non-test .blood edit (including package.blood) or shared 0-test helper
    # walk_models_tests.blood to the whole package, while keeping test-only edits direct.
    pkg/verify/*)
      if ! is_test_file "$f" || [ "$f" = "pkg/verify/walk_models_tests.blood" ]; then
        printf 'pkg/verify/\n' >> "$tmp/prefixes"
        expanded=1
      fi
      ;;
  esac
  if is_test_file "$f"; then
    pick_direct "$f"
  else
      stem=${f%.blood}
      pick_stem "$stem"
      dir=${f%/*}
      if [ "$expanded" -eq 0 ] && [ "$dir" != "$f" ]; then
        base=${dir##*/}
        leaf=${stem##*/}
        pick_stem "$dir/tests/$leaf"
        if [ "$dir/$base" != "$stem" ]; then
          pick_dir_stem "$dir" "$base"
        fi
        pick "$dir/tests.blood"
        pick_dir_stem "$dir" "${base}_${leaf}"
        # Walk up through plain subfolders (stopping before a nested package/workspace
        # manifest or non-package root `pkg`/`apps`) so prefix-family folds and pure
        # subfolder moves whose `*_tests.blood` stay beside the parent facade or in
        # `tests/` remain selected when a moved file is edited later.
        cur=$dir
        folded=$leaf
        dir_folded=""
        while :; do
          case $cur in
            */*) ;;
            *) break ;;
          esac
          parent=${cur%/*}
          case $parent in
            pkg|apps|.|"") break ;;
          esac
          case "$nl$pkg_manifest_dirs$nl" in
            *"$nl$cur$nl"*) break ;;
          esac
          case "$nl$ws_manifest_dirs$nl" in
            *"$nl$cur$nl"*)
              if is_git_workspace_manifest "$cur/workspace.blood"; then break; fi
              ;;
          esac
          cur_base=${cur##*/}
          parent_base=${parent##*/}
          folded="${cur_base}_${folded}"
          if [ -n "$dir_folded" ]; then
            dir_folded="${cur_base}_${dir_folded}"
          else
            dir_folded="$cur_base"
          fi
          pick_dir_stem "$parent" "$folded"
          if [ "$dir_folded" != "$cur_base" ]; then
            pick_dir_stem "$parent" "$dir_folded"
          fi
          pick_dir_stem "$parent" "$cur_base"
          pick_dir_stem "$parent" "$leaf"
          pick_dir_stem "$parent" "${base}_${leaf}"
          pick_dir_stem "$parent" "${parent_base}_${folded}"
          if [ "$dir_folded" != "$cur_base" ]; then
            pick_dir_stem "$parent" "${parent_base}_${dir_folded}"
          fi
          pick_dir_stem "$parent" "${parent_base}_${cur_base}"
          case $parent in
            compiler/llvm) pick_dir_stem "$parent" "${parent_base}_${leaf}" ;;
            compiler/check) if [ "$base" != "$cur_base" ]; then pick_dir_stem "$parent" "$base"; fi ;;
          esac
          cur=$parent
        done
      fi
      # Map non-test std/**/*.blood edits across every path segment to matching compiler/std_tests/* suites.
      case $f in
        std/*)
          _sd_rem=${stem#std/}
          while [ -n "$_sd_rem" ]; do
            case $_sd_rem in
              */*) _sd_seg=${_sd_rem%%/*}; _sd_rem=${_sd_rem#*/} ;;
              *) _sd_seg=$_sd_rem; _sd_rem="" ;;
            esac
            pick_std_tests_prefix "$_sd_seg"
            pick_std_tests_prefix "cov_$_sd_seg"
          done
          ;;
      esac
  fi
done < "$tmp/changed"

# compiler/codegen/hot_sizes_tests.blood pins 64-bit byte-size ceilings across compiler/,
# std/meta/, and pkg/core/ (plus their transitive field types and layout rules). Scan
# all_changed separately so pkg/core/ triggers it without joining the `set --` test roots,
# existing per-file `case $f in` arms are never shadowed, and transitive edits cannot drift
# past a hand-maintained subdirectory list.
while IFS= read -r hf; do
  case $hf in
    *.blood|*.blood\") ;;
    *) continue ;;
  esac
  if is_test_file "$hf"; then continue; fi
  case $hf in
    compiler/*|std/*|pkg/core/*|\"pkg/core/*)
      pick "compiler/codegen/hot_sizes_tests.blood"
      break
      ;;
  esac
done < "$tmp/all_changed"

# Non-shadowing second pass over non-test `changed` files: adds cross-cutting and multi-suite
# triggers (cache-key/differential, toolchain, lint, and std/rt mappings) without shadowing or
# duplicating existing per-file `case $f in` arms (such as `replay.blood` or `cli/views.blood`).
while IFS= read -r cf; do
  case $cf in
    *.blood|*.blood\") ;;
    *) continue ;;
  esac
  if is_test_file "$cf"; then continue; fi
  case $cf in
    # Shared triggers: keep std_archive/filter.blood before std_archive/* below.
    compiler/emit/shard/*|compiler/emit/object_receipt.blood|compiler/emit/cc_digest.blood|\
    compiler/emit/cc/objcache.blood|compiler/emit/frozen_ctx.blood|\
    compiler/emit/unit_ir_cache.blood|compiler/emit/unit_ir_cache/*|\
    compiler/emit/direct/bucket/cache.blood|compiler/emit/direct/bucket/buf_facts.blood|\
    compiler/emit/direct/leaves.blood|compiler/emit/direct/leaves/*|compiler/emit/std_archive.blood|compiler/emit/std_archive/filter.blood|\
    compiler/query/closed_bundle.blood)
      pick "compiler/emit/cache_key_prop_tests.blood"
      pick "compiler/drive/build/ref_swap_tests.blood"
      pick "compiler/drive/build/incremental_diff_tests.blood"
      ;;
    # Property-only triggers: key helpers, size-recipe tag, worker threshold, and shared types.
    compiler/emit/cc/ir.blood|compiler/emit/direct/bucket/global_buf.blood|\
    compiler/emit/dev/projection.blood|compiler/emit/types.blood|compiler/emit/glue.blood|\
    compiler/bir/symbol_id.blood)
      pick "compiler/emit/cache_key_prop_tests.blood"
      ;;
    # Driver differential triggers: object publish/receipts, build products, checkout, close, verdicts.
    compiler/emit/direct/receipt.blood|compiler/emit/direct/receipt/*|compiler/emit/direct/publish.blood|compiler/emit/build.blood|\
    compiler/emit/std_archive/*|compiler/drive/build/product/*|\
    compiler/drive/test_run/verdicts.blood|compiler/drive/test_run/replay.blood|\
    compiler/drive/test_run/graph.blood|compiler/drive/session/checkout/*|\
    compiler/query/close.blood|compiler/query/close/*)
      pick "compiler/drive/build/ref_swap_tests.blood"
      pick "compiler/drive/build/incremental_diff_tests.blood"
      ;;
    compiler/drive/env_knobs.blood)
      pick "compiler/drive/daemon/daemon_tests.blood"
      pick "compiler/drive/test_run/verdicts_tests.blood"
      pick "compiler/drive/build/ref_swap_tests.blood"
      pick "compiler/drive/build/incremental_diff_tests.blood"
      ;;
    compiler/emit/cc.blood)
      pick "compiler/emit/thinlto_partition_tests.blood"
      ;;
    compiler/emit/link_proof/prove.blood)
      pick "compiler/emit/thinlto_partition_tests.blood"
      pick "compiler/emit/link_proof_compiler_path_tests.blood"
      ;;
    compiler/emit/link_proof.blood|compiler/drive_core/toolchain/lld.blood)
      pick "compiler/emit/link_proof_compiler_path_tests.blood"
      ;;
    compiler/emit/native/probe/*)
      pick "compiler/drive/build/product_tests.blood"
      ;;
    std/meta/derive.blood|std/meta/derive/*|std/meta/json.blood|std/meta/json/*)
      pick "compiler/std_tests/derived_refined_tests.blood"
      pick "compiler/std_tests/f32_derive_tests.blood"
      ;;
    std/bind/pack_derive.blood)
      pick "compiler/std_tests/derived_refined_tests.blood"
      ;;
    std/rand.blood)
      pick "compiler/std_tests/random_tests.blood"
      pick "compiler/std_tests/random_sys_tests.blood"
      ;;
    std/hash.blood)
      pick "compiler/std_tests/blake3_speed_tests.blood"
      ;;
    pkg/ui/terminal/workspaces.blood)
      pick "pkg/ui/terminal/workspace_tests.blood"
      ;;
    std/rt/buf.blood|compiler/codegen/sites.blood|compiler/llvm/runtime/trap_sites.blood)
      pick "std/rt/io_tests.blood"
      ;;
    std/rt/sync.blood)
      pick "std/rt/inj_grow_tests.blood"
      ;;
    compiler/llvm/llvm_unit_rt.blood)
      pick "compiler/llvm/llvm_preamble_tests.blood"
      ;;
    compiler/llvm/runtime/sigs.blood|compiler/codegen/unit_input.blood)
      pick "compiler/llvm/ffi_callback_tests.blood"
      ;;
    compiler/lint/types.blood|compiler/drive/lint/fix_plan.blood|compiler/drive/lint/run.blood)
      pick "compiler/lint/fixable_tests.blood"
      ;;
    compiler/drive/lint/graph.blood|compiler/drive/cli/views.blood|compiler/drive/cli.blood)
      pick "compiler/drive/lint/dead_tests.blood"
      ;;
    compiler/drive_core/toolchain/direct_ld.blood)
      pick "compiler/drive_core/toolchain/clang_config_tests.blood"
      pick "compiler/drive_core/toolchain/lld_tests.blood"
      ;;
    compiler/drive_core/toolchain/link_toolchain.blood)
      pick "compiler/drive_core/toolchain/clang_config_tests.blood"
      pick "compiler/drive_core/toolchain/win_lld_tests.blood"
      ;;
  esac
done < "$tmp/changed"

if [ -s "$tmp/prefixes" ]; then
  sort -u "$tmp/prefixes" > "$tmp/prefixes.u"
  while IFS= read -r pfx; do
    while IFS= read -r t; do
      case $t in
        "$pfx"*|"\"$pfx"*)
          if is_test_file "$t"; then
            case $t in
              *[!A-Za-z0-9._/-]*) die "refusing a path with unsupported characters: $t" ;;
            esac
            if ! covered "$t"; then printf '%s\n' "$t" >> "$tmp/picked"; fi
          fi
          ;;
      esac
    done < "$tmp/tree"
  done < "$tmp/prefixes.u"
fi

if [ -s "$tmp/manifest" ]; then
  manifest_changed=0
  if grep -qxF -e "$manifest_path" "$tmp/all_changed"; then
    manifest_changed=1
  fi
  if [ "$manifest_changed" -eq 1 ]; then
    awk -v target_os="$target_os" '
      BEGIN { FS = "\t" }
      {
        if (target_os == "any" || $2 == "any" || $2 == target_os) print $1
      }
    ' "$tmp/manifest" > "$tmp/host_picked"
  elif [ -s "$tmp/all_changed" ]; then
    host_manifest_awk match "$tmp/manifest" "$target_os" "$tmp/all_changed" > "$tmp/host_picked"
  else
    : > "$tmp/host_picked"
  fi
  while IFS= read -r ht; do
    pick "$ht"
  done < "$tmp/host_picked"
fi

if [ -s "$tmp/std_pfx" ]; then
  awk -v pfx_file="$tmp/std_pfx" '
    FILENAME == pfx_file {
      if ($0 != "") pfx[$0] = 1
      next
    }
    {
      u = $0
      if (substr(u, 1, 1) == "\"" && substr(u, length(u), 1) == "\"") {
        u = substr(u, 2, length(u) - 2)
      }
      if (u ~ /^compiler\/std_tests\/.*(_tests|_test|_spec)\.blood$/ || u ~ /^compiler\/std_tests\/.*\/tests\.blood$/) {
        base = substr(u, 20)
        for (k in pfx) {
          kl = length(k)
          if (substr(base, 1, kl) == k) {
            sep = substr(base, kl + 1, 1)
            if (sep == "_" || sep == "-" || sep == "/") {
              print $0
              next
            }
          }
        }
      }
    }
  ' "$tmp/std_pfx" "$tmp/tree" >> "$tmp/cand_pick"
fi
if [ -s "$tmp/cand_pick" ]; then
  awk -v tree_file="$tmp/tree" 'FILENAME == tree_file { tree[$0] = 1; next } tree[$0] && !seen[$0]++ { print }' "$tmp/tree" "$tmp/cand_pick" > "$tmp/cand_pick.hit"
  while IFS= read -r _cp; do
    case $_cp in
      *[!A-Za-z0-9._/-]*) die "refusing a path with unsupported characters: $_cp" ;;
    esac
    if ! covered "$_cp"; then printf '%s\n' "$_cp" >> "$tmp/picked"; fi
  done < "$tmp/cand_pick.hit"
fi
if [ -s "$tmp/cand_direct" ]; then
  awk -v tree_file="$tmp/tree" 'FILENAME == tree_file { tree[$0] = 1; next } tree[$0] && !seen[$0]++ { print }' "$tmp/tree" "$tmp/cand_direct" >> "$tmp/picked"
fi

sort -u "$tmp/picked"
