#!/bin/sh
# tools/ci-select-compiler-tests-test.sh - deterministic unit tests for tools/ci-select-compiler-tests.sh.
#
#   sh tools/ci-select-compiler-tests-test.sh
#
# Uses temporary local git repositories to verify exact sibling selection, package-root
# `<dir>/<basename>_{tests,test,spec}.blood` and `<dir>/tests.blood` selection, direct test
# edits, `covered()` exclusions, deleted sources, deduplication/sorting, full-package prefix
# expansion, nested directories (without picking the parent's own package-root suite),
# invalid-path rejection, the
# `tools/ci-host-test-inputs.tsv` host-input manifest (globs, `--os`, manifest edits,
# deletions/renames, validation), undeclared `drive_copy_std`/`copy_std_sources` caller detection,
# and live validation that every selector source pattern and `pick` target is tracked.
set -eu
LC_ALL=C
export LC_ALL
# Isolate fixture git repos from caller config, hooks, and repo-location overrides.
GIT_CONFIG_NOSYSTEM=1; export GIT_CONFIG_NOSYSTEM
GIT_CONFIG_GLOBAL=/dev/null; export GIT_CONFIG_GLOBAL
unset CDPATH GIT_CONFIG GIT_CONFIG_SYSTEM GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT \
  GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_SHALLOW_FILE \
  GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_TEMPLATE_DIR

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
script=$repo/tools/ci-select-compiler-tests.sh
test_sh=${CI_SELECT_SH:-sh}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ci-select-compiler-tests-test.XXXXXX")
cleanup() {
  rm -rf "$tmp" || :
}
trap cleanup EXIT
trap 'cleanup; trap - HUP EXIT; kill -HUP $$' HUP
trap 'cleanup; trap - INT EXIT; kill -INT $$' INT
trap 'cleanup; trap - TERM EXIT; kill -TERM $$' TERM

pass=0
fail=0
out=$tmp/out
err=$tmp/err
want=$tmp/want

init_repo() {
  d=$tmp/$1
  rm -rf "$d"
  mkdir -p "$d"
  git -C "$d" init --quiet --template= -b main
  git -C "$d" config user.name "Test User"
  git -C "$d" config user.email "test@example.com"
  git -C "$d" config commit.gpgsign false
  git -C "$d" config core.autocrlf false
}

put_file() {
  d=$tmp/$1
  p=$2
  body=$3
  mkdir -p "$d/$(dirname -- "$p")"
  printf '%s\n' "$body" > "$d/$p"
}

commit_all() {
  d=$tmp/$1
  msg=$2
  git -C "$d" add -A
  git -C "$d" commit --quiet --no-gpg-sign -m "$msg"
}

check_select() {
  d=$tmp/$1
  label=$2
  base=$3
  head=$4
  want_rc=$5
  cat > "$want"
  rc=0
  (CDPATH='' cd -- "$d" && "$test_sh" "$script" "$base" "$head") > "$out" 2> "$err" || rc=$?
  if [ "$rc" -ne "$want_rc" ]; then
    fail=$((fail + 1))
    printf 'FAIL %s: exit %s, want %s\n' "$label" "$rc" "$want_rc" >&2
    printf '  stdout:\n' >&2
    sed 's/^/    /' "$out" >&2
    printf '  stderr:\n' >&2
    sed 's/^/    /' "$err" >&2
    return 0
  fi
  if ! diff -u "$want" "$out" > "$tmp/diff"; then
    fail=$((fail + 1))
    printf 'FAIL %s: stdout mismatch\n' "$label" >&2
    sed 's/^/    /' "$tmp/diff" >&2
    return 0
  fi
  pass=$((pass + 1))
  printf 'ok   %s\n' "$label"
}

# 1. Exact sibling only (no package-root test present).
init_repo r1
put_file r1 compiler/forge/trust.blood "fn a() -> u32 { 1 }"
put_file r1 compiler/forge/trust_tests.blood 'test "t" {}'
commit_all r1 base
put_file r1 compiler/forge/trust.blood "fn a() -> u32 { 2 }"
commit_all r1 edit
check_select r1 "exact sibling when package-root absent" HEAD~1 HEAD 0 <<'EOF'
compiler/forge/trust_tests.blood
EOF

# 2. Package-root fallback when exact sibling is absent.
init_repo r2
put_file r2 compiler/forge/trust.blood "fn a() -> u32 { 1 }"
put_file r2 compiler/forge/forge_tests.blood 'test "t" {}'
commit_all r2 base
put_file r2 compiler/forge/trust.blood "fn a() -> u32 { 2 }"
commit_all r2 edit
check_select r2 "package-root fallback when sibling absent" HEAD~1 HEAD 0 <<'EOF'
compiler/forge/forge_tests.blood
EOF

# 3. Both exact sibling and package-root present: both picked, deduplicated, sorted.
init_repo r3
put_file r3 compiler/forge/trust.blood "fn a() -> u32 { 1 }"
put_file r3 compiler/forge/forge.blood "fn b() -> u32 { 1 }"
put_file r3 compiler/forge/trust_tests.blood 'test "t" {}'
put_file r3 compiler/forge/forge_tests.blood 'test "f" {}'
commit_all r3 base
put_file r3 compiler/forge/trust.blood "fn a() -> u32 { 2 }"
put_file r3 compiler/forge/forge.blood "fn b() -> u32 { 2 }"
commit_all r3 edit
check_select r3 "sibling and package-root both picked, deduplicated, sorted" HEAD~1 HEAD 0 <<'EOF'
compiler/forge/forge_tests.blood
compiler/forge/trust_tests.blood
EOF

# 4. Package-root _test, _spec, and dir/tests.blood; library test.blood/spec.blood ignored.
init_repo r4
put_file r4 compiler/resolve/call.blood "fn c() -> u32 { 1 }"
put_file r4 compiler/resolve/resolve_test.blood 'test "rt" {}'
put_file r4 compiler/resolve/resolve_spec.blood 'test "rs" {}'
put_file r4 compiler/syntax/ast.blood "fn s() -> u32 { 1 }"
put_file r4 compiler/syntax/tests.blood 'test "st" {}'
put_file r4 compiler/syntax/test.blood "fn helper() {}"
put_file r4 std/cli/plan.blood "fn p() -> u32 { 1 }"
put_file r4 std/cli/spec.blood "fn spec_lib() {}"
put_file r4 pkg/ui/view.blood "fn v() -> u32 { 1 }"
put_file r4 pkg/ui/test.blood "fn tape_lib() {}"
commit_all r4 base
put_file r4 compiler/resolve/call.blood "fn c() -> u32 { 2 }"
put_file r4 compiler/syntax/ast.blood "fn s() -> u32 { 2 }"
put_file r4 std/cli/plan.blood "fn p() -> u32 { 2 }"
put_file r4 pkg/ui/view.blood "fn v() -> u32 { 2 }"
commit_all r4 edit
check_select r4 "package-root _test, _spec, and tests.blood; non-test test.blood/spec.blood excluded" HEAD~1 HEAD 0 <<'EOF'
compiler/resolve/resolve_spec.blood
compiler/resolve/resolve_test.blood
compiler/syntax/tests.blood
EOF

# 5. Direct test edit (including covered() test) is picked once via pick_direct.
init_repo r5
put_file r5 compiler/forge/forge_tests.blood 'test "f" { assert true }'
put_file r5 compiler/asm/asm_tests.blood 'test "a" { assert true }'
commit_all r5 base
put_file r5 compiler/forge/forge_tests.blood 'test "f" { assert 1 == 1 }'
put_file r5 compiler/asm/asm_tests.blood 'test "a" { assert 1 == 1 }'
commit_all r5 edit
check_select r5 "direct test edit emitted once even when covered" HEAD~1 HEAD 0 <<'EOF'
compiler/asm/asm_tests.blood
compiler/forge/forge_tests.blood
EOF

# 6. covered() exclusion respected for inferred package-root test and dir/tests.blood.
init_repo r6
put_file r6 compiler/asm/x64.blood "fn x() -> u32 { 1 }"
put_file r6 compiler/asm/asm_tests.blood 'test "a" {}'
put_file r6 compiler/query/plan.blood "fn q() -> u32 { 1 }"
put_file r6 compiler/query/tests.blood 'test "q" {}'
commit_all r6 base
put_file r6 compiler/asm/x64.blood "fn x() -> u32 { 2 }"
put_file r6 compiler/query/plan.blood "fn q() -> u32 { 2 }"
commit_all r6 edit
check_select r6 "covered() excludes inferred package-root tests" HEAD~1 HEAD 0 <<'EOF'
EOF

# 7. Deleted source file still picks surviving sibling and package-root test; deleted test omitted.
init_repo r7
put_file r7 compiler/forge/trust.blood "fn a() -> u32 { 1 }"
put_file r7 compiler/forge/trust_tests.blood 'test "t" {}'
put_file r7 compiler/forge/forge_tests.blood 'test "f" {}'
put_file r7 compiler/forge/gone_tests.blood 'test "g" {}'
commit_all r7 base
rm "$tmp/r7/compiler/forge/trust.blood" "$tmp/r7/compiler/forge/gone_tests.blood"
commit_all r7 delete
check_select r7 "deleted source picks surviving sibling and package-root; deleted test omitted" HEAD~1 HEAD 0 <<'EOF'
compiler/forge/forge_tests.blood
compiler/forge/trust_tests.blood
EOF

# 8. Full-package expansion prefix still expands all package tests cleanly.
init_repo r8
put_file r8 std/crypto/sha256.blood "fn h() -> u32 { 1 }"
put_file r8 std/crypto/crypto_tests.blood 'test "c" {}'
put_file r8 std/crypto/sha256_tests.blood 'test "s" {}'
put_file r8 std/crypto/tests.blood 'test "t" {}'
commit_all r8 base
put_file r8 std/crypto/sha256.blood "fn h() -> u32 { 2 }"
commit_all r8 edit
check_select r8 "full-package expansion prefix emits all tests deduplicated" HEAD~1 HEAD 0 <<'EOF'
std/crypto/crypto_tests.blood
std/crypto/sha256_tests.blood
std/crypto/tests.blood
EOF

# 9. Nested directory picks its own package-root suite, not its parent's package-root suite.
init_repo r9
put_file r9 compiler/drive/drive_tests.blood 'test "d" {}'
put_file r9 compiler/drive/timings/extra.blood "fn e() -> u32 { 1 }"
put_file r9 compiler/drive/timings/timings_tests.blood 'test "tm" {}'
put_file r9 compiler/drive/workspace/manifest_parse.blood "fn m() -> u32 { 1 }"
commit_all r9 base
put_file r9 compiler/drive/timings/extra.blood "fn e() -> u32 { 2 }"
put_file r9 compiler/drive/workspace/manifest_parse.blood "fn m() -> u32 { 2 }"
commit_all r9 edit
check_select r9 "nested dir picks own package-root only, not parent package-root suite" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/timings/timings_tests.blood
EOF

# 10. Unsupported character in .blood path exits 2.
init_repo r10
put_file r10 compiler/forge/trust.blood "fn a() -> u32 { 1 }"
commit_all r10 base
put_file r10 "compiler/forge/bad name.blood" "fn b() -> u32 { 1 }"
commit_all r10 bad
check_select r10 "unsupported character in path exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
if ! grep -q 'unsupported characters' "$err"; then
  fail=$((fail + 1))
  printf 'FAIL unsupported character stderr: missing expected message\n' >&2
  sed 's/^/    /' "$err" >&2
else
  pass=$((pass + 1))
  printf 'ok   unsupported character stderr mentions refusal\n'
fi

# U+1FA78 source-file alias is rejected in-repo (git core.quotePath=true emits .\360\237\251\270").
init_repo r10_alias
put_file r10_alias std/crypto/ok.blood "fn a() -> u32 { 0 }"
commit_all r10_alias init
alias_drop=$(printf '\360\237\251\270')
put_file r10_alias "std/crypto/x.${alias_drop}" "fn b() -> u32 { 1 }"
commit_all r10_alias alias
check_select r10_alias "U+1FA78 alias path exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
if ! grep -q 'unsupported characters' "$err"; then
  fail=$((fail + 1))
  printf 'FAIL U+1FA78 alias stderr: missing expected message\n' >&2
else
  pass=$((pass + 1))
fi

check_select_os() {
  d=$tmp/$1
  label=$2
  os=$3
  base=$4
  head=$5
  want_rc=$6
  cat > "$want"
  rc=0
  (CDPATH='' cd -- "$d" && "$test_sh" "$script" --os "$os" "$base" "$head") > "$out" 2> "$err" || rc=$?
  if [ "$rc" -ne "$want_rc" ]; then
    fail=$((fail + 1))
    printf 'FAIL %s: exit %s, want %s\n' "$label" "$rc" "$want_rc" >&2
    printf '  stdout:\n' >&2
    sed 's/^/    /' "$out" >&2
    printf '  stderr:\n' >&2
    sed 's/^/    /' "$err" >&2
    return 0
  fi
  if ! diff -u "$want" "$out" > "$tmp/diff"; then
    fail=$((fail + 1))
    printf 'FAIL %s: stdout mismatch\n' "$label" >&2
    sed 's/^/    /' "$tmp/diff" >&2
    return 0
  fi
  pass=$((pass + 1))
  printf 'ok   %s\n' "$label"
}

check_err_contains() {
  label=$1
  needle=$2
  if ! grep -qF -e "$needle" "$err"; then
    fail=$((fail + 1))
    printf 'FAIL %s: stderr missing %s\n' "$label" "$needle" >&2
    sed 's/^/    /' "$err" >&2
  else
    pass=$((pass + 1))
    printf 'ok   %s\n' "$label"
  fi
}

seed_host_repo() {
  r=$1
  init_repo "$r"
  put_file "$r" tools/ci-host-test-inputs.tsv "$(printf '# header comment\n# test\trequired_os\tinput_roots\n\ncompiler/drive/build_tests.blood\tlinux\tstd/**\ncompiler/drive/chan_unwind_tests.blood\tlinux\tstd/**\ncompiler/drive/stack_env_closure_tests.blood\tlinux\tstd/**')"
  put_file "$r" compiler/drive/build_tests.blood 'priv fn drive_copy_std(dir: str) {}
test "b" { drive_copy_std("d")? }'
  put_file "$r" compiler/drive/chan_unwind_tests.blood 'test "c" { drive_copy_std("d")? }'
  put_file "$r" compiler/drive/stack_env_closure_tests.blood 'test "s" { drive_copy_std("d")? }'
  put_file "$r" std/sync/channel.blood 'fn ch() -> u32 { 1 }'
  put_file "$r" std/sync/channel_tests.blood 'test "ch" {}'
  put_file "$r" stdlib/other.blood 'fn other() -> u32 { 1 }'
  put_file "$r" compiler/syntax/ast.blood 'fn ast() -> u32 { 1 }'
  put_file "$r" docs/guide.md 'hello'
  commit_all "$r" base
}

# 11. #3968 regression: editing std/sync/channel.blood selects the declared drive_copy_std host tests.
seed_host_repo r11
put_file r11 std/sync/channel.blood 'fn ch() -> u32 { 2 }'
commit_all r11 edit-channel
check_select r11 "host manifest: std/sync/channel.blood selects chan_unwind_tests and siblings (default any)" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
std/sync/channel_tests.blood
EOF
check_select_os r11 "host manifest: --os linux selects linux host tests" linux HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
std/sync/channel_tests.blood
EOF
check_select_os r11 "host manifest: --os macos filters out linux host tests" macos HEAD~1 HEAD 0 <<'EOF'
std/sync/channel_tests.blood
EOF
check_select_os r11 "host manifest: --os any matches linux host tests" any HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
std/sync/channel_tests.blood
EOF
check_select_os r11 "host manifest: invalid --os exits 2" plan9 HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: invalid --os stderr mentions invalid" "invalid --os"

# 12. Unrelated edits do not select host tests; non-.blood edits inside std/** do.
seed_host_repo r12
put_file r12 docs/guide.md 'updated'
commit_all r12 docs-only
check_select r12 "host manifest: docs-only edit selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF
put_file r12 stdlib/other.blood 'fn other() -> u32 { 2 }'
commit_all r12 stdlib-prefix
check_select r12 "host manifest: stdlib/ does not match std/**" HEAD~1 HEAD 0 <<'EOF'
EOF
put_file r12 compiler/syntax/ast.blood 'fn ast() -> u32 { 2 }'
commit_all r12 unrelated-compiler
check_select r12 "host manifest: unrelated compiler edit skips host tests" HEAD~1 HEAD 0 <<'EOF'
EOF
put_file r12 std/sync/helper.c 'int x = 1;'
commit_all r12 non-blood-in-std
check_select r12 "host manifest: non-.blood edit under std/** selects host tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
EOF

# 13. Glob forms (exact, single-segment *, mid-path **, comma-separated) and required_os=any.
init_repo r13
put_file r13 tools/ci-host-test-inputs.tsv "$(printf 'compiler/drive/exact_tests.blood\tany\tpkg/core/abi.h,std/sync/*.blood\ncompiler/drive/deep_tests.blood\tmacos\tstd/**/*.h')"
put_file r13 compiler/drive/exact_tests.blood 'test "e" {}'
put_file r13 compiler/drive/deep_tests.blood 'test "d" {}'
put_file r13 pkg/core/abi.h 'int a;'
put_file r13 std/sync/sub/nested.blood 'fn n() {}'
put_file r13 std/sync/top.blood 'fn t() {}'
put_file r13 std/top.h 'int h;'
put_file r13 std/a/b/deep.h 'int dh;'
commit_all r13 base
put_file r13 std/sync/sub/nested.blood 'fn n() { 1 }'
commit_all r13 nested-star
check_select r13 "host manifest: single-segment * does not cross slash" HEAD~1 HEAD 0 <<'EOF'
EOF
put_file r13 std/sync/top.blood 'fn t() { 1 }'
commit_all r13 top-star
check_select_os r13 "host manifest: single-segment * matches and required_os=any passes --os windows" windows HEAD~1 HEAD 0 <<'EOF'
compiler/drive/exact_tests.blood
EOF
put_file r13 pkg/core/abi.h 'int a = 2;'
commit_all r13 exact-outside-roots
check_select r13 "host manifest: comma-separated exact root outside scoped roots matches" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/exact_tests.blood
EOF
put_file r13 std/top.h 'int h = 2;'
commit_all r13 deep-zero-segs
check_select_os r13 "host manifest: std/**/*.h matches zero intermediate segments on macos" macos HEAD~1 HEAD 0 <<'EOF'
compiler/drive/deep_tests.blood
EOF
put_file r13 std/a/b/deep.h 'int dh = 2;'
commit_all r13 deep-many-segs
check_select_os r13 "host manifest: std/**/*.h matches nested path, filtered out on linux" linux HEAD~1 HEAD 0 <<'EOF'
EOF

# 14. Direct edit of a listed host test selects only that test once.
seed_host_repo r14
put_file r14 compiler/drive/chan_unwind_tests.blood 'test "c" { let x = 1; drive_copy_std("d")? }'
commit_all r14 edit-listed-test
check_select r14 "host manifest: direct edit of listed test picks only that test" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/chan_unwind_tests.blood
EOF

# 15. Modifying tools/ci-host-test-inputs.tsv selects all OS-matching listed tests (respecting covered()).
seed_host_repo r15
put_file r15 compiler/drive/extra_tests.blood 'test "ex" {}'
put_file r15 compiler/asm/covered_host_tests.blood 'test "cov" {}'
commit_all r15 add-test-files
put_file r15 tools/ci-host-test-inputs.tsv "$(printf 'compiler/asm/covered_host_tests.blood\tlinux\tstd/**\ncompiler/drive/build_tests.blood\tlinux\tstd/**\ncompiler/drive/chan_unwind_tests.blood\tlinux\tstd/**\ncompiler/drive/extra_tests.blood\tany\tstd/**\ncompiler/drive/stack_env_closure_tests.blood\tlinux\tstd/**')"
commit_all r15 edit-manifest-only
check_select_os r15 "host manifest: editing manifest selects all OS-matching non-covered tests (linux)" linux HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/extra_tests.blood
compiler/drive/stack_env_closure_tests.blood
EOF
check_select_os r15 "host manifest: editing manifest respects --os macos and skips covered()" macos HEAD~1 HEAD 0 <<'EOF'
compiler/drive/extra_tests.blood
EOF

# 16. Deletions and renames handled cleanly.
seed_host_repo r16
put_file r16 std/sync/old.blood 'fn old() {}'
put_file r16 docs/incoming.txt 'in'
commit_all r16 add-extra
rm "$tmp/r16/std/sync/old.blood"
commit_all r16 del-std-file
check_select r16 "host manifest: deleting file under std/** selects host tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
EOF
git -C "$tmp/r16" mv std/sync/channel.blood docs/moved_channel.txt
commit_all r16 rename-out-of-std
check_select r16 "host manifest: renaming file out of std/** selects host tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
std/sync/channel_tests.blood
EOF
git -C "$tmp/r16" mv docs/incoming.txt std/sync/incoming.txt
commit_all r16 rename-into-std
check_select r16 "host manifest: renaming file into std/** selects host tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
compiler/drive/stack_env_closure_tests.blood
EOF
rm "$tmp/r16/compiler/drive/stack_env_closure_tests.blood"
put_file r16 std/sync/incoming.txt 'changed'
commit_all r16 del-listed-test
check_select r16 "host manifest: deleted listed test is omitted without failing" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_unwind_tests.blood
EOF
check_err_contains "host manifest: deleted listed test warns on stderr" "stack_env_closure_tests.blood"
git -C "$tmp/r16" mv compiler/drive/chan_unwind_tests.blood compiler/drive/chan_renamed_tests.blood
commit_all r16 rename-listed-test-stale
check_select r16 "host manifest: renaming drive_copy_std test without updating manifest fails" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: stale rename stderr names new path" "compiler/drive/chan_renamed_tests.blood"
put_file r16 tools/ci-host-test-inputs.tsv "$(printf 'compiler/drive/build_tests.blood\tlinux\tstd/**\ncompiler/drive/chan_renamed_tests.blood\tlinux\tstd/**')"
commit_all r16 update-manifest-after-rename
check_select r16 "host manifest: updating manifest after rename succeeds without old path" HEAD~2 HEAD 0 <<'EOF'
compiler/drive/build_tests.blood
compiler/drive/chan_renamed_tests.blood
EOF

# 17. Undeclared drive_copy_std caller fails clearly (including multiline/qualified and deleted manifest).
seed_host_repo r17
put_file r17 compiler/drive/sneaky_tests.blood 'test "s" {
  drive_copy_std("d")?
}'
commit_all r17 add-sneaky
check_select r17 "host manifest: undeclared drive_copy_std caller exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: undeclared caller stderr names test" "compiler/drive/sneaky_tests.blood"
check_err_contains "host manifest: undeclared caller stderr names manifest" "tools/ci-host-test-inputs.tsv"
put_file r17 compiler/drive/sneaky_tests.blood 'test "s" {
  blood.drive.drive_copy_std
    ("d")?
}'
commit_all r17 multiline-sneaky
check_select r17 "host manifest: multiline qualified drive_copy_std call exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: multiline caller stderr names test" "compiler/drive/sneaky_tests.blood"
rm "$tmp/r17/compiler/drive/sneaky_tests.blood" "$tmp/r17/tools/ci-host-test-inputs.tsv"
commit_all r17 drop-manifest
check_select r17 "host manifest: deleting manifest while callers remain exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: missing manifest stderr notes absence" "manifest absent in HEAD"
check_err_contains "host manifest: missing manifest stderr names caller" "compiler/drive/chan_unwind_tests.blood"

# 18. No false positives on comments, strings, triple-quoted strings, char literals, fn defs, or substrings.
seed_host_repo r18
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
// drive_copy_std("line")
/// drive_copy_std("doc")
/* drive_copy_std("blk") */
/* outer /* drive_copy_std("nested") */ still drive_copy_std("after") */
priv fn drive_copy_std(dir: str) {}
fn /* c */ drive_copy_std(dir: str) {}
fn
drive_copy_std(dir: str) {}
priv fn my_drive_copy_std(dir: str) {}
test "m" {
  let a = "drive_copy_std(str)"
  let e = "esc \" drive_copy_std(str)"
  let b = """
    drive_copy_std(triple)
  """
  let q = '\''
  let dq = '"'
  let s = "after dq drive_copy_std(str)"
  my_drive_copy_std("ok")
  let _ = (a, e, b, q, dq, s)
}
BLOOD
commit_all r18 mentions-only
check_select r18 "host manifest: comments/strings/triple-quotes/char-lits/fn-defs/substrings are not flagged" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/mentions_only_tests.blood
EOF
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" { let q = '\''; drive_copy_std("real")?; let _ = q }
BLOOD
commit_all r18 real-after-escaped-char
check_select r18 "host manifest: real call after escaped char literal on same line is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: escaped-char caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" { 'outer: for i in 0..1 { drive_copy_std("real")?; let _ = i } }
BLOOD
commit_all r18 real-after-label
check_select r18 "host manifest: real call after loop label apostrophe is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: label caller stderr names test" "compiler/drive/mentions_only_tests.blood"

cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let a = r#"drive_copy_std("fake")"#
  let b = r"drive_copy_std(fake0)"
  let c = r""
  let d = r##"
    "/* not a comment
    "# not the closer
    drive_copy_std("fake-multi")
  "##
  let e = r##"quote at eol then hashes on next line
"
## still inside raw string drive_copy_std("fake-eol")
"##
  let f = r#"""""#
  let g = "interp ${r#"drive_copy_std("fake-interp")"#}"
  let h = b"byte ${not a hole}"
  let j = c"cstr ${not a hole}"
  let k = "$${r#\"drive_copy_std(fake-esc)\"#}"
  fn r#drive_copy_std(x: str) {}
  let _ = (a, b, c, d, e, f, g, h, j, k)
}
BLOOD
commit_all r18 raw-mentions-only
check_select r18 "host manifest: raw/byte/C/interp strings and fn r#drive_copy_std are not flagged" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/mentions_only_tests.blood
EOF
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let src = r#"let x = "/*""#
  let _ = src
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-slash-star-repro
check_select r18 "host manifest: real call after r#\"let x = \"/*\"\"# is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw slash-star caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let src = r##"
    "/*
    "#
  "##
  let _ = src
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-multiline-repro
check_select r18 "host manifest: real call after multiline r##\"...\"## is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw multiline caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let s1 = r#"\"#
  let s2 = r"\"
  let _ = (s1, s2)
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-trailing-backslash
check_select r18 "host manifest: trailing backslash in r#\"\\\"# and r\"\\\" does not hide call" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw backslash caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let foo_r = foo_r#"/*"
  let _ = 0r#"/*"
  let _ = foo_r
  drive_copy_std("real")?
}
BLOOD
commit_all r18 ident-ending-in-r
check_select r18 "host manifest: identifier or digit ending in r is not misread as raw string prefix" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: foo_r caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let s = "wrap: ${r#"/*"#}"
  let t = "slash: ${r"\"}"
  let _ = (s, t)
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-inside-interp
check_select r18 "host manifest: raw string inside interpolation hole does not hide call" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: interp raw caller stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let r#fn = 1
  let _ = r#fn
  r#drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-ident-call
check_select r18 "host manifest: raw identifier r#drive_copy_std call is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw ident caller stderr names test" "compiler/drive/mentions_only_tests.blood"

cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let a = r"""drive_copy_std("fake")"""
  let b = r"""blood
    """""
    drive_copy_std("fake-after-5-quotes")
  """
  let _ = (a, b)
}
BLOOD
commit_all r18 raw-block-mentions-only
check_select r18 "host manifest: r\"\"\"...\"\"\" raw block strings (including longer quote run) are ignored" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/mentions_only_tests.blood
EOF
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let s = r"""blood
let x = "/*
"""
  let _ = s
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-block-3-repro
check_select r18 "host manifest: real call after r\"\"\"blood...\"\"\" is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw block 3 stderr names test" "compiler/drive/mentions_only_tests.blood"
cat <<'BLOOD' > "$tmp/r18/compiler/drive/mentions_only_tests.blood"
test "m" {
  let s = r""""blood
"""/*
""""
  let _ = s
  drive_copy_std("real")?
}
BLOOD
commit_all r18 raw-block-4-repro
check_select r18 "host manifest: real call after r\"\"\"\"blood...\"\"\"\" is caught" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: raw block 4 stderr names test" "compiler/drive/mentions_only_tests.blood"

# 19. Malformed manifest rows are rejected cleanly with exit 2.
check_bad_manifest() {
  bm_label=$1
  bm_body=$2
  bm_needle=$3
  init_repo r19
  mkdir -p "$tmp/r19/tools" "$tmp/r19/docs"
  printf '%s' "$bm_body" > "$tmp/r19/tools/ci-host-test-inputs.tsv"
  printf 'x\n' > "$tmp/r19/docs/a.md"
  commit_all r19 base
  printf 'y\n' > "$tmp/r19/docs/a.md"
  commit_all r19 edit
  check_select r19 "malformed manifest: $bm_label" HEAD~1 HEAD 2 <<'EOF'
EOF
  check_err_contains "malformed manifest stderr: $bm_label" "$bm_needle"
}
check_bad_manifest "spaces instead of tabs" "$(printf 'compiler/drive/a_tests.blood linux std/**\n')" "3 tab-separated columns"
check_bad_manifest "extra column" "$(printf 'compiler/drive/a_tests.blood\tlinux\tstd/**\textra\n')" "3 tab-separated columns"
check_bad_manifest "duplicate test" "$(printf 'compiler/drive/a_tests.blood\tlinux\tstd/**\ncompiler/drive/a_tests.blood\tmacos\tstd/**\n')" "duplicate test entry"
check_bad_manifest "invalid required_os" "$(printf 'compiler/drive/a_tests.blood\tbsd\tstd/**\n')" "invalid required_os"
check_bad_manifest "empty input_roots segment" "$(printf 'compiler/drive/a_tests.blood\tlinux\tstd/**,\n')" "invalid input root"
check_bad_manifest "parent traversal in input_roots" "$(printf 'compiler/drive/a_tests.blood\tlinux\t../std/**\n')" "invalid input root"
check_bad_manifest "non-.blood test" "$(printf 'compiler/drive/a_tests.txt\tlinux\tstd/**\n')" "must end in .blood"
check_bad_manifest "CRLF line ending" "$(printf 'compiler/drive/a_tests.blood\tlinux\tstd/**\r\n')" "CRLF"

# 20. Comment-only manifest with no callers passes cleanly.
init_repo r20
put_file r20 tools/ci-host-test-inputs.tsv "$(printf '# empty manifest\n\n# test\trequired_os\tinput_roots')"
put_file r20 docs/a.md '1'
commit_all r20 base
put_file r20 docs/a.md '2'
commit_all r20 edit
check_select r20 "host manifest: comment-only manifest with no callers exits 0" HEAD~1 HEAD 0 <<'EOF'
EOF

# 21. Full-package prefix expansion refuses a test file containing a space.
init_repo r21
put_file r21 std/crypto/sha256.blood "fn h() -> u32 { 1 }"
put_file r21 "std/crypto/bad name_tests.blood" 'test "b" {}'
commit_all r21 base
put_file r21 std/crypto/sha256.blood "fn h() -> u32 { 2 }"
commit_all r21 edit
check_select r21 "prefix expansion refuses space in test path (exit 2)" HEAD~1 HEAD 2 <<'INNER'
INNER
if ! grep -q 'unsupported characters' "$err"; then
  fail=$((fail + 1))
  printf 'FAIL prefix expansion space stderr: missing expected message\n' >&2
  sed 's/^/    /' "$err" >&2
else
  pass=$((pass + 1))
  printf 'ok   prefix expansion space stderr mentions refusal\n'
fi

# 22. Full-package prefix expansion refuses a non-ASCII test file even with core.quotePath=false.
init_repo r22
git -C "$tmp/r22" config core.quotePath false
nonascii_test=$(printf 'std/crypto/caf\303\251_tests.blood')
put_file r22 std/crypto/sha256.blood "fn h() -> u32 { 1 }"
put_file r22 "$nonascii_test" 'test "n" {}'
commit_all r22 base
put_file r22 std/crypto/sha256.blood "fn h() -> u32 { 2 }"
commit_all r22 edit
check_select r22 "prefix expansion refuses non-ASCII test under core.quotePath=false" HEAD~1 HEAD 2 <<'INNER'
INNER
if ! grep -q 'unsupported characters' "$err"; then
  fail=$((fail + 1))
  printf 'FAIL prefix expansion non-ASCII stderr: missing expected message\n' >&2
  sed 's/^/    /' "$err" >&2
else
  pass=$((pass + 1))
  printf 'ok   prefix expansion non-ASCII stderr mentions refusal\n'
fi

# 23. Full-package prefix expansion still ignores a non-test non-ASCII file under core.quotePath=false.
init_repo r23
git -C "$tmp/r23" config core.quotePath false
nonascii_note=$(printf 'std/crypto/caf\303\251_note.txt')
put_file r23 std/crypto/sha256.blood "fn h() -> u32 { 1 }"
put_file r23 std/crypto/sha256_tests.blood 'test "s" {}'
put_file r23 "$nonascii_note" "note"
commit_all r23 base
put_file r23 std/crypto/sha256.blood "fn h() -> u32 { 2 }"
commit_all r23 edit
check_select r23 "prefix expansion ignores non-test non-ASCII file under core.quotePath=false" HEAD~1 HEAD 0 <<'INNER'
std/crypto/sha256_tests.blood
INNER

# 24. Invoking from a nested subdirectory still resolves repo-root pathspecs and manifest rows.
init_repo r24
put_file r24 tools/nested/.keep ""
put_file r24 compiler/sub/a.blood "fn a() -> u32 { 1 }"
put_file r24 compiler/sub/a_tests.blood 'test "a" {}'
put_file r24 std/core/b.blood "fn b() -> u32 { 1 }"
put_file r24 std/core/b_tests.blood 'test "b" {}'
put_file r24 compiler/drive/h_tests.blood 'test "h" { drive_copy_std() }'
printf 'compiler/drive/h_tests.blood\tany\tdocs/spec.md\n' > "$tmp/r24/tools/ci-host-test-inputs.tsv"
put_file r24 docs/spec.md "v1"
commit_all r24 base
put_file r24 compiler/sub/a.blood "fn a() -> u32 { 2 }"
put_file r24 docs/spec.md "v2"
commit_all r24 edit
for sub in tools/nested compiler/sub; do
  rc=0
  (CDPATH='' cd -- "$tmp/r24/$sub" && "$test_sh" "$script" HEAD~1 HEAD) > "$out" 2> "$err" || rc=$?
  printf 'compiler/drive/h_tests.blood\ncompiler/sub/a_tests.blood\n' > "$want"
  if [ "$rc" -eq 0 ] && diff -u "$want" "$out" > "$tmp/diff"; then
    pass=$((pass + 1))
    printf 'ok   subdirectory invocation from %s selects root-relative tests\n' "$sub"
  else
    fail=$((fail + 1))
    printf 'FAIL subdirectory invocation from %s: rc=%s\n' "$sub" "$rc" >&2
    cat "$tmp/diff" >&2
    cat "$err" >&2
  fi
done

# 25. Invoking from a subdirectory still detects undeclared drive_copy_std callers.
init_repo r25
put_file r25 tools/.keep ""
put_file r25 compiler/drive/u_tests.blood 'test "u" { drive_copy_std() }'
commit_all r25 base
git -C "$tmp/r25" commit --quiet --no-gpg-sign --allow-empty -m edit
rc=0
(CDPATH='' cd -- "$tmp/r25/tools" && "$test_sh" "$script" HEAD~1 HEAD) > "$out" 2> "$err" || rc=$?
if [ "$rc" -eq 2 ] && grep -q 'undeclared drive_copy_std' "$err"; then
  pass=$((pass + 1))
  printf 'ok   subdirectory invocation detects undeclared drive_copy_std caller\n'
else
  fail=$((fail + 1))
  printf 'FAIL subdirectory undeclared drive_copy_std: rc=%s\n' "$rc" >&2
  cat "$err" >&2
fi

# 26. Undeclared copy_std_sources caller detection, ignore cases, and manifest selection.
init_repo r26
put_file r26 std/sys/ip.blood 'fn ip() -> u32 { 1 }'
put_file r26 std/sys/ip_tests.blood 'test "ip" {}'
put_file r26 std/tasks_tests.blood 'pub fn copy_std_sources(src: str, dst: str) {}
test "t" { copy_std_sources("a", "b")? }'
commit_all r26 base
check_select r26 "host manifest: undeclared copy_std_sources without manifest exits 2" HEAD HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: copy_std_sources missing manifest stderr" "manifest absent in HEAD"
check_err_contains "host manifest: copy_std_sources missing manifest names test" "std/tasks_tests.blood"
check_err_contains "host manifest: copy_std_sources missing manifest names helper" "copy_std_sources"

put_file r26 tools/ci-host-test-inputs.tsv "$(printf 'std/tasks_tests.blood\tlinux\tstd/**')"
put_file r26 std/sync/shared_tests.blood 'test "s" {
  std.tasks.copy_std_sources
    ("a", "b")?;
}'
commit_all r26 add-shared
check_select r26 "host manifest: undeclared multiline qualified copy_std_sources exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: undeclared qualified copy_std_sources names test" "std/sync/shared_tests.blood"
check_err_contains "host manifest: undeclared qualified copy_std_sources names manifest" "tools/ci-host-test-inputs.tsv"

put_file r26 std/sync/shared_tests.blood 'test "s" { std.tasks.r#copy_std_sources("a", "b")? }'
commit_all r26 raw-ident-shared
check_select r26 "host manifest: undeclared r#copy_std_sources exits 2" HEAD~1 HEAD 2 <<'EOF'
EOF
check_err_contains "host manifest: undeclared r#copy_std_sources names test" "std/sync/shared_tests.blood"

cat <<'BLOOD' > "$tmp/r26/std/sync/shared_tests.blood"
// copy_std_sources("line")
/* copy_std_sources("blk") */
pub fn copy_std_sources(src: str, dst: str) {}
fn r#copy_std_sources(src: str, dst: str) {}
fn my_copy_std_sources(src: str, dst: str) {}
test "s" {
  let a = "copy_std_sources(str)"
  let b = r#"copy_std_sources(raw)"#
  let c = """
    copy_std_sources(triple)
  """
  my_copy_std_sources("a", "b")
  let _ = (a, b, c)
}
BLOOD
commit_all r26 mentions-only-copy-std
check_select r26 "host manifest: copy_std_sources comments/strings/fn-defs/substrings ignored" HEAD~1 HEAD 0 <<'EOF'
std/sync/shared_tests.blood
std/tasks_tests.blood
EOF

put_file r26 std/sync/shared_tests.blood 'test "s" { std.tasks.copy_std_sources("a", "b")?; }'
put_file r26 std/crypto/secret_tests.blood 'test "k" { std.tasks.copy_std_sources("a", "b")? }'
put_file r26 tools/ci-host-test-inputs.tsv "$(printf 'std/crypto/secret_tests.blood\tlinux\tstd/**\nstd/sync/shared_tests.blood\tlinux\tstd/**\nstd/tasks_tests.blood\tlinux\tstd/**')"
commit_all r26 register-all-three
put_file r26 std/sys/ip.blood 'fn ip() -> u32 { 2 }'
commit_all r26 edit-ip
check_select r26 "host manifest: std/sys/ip.blood selects all three copy_std_sources tests (default any)" HEAD~1 HEAD 0 <<'EOF'
std/crypto/secret_tests.blood
std/sync/shared_tests.blood
std/sys/ip_tests.blood
std/tasks_tests.blood
EOF
check_select_os r26 "host manifest: std/sys/ip.blood selects all three copy_std_sources tests (--os linux)" linux HEAD~1 HEAD 0 <<'EOF'
std/crypto/secret_tests.blood
std/sync/shared_tests.blood
std/sys/ip_tests.blood
std/tasks_tests.blood
EOF
check_select_os r26 "host manifest: std/sys/ip.blood skips linux copy_std_sources tests (--os macos)" macos HEAD~1 HEAD 0 <<'EOF'
std/sys/ip_tests.blood
EOF

# 27. Live host-input manifest stays LC_ALL=C sorted and maps editor_drift_tests.blood inputs.
live_manifest=$repo/tools/ci-host-test-inputs.tsv
grep -vE '^[[:space:]]*(#|$)' "$live_manifest" > "$tmp/r27.rows"
cut -f1 "$tmp/r27.rows" > "$tmp/r27.keys"
if [ -s "$tmp/r27.keys" ] && sort -cu "$tmp/r27.keys" 2>/dev/null; then
  printf 'ok   live host manifest is non-empty and LC_ALL=C sorted\n'
  pass=$((pass + 1))
else
  printf 'FAIL: tools/ci-host-test-inputs.tsv is empty or not strictly sorted by test in LC_ALL=C order\n' >&2
  fail=$((fail + 1))
fi
grep '^compiler/syntax/editor_drift_tests\.blood	' "$tmp/r27.rows" > "$tmp/r27.edrow" || true
if [ "$(wc -l < "$tmp/r27.edrow" | tr -d ' ')" -eq 1 ]; then
  printf 'ok   live host manifest lists compiler/syntax/editor_drift_tests.blood\n'
  pass=$((pass + 1))
else
  printf 'FAIL: tools/ci-host-test-inputs.tsv missing compiler/syntax/editor_drift_tests.blood row\n' >&2
  fail=$((fail + 1))
fi
init_repo r27
put_file r27 compiler/syntax/editor_drift_tests.blood 'test "ed" {}'
put_file r27 compiler/syntax/parse/token/kinds.blood 'pub enum Keyword {}'
put_file r27 editors/README.md 'hi'
put_file r27 editors/tree-sitter/grammar.js 'module.exports = {}'
put_file r27 editors_other/note.txt 'nope'
put_file r27 site/vendor/landing-base/src/highlight.ts 'export const x = 1'
put_file r27 site/vendor/landing-base/src/other.ts 'export const y = 2'
mkdir -p "$tmp/r27/tools"
cp "$tmp/r27.edrow" "$tmp/r27/tools/ci-host-test-inputs.tsv"
commit_all r27 base
put_file r27 editors/tree-sitter/grammar.js 'module.exports = { a: 1 }'
commit_all r27 edit-grammar
check_select r27 "host manifest: editors/ edit selects editor_drift_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/syntax/editor_drift_tests.blood
EOF
put_file r27 editors/README.md 'hi2'
commit_all r27 edit-editor-readme
check_select r27 "host manifest: editors/README.md edit selects editor_drift_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/syntax/editor_drift_tests.blood
EOF
put_file r27 site/vendor/landing-base/src/highlight.ts 'export const x = 2'
commit_all r27 edit-highlight
check_select r27 "host manifest: site/vendor/landing-base/src/highlight.ts edit selects editor_drift_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/syntax/editor_drift_tests.blood
EOF
put_file r27 compiler/syntax/parse/token/kinds.blood 'pub enum Keyword { Fn }'
commit_all r27 edit-tokens
check_select r27 "host manifest: parse/token/kinds.blood edit selects editor_drift_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/syntax/editor_drift_tests.blood
EOF
put_file r27 editors_other/note.txt 'nope2'
put_file r27 site/vendor/landing-base/src/other.ts 'export const y = 3'
commit_all r27 edit-unrelated
check_select r27 "host manifest: unrelated editors_other and site/vendor/landing-base/src/other ignored" HEAD~1 HEAD 0 <<'EOF'
EOF
check_select_os r27 "host manifest: editor_drift_tests runs on --os linux" linux HEAD~5 HEAD~4 0 <<'EOF'
compiler/syntax/editor_drift_tests.blood
EOF

# 28. Folded prefix-family tests stay selected through plain-subfolder ancestors and stop at package boundaries.
init_repo r28
put_file r28 compiler/emit/native/dev.blood 'fn dev() -> u32 { 1 }'
put_file r28 compiler/emit/native/probe/scan.blood 'fn scan() -> u32 { 1 }'
put_file r28 compiler/resolve/expr/open.blood 'fn open() -> u32 { 1 }'
put_file r28 compiler/codec/expr/read_stack.blood 'fn read_stack() -> u32 { 1 }'
put_file r28 compiler/codec/expr/read/stack.blood 'fn stack() -> u32 { 1 }'
put_file r28 compiler/codec/packed.blood 'fn packed() -> u32 { 1 }'
put_file r28 compiler/codec/canon.blood 'fn canon() -> u32 { 1 }'
put_file r28 compiler/drive/profile/asm_diff.blood 'fn asm_diff() -> u32 { 1 }'
put_file r28 std/json/doc/node.blood 'fn node() -> u32 { 1 }'
put_file r28 compiler/emit/native_dev_tests.blood 'test "t" {}'
put_file r28 compiler/emit/native_tests.blood 'test "t" {}'
put_file r28 compiler/emit/native_probe_tests.blood 'test "t" {}'
put_file r28 compiler/resolve/expr_open_tests.blood 'test "t" {}'
put_file r28 compiler/resolve/expr_tests.blood 'test "t" {}'
put_file r28 compiler/codec/codec_expr_tests.blood 'test "t" {}'
put_file r28 compiler/codec/tests/codec_expr_read_stack_tests.blood 'test "t" {}'
put_file r28 compiler/codec/tests/codec_canon_tests.blood 'test "t" {}'
put_file r28 compiler/codec/tests/packed_tests.blood 'test "t" {}'
put_file r28 compiler/codec/tests/codec_expr_read_tests.blood 'test "t" {}'
put_file r28 compiler/drive/asm_diff_tests.blood 'test "t" {}'
put_file r28 std/json_tests.blood 'test "t" {}'
put_file r28 pkg/ui/sub/package.blood 'name "sub"'
put_file r28 pkg/ui/sub/bar.blood 'fn bar() -> u32 { 1 }'
put_file r28 pkg/ui/sub/bar_tests.blood 'test "t" {}'
put_file r28 pkg/ui/sub/inner/bar.blood 'fn bar() -> u32 { 1 }'
put_file r28 pkg/ui/sub_bar_tests.blood 'test "t" {}'
put_file r28 pkg/ui/sub_tests.blood 'test "t" {}'
put_file r28 pkg/ui/bar_tests.blood 'test "t" {}'
put_file r28 pkg/ui/ws/workspace.blood 'Workspace { members: [] }'
put_file r28 pkg/ui/ws/item.blood 'fn item() -> u32 { 1 }'
put_file r28 pkg/ui/ws/item_tests.blood 'test "t" {}'
put_file r28 pkg/ui/ws_tests.blood 'test "t" {}'
put_file r28 pkg/ui/modws/workspace.blood 'namespace ui.modws; fn ws() -> u32 { 1 }'
put_file r28 pkg/ui/modws/item.blood 'fn item() -> u32 { 1 }'
put_file r28 pkg/ui/modws/item_tests.blood 'test "t" {}'
put_file r28 pkg/ui/modws_tests.blood 'test "t" {}'
mkdir -p "$tmp/r28/pkg/ui/wsdot"
printf '\357\273\277#!/usr/bin/env blood\r// note\r\013\014. \013Workspace\014{ members: [] }\r' > "$tmp/r28/pkg/ui/wsdot/workspace.blood"
put_file r28 pkg/ui/wsdot/item.blood 'fn item() -> u32 { 1 }'
put_file r28 pkg/ui/wsdot/item_tests.blood 'test "t" {}'
put_file r28 pkg/ui/wsdot_tests.blood 'test "t" {}'
mkdir -p "$tmp/r28/pkg/ui/symws"
ln -s 'Workspace { members: [] }' "$tmp/r28/pkg/ui/symws/workspace.blood"
put_file r28 pkg/ui/symws/item.blood 'fn item() -> u32 { 1 }'
put_file r28 pkg/ui/symws/item_tests.blood 'test "t" {}'
put_file r28 pkg/ui/symws_tests.blood 'test "t" {}'
commit_all r28 base
put_file r28 compiler/emit/native/dev.blood 'fn dev() -> u32 { 2 }'
commit_all r28 edit-emit-dev
check_select r28 "folded source: native/dev.blood selects ancestor prefix suites" HEAD~1 HEAD 0 <<'EOF'
compiler/emit/native_dev_tests.blood
compiler/emit/native_tests.blood
EOF
put_file r28 compiler/emit/native/probe/scan.blood 'fn scan() -> u32 { 2 }'
commit_all r28 edit-emit-probe-scan
check_select r28 "folded source: native/probe/scan.blood selects ancestor prefix suites" HEAD~1 HEAD 0 <<'EOF'
compiler/emit/native_probe_tests.blood
compiler/emit/native_tests.blood
EOF
put_file r28 compiler/resolve/expr/open.blood 'fn open() -> u32 { 2 }'
commit_all r28 edit-resolve-expr-open
check_select r28 "folded source: resolve/expr/open.blood selects ancestor prefix suites" HEAD~1 HEAD 0 <<'EOF'
compiler/resolve/expr_open_tests.blood
compiler/resolve/expr_tests.blood
EOF
put_file r28 compiler/codec/expr/read_stack.blood 'fn read_stack() -> u32 { 2 }'
commit_all r28 edit-codec-expr-read-stack
check_select r28 "folded source: codec/expr/read_stack.blood selects ancestor prefix suites" HEAD~1 HEAD 0 <<'EOF'
compiler/codec/codec_expr_tests.blood
compiler/codec/tests/codec_expr_read_stack_tests.blood
EOF
put_file r28 compiler/codec/expr/read_work.blood 'fn read_work() -> u32 { 2 }'
commit_all r28 edit-codec-expr-read-work
check_select r28 "explicit arm: codec/expr/read_work.blood selects codec_expr and read_stack suites" HEAD~1 HEAD 0 <<'EOF'
compiler/codec/codec_expr_tests.blood
compiler/codec/tests/codec_expr_read_stack_tests.blood
EOF
put_file r28 compiler/codec/canon.blood 'fn canon() -> u32 { 2 }'
commit_all r28 edit-codec-canon
check_select r28 "folded source: codec/canon.blood selects tests/ prefix suite" HEAD~1 HEAD 0 <<'EOF'
compiler/codec/tests/codec_canon_tests.blood
EOF
put_file r28 compiler/codec/packed.blood 'fn packed() -> u32 { 2 }'
commit_all r28 edit-codec-packed
check_select r28 "folded source: codec/packed.blood selects same-dir tests/packed_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codec/tests/packed_tests.blood
EOF
put_file r28 compiler/codec/expr/read/stack.blood 'fn stack() -> u32 { 2 }'
commit_all r28 edit-codec-expr-read-nested-stack
check_select r28 "folded source: codec/expr/read/stack.blood selects 2-level tests/ prefix suites" HEAD~1 HEAD 0 <<'EOF'
compiler/codec/codec_expr_tests.blood
compiler/codec/tests/codec_expr_read_stack_tests.blood
compiler/codec/tests/codec_expr_read_tests.blood
EOF
put_file r28 compiler/drive/profile/asm_diff.blood 'fn asm_diff() -> u32 { 2 }'
commit_all r28 edit-drive-profile-asm-diff
check_select r28 "folded source: drive/profile/asm_diff.blood selects parent/leaf suite" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/asm_diff_tests.blood
EOF
put_file r28 std/json/doc/node.blood 'fn node() -> u32 { 2 }'
commit_all r28 edit-std-json-doc-node
check_select r28 "folded source: std/json/doc/node.blood climbs into std/" HEAD~1 HEAD 0 <<'EOF'
std/json_tests.blood
EOF
put_file r28 pkg/ui/sub/bar.blood 'fn bar() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-sub-bar
check_select r28 "folded source: nested package boundary stops ancestor prefix lookup" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/sub/bar_tests.blood
EOF
put_file r28 pkg/ui/sub/inner/bar.blood 'fn bar() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-sub-inner-bar
check_select r28 "folded source: nested package stops walk keyed on parent leaf and prefix" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/sub/bar_tests.blood
EOF
put_file r28 pkg/ui/ws/item.blood 'fn item() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-ws-item
check_select r28 "folded source: workspace boundary stops ancestor prefix lookup" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/ws/item_tests.blood
EOF
put_file r28 pkg/ui/modws/item.blood 'fn item() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-modws-item
check_select r28 "folded source: Blood source workspace.blood does not stop ancestor prefix lookup" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/modws/item_tests.blood
pkg/ui/modws_tests.blood
EOF
put_file r28 pkg/ui/wsdot/item.blood 'fn item() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-wsdot-item
check_select r28 "folded source: BOM + #! + VT/FF + .Workspace manifest stops ancestor prefix lookup" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/wsdot/item_tests.blood
EOF
put_file r28 pkg/ui/symws/item.blood 'fn item() -> u32 { 2 }'
commit_all r28 edit-pkg-ui-symws-item
check_select r28 "folded source: git symlink 120000 workspace.blood does not stop ancestor prefix lookup" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/symws/item_tests.blood
pkg/ui/symws_tests.blood
EOF

# Direct unit checks for tools/workspace-manifest.sh: bounds (16 MiB exact accept vs +1 reject),
# NUL bytes, strict RFC 3629 UTF-8 (including valid multibyte at EOF and invalid bytes after head),
# and streaming performance on 1 MiB single-line and 50k-line inputs.
wm_rc=0
(
  . "$repo/tools/workspace-manifest.sh"
  # 1. Exact 16_777_216 bytes accepted; 16_777_217 bytes rejected.
  hdr='Workspace { members: [] }
'
  hdr_len=${#hdr}
  exact_pad=$((16777216 - hdr_len))
  if ! { printf '%s' "$hdr"; dd if=/dev/zero bs=65536 count=256 2>/dev/null | tr '\000' ' ' | head -c "$exact_pad"; } | is_workspace_manifest_stream; then
    exit 10
  fi
  if { printf '%s' "$hdr"; dd if=/dev/zero bs=65536 count=257 2>/dev/null | tr '\000' ' ' | head -c "$((exact_pad + 1))"; } | is_workspace_manifest_stream; then
    exit 11
  fi
  # 2. NUL bytes rejected (both mid-head and after head).
  if printf 'Workspace\000junk\n{\n' | is_workspace_manifest_stream; then
    exit 12
  fi
  if printf 'Workspace {\000' | is_workspace_manifest_stream; then
    exit 13
  fi
  # 3. Valid multibyte UTF-8 at EOF accepted; invalid UTF-8 rejected.
  if ! printf 'Workspace { members: [] }\n// \364\217\277\277\355\237\277' | is_workspace_manifest_stream; then
    exit 14
  fi
  if printf '\377Workspace { members: [] }\n' | is_workspace_manifest_stream; then
    exit 15
  fi
  if printf 'Workspace { members: [] }\n\364\220\200\200' | is_workspace_manifest_stream; then
    exit 16
  fi
  if printf 'Workspace { members: [] }\n\370\210\200\200\200' | is_workspace_manifest_stream; then
    exit 17
  fi
  if printf 'Workspace { members: [] }\n\355\240\200' | is_workspace_manifest_stream; then
    exit 18
  fi
  # 4. Streaming linear-time checks: 1 MiB single line (Workspace & source) and 50k lines.
  if ! { printf 'Workspace { members: ["'; dd if=/dev/zero bs=1024 count=1024 2>/dev/null | tr '\000' 'a'; printf '"] }\n'; } | is_workspace_manifest_stream; then
    exit 19
  fi
  if { printf 'namespace repro; // '; dd if=/dev/zero bs=1024 count=1024 2>/dev/null | tr '\000' 'a'; printf '\n'; } | is_workspace_manifest_stream; then
    exit 20
  fi
  if ! awk 'BEGIN { print "Workspace { members: ["; for (i = 0; i < 50000; i++) print "  \"pkg/m" i "\","; print "] }" }' | is_workspace_manifest_stream; then
    exit 21
  fi
) || wm_rc=$?
if [ "$wm_rc" -eq 0 ]; then
  pass=$((pass + 1))
  printf 'ok   workspace-manifest.sh streaming bounds, NUL, and strict UTF-8 guards\n'
else
  fail=$((fail + 1))
  printf 'FAIL workspace-manifest.sh streaming guard (rc=%s)\n' "$wm_rc" >&2
fi

# 29. Editing only compiler/drive/session/resident.blood selects daemon_tests and state_tests.
init_repo r29
put_file r29 compiler/drive/session/resident.blood 'fn resident() -> u32 { 1 }'
put_file r29 compiler/drive/daemon/daemon_tests.blood 'test "d" {}'
put_file r29 compiler/drive/daemon/state_tests.blood 'test "s" {}'
commit_all r29 base
put_file r29 compiler/drive/session/resident.blood 'fn resident() -> u32 { 2 }'
commit_all r29 edit
check_select r29 "resident.blood selects daemon_tests and state_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/daemon/daemon_tests.blood
compiler/drive/daemon/state_tests.blood
EOF

# 29b. Editing only compiler/drive/env_knobs.blood selects daemon, verdict, and differential suites.
init_repo r29_env_knobs
put_file r29_env_knobs compiler/drive/env_knobs.blood 'fn env_knobs() -> u32 { 1 }'
put_file r29_env_knobs compiler/drive/daemon/daemon_tests.blood 'test "d" {}'
put_file r29_env_knobs compiler/drive/test_run/verdicts_tests.blood 'test "v" {}'
put_file r29_env_knobs compiler/drive/build/ref_swap_tests.blood 'test "rs" {}'
put_file r29_env_knobs compiler/drive/build/incremental_diff_tests.blood 'test "id" {}'
commit_all r29_env_knobs base
put_file r29_env_knobs compiler/drive/env_knobs.blood 'fn env_knobs() -> u32 { 2 }'
commit_all r29_env_knobs edit
check_select r29_env_knobs "env_knobs.blood selects daemon, verdicts, ref_swap, and incremental_diff" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/incremental_diff_tests.blood
compiler/drive/build/ref_swap_tests.blood
compiler/drive/daemon/daemon_tests.blood
compiler/drive/test_run/verdicts_tests.blood
EOF

# 30. Editing only compiler/drive/session/execute.blood selects the drive test suites.
init_repo r30
put_file r30 compiler/drive/session/execute.blood 'fn execute() -> u32 { 1 }'
put_file r30 compiler/drive/run_tests.blood 'test "r" {}'
put_file r30 compiler/drive/qv2/frozen_ordinary_tests.blood 'test "f" {}'
put_file r30 compiler/drive/qv2/scoped_borrow_tests.blood 'test "b" {}'
put_file r30 compiler/drive/qv2/staged_tests.blood 'test "s" {}'
commit_all r30 base
put_file r30 compiler/drive/session/execute.blood 'fn execute() -> u32 { 2 }'
commit_all r30 edit
check_select r30 "execute.blood selects drive test suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/qv2/frozen_ordinary_tests.blood
compiler/drive/qv2/scoped_borrow_tests.blood
compiler/drive/qv2/staged_tests.blood
compiler/drive/run_tests.blood
EOF

# 30b. Prove entry authorization and query edits select the shared regression suite.
init_repo r30b
put_file r30b compiler/query/stage/entry_needs.blood 'fn entry() -> u32 { 1 }'
put_file r30b compiler/drive/profile/query_prove.blood 'fn prove() -> u32 { 1 }'
put_file r30b compiler/drive/session/prepare_readonly_tests.blood 'test "p" {}'
commit_all r30b base
put_file r30b compiler/query/stage/entry_needs.blood 'fn entry() -> u32 { 2 }'
commit_all r30b edit-entry
check_select r30b "entry_needs selects prepare_readonly_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/session/prepare_readonly_tests.blood
EOF
put_file r30b compiler/drive/profile/query_prove.blood 'fn prove() -> u32 { 2 }'
commit_all r30b edit-prove
check_select r30b "query_prove selects prepare_readonly_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/session/prepare_readonly_tests.blood
EOF

# 31. Editing only compiler/lint/rules/<rule>.blood still selects lint_tests.blood.
init_repo r31
put_file r31 compiler/lint/rules/arena_view.blood 'fn arena_view() -> u32 { 1 }'
put_file r31 compiler/lint/arena_view_tests.blood 'test "a" {}'
put_file r31 compiler/lint/lint_tests.blood 'test "l" {}'
put_file r31 compiler/lint/rules_tests.blood 'test "r" {}'
commit_all r31 base
put_file r31 compiler/lint/rules/arena_view.blood 'fn arena_view() -> u32 { 2 }'
commit_all r31 edit
check_select r31 "compiler/lint/rules/* selects lint_tests.blood alongside leaf and rules tests" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/arena_view_tests.blood
compiler/lint/lint_tests.blood
compiler/lint/rules_tests.blood
EOF

# 32. Editing only compiler/drive/test_plan_k2.blood selects its moved test in test_run/plan_tests.blood.
init_repo r32
put_file r32 compiler/drive/test_plan_k2.blood 'fn plan() -> u32 { 1 }'
put_file r32 compiler/drive/test_run/plan_tests.blood 'test "p" {}'
commit_all r32 base
put_file r32 compiler/drive/test_plan_k2.blood 'fn plan() -> u32 { 2 }'
commit_all r32 edit
check_select r32 "test_plan_k2.blood selects test_run/plan_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/test_run/plan_tests.blood
EOF

# 32b. Editing only compiler/drive/test_run/exec/entry.blood selects concurrent_tests.blood and plan_tests.blood.
init_repo r32b
put_file r32b compiler/drive/test_run/exec/entry.blood 'fn entry() -> u32 { 1 }'
put_file r32b compiler/drive/test_run/concurrent_tests.blood 'test "c" {}'
put_file r32b compiler/drive/test_run/plan_tests.blood 'test "p" {}'
commit_all r32b base
put_file r32b compiler/drive/test_run/exec/entry.blood 'fn entry() -> u32 { 2 }'
commit_all r32b edit
check_select r32b "test_run/exec/entry.blood selects concurrent_tests.blood and plan_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/test_run/concurrent_tests.blood
compiler/drive/test_run/plan_tests.blood
EOF

# 32c. Editing only compiler/drive/test_run/replay.blood selects qv2/staged_tests.blood and concurrent_tests.blood.
init_repo r32c
put_file r32c compiler/drive/test_run/replay.blood 'fn replay() -> u32 { 1 }'
put_file r32c compiler/drive/qv2/staged_tests.blood 'test "s" {}'
put_file r32c compiler/drive/test_run/concurrent_tests.blood 'test "c" {}'
put_file r32c compiler/drive/test_run/verdicts_tests.blood 'test "v" {}'
commit_all r32c base
put_file r32c compiler/drive/test_run/replay.blood 'fn replay() -> u32 { 2 }'
commit_all r32c edit
check_select r32c "test_run/replay.blood selects qv2/staged_tests.blood, concurrent_tests.blood, and verdicts_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/qv2/staged_tests.blood
compiler/drive/test_run/concurrent_tests.blood
compiler/drive/test_run/verdicts_tests.blood
EOF

# 32d. Editing only compiler/drive/test_run/exec/lock.blood selects concurrent_tests.blood and plan_tests.blood.
init_repo r32d
put_file r32d compiler/drive/test_run/exec/lock.blood 'fn lock() -> u32 { 1 }'
put_file r32d compiler/drive/test_run/concurrent_tests.blood 'test "c" {}'
put_file r32d compiler/drive/test_run/plan_tests.blood 'test "p" {}'
commit_all r32d base
put_file r32d compiler/drive/test_run/exec/lock.blood 'fn lock() -> u32 { 2 }'
commit_all r32d edit
check_select r32d "test_run/exec/lock.blood selects concurrent_tests.blood and plan_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/test_run/concurrent_tests.blood
compiler/drive/test_run/plan_tests.blood
EOF

# 32e. Editing only compiler/drive/test_run/exec/{run,batch,core}.blood selects concurrent_tests.blood (and scalpel_tests.blood for core.blood).
init_repo r32e
put_file r32e compiler/drive/test_run/exec/run.blood 'fn run() -> u32 { 1 }'
put_file r32e compiler/drive/test_run/exec/batch.blood 'fn batch() -> u32 { 1 }'
put_file r32e compiler/drive/test_run/exec/core.blood 'fn core() -> u32 { 1 }'
put_file r32e compiler/drive/test_run/concurrent_tests.blood 'test "c" {}'
put_file r32e compiler/drive/scalpel_tests.blood 'test "s" {}'
commit_all r32e base
put_file r32e compiler/drive/test_run/exec/run.blood 'fn run() -> u32 { 2 }'
commit_all r32e edit-run
check_select r32e "test_run/exec/run.blood selects concurrent_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/test_run/concurrent_tests.blood
EOF
put_file r32e compiler/drive/test_run/exec/batch.blood 'fn batch() -> u32 { 2 }'
commit_all r32e edit-batch
check_select r32e "test_run/exec/batch.blood selects concurrent_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/test_run/concurrent_tests.blood
EOF
put_file r32e compiler/drive/test_run/exec/core.blood 'fn core() -> u32 { 2 }'
commit_all r32e edit-core
check_select r32e "test_run/exec/core.blood selects scalpel_tests.blood and concurrent_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/scalpel_tests.blood
compiler/drive/test_run/concurrent_tests.blood
EOF

# 33. Editing only compiler/lint/rules/unused/needs.blood selects lint_tests.blood, rules_tests.blood and unused_needs_tests.blood.
init_repo r33
put_file r33 compiler/lint/rules/unused/needs.blood 'fn needs() -> u32 { 1 }'
put_file r33 compiler/lint/lint_tests.blood 'test "l" {}'
put_file r33 compiler/lint/rules_tests.blood 'test "r" {}'
put_file r33 compiler/lint/unused_needs_tests.blood 'test "u" {}'
commit_all r33 base
put_file r33 compiler/lint/rules/unused/needs.blood 'fn needs() -> u32 { 2 }'
commit_all r33 edit
check_select r33 "compiler/lint/rules/unused/needs.blood selects lint, rules and unused_needs tests" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/lint_tests.blood
compiler/lint/rules_tests.blood
compiler/lint/unused_needs_tests.blood
EOF

# 34. Editing cli_guide.blood selects all four guide test suites (eval_dx_tests, new_tests, cli_tests, query_tests); compiler/lint sources select eval_dx_tests; lint test edits stay test-only.
init_repo r34
put_file r34 compiler/drive/cli_guide.blood 'fn guide() -> u32 { 1 }'
put_file r34 compiler/drive/cli/eval_dx_tests.blood 'test "e" {}'
put_file r34 compiler/drive/cli/new_tests.blood 'test "n" {}'
put_file r34 compiler/drive/cli_tests.blood 'test "c" {}'
put_file r34 compiler/drive/read/query_tests.blood 'test "q" {}'
put_file r34 compiler/drive/guide_data.blood 'fn guide_data() -> u32 { 1 }'
put_file r34 compiler/drive/packages/catalog_data.blood 'fn catalog_data() -> u32 { 1 }'
put_file r34 compiler/drive/packages/search_tests.blood 'test "s" {}'
put_file r34 compiler/drive/cli_parse_tests.blood 'test "cp" {}'
put_file r34 compiler/lint/rules/unused/fails.blood 'fn fails() -> u32 { 1 }'
put_file r34 compiler/lint/types.blood 'fn types() -> u32 { 1 }'
put_file r34 compiler/lint/lint_tests.blood 'test "l" {}'
put_file r34 compiler/lint/rules_tests.blood 'test "r" {}'
put_file r34 compiler/lint/unused_fails_tests.blood 'test "u" {}'
commit_all r34 base
put_file r34 compiler/drive/cli_guide.blood 'fn guide() -> u32 { 2 }'
commit_all r34 edit-cli-guide
check_select r34 "cli_guide.blood selects eval_dx_tests, new_tests, cli_tests and query_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/cli/eval_dx_tests.blood
compiler/drive/cli/new_tests.blood
compiler/drive/cli_tests.blood
compiler/drive/read/query_tests.blood
EOF
put_file r34 compiler/drive/guide_data.blood 'fn guide_data() -> u32 { 2 }'
commit_all r34 edit-guide-data
check_select r34 "guide_data.blood selects cli_parse_tests and cli_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/cli_parse_tests.blood
compiler/drive/cli_tests.blood
EOF
put_file r34 compiler/drive/packages/catalog_data.blood 'fn catalog_data() -> u32 { 2 }'
commit_all r34 edit-catalog-data
check_select r34 "catalog_data.blood selects search_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/packages/search_tests.blood
EOF
put_file r34 compiler/lint/rules/unused/fails.blood 'fn fails() -> u32 { 2 }'
commit_all r34 edit-lint-rule
check_select r34 "compiler/lint/rules/unused/fails.blood selects eval_dx, lint, rules and unused_fails tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/cli/eval_dx_tests.blood
compiler/lint/lint_tests.blood
compiler/lint/rules_tests.blood
compiler/lint/unused_fails_tests.blood
EOF
put_file r34 compiler/lint/types.blood 'fn types() -> u32 { 2 }'
commit_all r34 edit-lint-source
check_select r34 "compiler/lint/types.blood selects eval_dx and lint tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/cli/eval_dx_tests.blood
compiler/lint/lint_tests.blood
EOF
put_file r34 compiler/lint/lint_tests.blood 'test "l" { assert true }'
commit_all r34 edit-lint-test
check_select r34 "compiler/lint/lint_tests.blood test-only edit stays test-only" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/lint_tests.blood
EOF
put_file r34 compiler/lint/rules/unused/fails_tests.blood 'test "f" { assert true }'
commit_all r34 edit-lint-nested-test
check_select r34 "compiler/lint/rules/unused/fails_tests.blood nested test-only edit stays test-only" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/rules/unused/fails_tests.blood
EOF

# 35. Editing core VM files selects their eval suites without pulling in unrelated eval suites.
init_repo r35
put_file r35 compiler/eval/value.blood 'fn value() -> u32 { 1 }'
put_file r35 compiler/eval/value/write.blood 'fn write() -> u32 { 1 }'
put_file r35 compiler/eval/value/nested_tests.blood 'test "n" {}'
put_file r35 compiler/eval/vm_exec.blood 'fn vm_exec() -> u32 { 1 }'
put_file r35 compiler/eval/interp_seq.blood 'fn interp_seq() -> u32 { 1 }'
put_file r35 compiler/eval/interp.blood 'fn interp() -> u32 { 1 }'
put_file r35 compiler/eval/audit_soundness_vm_tests.blood 'test "a" {}'
put_file r35 compiler/eval/budget_tests.blood 'test "b" {}'
put_file r35 compiler/eval/buf_write_tests.blood 'test "w" {}'
put_file r35 compiler/eval/derive_meta_tests.blood 'test "dm" {}'
put_file r35 compiler/eval/interp_tests.blood 'test "i" {}'
put_file r35 compiler/eval/interp_edges_tests.blood 'test "e" {}'
put_file r35 compiler/eval/interp_host_tests.blood 'test "h" {}'
put_file r35 compiler/eval/interp_place_tests.blood 'test "p" {}'
put_file r35 compiler/eval/interp_rt_cells_tests.blood 'test "r" {}'
put_file r35 compiler/eval/interp_seq_tests.blood 'test "s" {}'
put_file r35 compiler/eval/consts_tests.blood 'test "c" {}'
put_file r35 compiler/eval/interp_scalar_tests.blood 'test "sc" {}'
put_file r35 compiler/eval/vm_exec_tests.blood 'test "ve" {}'
put_file r35 compiler/eval/interp_seq_bytes_tests.blood 'test "sb" {}'
put_file r35 compiler/eval/interp_seq_place_tests.blood 'test "sp" {}'
put_file r35 compiler/eval/vm_fibers.blood 'fn vm_fibers() -> u32 { 1 }'
put_file r35 compiler/eval/vm_fibers/tape.blood 'fn tape() -> u32 { 1 }'
put_file r35 compiler/eval/value_gc_tests.blood 'test "vg" {}'
put_file r35 compiler/eval/value_view_tests.blood 'test "v" {}'
put_file r35 compiler/eval/vm_fibers_tests.blood 'test "f" {}'
put_file r35 compiler/eval/plan_tests.blood 'test "pl" {}'
put_file r35 compiler/eval/meta_adapt.blood 'fn meta_adapt() -> u32 { 1 }'
put_file r35 compiler/eval/meta_adapt/check.blood 'fn check() -> u32 { 1 }'
put_file r35 compiler/eval/meta_adapt/nested_tests.blood 'test "n" {}'
put_file r35 compiler/eval/meta_adapt_tests.blood 'test "ma" {}'
put_file r35 compiler/eval/meta_adapt_guard_tests.blood 'test "g" {}'
commit_all r35 base
put_file r35 compiler/eval/value.blood 'fn value() -> u32 { 2 }'
commit_all r35 edit-value
check_select r35 "compiler/eval/value.blood selects all core VM eval suites but not plan_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/audit_soundness_vm_tests.blood
compiler/eval/budget_tests.blood
compiler/eval/buf_write_tests.blood
compiler/eval/derive_meta_tests.blood
compiler/eval/interp_edges_tests.blood
compiler/eval/interp_host_tests.blood
compiler/eval/interp_place_tests.blood
compiler/eval/interp_rt_cells_tests.blood
compiler/eval/interp_seq_bytes_tests.blood
compiler/eval/interp_seq_place_tests.blood
compiler/eval/interp_seq_tests.blood
compiler/eval/interp_tests.blood
compiler/eval/value_gc_tests.blood
compiler/eval/value_view_tests.blood
compiler/eval/vm_fibers_tests.blood
EOF
put_file r35 compiler/eval/value/write.blood 'fn write() -> u32 { 2 }'
commit_all r35 edit-value-write
check_select r35 "compiler/eval/value/write.blood selects all core VM eval suites but not plan_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/audit_soundness_vm_tests.blood
compiler/eval/budget_tests.blood
compiler/eval/buf_write_tests.blood
compiler/eval/derive_meta_tests.blood
compiler/eval/interp_edges_tests.blood
compiler/eval/interp_host_tests.blood
compiler/eval/interp_place_tests.blood
compiler/eval/interp_rt_cells_tests.blood
compiler/eval/interp_seq_bytes_tests.blood
compiler/eval/interp_seq_place_tests.blood
compiler/eval/interp_seq_tests.blood
compiler/eval/interp_tests.blood
compiler/eval/value_gc_tests.blood
compiler/eval/value_view_tests.blood
compiler/eval/vm_fibers_tests.blood
EOF
put_file r35 compiler/eval/value/nested_tests.blood 'test "n2" {}'
commit_all r35 edit-value-nested-test
check_select r35 "compiler/eval/value/nested_tests.blood stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/value/nested_tests.blood
EOF
put_file r35 compiler/eval/vm_exec.blood 'fn vm_exec() -> u32 { 2 }'
commit_all r35 edit-vm-exec
check_select r35 "compiler/eval/vm_exec.blood selects audit_soundness_vm_tests, value_gc and vm_exec tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/audit_soundness_vm_tests.blood
compiler/eval/value_gc_tests.blood
compiler/eval/vm_exec_tests.blood
EOF
put_file r35 compiler/eval/vm_fibers.blood 'fn vm_fibers() -> u32 { 2 }'
commit_all r35 edit-vm-fibers
check_select r35 "compiler/eval/vm_fibers.blood selects value_gc and vm_fibers tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/value_gc_tests.blood
compiler/eval/vm_fibers_tests.blood
EOF
put_file r35 compiler/eval/vm_fibers/tape.blood 'fn tape() -> u32 { 2 }'
commit_all r35 edit-vm-fibers-tape
check_select r35 "compiler/eval/vm_fibers/tape.blood selects value_gc and vm_fibers tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/value_gc_tests.blood
compiler/eval/vm_fibers_tests.blood
EOF
put_file r35 compiler/eval/meta_adapt.blood 'fn meta_adapt() -> u32 { 2 }'
commit_all r35 edit-meta-adapt
check_select r35 "compiler/eval/meta_adapt.blood selects meta_adapt tests and guard tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/meta_adapt_guard_tests.blood
compiler/eval/meta_adapt_tests.blood
EOF
put_file r35 compiler/eval/meta_adapt/check.blood 'fn check() -> u32 { 2 }'
commit_all r35 edit-meta-adapt-check
check_select r35 "compiler/eval/meta_adapt/check.blood selects meta_adapt tests and guard tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/meta_adapt_guard_tests.blood
compiler/eval/meta_adapt_tests.blood
EOF
put_file r35 compiler/eval/meta_adapt/nested_tests.blood 'test "n2" {}'
commit_all r35 edit-meta-adapt-nested-test
check_select r35 "compiler/eval/meta_adapt/nested_tests.blood stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/meta_adapt/nested_tests.blood
EOF
put_file r35 compiler/eval/interp_seq.blood 'fn interp_seq() -> u32 { 2 }'
commit_all r35 edit-interp-seq
check_select r35 "compiler/eval/interp_seq.blood selects budget, consts, interp, interp_rt_cells, interp_scalar, interp_seq, interp_seq_bytes, interp_seq_place, value_gc and vm_exec tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/budget_tests.blood
compiler/eval/consts_tests.blood
compiler/eval/interp_rt_cells_tests.blood
compiler/eval/interp_scalar_tests.blood
compiler/eval/interp_seq_bytes_tests.blood
compiler/eval/interp_seq_place_tests.blood
compiler/eval/interp_seq_tests.blood
compiler/eval/interp_tests.blood
compiler/eval/value_gc_tests.blood
compiler/eval/vm_exec_tests.blood
EOF
put_file r35 compiler/eval/interp.blood 'fn interp() -> u32 { 2 }'
commit_all r35 edit-interp
check_select r35 "compiler/eval/interp.blood selects budget, interp_edges, interp_rt_cells, interp and value_gc tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/budget_tests.blood
compiler/eval/interp_edges_tests.blood
compiler/eval/interp_rt_cells_tests.blood
compiler/eval/interp_tests.blood
compiler/eval/value_gc_tests.blood
EOF
put_file r35 compiler/eval/budget_tests.blood 'test "b" { assert true }'
commit_all r35 edit-budget-test
check_select r35 "compiler/eval/budget_tests.blood test-only edit stays test-only" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/budget_tests.blood
EOF

# 36. compiler/llvm pure subfolder moves still select their root *_tests.blood siblings.
init_repo r36
put_file r36 compiler/llvm/crypto/sha256.blood 'fn sha256() -> u32 { 1 }'
put_file r36 compiler/llvm/crypto/probes.blood 'fn probes() -> u32 { 1 }'
put_file r36 compiler/llvm/ir/consts.blood 'fn consts() -> u32 { 1 }'
put_file r36 compiler/llvm/ir/preamble.blood 'fn preamble() -> u32 { 1 }'
put_file r36 compiler/llvm/objc/block.blood 'fn block() -> u32 { 1 }'
put_file r36 compiler/llvm/abi.blood 'fn abi() -> u32 { 1 }'
put_file r36 compiler/llvm/loop_idioms/patterns.blood 'fn patterns() -> u32 { 1 }'
put_file r36 compiler/llvm/llvm_simd_tests.blood 'test "s" {}'
put_file r36 compiler/llvm/aes_gcm_tests.blood 'test "a" {}'
put_file r36 compiler/llvm/cpu_features_tests.blood 'test "c" {}'
put_file r36 compiler/llvm/crc32_tests.blood 'test "r" {}'
put_file r36 compiler/llvm/sha1_tests.blood 'test "1" {}'
put_file r36 compiler/llvm/sha256_avx2_tests.blood 'test "2" {}'
put_file r36 compiler/llvm/sha512_tests.blood 'test "5" {}'
put_file r36 compiler/llvm/llvm_consts_tests.blood 'test "k" {}'
put_file r36 compiler/llvm/llvm_preamble_tests.blood 'test "p" {}'
put_file r36 compiler/llvm/objc_ir_tests.blood 'test "o" {}'
put_file r36 compiler/llvm/llvm_abi_tests.blood 'test "b" {}'
put_file r36 compiler/llvm/llvm_loop_idiom_tests.blood 'test "l" {}'
commit_all r36 base
put_file r36 compiler/llvm/crypto/sha256.blood 'fn sha256() -> u32 { 2 }'
commit_all r36 edit-crypto-sha256
check_select r36 "llvm move: crypto/sha256.blood selects llvm_simd_tests and sha256_avx2_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_simd_tests.blood
compiler/llvm/sha256_avx2_tests.blood
EOF
put_file r36 compiler/llvm/crypto/probes.blood 'fn probes() -> u32 { 2 }'
commit_all r36 edit-crypto-probes
check_select r36 "llvm move: crypto/probes.blood selects all crypto suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/aes_gcm_tests.blood
compiler/llvm/cpu_features_tests.blood
compiler/llvm/crc32_tests.blood
compiler/llvm/llvm_simd_tests.blood
compiler/llvm/sha1_tests.blood
compiler/llvm/sha256_avx2_tests.blood
compiler/llvm/sha512_tests.blood
EOF
put_file r36 compiler/llvm/ir/consts.blood 'fn consts() -> u32 { 2 }'
commit_all r36 edit-ir-consts
check_select r36 "llvm move: ir/consts.blood selects llvm_consts_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_consts_tests.blood
EOF
put_file r36 compiler/llvm/ir/preamble.blood 'fn preamble() -> u32 { 2 }'
commit_all r36 edit-ir-preamble
check_select r36 "llvm move: ir/preamble.blood selects llvm_preamble_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_preamble_tests.blood
EOF
put_file r36 compiler/llvm/objc/block.blood 'fn block() -> u32 { 2 }'
commit_all r36 edit-objc-block
check_select r36 "llvm move: objc/block.blood selects objc_ir_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/objc_ir_tests.blood
EOF
put_file r36 compiler/llvm/abi.blood 'fn abi() -> u32 { 2 }'
commit_all r36 edit-abi
check_select r36 "llvm move: abi.blood selects llvm_abi_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_abi_tests.blood
EOF
put_file r36 compiler/llvm/loop_idioms/patterns.blood 'fn patterns() -> u32 { 2 }'
commit_all r36 edit-loop-idioms-patterns
check_select r36 "llvm move: loop_idioms/patterns.blood selects singular llvm_loop_idiom_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_loop_idiom_tests.blood
EOF

# 37. compiler/llvm subfolder moves map onto their package-root suites, nested test files
#     stay direct-only, and the folded parent/leaf fallback stays scoped to compiler/llvm.
init_repo r37
put_file r37 compiler/llvm/glue/ownership.blood 'fn ownership() -> u32 { 1 }'
put_file r37 compiler/llvm/glue/tags.blood 'fn tags() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_type_glue/enums_closures_runtime.blood 'fn enums_closures_runtime() -> u32 { 1 }'
put_file r37 compiler/llvm/ir/unit_consts.blood 'fn unit_consts() -> u32 { 1 }'
put_file r37 compiler/llvm/body/ops.blood 'fn ops() -> u32 { 1 }'
put_file r37 compiler/llvm/body/place_ops.blood 'fn place_ops() -> u32 { 1 }'
put_file r37 compiler/llvm/body/wide_mul.blood 'fn wide_mul() -> u32 { 1 }'
put_file r37 compiler/llvm/ffi/cresults.blood 'fn cresults() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/sub/thing.blood 'fn thing() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/sub/package.blood 'package compiler.llvm.runtime.sub'
put_file r37 compiler/llvm/ffi/trampoline_emit.blood 'fn trampoline_emit() -> u32 { 1 }'
put_file r37 compiler/codegen/c_ffi.blood 'fn c_ffi() -> u32 { 1 }'
put_file r37 compiler/llvm/ffi/cdylib_embed.blood 'fn cdylib_embed() -> u32 { 1 }'
put_file r37 compiler/llvm/buf/resize.blood 'fn resize() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_unit_entry.blood 'fn unit_entry() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_unit_input/verify.blood 'fn verify() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/freestanding.blood 'fn freestanding() -> u32 { 1 }'
put_file r37 compiler/llvm/body/wasm.blood 'priv fn body_wasm() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/wasm.blood 'fn wasm() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/libc.blood 'fn libc() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/sigs.blood 'fn sigs() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_rt_views.blood 'fn views() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_rt_prelude.blood 'fn prelude() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_rt_glue.blood 'fn runtime_ops() -> u32 { 1 }'
put_file r37 compiler/llvm/llvm_crash_unwind.blood 'fn crash_unwind() -> u32 { 1 }'
put_file r37 compiler/llvm/runtime/export_frame.blood 'fn export_frame() -> u32 { 1 }'
put_file r37 compiler/llvm/objc/block.blood 'fn block() -> u32 { 1 }'
put_file r37 compiler/llvm/objc/try.blood 'fn objc_try() -> u32 { 1 }'
put_file r37 compiler/llvm/ffi/trampoline.blood 'fn trampoline() -> u32 { 1 }'
put_file r37 compiler/llvm/unit/export.blood 'fn export() -> u32 { 1 }'
put_file r37 compiler/llvm/objc/objc_extra_tests.blood 'test "objc" {}'
put_file r37 compiler/llvm/tests.blood 'test "root" {}'
put_file r37 compiler/llvm/buf/tests.blood 'test "buf" {}'
put_file r37 compiler/llvm/buf/foo_test.blood 'test "foo" {}'
put_file r37 compiler/llvm/buf/foo_spec.blood 'test "foospec" {}'
put_file r37 compiler/llvm/runtime/sub_thing_tests.blood 'test "subthing" {}'
put_file r37 compiler/foo/bar/baz.blood 'fn baz() -> u32 { 1 }'
put_file r37 compiler/foo/foo_baz_tests.blood 'test "baz" {}'
put_file r37 compiler/llvm/aes_gcm_tests.blood 'test "a" {}'
put_file r37 compiler/llvm/carry_arith_tests.blood 'test "b" {}'
put_file r37 compiler/llvm/cdylib_trap_abi_tests.blood 'test "c" {}'
put_file r37 compiler/llvm/cp2_backend_tests.blood 'test "d" {}'
put_file r37 compiler/llvm/cpu_features_tests.blood 'test "e" {}'
put_file r37 compiler/llvm/crash_trace_tests.blood 'test "f" {}'
put_file r37 compiler/llvm/crc32_tests.blood 'test "g" {}'
put_file r37 compiler/llvm/ffi_callback_tests.blood 'test "h" {}'
put_file r37 compiler/llvm/ffi_sink_tests.blood 'test "i" {}'
put_file r37 compiler/llvm/llvm_body_tests.blood 'test "j" {}'
put_file r37 compiler/llvm/llvm_buf_check_tests.blood 'test "j1" {}'
put_file r37 compiler/llvm/llvm_buf_emplace_tests.blood 'test "j2" {}'
put_file r37 compiler/llvm/llvm_buf_fill_tests.blood 'test "j3" {}'
put_file r37 compiler/llvm/buf_separate_storage_tests.blood 'test "j3b" {}'
put_file r37 compiler/llvm/library_trap_firewall_tests.blood 'test "j3c" {}'
put_file r37 compiler/llvm/llvm_mutex_unwind_tests.blood 'test "j3d" {}'
put_file r37 compiler/llvm/llvm_wasm32_gep_tests.blood 'test "j4" {}'
put_file r37 compiler/llvm/llvm_wasm32_tests.blood 'test "j5" {}'
put_file r37 compiler/llvm/llvm_wasm_rt_tests.blood 'test "j6" {}'
put_file r37 compiler/llvm/llvm_cargs_tests.blood 'test "k" {}'
put_file r37 compiler/llvm/llvm_const_index_tests.blood 'test "l" {}'
put_file r37 compiler/llvm/llvm_consts_tests.blood 'test "m" {}'
put_file r37 compiler/llvm/llvm_drop_drain_tests.blood 'test "n" {}'
put_file r37 compiler/llvm/llvm_enum_drop_tests.blood 'test "o" {}'
put_file r37 compiler/llvm/llvm_fn_emit_tests.blood 'test "p" {}'
put_file r37 compiler/llvm/llvm_glue_index_tests.blood 'test "q" {}'
put_file r37 compiler/llvm/llvm_hot_unwind_tests.blood 'test "r" {}'
put_file r37 compiler/llvm/llvm_frame_bounds_tests.blood 'test "s0" {}'
put_file r37 compiler/llvm/llvm_rc_tests.blood 'test "s" {}'
put_file r37 compiler/llvm/llvm_rt_region_tests.blood 'test "t" {}'
put_file r37 compiler/llvm/llvm_rt_sigs_tests.blood 'test "u" {}'
put_file r37 compiler/llvm/llvm_rt_views_tests.blood 'test "v" {}'
put_file r37 compiler/llvm/llvm_runtime_c_tests.blood 'test "w" {}'
put_file r37 compiler/llvm/llvm_str_byte_tests.blood 'test "x" {}'
put_file r37 compiler/llvm/llvm_str_push_tests.blood 'test "y" {}'
put_file r37 compiler/llvm/llvm_trampoline_tests.blood 'test "z" {}'
put_file r37 compiler/llvm/llvm_traps_tests.blood 'test "aa" {}'
put_file r37 compiler/llvm/llvm_type_glue_tests.blood 'test "ab" {}'
put_file r37 compiler/llvm/llvm_unit_entry_tests.blood 'test "ac" {}'
put_file r37 compiler/llvm/llvm_unit_keys_tests.blood 'test "ad" {}'
put_file r37 compiler/llvm/llvm_unit_rt_tests.blood 'test "ae" {}'
put_file r37 compiler/llvm/llvm_unit_tests.blood 'test "af" {}'
put_file r37 compiler/llvm/llvm_unit_unwind_tests.blood 'test "ag" {}'
put_file r37 compiler/llvm/mul_wide_tests.blood 'test "ah" {}'
put_file r37 compiler/llvm/objc_ir_tests.blood 'test "ai" {}'
put_file r37 compiler/llvm/sha1_tests.blood 'test "aj" {}'
put_file r37 compiler/llvm/sha512_tests.blood 'test "ak" {}'
put_file r37 compiler/llvm/stack_cap_unwind_tests.blood 'test "al" {}'
commit_all r37 base
put_file r37 compiler/llvm/glue/ownership.blood 'fn ownership() -> u32 { 2 }'
commit_all r37 edit-glue-ownership
check_select r37 "llvm move: glue/ownership.blood selects rc, enum-drop, type-glue, and glue-index suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_enum_drop_tests.blood
compiler/llvm/llvm_glue_index_tests.blood
compiler/llvm/llvm_rc_tests.blood
compiler/llvm/llvm_type_glue_tests.blood
EOF
put_file r37 compiler/llvm/glue/tags.blood 'fn tags() -> u32 { 2 }'
commit_all r37 edit-glue-tags
check_select r37 "llvm move: glue/tags.blood selects type-glue, unit-rt, and unit-keys suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_type_glue_tests.blood
compiler/llvm/llvm_unit_keys_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
EOF
put_file r37 compiler/llvm/llvm_type_glue/enums_closures_runtime.blood 'fn enums_closures_runtime() -> u32 { 2 }'
commit_all r37 edit-glue-enums-closures
check_select r37 "llvm move: llvm_type_glue/enums_closures_runtime.blood selects type-glue, drop-drain, and frame-bounds suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_drop_drain_tests.blood
compiler/llvm/llvm_frame_bounds_tests.blood
compiler/llvm/llvm_type_glue_tests.blood
EOF
put_file r37 compiler/llvm/ir/unit_consts.blood 'fn unit_consts() -> u32 { 2 }'
commit_all r37 edit-ir-unit-consts
check_select r37 "llvm move: ir/unit_consts.blood selects consts and unit-rt suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_consts_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
EOF
put_file r37 compiler/llvm/body/ops.blood 'fn ops() -> u32 { 2 }'
commit_all r37 edit-body-ops
check_select r37 "llvm move: body/ops.blood selects fn-emit and body suites (body via ancestor walk)" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_body_tests.blood
compiler/llvm/llvm_fn_emit_tests.blood
EOF
put_file r37 compiler/llvm/body/place_ops.blood 'fn place_ops() -> u32 { 2 }'
commit_all r37 edit-body-place-ops
check_select r37 "llvm move: body/place_ops.blood selects cp2 backend and body suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/cp2_backend_tests.blood
compiler/llvm/llvm_body_tests.blood
EOF
put_file r37 compiler/llvm/body/wide_mul.blood 'fn wide_mul() -> u32 { 2 }'
commit_all r37 edit-body-wide-mul
check_select r37 "llvm move: body/wide_mul.blood selects mul-wide and body suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_body_tests.blood
compiler/llvm/mul_wide_tests.blood
EOF
put_file r37 compiler/llvm/ffi/cresults.blood 'fn cresults() -> u32 { 2 }'
commit_all r37 edit-ffi-cresults
check_select r37 "llvm move: ffi/cresults.blood selects cargs suite" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_cargs_tests.blood
EOF
put_file r37 compiler/llvm/ffi/trampoline_emit.blood 'fn trampoline_emit() -> u32 { 2 }'
commit_all r37 edit-ffi-trampoline-emit
check_select r37 "llvm move: ffi/trampoline_emit.blood selects trampoline and ffi callback suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_trampoline_tests.blood
EOF
put_file r37 compiler/codegen/c_ffi.blood 'fn c_ffi() -> u32 { 2 }'
commit_all r37 edit-codegen-c-ffi
check_select r37 "llvm move: codegen/c_ffi.blood selects trampoline and ffi callback suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_trampoline_tests.blood
EOF
put_file r37 compiler/llvm/ffi/cdylib_embed.blood 'fn cdylib_embed() -> u32 { 2 }'
commit_all r37 edit-ffi-cdylib-embed
check_select r37 "llvm move: ffi/cdylib_embed.blood selects cdylib trap abi and library trap firewall suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/cdylib_trap_abi_tests.blood
compiler/llvm/library_trap_firewall_tests.blood
EOF
put_file r37 compiler/llvm/buf/resize.blood 'fn resize() -> u32 { 2 }'
commit_all r37 edit-buf-resize
check_select r37 "llvm move: buf/resize.blood selects all buf suites and buf/tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/buf/tests.blood
compiler/llvm/buf_separate_storage_tests.blood
compiler/llvm/llvm_buf_check_tests.blood
compiler/llvm/llvm_buf_emplace_tests.blood
compiler/llvm/llvm_buf_fill_tests.blood
EOF
put_file r37 compiler/llvm/llvm_unit_entry.blood 'fn unit_entry() -> u32 { 2 }'
commit_all r37 edit-llvm-unit-entry
check_select r37 "llvm move: llvm_unit_entry.blood selects unit-entry suite and root tests via pick_stem and dir fallback" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_unit_entry_tests.blood
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/llvm_unit_input/verify.blood 'fn verify() -> u32 { 2 }'
commit_all r37 edit-unit-verify
check_select r37 "llvm move: llvm_unit_input/verify.blood selects unit-keys suite" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_unit_keys_tests.blood
EOF
put_file r37 compiler/llvm/body/wasm.blood 'priv fn body_wasm() -> u32 { 2 }'
commit_all r37 edit-body-wasm
check_select r37 "llvm move: body/wasm.blood selects wasm and body suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_body_tests.blood
compiler/llvm/llvm_wasm32_gep_tests.blood
compiler/llvm/llvm_wasm32_tests.blood
compiler/llvm/llvm_wasm_rt_tests.blood
EOF
put_file r37 compiler/llvm/runtime/wasm.blood 'fn wasm() -> u32 { 2 }'
commit_all r37 edit-runtime-wasm
check_select r37 "llvm move: runtime/wasm.blood selects wasm rt and wasm32 suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_wasm32_gep_tests.blood
compiler/llvm/llvm_wasm32_tests.blood
compiler/llvm/llvm_wasm_rt_tests.blood
EOF
put_file r37 compiler/llvm/runtime/freestanding.blood 'fn freestanding() -> u32 { 2 }'
commit_all r37 edit-runtime-freestanding
check_select r37 "llvm move: runtime/freestanding.blood selects wasm rt and wasm32 suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_wasm32_gep_tests.blood
compiler/llvm/llvm_wasm32_tests.blood
compiler/llvm/llvm_wasm_rt_tests.blood
EOF
put_file r37 compiler/llvm/runtime/libc.blood 'fn libc() -> u32 { 2 }'
commit_all r37 edit-runtime-libc
check_select r37 "llvm move: runtime/libc.blood selects runtime-c suite" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_runtime_c_tests.blood
EOF
put_file r37 compiler/llvm/runtime/sigs.blood 'fn sigs() -> u32 { 2 }'
commit_all r37 edit-runtime-sigs
check_select r37 "llvm move: runtime/sigs.blood selects ffi_callback and rt-sigs suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_rt_sigs_tests.blood
EOF
put_file r37 compiler/llvm/llvm_rt_views.blood 'fn views() -> u32 { 2 }'
commit_all r37 edit-runtime-views
check_select r37 "llvm move: llvm_rt_views.blood selects rt-views, str, and rt-region suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_rt_region_tests.blood
compiler/llvm/llvm_rt_views_tests.blood
compiler/llvm/llvm_str_byte_tests.blood
compiler/llvm/llvm_str_push_tests.blood
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/llvm_rt_prelude.blood 'fn prelude() -> u32 { 2 }'
commit_all r37 edit-runtime-prelude
check_select r37 "llvm move: llvm_rt_prelude.blood selects traps, fn-emit, unit-rt, and rt-region suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_fn_emit_tests.blood
compiler/llvm/llvm_rt_region_tests.blood
compiler/llvm/llvm_traps_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/llvm_rt_glue.blood 'fn runtime_ops() -> u32 { 2 }'
commit_all r37 edit-runtime-ops
check_select r37 "llvm move: llvm_rt_glue.blood selects type-glue, rt-views, str-byte, and str-push suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_rt_views_tests.blood
compiler/llvm/llvm_str_byte_tests.blood
compiler/llvm/llvm_str_push_tests.blood
compiler/llvm/llvm_type_glue_tests.blood
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/llvm_crash_unwind.blood 'fn crash_unwind() -> u32 { 2 }'
commit_all r37 edit-llvm-crash-unwind
check_select r37 "llvm move: llvm_crash_unwind.blood selects unwind, unit-rt, crash, stack-cap, hot-unwind, and mutex-unwind suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/crash_trace_tests.blood
compiler/llvm/llvm_hot_unwind_tests.blood
compiler/llvm/llvm_mutex_unwind_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
compiler/llvm/llvm_unit_unwind_tests.blood
compiler/llvm/stack_cap_unwind_tests.blood
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/runtime/export_frame.blood 'fn export_frame() -> u32 { 2 }'
commit_all r37 edit-runtime-export-frame
check_select r37 "llvm move: runtime/export_frame.blood selects unwind, unit-rt, crash, stack-cap, hot-unwind, and mutex-unwind suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/crash_trace_tests.blood
compiler/llvm/llvm_hot_unwind_tests.blood
compiler/llvm/llvm_mutex_unwind_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
compiler/llvm/llvm_unit_unwind_tests.blood
compiler/llvm/stack_cap_unwind_tests.blood
EOF
put_file r37 compiler/llvm/objc/block.blood 'fn block() -> u32 { 2 }'
commit_all r37 edit-objc-block
check_select r37 "llvm objc block selects objc-ir and ffi-callback suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/objc_ir_tests.blood
EOF
put_file r37 compiler/llvm/objc/try.blood 'fn objc_try() -> u32 { 2 }'
commit_all r37 edit-objc-try
check_select r37 "llvm objc try selects only objc-ir suite" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/objc_ir_tests.blood
EOF
put_file r37 compiler/llvm/ffi/trampoline.blood 'fn trampoline() -> u32 { 2 }'
commit_all r37 edit-ffi-trampoline
check_select r37 "llvm ffi trampoline selects ffi-callback and trampoline suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_trampoline_tests.blood
EOF
put_file r37 compiler/llvm/unit/export.blood 'fn export() -> u32 { 2 }'
commit_all r37 edit-unit-export
check_select r37 "llvm unit export selects ffi-callback and unit suites via ancestor fold" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_unit_tests.blood
EOF
put_file r37 compiler/llvm/objc/objc_extra_tests.blood 'test "objc2" {}'
commit_all r37 edit-nested-llvm-test
check_select r37 "llvm nested test file edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/objc/objc_extra_tests.blood
EOF
put_file r37 compiler/llvm/tests.blood 'test "root2" {}'
commit_all r37 edit-llvm-root-tests
check_select r37 "llvm root tests.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/tests.blood
EOF
put_file r37 compiler/llvm/buf/tests.blood 'test "buf2" {}'
commit_all r37 edit-llvm-buf-tests
check_select r37 "llvm buf/tests.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/buf/tests.blood
EOF
put_file r37 compiler/llvm/buf/foo_test.blood 'test "foo2" {}'
commit_all r37 edit-llvm-buf-foo-test
check_select r37 "llvm buf/foo_test.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/buf/foo_test.blood
EOF
put_file r37 compiler/llvm/buf/foo_spec.blood 'test "foospec2" {}'
commit_all r37 edit-llvm-buf-foo-spec
check_select r37 "llvm buf/foo_spec.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/buf/foo_spec.blood
EOF
put_file r37 compiler/llvm/runtime/sub/thing.blood 'fn thing() -> u32 { 2 }'
commit_all r37 edit-llvm-nested-package
check_select r37 "llvm nested package.blood stops the ancestor walk" HEAD~1 HEAD 0 <<'EOF'
EOF
put_file r37 compiler/foo/bar/baz.blood 'fn baz() -> u32 { 2 }'
commit_all r37 edit-non-llvm-nested
check_select r37 "non-llvm folder does not invoke parent_base_leaf fold" HEAD~1 HEAD 0 <<'EOF'
EOF

# 38. Live drift guard: every compiler/eval/ test file referencing a top-level symbol
# defined in compiler/eval/interp_seq.blood is selected when interp_seq.blood changes.
r38_awk='
  {
    sub(/\r$/, "")
    while (sub(/^@[A-Za-z_][A-Za-z0-9_.]*(\([^)]*\))?[ \t]+/, "")) {}
    if (/^(pub|priv)[ \t]+/) sub(/^(pub|priv)[ \t]+/, "")
    if (/^(fn|struct|enum|const)[ \t]+/) {
      sub(/^(fn|struct|enum|const)[ \t]+/, "")
      if (match($0, /^[A-Za-z_][A-Za-z0-9_]*/)) print substr($0, RSTART, RLENGTH)
    }
  }
'
live_seq=$repo/compiler/eval/interp_seq.blood
if [ ! -f "$live_seq" ]; then
  printf 'FAIL: live drift guard missing compiler/eval/interp_seq.blood\n' >&2
  fail=$((fail + 1))
else
  r38_rc=0
  LC_ALL=C awk "$r38_awk" "$live_seq" > "$tmp/r38.syms.raw" || r38_rc=$?
  if [ "$r38_rc" -ne 0 ]; then
    printf 'FAIL: live drift guard awk symbol extraction failed on compiler/eval/interp_seq.blood (exit %s)\n' "$r38_rc" >&2
    fail=$((fail + 1))
  elif ! LC_ALL=C sort -u "$tmp/r38.syms.raw" > "$tmp/r38.syms"; then
    printf 'FAIL: live drift guard failed to sort extracted symbols from compiler/eval/interp_seq.blood\n' >&2
    fail=$((fail + 1))
  elif [ ! -s "$tmp/r38.syms" ]; then
    printf 'FAIL: live drift guard extracted no symbols from compiler/eval/interp_seq.blood\n' >&2
    fail=$((fail + 1))
  elif ! grep -qxF 'seq_index' "$tmp/r38.syms"; then
    printf 'FAIL: live drift guard extracted symbols missing seq_index from compiler/eval/interp_seq.blood\n' >&2
    fail=$((fail + 1))
  else
    r38_rc=0
    find "$repo/compiler/eval" -type f \( -name '*_tests.blood' -o -name '*_test.blood' -o -name '*_spec.blood' -o -name 'tests.blood' \) > "$tmp/r38.files.raw" || r38_rc=$?
    if [ "$r38_rc" -ne 0 ]; then
      printf 'FAIL: live drift guard find failed under compiler/eval (exit %s)\n' "$r38_rc" >&2
      fail=$((fail + 1))
    elif ! LC_ALL=C sort "$tmp/r38.files.raw" > "$tmp/r38.files"; then
      printf 'FAIL: live drift guard failed to sort compiler/eval test file list\n' >&2
      fail=$((fail + 1))
    elif [ ! -s "$tmp/r38.files" ]; then
      printf 'FAIL: live drift guard found no compiler/eval test files\n' >&2
      fail=$((fail + 1))
    else
      r38_rc=0
      R38_PREFIX="$repo/" find "$repo/compiler/eval" -type f \( -name '*_tests.blood' -o -name '*_test.blood' -o -name '*_spec.blood' -o -name 'tests.blood' \) -exec awk '
        BEGIN { prefix = ENVIRON["R38_PREFIX"] }
        FNR == NR { syms[$0] = 1; next }
        {
          if (FILENAME in seen) next
          line = $0
          sub(/^[ \t]+/, "", line)
          if (line ~ /^\/\//) next
          n = split(line, toks, /[^A-Za-z0-9_]+/)
          for (i = 1; i <= n; i++) {
            if (toks[i] in syms) {
              print substr(FILENAME, length(prefix) + 1)
              seen[FILENAME] = 1
              next
            }
          }
        }
      ' "$tmp/r38.syms" {} + > "$tmp/r38.callers.raw" || r38_rc=$?
      if [ "$r38_rc" -ne 0 ]; then
        printf 'FAIL: live drift guard awk caller scan failed under compiler/eval (exit %s)\n' "$r38_rc" >&2
        fail=$((fail + 1))
      elif ! LC_ALL=C sort -u "$tmp/r38.callers.raw" > "$tmp/r38.callers"; then
        printf 'FAIL: live drift guard failed to sort compiler/eval test callers\n' >&2
        fail=$((fail + 1))
      elif [ ! -s "$tmp/r38.callers" ]; then
        printf 'FAIL: live drift guard found no compiler/eval test callers of compiler/eval/interp_seq.blood\n' >&2
        fail=$((fail + 1))
      else
      init_repo r38
      mkdir -p "$tmp/r38/compiler/eval"
      put_file r38 compiler/eval/interp_seq.blood 'fn interp_seq() -> u32 { 1 }'
      while IFS= read -r tf; do
        rel=${tf#"$repo/"}
        put_file r38 "$rel" 'test "t" {}'
      done < "$tmp/r38.files"
      commit_all r38 base
      put_file r38 compiler/eval/interp_seq.blood 'pub fn interp_seq() -> u32 { 2 }'
      commit_all r38 edit-interp-seq
      rc=0
      (CDPATH='' cd -- "$tmp/r38" && "$test_sh" "$script" HEAD~1 HEAD) > "$tmp/r38.selected" 2> "$tmp/r38.err" || rc=$?
      LC_ALL=C sort -u "$tmp/r38.selected" > "$tmp/r38.selected.sorted"
      comm_rc=0
      comm -23 "$tmp/r38.callers" "$tmp/r38.selected.sorted" > "$tmp/r38.missing" || comm_rc=$?
      if [ "$rc" -ne 0 ]; then
        printf 'FAIL live drift guard: selector exit %s, want 0\n' "$rc" >&2
        sed 's/^/    /' "$tmp/r38.err" >&2
        fail=$((fail + 1))
      elif [ "$comm_rc" -ne 0 ]; then
        printf 'FAIL live drift guard: comm failed comparing callers against selected tests (exit %s)\n' "$comm_rc" >&2
        fail=$((fail + 1))
      elif [ -s "$tmp/r38.missing" ]; then
        printf 'FAIL live drift guard: compiler/eval/interp_seq.blood change misses referencing eval tests:\n' >&2
        sed 's/^/    /' "$tmp/r38.missing" >&2
        fail=$((fail + 1))
      else
        printf 'ok   live drift guard selects every compiler/eval test referencing compiler/eval/interp_seq.blood\n'
        pass=$((pass + 1))
      fi
      fi
    fi
  fi
fi

# 38b. Attribute-stripping unit check for the live drift guard symbol extractor.
cat > "$tmp/r38_attr_unit.blood" <<'EOF'
@inline pub fn f_inline() {}
@cfg(foo) @inline priv fn f_multi() {}
@align(16) pub struct S_attr {}
fn f_bare() {}
// @inline pub fn f_comment() {}
pub const C_plain: u64 = 1
EOF
r38_unit_rc=0
LC_ALL=C awk "$r38_awk" "$tmp/r38_attr_unit.blood" > "$tmp/r38.unit.raw" || r38_unit_rc=$?
if [ "$r38_unit_rc" -ne 0 ]; then
  printf 'FAIL: live drift guard attribute unit awk extraction failed (exit %s)\n' "$r38_unit_rc" >&2
  fail=$((fail + 1))
elif ! LC_ALL=C sort -u "$tmp/r38.unit.raw" > "$tmp/r38.unit.syms"; then
  printf 'FAIL: live drift guard attribute unit failed to sort extracted symbols\n' >&2
  fail=$((fail + 1))
else
  cat > "$tmp/r38.unit.want" <<'EOF'
C_plain
S_attr
f_bare
f_inline
f_multi
EOF
  if cmp -s "$tmp/r38.unit.syms" "$tmp/r38.unit.want"; then
    printf 'ok   live drift guard attribute unit strips leading attributes and keywords\n'
    pass=$((pass + 1))
  else
    printf 'FAIL: live drift guard attribute unit symbol mismatch\n' >&2
    sed 's/^/    /' "$tmp/r38.unit.syms" >&2
    fail=$((fail + 1))
  fi
fi

# 39. Production test_runner.blood is not treated as a test or host caller;
# editing it selects its *_tests sibling.
init_repo r39
put_file r39 compiler/eval/interp.blood 'fn interp() -> u32 { 1 }'
put_file r39 compiler/eval/interp_tests.blood 'test "i" {}'
put_file r39 compiler/eval/budget_tests.blood 'test "b" {}'
put_file r39 compiler/eval/interp_edges_tests.blood 'test "e" {}'
put_file r39 compiler/eval/test_runner.blood 'priv fn drive_copy_std(dir: str) {}
fn interp_test() -> u32 { drive_copy_std("d")? 1 }'
put_file r39 compiler/eval/test_runner_tests.blood 'test "t" {}'
commit_all r39 base
put_file r39 compiler/eval/test_runner.blood 'priv fn drive_copy_std(dir: str) {}
fn interp_test() -> u32 { drive_copy_std("d")? 2 }'
commit_all r39 edit
check_select r39 "test_runner.blood edit selects test_runner_tests.blood only" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/test_runner_tests.blood
EOF
put_file r39 compiler/eval/interp.blood 'fn interp() -> u32 { 2 }'
commit_all r39 edit-interp
check_select r39 "interp.blood edit never emits test_runner.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/budget_tests.blood
compiler/eval/interp_edges_tests.blood
compiler/eval/interp_tests.blood
EOF
put_file r39 compiler/eval/interp.blood 'fn interp() -> u32 { 3 }'
put_file r39 compiler/eval/test_runner.blood 'priv fn drive_copy_std(dir: str) {}
fn interp_test() -> u32 { drive_copy_std("d")? 3 }'
commit_all r39 edit-interp-with-test
check_select r39 "interp.blood with test_runner.blood edit never emits test_runner.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/budget_tests.blood
compiler/eval/interp_edges_tests.blood
compiler/eval/interp_tests.blood
compiler/eval/test_runner_tests.blood
EOF

# 40. Live manifest maps compiler/lint/rules/landmines.blood and pkg/verify/**/*.blood
# to compiler/lint/fake_test_tests.blood.
init_repo r40
put_file r40 tools/ci-host-test-inputs.tsv "$(cat "$repo/tools/ci-host-test-inputs.tsv")"
put_file r40 compiler/lint/fake_test_tests.blood 'test "f" {}'
put_file r40 compiler/lint/rules/landmines.blood 'fn landmines() -> u32 { 1 }'
put_file r40 pkg/verify/checks.blood 'fn checks() -> u32 { 1 }'
put_file r40 pkg/verify/sub/checks.blood 'fn nested_checks() -> u32 { 1 }'
commit_all r40 base
put_file r40 compiler/lint/rules/landmines.blood 'fn landmines() -> u32 { 2 }'
commit_all r40 edit-landmines
check_select r40 "host manifest: landmines.blood selects fake_test_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/fake_test_tests.blood
EOF
put_file r40 pkg/verify/checks.blood 'fn checks() -> u32 { 2 }'
commit_all r40 edit-verify-checks
check_select r40 "host manifest: pkg/verify/**/*.blood selects fake_test_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/fake_test_tests.blood
EOF
put_file r40 pkg/verify/sub/checks.blood 'fn nested_checks() -> u32 { 2 }'
commit_all r40 edit-verify-nested-checks
check_select r40 "host manifest: pkg/verify/**/*.blood matches nested subdirectories" HEAD~1 HEAD 0 <<'EOF'
compiler/lint/fake_test_tests.blood
EOF

# 41. LLVM frame-bounds production file edits select llvm_frame_bounds_tests.blood.
init_repo r41
put_file r41 compiler/llvm/llvm_frame_bounds_tests.blood 'test "fb" {}'
put_file r41 compiler/llvm/llvm_fn_emit_tests.blood 'test "fe" {}'
put_file r41 compiler/codegen/layout_tests.blood 'test "l" {}'
put_file r41 compiler/codegen/layout.blood 'fn layout() -> u32 { 1 }'
put_file r41 compiler/check/sig/type.blood 'fn type() -> u32 { 1 }'
put_file r41 compiler/asm/native/abi.blood 'fn abi() -> u32 { 1 }'
put_file r41 compiler/asm/native/frame.blood 'fn frame() -> u32 { 1 }'
put_file r41 compiler/asm/native/ffi.blood 'fn ffi() -> u32 { 1 }'
put_file r41 compiler/llvm/body/fn_emit.blood 'fn fn_emit() -> u32 { 1 }'
put_file r41 compiler/llvm/body/values.blood 'fn values() -> u32 { 1 }'
commit_all r41 base
for r41_path in \
  compiler/codegen/layout.blood \
  compiler/check/sig/type.blood \
  compiler/asm/native/abi.blood \
  compiler/asm/native/frame.blood \
  compiler/asm/native/ffi.blood \
  compiler/llvm/body/fn_emit.blood \
  compiler/llvm/body/values.blood
do
  put_file r41 "$r41_path" 'fn changed() -> u32 { 2 }'
  commit_all r41 "edit-$r41_path"
  case $r41_path in
    compiler/codegen/layout.blood)
      check_select r41 "llvm frame bounds: $r41_path selects layout and bounds suites" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/layout_tests.blood
compiler/llvm/llvm_frame_bounds_tests.blood
EOF
      ;;
    compiler/llvm/body/fn_emit.blood)
      check_select r41 "llvm frame bounds: $r41_path selects fn_emit and bounds suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_fn_emit_tests.blood
compiler/llvm/llvm_frame_bounds_tests.blood
EOF
      ;;
    *)
      check_select r41 "llvm frame bounds: $r41_path selects bounds suite" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_frame_bounds_tests.blood
EOF
      ;;
  esac
done

# 42. Non-test .blood edits under pkg/verify/ expand to every pkg/verify/ test file
# (test-only edits stay direct), and non-test .blood edits under std/sync/ also select
# pkg/verify/sync_linear_tests.blood without suppressing sibling tests or expanding pkg/verify/.
if git -C "$repo" ls-files --error-unmatch pkg/verify/sync_linear_tests.blood >/dev/null 2>&1; then
  printf 'ok   live sync_linear_tests.blood target is tracked\n'
  pass=$((pass + 1))
else
  printf 'FAIL: live sync_linear_tests.blood target is missing from tracked files\n' >&2
  fail=$((fail + 1))
fi
init_repo r42
put_file r42 pkg/verify/conc_models_tests.blood 'test "cm" {}'
put_file r42 pkg/verify/shrink_cursor_tests.blood 'test "sc" {}'
put_file r42 pkg/verify/sweep_tests.blood 'test "sw" {}'
put_file r42 pkg/verify/sync_linear_tests.blood 'test "sl" {}'
put_file r42 pkg/verify/verify_tests.blood 'test "v" {}'
put_file r42 pkg/verify/sub/nested_tests.blood 'test "n" {}'
put_file r42 pkg/verify/run.blood 'priv fn run_it() -> u32 { 1 }'
put_file r42 pkg/verify/shrink.blood 'fn shrink() -> u32 { 1 }'
put_file r42 pkg/verify/walk_models_tests.blood 'fn walk_helper() -> u32 { 1 }'
put_file r42 pkg/verify/package.blood 'package verify'
put_file r42 pkg/verify/sub/helper.blood 'fn h() -> u32 { 1 }'
put_file r42 pkg/verify/README.md 'doc 1'
put_file r42 std/sync/channel.blood 'fn ch() -> u32 { 1 }'
put_file r42 std/sync/channel_tests.blood 'test "ch" {}'
put_file r42 std/sync/sub/wait.blood 'fn w() -> u32 { 1 }'
put_file r42 std/other.blood 'fn o() -> u32 { 1 }'
put_file r42 std/other_tests.blood 'test "o" {}'
commit_all r42 base

put_file r42 pkg/verify/run.blood 'priv fn run_it() -> u32 { 2 }'
commit_all r42 edit-run
check_select r42 "pkg/verify/run.blood expands to all pkg/verify test files" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/conc_models_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/sub/nested_tests.blood
pkg/verify/sweep_tests.blood
pkg/verify/sync_linear_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_models_tests.blood
EOF

put_file r42 pkg/verify/shrink.blood 'fn shrink() -> u32 { 2 }'
commit_all r42 edit-shrink
check_select r42 "pkg/verify/shrink.blood expands to all pkg/verify test files" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/conc_models_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/sub/nested_tests.blood
pkg/verify/sweep_tests.blood
pkg/verify/sync_linear_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_models_tests.blood
EOF

put_file r42 pkg/verify/walk_models_tests.blood 'fn walk_helper() -> u32 { 2 }'
commit_all r42 edit-walks-helper
check_select r42 "pkg/verify/walk_models_tests.blood expands to all pkg/verify test files" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/conc_models_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/sub/nested_tests.blood
pkg/verify/sweep_tests.blood
pkg/verify/sync_linear_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_models_tests.blood
EOF

put_file r42 pkg/verify/package.blood 'package verify # 2'
commit_all r42 edit-verify-manifest
check_select r42 "pkg/verify/package.blood expands to all pkg/verify test files" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/conc_models_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/sub/nested_tests.blood
pkg/verify/sweep_tests.blood
pkg/verify/sync_linear_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_models_tests.blood
EOF

put_file r42 pkg/verify/sub/helper.blood 'fn h() -> u32 { 2 }'
commit_all r42 edit-verify-nested
check_select r42 "nested pkg/verify source expands to all pkg/verify test files" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/conc_models_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/sub/nested_tests.blood
pkg/verify/sweep_tests.blood
pkg/verify/sync_linear_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_models_tests.blood
EOF

put_file r42 pkg/verify/shrink_cursor_tests.blood 'test "sc2" {}'
commit_all r42 edit-verify-test-only
check_select r42 "test-only edit under pkg/verify stays direct" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/shrink_cursor_tests.blood
EOF

put_file r42 pkg/verify/README.md 'doc 2'
commit_all r42 edit-verify-readme
check_select r42 "non-.blood edit under pkg/verify selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

put_file r42 std/sync/channel.blood 'fn ch() -> u32 { 2 }'
commit_all r42 edit-sync-channel
check_select r42 "std/sync/channel.blood selects sibling test and sync_linear_tests.blood" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/sync_linear_tests.blood
std/sync/channel_tests.blood
EOF

put_file r42 std/sync/sub/wait.blood 'fn w() -> u32 { 2 }'
commit_all r42 edit-sync-nested
check_select r42 "nested std/sync source selects sync_linear_tests.blood" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/sync_linear_tests.blood
EOF

put_file r42 std/sync/channel_tests.blood 'test "ch2" {}'
commit_all r42 edit-sync-test-only
check_select r42 "test-only edit under std/sync does not select sync_linear_tests.blood" HEAD~1 HEAD 0 <<'EOF'
std/sync/channel_tests.blood
EOF

put_file r42 std/other.blood 'fn o() -> u32 { 2 }'
commit_all r42 edit-std-other
check_select r42 "unrelated std/ edit does not select sync_linear_tests.blood" HEAD~1 HEAD 0 <<'EOF'
std/other_tests.blood
EOF

# 42a. Editing std/tape/shrink.blood selects its sibling/ancestor tape suites plus the pkg/verify/
# shrinker suites without expanding unrelated pkg/verify/ tests; test-only edits stay direct.
for shrink_target in \
  pkg/verify/shrink_cursor_tests.blood \
  pkg/verify/verify_tests.blood \
  pkg/verify/internal_tests.blood \
  pkg/verify/walk_tests.blood \
  pkg/verify/pbt_tests.blood; do
  if git -C "$repo" ls-files --error-unmatch "$shrink_target" >/dev/null 2>&1; then
    printf 'ok   live %s target is tracked\n' "$shrink_target"
    pass=$((pass + 1))
  else
    printf 'FAIL: live %s target is missing from tracked files\n' "$shrink_target" >&2
    fail=$((fail + 1))
  fi
done
init_repo r42_tape
put_file r42_tape std/tape/shrink.blood 'fn s() -> u32 { 1 }'
put_file r42_tape std/tape/shrink_tests.blood 'test "st" {}'
put_file r42_tape std/tape_tests.blood 'test "tt" {}'
put_file r42_tape pkg/verify/shrink_cursor_tests.blood 'test "sc" {}'
put_file r42_tape pkg/verify/verify_tests.blood 'test "vt" {}'
put_file r42_tape pkg/verify/internal_tests.blood 'test "it" {}'
put_file r42_tape pkg/verify/walk_tests.blood 'test "wt" {}'
put_file r42_tape pkg/verify/pbt_tests.blood 'test "pt" {}'
put_file r42_tape pkg/verify/conc_models_tests.blood 'test "cm" {}'
commit_all r42_tape base

put_file r42_tape std/tape/shrink.blood 'fn s() -> u32 { 2 }'
commit_all r42_tape edit-tape-shrink
check_select r42_tape "std/tape/shrink.blood selects tape and pkg/verify shrinker suites" HEAD~1 HEAD 0 <<'EOF'
pkg/verify/internal_tests.blood
pkg/verify/pbt_tests.blood
pkg/verify/shrink_cursor_tests.blood
pkg/verify/verify_tests.blood
pkg/verify/walk_tests.blood
std/tape/shrink_tests.blood
std/tape_tests.blood
EOF

put_file r42_tape std/tape/shrink_tests.blood 'test "st2" {}'
commit_all r42_tape edit-tape-shrink-test
check_select r42_tape "std/tape/shrink_tests.blood stays direct" HEAD~1 HEAD 0 <<'EOF'
std/tape/shrink_tests.blood
EOF

# 42b. Editing each scalpel subject selects scalpel_tests.blood without suppressing sibling tests;
# the guide arm keeps its targets; unrelated compiler/drive files do not select scalpel_tests.blood.
init_repo r44
put_file r44 compiler/drive/scalpel_tests.blood 'test "s" {}'
put_file r44 compiler/drive/lint/cache_tests.blood 'test "c" {}'
put_file r44 compiler/drive/lint/lint_tests.blood 'test "l" {}'
put_file r44 compiler/drive/cli_tests.blood 'test "cli" {}'
put_file r44 compiler/drive/other_tests.blood 'test "o" {}'
put_file r44 compiler/drive/scalpel_cli.blood 'fn scalpel_cli() -> u32 { 1 }'
put_file r44 compiler/drive/terminal.blood 'fn terminal() -> u32 { 1 }'
put_file r44 compiler/drive/test_run/receipt.blood 'fn receipt() -> u32 { 1 }'
put_file r44 compiler/drive/test_run/exec/core.blood 'fn core() -> u32 { 1 }'
put_file r44 compiler/drive/packages/cli/authority.blood 'fn authority() -> u32 { 1 }'
put_file r44 compiler/drive/qv2/evidence.blood 'fn evidence() -> u32 { 1 }'
put_file r44 compiler/drive/cli_guide.blood 'fn cli_guide() -> u32 { 1 }'
put_file r44 compiler/drive/lint/cache.blood 'fn cache() -> u32 { 1 }'
put_file r44 compiler/drive/other.blood 'fn other() -> u32 { 1 }'
commit_all r44 base
for r44_subject in compiler/drive/scalpel_cli.blood compiler/drive/terminal.blood compiler/drive/test_run/receipt.blood compiler/drive/test_run/exec/core.blood compiler/drive/packages/cli/authority.blood compiler/drive/qv2/evidence.blood; do
  put_file r44 "$r44_subject" 'fn changed() -> u32 { 2 }'
  commit_all r44 "edit $r44_subject"
  check_select r44 "$r44_subject selects scalpel_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/scalpel_tests.blood
EOF
done
put_file r44 compiler/drive/lint/cache.blood 'fn cache() -> u32 { 2 }'
commit_all r44 edit-cache
check_select r44 "lint/cache.blood selects cache_tests, lint_tests and scalpel_tests with expanded=0" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/lint/cache_tests.blood
compiler/drive/lint/lint_tests.blood
compiler/drive/scalpel_tests.blood
EOF
put_file r44 compiler/drive/other.blood 'fn other() -> u32 { 2 }'
commit_all r44 edit-other
check_select r44 "unrelated compiler/drive file does not select scalpel_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/other_tests.blood
EOF
put_file r44 compiler/drive/cli_guide.blood 'fn cli_guide() -> u32 { 2 }'
commit_all r44 edit-cli-guide
check_select r44 "cli_guide.blood selects cli_tests and scalpel_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/cli_tests.blood
compiler/drive/scalpel_tests.blood
EOF

# 43. Live selector path guard: every non-exclusion `case` source pattern and `pick` target
# in the per-file `case $f in and case $cf in` block of tools/ci-select-compiler-tests.sh must exist in the
# live tracked tree (the separate hot_sizes_tests.blood pick is checked in #45 below).
r43_rc=0
git -C "$repo" ls-files > "$tmp/r43.tracked" || r43_rc=$?
if [ "$r43_rc" -ne 0 ] || [ ! -s "$tmp/r43.tracked" ]; then
  printf 'FAIL: live selector path guard could not list tracked files (exit %s)\n' "$r43_rc" >&2
  fail=$((fail + 1))
else
  r43_awk='
    function odd_trailing_bs(s,   i, n) {
      n = 0
      for (i = length(s); i >= 1 && substr(s, i, 1) == "\\"; i--) n++
      return (n % 2) == 1
    }
    function safe_root_line(s,   i) { for (i = 1; i <= length(s); i++) if (index("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._/- \t", substr(s, i, 1)) == 0) return 0; return 1 }
    function safe_cov_pat(s,   i) { for (i = 1; i <= length(s); i++) if (index("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._/-*?[]!", substr(s, i, 1)) == 0) return 0; return 1 }
    function count_kw(s, kw,   n, rest, re, endi, last) {
      n = 0
      rest = s
      re = "(^|[ \t;&|()<>])" kw "([ \t;&|()<>]|$)"
      while (match(rest, re)) {
        n++
        endi = RSTART + RLENGTH - 1
        last = substr(rest, endi, 1)
        if (index(" \t;&|()<>", last) > 0 && endi > 1) rest = substr(rest, endi)
        else break
      }
      return n
    }
    function strip_comment(s, prev_sep,   i, ch, dq, sq, esc) {
      dq = 0
      sq = 0
      esc = 0
      for (i = 1; i <= length(s); i++) {
        ch = substr(s, i, 1)
        if (esc) { esc = 0; prev_sep = 0; continue }
        if (!sq && ch == "\\") { esc = 1; prev_sep = 0; continue }
        if (!sq && ch == "\"") { dq = !dq; prev_sep = 0; continue }
        if (!dq && ch == "\047") { sq = !sq; prev_sep = 0; continue }
        if (!dq && !sq && ch == "#" && prev_sep) {
          return substr(s, 1, i - 1)
        }
        prev_sep = (!dq && !sq && index(" \t;&|()<>", ch) > 0)
      }
      return s
    }
    function glob_re(p,   re, i, ch, j, cls) {
      re = "^"
      for (i = 1; i <= length(p); i++) {
        ch = substr(p, i, 1)
        if (ch == "*") re = re ".*"
        else if (ch == "?") re = re "."
        else if (ch == "[") {
          j = index(substr(p, i + 1), "]")
          if (j > 1) {
            cls = substr(p, i + 1, j - 1)
            if (cls != "!" && substr(cls, 1, 1) != "^" && index(cls, "\\") == 0 && index(cls, "[:") == 0 && index(cls, "[.") == 0 && index(cls, "[=") == 0) {
              if (substr(cls, 1, 1) == "!") cls = "^" substr(cls, 2)
              re = re "[" cls "]"
              i += j
            } else re = re "\\["
          } else re = re "\\["
        }
        else if (index("\\^$.|+(){}", ch) > 0) re = re "\\" ch
        else re = re ch
      }
      return re "$"
    }
    function bad_bracket(p,   i, n, j, cls, c, k, prev_end) {
      n = length(p)
      i = 1
      while (i <= n) {
        if (substr(p, i, 1) != "[") { i++; continue }
        j = index(substr(p, i + 1), "]")
        if (j == 0) return 0
        cls = substr(p, i + 1, j - 1)
        if (cls == "" || cls == "!" || substr(cls, 1, 1) == "^" || index(cls, "\\") > 0 || index(cls, "[:") > 0 || index(cls, "[.") > 0 || index(cls, "[=") > 0) return 1
        c = cls
        if (substr(c, 1, 1) == "!") c = substr(c, 2)
        prev_end = 0
        for (k = 1; k <= length(c); k++) {
          if (k > 1 && k < length(c) && substr(c, k, 1) == "-") {
            if (prev_end == k - 1) return 1
            if (substr(c, k - 1, 1) > substr(c, k + 1, 1)) return 1
            prev_end = k + 1
            k++
          }
        }
        i += j + 1
      }
      return 0
    }
    function has_glob(p) {
      return index(p, "*") > 0 || index(p, "?") > 0 || index(p, "[") > 0
    }
    function split_roots(   n, i) {
      n = split(roots_str, rparts, /[ \t]+/)
      nroots = 0
      for (i = 1; i <= n; i++) {
        if (rparts[i] != "") {
          nroots++
          roots[nroots] = rparts[i]
        }
      }
    }
    function in_scope(p,   r, root) {
      for (r = 1; r <= nroots; r++) {
        root = roots[r]
        if (p == root || substr(p, 1, length(root) + 1) == root "/") return 1
      }
      return 0
    }
    function is_covered(p,   k) {
      for (k = 1; k <= ncov; k++) {
        if (!has_glob(cov[k])) {
          if (p == cov[k]) return 1
        } else if (p ~ glob_re(cov[k])) return 1
      }
      return 0
    }
    function replace_all(s, needle, repl,   out, idx) {
      out = ""
      while ((idx = index(s, needle)) > 0) {
        out = out substr(s, 1, idx - 1) repl
        s = substr(s, idx + length(needle))
      }
      return out s
    }
    function bad(msg) {
      print msg > "/dev/stderr"
      errors++
    }
    function check_pick(target, lineNo) {
      checked++
      if (index(target, "$") > 0) {
        bad(lineNo ": " target " (unexpanded loop variable)")
        return
      }
      if (target !~ /\.blood$/) {
        bad(lineNo ": " target " (pick target is not a .blood file)")
        return
      }
      if (!in_scope(target)) {
        bad(lineNo ": " target " (pick target outside selector roots)")
        return
      }
      if (!(target in tracked)) {
        bad(lineNo ": " target)
        return
      }
      if (is_covered(target)) {
        bad(lineNo ": " target " (pick target is shadowed by covered())")
      }
    }
    FNR == NR { tracked[$0] = 1; next }
    {
      raw_code = strip_comment($0, !(in_roots && roots_str != "" && roots_str !~ /[ \t]$/))
      code = raw_code
      sub(/[ \t]+$/, "", code)
      if (!inblock) {
        if (!incov && !saw_set && code ~ /^set -- /) {
          saw_set = 1
          cont = odd_trailing_bs(raw_code)
          if (cont) line = substr(raw_code, 1, length(raw_code) - 1)
          else line = code
          sub(/^set -- /, "", line)
          if (!safe_root_line(line)) {
            bad(FNR ": unsupported syntax in set -- root list")
            in_roots = 0
            next
          }
          roots_str = line
          if (cont) in_roots = 1
          else split_roots()
          next
        } else if (in_roots) {
          cont = odd_trailing_bs(raw_code)
          if (cont) line = substr(raw_code, 1, length(raw_code) - 1)
          else line = code
          if (!safe_root_line(line)) {
            bad(FNR ": unsupported syntax in set -- root list")
            in_roots = 0
            next
          }
          roots_str = roots_str line
          if (!cont) {
            in_roots = 0
            split_roots()
          }
          next
        }
        if (!incov) {
          if (code ~ /^[ \t]*covered\(\)[ \t]*\{[ \t]*$/) {
            incov = 1
            next
          }
        } else {
          if (code ~ /^[ \t]*$/) next
          if (code ~ /^[ \t]*\}[ \t]*$/) {
            incov = 0
            next
          }
          if (code ~ /\\$/) {
            bad(FNR ": unsupported line continuation in covered()")
            next
          }
          if (code ~ /^[ \t]*(case \$1 in|esac|return 1)[ \t]*$/) next
          if (code ~ /^[^()]+\)[ \t]*return 0[ \t]*;;[ \t]*$/) {
            line = code
            pos = index(line, ")")
            if (pos > 0) {
              pats = substr(line, 1, pos - 1)
              sub(/^[ \t]+/, "", pats)
              sub(/[ \t]+$/, "", pats)
              if (pats == "") {
                bad(FNR ": empty pattern in covered()")
                next
              }
              n = split(pats, cparts, "|")
              for (k = 1; k <= n; k++) {
                pat = cparts[k]
                sub(/^[ \t]+/, "", pat)
                sub(/[ \t]+$/, "", pat)
                if (pat == "") {
                  bad(FNR ": empty alternative in covered()")
                  continue
                }
                if (bad_bracket(pat)) {
                  bad(FNR ": unsupported bracket expression in covered(): " pat)
                  continue
                }
                if (!safe_cov_pat(pat)) {
                  bad(FNR ": unsupported syntax in covered(): " pat)
                  continue
                }
                ncov++
                cov[ncov] = pat
              }
            }
            next
          }
          bad(FNR ": unsupported line in covered()")
          next
        }
        if (code == "  expanded=0") { saw_expanded = 1; next }
        if (saw_expanded && code == "  case $f in") {
          inblock = 1
          nested_case = 0
          saw_block = 1
          next
        }
        if (code == "  if is_test_file \"$cf\"; then continue; fi") { saw_cf = 1; next }
        if (saw_cf && code == "  case $cf in") {
          inblock = 2
          nested_case = 0
          saw_cf_block = 1
          cf_cont = ""
          next
        }
        next
      }
      if (code ~ /^[ \t]*$/) {
        if (inblock == 2 && cf_cont != "") {
          bad(FNR ": unterminated line continuation before blank/comment line in case $cf block")
          cf_cont = ""
        }
        next
      }
      if (code == "  esac" && nested_case == 0) {
        if (inblock == 2 && cf_cont != "") {
          bad(FNR ": unterminated line continuation in case $cf block")
          cf_cont = ""
        }
        inblock = 0
        saw_expanded = 0
        saw_cf = 0
        next
      }
      if (code ~ /(^|[ \t;&|()<>])(case|esac)([ \t;&|()<>]|$)/) {
        bad(FNR ": unsupported nested or inline case/esac in selector case block")
        nested_case += count_kw(code, "case") - count_kw(code, "esac")
        if (nested_case < 0) nested_case = 0
        next
      }
      if (code ~ /;;[ \t]*[^ \t]/) {
        bad(FNR ": unsupported trailing code after ;; in selector case block")
        next
      }
      if (code ~ /^[ \t]*\(/) {
        bad(FNR ": unsupported parenthesized arm or subshell in selector case block")
        next
      }
      if (inblock == 2 && odd_trailing_bs(raw_code)) {
        part = raw_code
        sub(/\\$/, "", part)
        sub(/^[ \t]+/, "", part)
        sub(/[ \t]+$/, "", part)
        cf_cont = (cf_cont == "" ? part : cf_cont " " part)
        next
      }
      if (inblock == 2 && cf_cont != "") {
        sub(/^[ \t]+/, "", code)
        code = cf_cont " " code
        cf_cont = ""
      }
      if (code ~ /\\$/) {
        bad(FNR ": unsupported line continuation in selector case block")
        next
      }
      if (code ~ /^[ \t]*for([ \t]|$)/) {
        if (loopvar != "" || code !~ /^[ \t]*for[ \t]+_[A-Za-z0-9_]+[ \t]+in[ \t]+[^;|&()]+;[ \t]*do[ \t]*$/) {
          bad(FNR ": unsupported for loop syntax in selector case block")
          next
        }
        line = code
        sub(/^[ \t]*for[ \t]+/, "", line)
        loopvar = line
        sub(/[ \t]+in[ \t].*/, "", loopvar)
        sub(/[ \t]+$/, "", loopvar)
        looplist = line
        sub(/^[^ \t]+[ \t]+in[ \t]+/, "", looplist)
        sub(/;[ \t]*do[ \t]*$/, "", looplist)
        sub(/^[ \t]+/, "", looplist)
        sub(/[ \t]+$/, "", looplist)
        if (looplist ~ /^[ \t]*$/) {
          bad(FNR ": unsupported for loop syntax in selector case block")
          loopvar = ""
          looplist = ""
          next
        }
        next
      }
      if (code ~ /^[ \t]*done[ \t]*$/ || code ~ /^[ \t]*done[ \t]*;;[ \t]*$/) {
        if (loopvar == "") {
          bad(FNR ": unmatched done in selector case block")
        } else {
          loopvar = ""
          looplist = ""
        }
        next
      }
      if (code ~ /^[ \t]*;;[ \t]*$/) next
      arm_pats = ""
      arm_body = ""
      have_arm = 0
      rest = code
      pos = index(code, ")")
      lp = index(code, "(")
      if (pos > 0 && (lp == 0 || lp > pos)) {
        arm_pats = substr(code, 1, pos - 1)
        sub(/^[ \t]+/, "", arm_pats)
        sub(/[ \t]+$/, "", arm_pats)
        arm_body = substr(code, pos + 1)
        sub(/^[ \t]+/, "", arm_body)
        sub(/[ \t]+$/, "", arm_body)
        have_arm = 1
        rest = arm_body
      }
      rem = ""
      while (match(rest, /(^|[ \t;&|()<>])pick "[^"]*"/)) {
        lead = substr(rest, RSTART, 1)
        if (lead == "p") plen = 0
        else plen = 1
        nxt = substr(rest, RSTART + RLENGTH, 1)
        if (nxt != "" && index(" \t;&|()<>", nxt) == 0) {
          rem = rem substr(rest, 1, RSTART + RLENGTH - 1)
          rest = substr(rest, RSTART + RLENGTH)
          continue
        }
        rem = rem substr(rest, 1, RSTART - 1) " "
        token = substr(rest, RSTART + plen, RLENGTH - plen)
        target = token
        sub(/^pick "/, "", target)
        sub(/"$/, "", target)
        if (loopvar != "") {
          needle = "$" "{" loopvar "}"
          if (index(target, needle) > 0) {
            n = split(looplist, words, /[ \t]+/)
            for (k = 1; k <= n; k++) {
              if (words[k] != "") check_pick(replace_all(target, needle, words[k]), FNR)
            }
            rest = substr(rest, RSTART + RLENGTH)
            continue
          }
        }
        check_pick(target, FNR)
        rest = substr(rest, RSTART + RLENGTH)
      }
      rem = rem rest
      if (rem ~ /(^|[ \t;&|()<>])done([ \t;&|()<>]|$)/) {
        bad(FNR ": unsupported inline done in selector case block")
        next
      }
      if (rem ~ /(^|[ \t;&|()<>])pick([ \t;&|()<>]|$)/) {
        bad(FNR ": unsupported pick syntax (expected double-quoted pick \"...\")")
      }
      if (have_arm) {
        if (arm_body ~ /^;;$/) next
        if (arm_pats ~ /^[ \t]*$/) next
        n = split(arm_pats, parts, "|")
        for (k = 1; k <= n; k++) {
          pat = parts[k]
          sub(/^[ \t]+/, "", pat)
          sub(/[ \t]+$/, "", pat)
          if (pat == "") continue
          checked++
          if (has_glob(pat)) {
            if (bad_bracket(pat)) {
              bad(FNR ": unsupported bracket expression: " pat)
              continue
            }
            re = glob_re(pat)
            found = 0
            for (t in tracked) {
              if (in_scope(t) && (t ~ /\.blood$/) && (t ~ re)) { found = 1; break }
            }
            if (!found) bad(FNR ": " pat)
          } else if (!in_scope(pat) || pat !~ /\.blood$/ || !(pat in tracked)) {
            bad(FNR ": " pat)
          }
        }
      }
    }
    END {
      if (nroots == 0) bad("0: could not extract selector root set from script")
      if (ncov == 0) bad("0: could not extract covered() patterns from script")
      if (incov != 0) bad("0: unterminated covered() function")
      if (saw_block == 0) bad("0: could not locate selector case block in script")
      if (require_cf && saw_cf_block == 0) bad("0: could not locate case $cf block in script")
      if (inblock != 0) bad("0: unterminated selector case block")
      if (loopvar != "") bad("0: unterminated for loop in selector case block")
      if (checked == 0) bad("0: selector case block matched zero arms or picks")
      if (errors > 0) exit 1
      print checked
    }
  '
  r43_rc=0
  LC_ALL=C awk -v require_cf=1 "$r43_awk" "$tmp/r43.tracked" "$script" > "$tmp/r43.count" 2> "$tmp/r43.err" || r43_rc=$?
  r43_count=$(cat "$tmp/r43.count")
  if [ "$r43_rc" -ne 0 ]; then
    printf 'FAIL: live selector path guard found stale selector paths or pick targets:\n' >&2
    sed 's/^/    /' "$tmp/r43.err" >&2
    fail=$((fail + 1))
  elif [ -z "$r43_count" ] || [ "$r43_count" -le 0 ]; then
    printf 'FAIL: live selector path guard checked zero selector patterns or pick targets\n' >&2
    fail=$((fail + 1))
  else
    printf 'ok   live selector path guard checked %s source patterns and pick targets against tracked files\n' "$r43_count"
    pass=$((pass + 1))
  fi
  cat > "$tmp/r43.mini_tracked" <<'EOF'
compiler/a.blood
compiler/docs/README.md
compiler/query/q_tests.blood
compiler/ok_tests.blood
other/x.blood
EOF
  cat > "$tmp/r43.mini_bad" <<'EOF'
set -- compiler # other
covered() {
  case $1 in
    compiler/query/* | compiler/query2/*) return 0 ;;
  esac
  return 1
}
  expanded=0
  case $f in
    compiler/missing.blood) : ;;
    compiler/docs/*) : ;;
    compiler/a.blood) pick "other/x.blood" ;;
    compiler/a.blood) pick "compiler/query/q_tests.blood" ;;
    for _x in a; do pick "compiler/ok_tests.blood"; done
    pick compiler/ok_tests.blood
    compiler/[]) : ;;
    compiler/[!]) : ;;
    compiler/[^]) pick "compiler/ok_tests.blood" ;;
    compiler/[\]) pick "compiler/ok_tests.blood" ;;
    compiler/[[:alpha:]]) : ;;
    compiler/[z-a]) : ;;
    compiler/a.blood \
    compiler/a.blood) pick compiler/ok_tests.blood; pick "compiler/ok_tests.blood" ;;
    compiler/a.blood) pick 'compiler/ok_tests.blood'; pick "compiler/ok_tests.blood" ;;
    compiler/a.blood) pick  "compiler/ok_tests.blood"; pick "compiler/ok_tests.blood" ;;
    compiler/a.blood) pick "compiler/ok_tests.blood"x ;;
    compiler/a.blood)pick compiler/ok_tests.blood ;;
      compiler/missing2.blood) pick "compiler/ok_tests.blood" ;;
      for _x in a; do for _y in b; do
      for _x in a; do
      for _y in b; do
      done
      done
    (compiler/missing_p.blood) pick "compiler/ok_tests.blood" ;;
    compiler/a.blood) pick "compiler/ok_tests.blood" ;; compiler/missing_t.blood) : ;;
    case $target_os in
  esac
    compiler/after_nested.blood) : ;;
    compiler/a.blood) pick "compiler/ok_tests.blood" ;; # done pick "compiler/missing3.blood"
    compiler/zz*) ;; # excluded
    compiler/[+--0-5].blood) : ;;
  esac
  if is_test_file "$cf"; then continue; fi
  case $cf in
    compiler/a.blood|\
    compiler/cf_missing.blood)
      pick \
        "compiler/cf_missing_tests.blood"
      ;;
  esac
EOF
  cat > "$tmp/r43.mini_want" <<'EOF'
10: compiler/missing.blood
11: compiler/docs/*
12: other/x.blood (pick target outside selector roots)
13: compiler/query/q_tests.blood (pick target is shadowed by covered())
14: unsupported for loop syntax in selector case block
15: unsupported pick syntax (expected double-quoted pick "...")
16: unsupported bracket expression: compiler/[]
17: unsupported bracket expression: compiler/[!]
18: unsupported bracket expression: compiler/[^]
19: unsupported bracket expression: compiler/[\]
20: unsupported bracket expression: compiler/[[:alpha:]]
21: unsupported bracket expression: compiler/[z-a]
22: unsupported line continuation in selector case block
23: unsupported pick syntax (expected double-quoted pick "...")
24: unsupported pick syntax (expected double-quoted pick "...")
25: unsupported pick syntax (expected double-quoted pick "...")
26: unsupported pick syntax (expected double-quoted pick "...")
27: unsupported pick syntax (expected double-quoted pick "...")
28: compiler/missing2.blood
29: unsupported for loop syntax in selector case block
31: unsupported for loop syntax in selector case block
33: unmatched done in selector case block
34: unsupported parenthesized arm or subshell in selector case block
35: unsupported trailing code after ;; in selector case block
36: unsupported nested or inline case/esac in selector case block
37: unsupported nested or inline case/esac in selector case block
38: compiler/after_nested.blood
41: compiler/[+--0-5].blood
46: compiler/cf_missing.blood
48: compiler/cf_missing_tests.blood
EOF
  r43_neg_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.mini_bad" > "$tmp/r43.mini_out" 2> "$tmp/r43.mini_err" || r43_neg_rc=$?
  r43_neg_ok=1
  if [ "$r43_neg_rc" -ne 1 ]; then
    printf 'FAIL: live selector path guard self-test exited %s (want 1)\n' "$r43_neg_rc" >&2
    r43_neg_ok=0
  fi
  if ! diff -u "$tmp/r43.mini_want" "$tmp/r43.mini_err" > "$tmp/r43.mini_diff"; then
    printf 'FAIL: live selector path guard self-test stderr mismatch:\n' >&2
    sed 's/^/    /' "$tmp/r43.mini_diff" >&2
    r43_neg_ok=0
  fi
  if [ "$r43_neg_ok" -eq 0 ]; then
    sed 's/^/    /' "$tmp/r43.mini_err" >&2
    fail=$((fail + 1))
  else
    printf 'ok   live selector path guard self-test rejects invalid selector constructs\n'
    pass=$((pass + 1))
  fi
  cat > "$tmp/r43.mini_cov" <<'EOF'
set -- compiler
covered() {
  case $1 in
    compiler/query/*) return 0 ;;
    compiler/"query"/*) return 0 ;;
    compiler/[^q]/*) return 0 ;;
    compiler/query/*)
      return 0 ;;
    compiler/a/*) return 0 ;; compiler/b/*) return 0 ;;
    compiler/[[:alpha:]]k_tests.blood) return 0 ;;
    (compiler/c/*) return 0 ;;
    compiler/`printf ok`_tests.blood) return 0 ;;
    compiler/'q'/*) return 0 ;;
    compiler/q\/*) return 0 ;;
    compiler/$q/*) return 0 ;;
        ) return 0 ;;
    compiler/[+---z]/*) return 0 ;;
  esac
  return 1
}
  expanded=0
  case $f in
    compiler/a.blood) : ;;
  esac
EOF
  cat > "$tmp/r43.cov_want" <<'EOF'
5: unsupported syntax in covered(): compiler/"query"/*
6: unsupported bracket expression in covered(): compiler/[^q]/*
7: unsupported line in covered()
8: unsupported line in covered()
9: unsupported line in covered()
10: unsupported bracket expression in covered(): compiler/[[:alpha:]]k_tests.blood
11: unsupported line in covered()
12: unsupported syntax in covered(): compiler/`printf ok`_tests.blood
13: unsupported syntax in covered(): compiler/'q'/*
14: unsupported syntax in covered(): compiler/q\/*
15: unsupported syntax in covered(): compiler/$q/*
16: empty pattern in covered()
17: unsupported bracket expression in covered(): compiler/[+---z]/*
EOF
  r43_cov_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.mini_cov" > "$tmp/r43.cov_out" 2> "$tmp/r43.cov_err" || r43_cov_rc=$?
  r43_cov_ok=1
  if [ "$r43_cov_rc" -ne 1 ]; then
    printf 'FAIL: live selector path guard covered() self-test exited %s (want 1)\n' "$r43_cov_rc" >&2
    r43_cov_ok=0
  fi
  if ! diff -u "$tmp/r43.cov_want" "$tmp/r43.cov_err" > "$tmp/r43.cov_diff"; then
    printf 'FAIL: live selector path guard covered() self-test stderr mismatch:\n' >&2
    sed 's/^/    /' "$tmp/r43.cov_diff" >&2
    r43_cov_ok=0
  fi
  if [ "$r43_cov_ok" -eq 0 ]; then
    sed 's/^/    /' "$tmp/r43.cov_err" >&2
    fail=$((fail + 1))
  else
    printf 'ok   live selector path guard self-test rejects invalid covered() forms\n'
    pass=$((pass + 1))
  fi
  r43_nocf_rc=0
  LC_ALL=C awk -v require_cf=1 "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.mini_cov" >/dev/null 2>"$tmp/r43.nocf_err" || r43_nocf_rc=$?
  if [ "$r43_nocf_rc" -eq 1 ] && grep -qF 'could not locate case $cf block' "$tmp/r43.nocf_err"; then
    printf 'ok   live selector path guard self-test requires case $cf block when require_cf=1\n'
    pass=$((pass + 1))
  else
    printf 'FAIL: live selector path guard require_cf=1 self-test failed (rc=%s)\n' "$r43_nocf_rc" >&2
    cat "$tmp/r43.nocf_err" >&2
    fail=$((fail + 1))
  fi
  r43_roots_ok=1
  r43_roots_n=0
  for r43_line in 'set -- compiler \ ' 'set -- compiler \\' 'set -- compiler \ # note' 'set -- compiler\\\' "set -- compiler ; : other" "set -- compiler 'x other y'"; do
    r43_roots_n=$((r43_roots_n + 1))
    {
      printf '%s\n' "$r43_line"
      printf '%s\n' ': other'
      printf '%s\n' 'covered() {'
      printf '%s\n' '  case $1 in'
      printf '%s\n' '    compiler/query/*) return 0 ;;'
      printf '%s\n' '  esac'
      printf '%s\n' '  return 1'
      printf '%s\n' '}'
      printf '%s\n' '  expanded=0'
      printf '%s\n' '  case $f in'
      printf '%s\n' '    other/x.blood) pick "other/x.blood" ;;'
      printf '%s\n' '  esac'
    } > "$tmp/r43.roots$r43_roots_n"
    r43_rc=0
    LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
    if [ "$r43_rc" -ne 1 ] || ! grep -q 'unsupported syntax in set -- root list' "$tmp/r43.roots_err"; then
      printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
      sed 's/^/    /' "$tmp/r43.roots_err" >&2
      r43_roots_ok=0
    fi
  done
  r43_roots_n=$((r43_roots_n + 1))
  {
    printf '%s\n' 'set -- compiler \'
    printf '%s\n' '  pkg \\'
    printf '%s\n' ': other'
    printf '%s\n' 'covered() {'
    printf '%s\n' '  case $1 in'
    printf '%s\n' '    compiler/query/*) return 0 ;;'
    printf '%s\n' '  esac'
    printf '%s\n' '  return 1'
    printf '%s\n' '}'
    printf '%s\n' '  expanded=0'
    printf '%s\n' '  case $f in'
    printf '%s\n' '    other/x.blood) pick "other/x.blood" ;;'
    printf '%s\n' '  esac'
  } > "$tmp/r43.roots$r43_roots_n"
  r43_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
  if [ "$r43_rc" -ne 1 ] || ! grep -q 'unsupported syntax in set -- root list' "$tmp/r43.roots_err"; then
    printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
    sed 's/^/    /' "$tmp/r43.roots_err" >&2
    r43_roots_ok=0
  fi
  r43_roots_n=$((r43_roots_n + 1))
  {
    printf '%s\n' 'set -- compiler\'
    printf '%s\n' 'other'
    printf '%s\n' 'covered() {'
    printf '%s\n' '  case $1 in'
    printf '%s\n' '    compiler/query/*) return 0 ;;'
    printf '%s\n' '  esac'
    printf '%s\n' '  return 1'
    printf '%s\n' '}'
    printf '%s\n' '  expanded=0'
    printf '%s\n' '  case $f in'
    printf '%s\n' '    compiler/a.blood) pick "compiler/ok_tests.blood" ;;'
    printf '%s\n' '  esac'
  } > "$tmp/r43.roots$r43_roots_n"
  r43_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
  cat > "$tmp/r43.roots8_want" <<'EOF'
11: compiler/ok_tests.blood (pick target outside selector roots)
11: compiler/a.blood
EOF
  r43_roots8_ok=0
  if [ "$r43_rc" -eq 1 ] && diff -u "$tmp/r43.roots8_want" "$tmp/r43.roots_err" > "$tmp/r43.roots8_diff"; then
    r43_roots8_ok=1
  fi
  if [ "$r43_roots8_ok" -eq 0 ]; then
    printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
    sed 's/^/    /' "$tmp/r43.roots_err" >&2
    if [ -s "$tmp/r43.roots8_diff" ]; then sed 's/^/    /' "$tmp/r43.roots8_diff" >&2; fi
    r43_roots_ok=0
  fi
  r43_roots_n=$((r43_roots_n + 1))
  {
    printf '%s\n' 'set -- compiler\'
    printf '%s\n' '#other'
    printf '%s\n' 'covered() {'
    printf '%s\n' '  case $1 in'
    printf '%s\n' '    compiler/query/*) return 0 ;;'
    printf '%s\n' '  esac'
    printf '%s\n' '  return 1'
    printf '%s\n' '}'
    printf '%s\n' '  expanded=0'
    printf '%s\n' '  case $f in'
    printf '%s\n' '    compiler/a.blood) pick "compiler/ok_tests.blood" ;;'
    printf '%s\n' '  esac'
  } > "$tmp/r43.roots$r43_roots_n"
  r43_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
  if [ "$r43_rc" -ne 1 ] || ! grep -Fq 'unsupported syntax in set -- root list' "$tmp/r43.roots_err"; then
    printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
    sed 's/^/    /' "$tmp/r43.roots_err" >&2
    r43_roots_ok=0
  fi
  r43_roots_n=$((r43_roots_n + 1))
  {
    printf '%s\n' 'set -- compiler\'
    printf '%s\n' '\'
    printf '%s\n' '#other'
    printf '%s\n' 'covered() {'
    printf '%s\n' '  case $1 in'
    printf '%s\n' '    compiler/query/*) return 0 ;;'
    printf '%s\n' '  esac'
    printf '%s\n' '  return 1'
    printf '%s\n' '}'
    printf '%s\n' '  expanded=0'
    printf '%s\n' '  case $f in'
    printf '%s\n' '    compiler/a.blood) pick "compiler/ok_tests.blood" ;;'
    printf '%s\n' '  esac'
  } > "$tmp/r43.roots$r43_roots_n"
  r43_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
  if [ "$r43_rc" -ne 1 ] || ! grep -Fq 'unsupported syntax in set -- root list' "$tmp/r43.roots_err"; then
    printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
    sed 's/^/    /' "$tmp/r43.roots_err" >&2
    r43_roots_ok=0
  fi
  r43_roots_n=$((r43_roots_n + 1))
  {
    printf '%s\n' 'set -- compiler \'
    printf '%s\n' '  other\'
    printf '%s\n' '# note'
    printf '%s\n' 'covered() {'
    printf '%s\n' '  case $1 in'
    printf '%s\n' '    compiler/query/*) return 0 ;;'
    printf '%s\n' '  esac'
    printf '%s\n' '  return 1'
    printf '%s\n' '}'
    printf '%s\n' '  expanded=0'
    printf '%s\n' '  case $f in'
    printf '%s\n' '    compiler/a.blood) pick "compiler/ok_tests.blood" ;;'
    printf '%s\n' '  esac'
  } > "$tmp/r43.roots$r43_roots_n"
  r43_rc=0
  LC_ALL=C awk "$r43_awk" "$tmp/r43.mini_tracked" "$tmp/r43.roots$r43_roots_n" > "$tmp/r43.roots_out" 2> "$tmp/r43.roots_err" || r43_rc=$?
  if [ "$r43_rc" -ne 1 ] || ! grep -Fq 'unsupported syntax in set -- root list' "$tmp/r43.roots_err"; then
    printf 'FAIL: live selector path guard set -- root self-test #%s exited %s\n' "$r43_roots_n" "$r43_rc" >&2
    sed 's/^/    /' "$tmp/r43.roots_err" >&2
    r43_roots_ok=0
  fi
  if [ "$r43_roots_ok" -eq 0 ]; then
    fail=$((fail + 1))
  else
    printf 'ok   live selector path guard self-test rejects malformed set -- root lists\n'
    pass=$((pass + 1))
  fi
fi

# 44. Full-prefix expansion for compiler/own/ and compiler/prove/ (excluding covered strict_tests.blood).
init_repo r44
put_file r44 compiler/own/sig/foo.blood "fn f() -> u32 { 1 }"
put_file r44 compiler/own/strict_tests.blood 'test "strict" {}'
put_file r44 compiler/own/own_fuzz_tests.blood 'test "fuzz" {}'
put_file r44 compiler/own/flow/bar_tests.blood 'test "bar" {}'
put_file r44 compiler/own/README.md "doc 1"
put_file r44 compiler/prove/kernel/step.blood "fn k() -> u32 { 1 }"
put_file r44 compiler/prove/domain_tests.blood 'test "dom" {}'
put_file r44 compiler/prove/bir/verify_tests.blood 'test "ver" {}'
put_file r44 compiler/check/other_tests.blood 'test "other" {}'
commit_all r44 base

put_file r44 compiler/own/sig/foo.blood "fn f() -> u32 { 2 }"
commit_all r44 edit-own
check_select r44 "compiler/own/ edit expands all uncovered compiler/own/ tests only" HEAD~1 HEAD 0 <<'EOF'
compiler/own/flow/bar_tests.blood
compiler/own/own_fuzz_tests.blood
EOF

put_file r44 compiler/prove/kernel/step.blood "fn k() -> u32 { 2 }"
commit_all r44 edit-prove
check_select r44 "compiler/prove/ edit expands all compiler/prove/ tests only" HEAD~1 HEAD 0 <<'EOF'
compiler/prove/bir/verify_tests.blood
compiler/prove/domain_tests.blood
EOF

put_file r44 compiler/own/README.md "doc 2"
commit_all r44 edit-own-doc
check_select r44 "non-.blood edit under compiler/own/ selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

put_file r44 compiler/prove/domain_tests.blood 'test "dom2" {}'
commit_all r44 edit-prove-test
check_select r44 "compiler/prove/ test-file edit expands full prefix (matching std/crypto/)" HEAD~1 HEAD 0 <<'EOF'
compiler/prove/bir/verify_tests.blood
compiler/prove/domain_tests.blood
EOF

# 44b. Incremental cache-key property tests and warm-vs-cold differential suites on non-test
# .blood edits to cache-key, shard, object-cache, build-product, checkout, close, and test-verdict
# modules (without shadowing existing per-file case arms such as replay.blood).
inc_shared_paths='
  compiler/emit/object_receipt.blood
  compiler/emit/cc_digest.blood
  compiler/emit/cc/objcache.blood
  compiler/emit/frozen_ctx.blood
  compiler/emit/unit_ir_cache.blood
  compiler/emit/unit_ir_cache/scan.blood
  compiler/emit/direct/bucket/cache.blood
  compiler/emit/direct/bucket/buf_facts.blood
  compiler/emit/direct/leaves.blood
  compiler/emit/direct/leaves/plan.blood
  compiler/emit/direct/leaves/select.blood
  compiler/emit/std_archive.blood
  compiler/emit/std_archive/filter.blood
  compiler/query/closed_bundle.blood
'
inc_prop_paths='
  compiler/emit/cc/ir.blood
  compiler/emit/direct/bucket/global_buf.blood
  compiler/emit/dev/projection.blood
  compiler/emit/types.blood
  compiler/emit/glue.blood
  compiler/bir/symbol_id.blood
'
inc_driver_paths='
  compiler/emit/direct/receipt.blood
  compiler/emit/direct/receipt/compile.blood
  compiler/emit/direct/publish.blood
  compiler/emit/build.blood
  compiler/emit/std_archive/build.blood
  compiler/drive/build/product/model.blood
  compiler/drive/test_run/verdicts.blood
  compiler/drive/test_run/graph.blood
  compiler/drive/session/checkout/read.blood
  compiler/query/close.blood
  compiler/query/close/graph.blood
'
inc_live_failed=0
for inc_target in \
  compiler/emit/cache_key_prop_tests.blood \
  compiler/drive/build/ref_swap_tests.blood \
  compiler/drive/build/incremental_diff_tests.blood \
  compiler/emit/shard/plan/deps.blood \
  compiler/drive/test_run/replay.blood \
  $inc_shared_paths $inc_prop_paths $inc_driver_paths; do
  if git -C "$repo" ls-files --error-unmatch "$inc_target" >/dev/null 2>&1; then
    pass=$((pass + 1))
  else
    printf 'FAIL: live incremental selector path missing from tracked files: %s\n' "$inc_target" >&2
    fail=$((fail + 1))
    inc_live_failed=1
  fi
done
if [ "$inc_live_failed" -eq 0 ]; then
  printf 'ok   live incremental selector paths checked\n'
fi

init_repo r_inc
put_file r_inc compiler/emit/cache_key_prop_tests.blood 'test "ck" {}'
put_file r_inc compiler/drive/build/ref_swap_tests.blood 'test "rs" {}'
put_file r_inc compiler/drive/build/incremental_diff_tests.blood 'test "id" {}'
put_file r_inc compiler/emit/shard/plan/deps.blood 'fn f() -> u32 { 1 }'
put_file r_inc compiler/emit/shard/plan/deps_tests.blood 'test "dt" {}'
put_file r_inc compiler/drive/test_run/replay.blood 'fn f() -> u32 { 1 }'
put_file r_inc compiler/drive/qv2/staged_tests.blood 'test "st" {}'
put_file r_inc compiler/drive/test_run/concurrent_tests.blood 'test "ct" {}'
put_file r_inc compiler/print/print.blood 'fn f() -> u32 { 1 }'
for inc_path in $inc_shared_paths $inc_prop_paths $inc_driver_paths; do
  put_file r_inc "$inc_path" 'fn f() -> u32 { 1 }'
done
commit_all r_inc base

put_file r_inc compiler/emit/shard/plan/deps.blood 'fn f() -> u32 { 2 }'
commit_all r_inc edit-shard-deps
check_select r_inc "shard/plan/deps.blood selects cache_key_prop, ref_swap, and incremental_diff" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/incremental_diff_tests.blood
compiler/drive/build/ref_swap_tests.blood
compiler/emit/cache_key_prop_tests.blood
compiler/emit/shard/plan/deps_tests.blood
EOF

for inc_path in $inc_shared_paths; do
  put_file r_inc "$inc_path" 'fn f() -> u32 { 2 }'
  commit_all r_inc "edit-$inc_path"
  check_select r_inc "$inc_path selects all three incremental suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/incremental_diff_tests.blood
compiler/drive/build/ref_swap_tests.blood
compiler/emit/cache_key_prop_tests.blood
EOF
done

for inc_path in $inc_prop_paths; do
  put_file r_inc "$inc_path" 'fn f() -> u32 { 2 }'
  commit_all r_inc "edit-$inc_path"
  check_select r_inc "$inc_path selects cache_key_prop only" HEAD~1 HEAD 0 <<'EOF'
compiler/emit/cache_key_prop_tests.blood
EOF
done

for inc_path in $inc_driver_paths; do
  put_file r_inc "$inc_path" 'fn f() -> u32 { 2 }'
  commit_all r_inc "edit-$inc_path"
  check_select r_inc "$inc_path selects ref_swap and incremental_diff" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/incremental_diff_tests.blood
compiler/drive/build/ref_swap_tests.blood
EOF
done

put_file r_inc compiler/drive/test_run/replay.blood 'fn f() -> u32 { 2 }'
commit_all r_inc edit-replay
check_select r_inc "test_run/replay.blood keeps existing arm and adds ref_swap and incremental_diff" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/incremental_diff_tests.blood
compiler/drive/build/ref_swap_tests.blood
compiler/drive/qv2/staged_tests.blood
compiler/drive/test_run/concurrent_tests.blood
EOF

put_file r_inc compiler/emit/shard/plan/deps_tests.blood 'test "dt2" {}'
commit_all r_inc edit-shard-test-only
check_select r_inc "test-only edit under emit/shard/ stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/emit/shard/plan/deps_tests.blood
EOF

put_file r_inc compiler/print/print.blood 'fn f() -> u32 { 2 }'
commit_all r_inc edit-unrelated
check_select r_inc "unrelated compiler/print/ edit does not select incremental suites" HEAD~1 HEAD 0 <<'EOF'
EOF

# Shared ThinLTO partition digest and linker-proof tests follow cc.blood and link_proof/prove.blood
# without shadowing sibling cc_tests.blood / link_proof_tests.blood selection.
if git -C "$repo" ls-files --error-unmatch \
  compiler/emit/thinlto_partition_tests.blood >/dev/null 2>&1; then
  printf 'ok   live thinlto_partition_tests.blood target is tracked\n'
  pass=$((pass + 1))
else
  printf 'FAIL: live thinlto_partition_tests.blood target is missing from tracked files\n' >&2
  fail=$((fail + 1))
fi

init_repo r_thinlto
put_file r_thinlto compiler/emit/thinlto_partition_tests.blood 'test "tp" {}'
put_file r_thinlto compiler/emit/cc.blood 'fn cc() -> u32 { 1 }'
put_file r_thinlto compiler/emit/cc_tests.blood 'test "cc" {}'
put_file r_thinlto compiler/emit/link_proof/prove.blood 'fn pr() -> u32 { 1 }'
put_file r_thinlto compiler/emit/link_proof_tests.blood 'test "lp" {}'
put_file r_thinlto compiler/print/print.blood 'fn p() -> u32 { 1 }'
commit_all r_thinlto base

put_file r_thinlto compiler/emit/cc.blood 'fn cc() -> u32 { 2 }'
commit_all r_thinlto edit-cc
check_select r_thinlto "cc.blood selects cc_tests and thinlto_partition_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/emit/cc_tests.blood
compiler/emit/thinlto_partition_tests.blood
EOF

put_file r_thinlto compiler/emit/link_proof/prove.blood 'fn pr() -> u32 { 2 }'
commit_all r_thinlto edit-prove
check_select r_thinlto \
  "link_proof/prove.blood selects link_proof_tests and thinlto_partition_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/emit/link_proof_tests.blood
compiler/emit/thinlto_partition_tests.blood
EOF

put_file r_thinlto compiler/print/print.blood 'fn p() -> u32 { 2 }'
commit_all r_thinlto edit-unrelated
check_select r_thinlto "unrelated edit skips thinlto_partition_tests" HEAD~1 HEAD 0 <<'EOF'
EOF

# 45. compiler/codegen/hot_sizes_tests.blood selection on non-test .blood edits under
# compiler/, std/, and pkg/core/ (without shadowing existing case arms).
if git -C "$repo" ls-files --error-unmatch compiler/codegen/hot_sizes_tests.blood >/dev/null 2>&1; then
  printf 'ok   live hot_sizes_tests.blood target is tracked\n'
  pass=$((pass + 1))
else
  printf 'FAIL: live hot_sizes_tests.blood target is missing from tracked files\n' >&2
  fail=$((fail + 1))
fi

init_repo r45
put_file r45 compiler/codegen/hot_sizes_tests.blood 'test "sizes" {}'
put_file r45 compiler/codegen/layout.blood 'fn layout() -> u32 { 1 }'
put_file r45 compiler/llvm/llvm_frame_bounds_tests.blood 'test "fb" {}'
put_file r45 compiler/bir/types.blood 'fn t() -> u32 { 1 }'
put_file r45 compiler/bir/bir_tests.blood 'test "bir" {}'
put_file r45 compiler/bir/README.md 'doc 1'
put_file r45 compiler/eval/value.blood 'fn v() -> u32 { 1 }'
put_file r45 compiler/eval/test_runner.blood 'fn it() -> u32 { 1 }'
put_file r45 compiler/eval/interp_tests.blood 'test "interp" {}'
put_file r45 compiler/query/schema.blood 'fn q() -> u32 { 1 }'
put_file r45 compiler/query/schema_tests.blood 'test "q" {}'
put_file r45 std/meta/nodes.blood 'fn n() -> u32 { 1 }'
put_file r45 pkg/core/query.blood 'fn r() -> u32 { 1 }'
put_file r45 pkg/core/contract_tests.blood 'test "c" {}'
put_file r45 pkg/core/README.md 'doc 1'
put_file r45 pkg/tls/foo.blood 'fn tls() -> u32 { 1 }'
put_file r45 pkg/tls/foo_tests.blood 'test "tls" {}'
commit_all r45 base

put_file r45 compiler/bir/types.blood 'fn t() -> u32 { 2 }'
commit_all r45 edit-bir-types
check_select r45 "compiler/bir/types.blood selects bir_tests and hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/bir/bir_tests.blood
compiler/codegen/hot_sizes_tests.blood
EOF

put_file r45 compiler/codegen/layout.blood 'fn layout() -> u32 { 2 }'
commit_all r45 edit-layout
check_select r45 "compiler/codegen/layout.blood keeps llvm_frame_bounds_tests and adds hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
compiler/llvm/llvm_frame_bounds_tests.blood
EOF

put_file r45 compiler/eval/value.blood 'fn v() -> u32 { 2 }'
commit_all r45 edit-eval-value
check_select r45 "compiler/eval/value.blood keeps interp_tests and adds hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
compiler/eval/interp_tests.blood
EOF

put_file r45 compiler/eval/test_runner.blood 'fn it() -> u32 { 2 }'
commit_all r45 edit-eval-interp-test-src
check_select r45 "non-test compiler/eval/test_runner.blood selects hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
EOF

put_file r45 compiler/query/schema.blood 'fn q() -> u32 { 2 }'
commit_all r45 edit-query-schema
check_select r45 "compiler/query/schema.blood selects hot_sizes_tests while keeping query tests covered" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
EOF

put_file r45 std/meta/nodes.blood 'fn n() -> u32 { 2 }'
commit_all r45 edit-std-meta
check_select r45 "std/meta/nodes.blood selects hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
EOF

put_file r45 pkg/core/query.blood 'fn r() -> u32 { 2 }'
commit_all r45 edit-pkg-core
check_select r45 "pkg/core/query.blood selects hot_sizes_tests without selecting pkg/core tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
EOF

put_file r45 compiler/bir/bir_tests.blood 'test "bir2" {}'
commit_all r45 edit-bir-test-only
check_select r45 "test-only edit under compiler/ does not select hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/bir/bir_tests.blood
EOF

put_file r45 pkg/core/contract_tests.blood 'test "c2" {}'
commit_all r45 edit-pkg-core-test-only
check_select r45 "test-only edit under pkg/core/ selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

put_file r45 compiler/bir/README.md 'doc 2'
put_file r45 pkg/core/README.md 'doc 2'
commit_all r45 edit-docs-only
check_select r45 "non-.blood edits under compiler/ and pkg/core/ select nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

put_file r45 pkg/tls/foo.blood 'fn tls() -> u32 { 2 }'
commit_all r45 edit-pkg-tls
check_select r45 "pkg/tls/ edit does not select hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
pkg/tls/foo_tests.blood
EOF

r45_quoted_src=$(printf 'pkg/core/caf\303\251.blood')
put_file r45 "$r45_quoted_src" 'fn q() -> u32 { 1 }'
commit_all r45 add-quoted-pkg-core-src
check_select r45 "quoted non-ASCII pkg/core/ source selects hot_sizes_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/codegen/hot_sizes_tests.blood
EOF

r45_quoted_test=$(printf 'pkg/core/caf\303\251_tests.blood')
put_file r45 "$r45_quoted_test" 'test "qt" {}'
commit_all r45 add-quoted-pkg-core-test
check_select r45 "quoted non-ASCII pkg/core/ test file selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

# 45b. compiler/drive/qv2/import.blood selects both import_source_tests.blood and import_tests.blood.
init_repo r45b
put_file r45b compiler/drive/qv2/import.blood 'fn imp() -> u32 { 1 }'
put_file r45b compiler/drive/qv2/import_tests.blood 'test "it" {}'
put_file r45b compiler/drive/qv2/import_source_tests.blood 'test "ist" {}'
commit_all r45b base
put_file r45b compiler/drive/qv2/import.blood 'fn imp() -> u32 { 2 }'
commit_all r45b edit-import
check_select r45b "compiler/drive/qv2/import.blood selects import_source_tests and import_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/qv2/import_source_tests.blood
compiler/drive/qv2/import_tests.blood
EOF

# 46. Sanitizer and runtime IR shard (`unit_rt_ir`) emitters select compiler/llvm/llvm_sanitizer_tests.blood.
init_repo r46
put_file r46 compiler/llvm/llvm_sanitizer_tests.blood 'test "san" {}'
put_file r46 compiler/llvm/llvm_crash_unwind.blood 'fn u() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_rt_prelude.blood 'fn p() -> u32 { 1 }'
put_file r46 compiler/llvm/runtime/sigs.blood 'fn s() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_type_glue/enums_closures_runtime.blood 'fn e() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_unit_rt.blood 'fn r() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_unit.blood 'fn un() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_body.blood 'fn b() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_unit/decls.blood 'fn d() -> u32 { 1 }'
put_file r46 compiler/llvm/llvm_unit_input.blood 'fn ui() -> u32 { 1 }'
put_file r46 compiler/codegen/sanitizer.blood 'fn cs() -> u32 { 1 }'
put_file r46 compiler/codegen/unit_input.blood 'fn cui() -> u32 { 1 }'
commit_all r46 base

for rt_src in \
  compiler/llvm/llvm_crash_unwind.blood \
  compiler/llvm/llvm_rt_prelude.blood \
  compiler/llvm/runtime/sigs.blood \
  compiler/llvm/llvm_type_glue/enums_closures_runtime.blood \
  compiler/llvm/llvm_unit_rt.blood \
  compiler/llvm/llvm_unit.blood \
  compiler/llvm/llvm_body.blood \
  compiler/llvm/llvm_unit/decls.blood \
  compiler/llvm/llvm_unit_input.blood \
  compiler/codegen/sanitizer.blood \
  compiler/codegen/unit_input.blood
do
  put_file r46 "$rt_src" 'fn changed() -> u32 { 2 }'
  commit_all r46 "edit-$rt_src"
  check_select r46 "$rt_src selects compiler/llvm/llvm_sanitizer_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_sanitizer_tests.blood
EOF
done
for ui_test in \
  compiler/llvm/clmul_x86_tests.blood \
  compiler/llvm/ffi_callback_tests.blood \
  compiler/llvm/llvm_consts_tests.blood \
  compiler/llvm/llvm_r2_ssot_tests.blood \
  compiler/llvm/llvm_rt_sigs_tests.blood \
  compiler/llvm/llvm_unit_input_tests.blood \
  compiler/llvm/llvm_unit_keys_tests.blood \
  compiler/llvm/llvm_unit_rt_tests.blood \
  compiler/llvm/llvm_unit_tests.blood \
  compiler/prove/verify_bir_unit_leaves_tests.blood
do
  put_file r46 "$ui_test" 'test "ui" {}'
done
commit_all r46 add-unit-input-suites
put_file r46 compiler/codegen/unit_input.blood 'fn changed2() -> u32 { 3 }'
commit_all r46 edit-codegen-unit-input
check_select r46 "compiler/codegen/unit_input.blood selects moved unit-input suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/clmul_x86_tests.blood
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_consts_tests.blood
compiler/llvm/llvm_r2_ssot_tests.blood
compiler/llvm/llvm_rt_sigs_tests.blood
compiler/llvm/llvm_sanitizer_tests.blood
compiler/llvm/llvm_unit_input_tests.blood
compiler/llvm/llvm_unit_keys_tests.blood
compiler/llvm/llvm_unit_rt_tests.blood
compiler/llvm/llvm_unit_tests.blood
compiler/prove/verify_bir_unit_leaves_tests.blood
EOF

# 47. Editing nominal_instances.blood, nominal.blood, plan_unit/refs_types.blood, or types.blood
# selects nominal, generic-recursive e2e, and cdylib header suites.
init_repo r47
put_file r47 compiler/link/nominal_instances.blood 'fn ni() -> u32 { 1 }'
put_file r47 compiler/link/nominal.blood 'fn nom() -> u32 { 1 }'
put_file r47 compiler/link/nominal_tests.blood 'test "nt" {}'
put_file r47 compiler/link/nominal_handoff_tests.blood 'test "nh" {}'
put_file r47 compiler/link/nominal_pipeline_tests.blood 'test "np" {}'
put_file r47 compiler/link/plan_unit/refs_types.blood 'fn rt() -> u32 { 1 }'
put_file r47 compiler/link/plan_unit_tests.blood 'test "pu" {}'
put_file r47 compiler/link/plan_nominal_tests.blood 'test "pn" {}'
put_file r47 compiler/link/types.blood 'fn ty() -> u32 { 1 }'
put_file r47 compiler/link/types_tests.blood 'test "tt" {}'
put_file r47 compiler/link/const_handoff_tests.blood 'test "ch" {}'
put_file r47 compiler/link/link_tests.blood 'test "lt" {}'
put_file r47 compiler/drive/generic_recursive_e2e_tests.blood 'test "gr" {}'
put_file r47 compiler/emit/cdylib_header_tests.blood 'test "cd" {}'
commit_all r47 base
put_file r47 compiler/link/nominal_instances.blood 'fn ni() -> u32 { 2 }'
commit_all r47 edit-ni
check_select r47 "nominal_instances.blood selects nominal, recursive e2e, and cdylib header suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/generic_recursive_e2e_tests.blood
compiler/emit/cdylib_header_tests.blood
compiler/link/link_tests.blood
compiler/link/nominal_handoff_tests.blood
compiler/link/nominal_pipeline_tests.blood
compiler/link/nominal_tests.blood
EOF
put_file r47 compiler/link/nominal.blood 'fn nom() -> u32 { 2 }'
commit_all r47 edit-nom
check_select r47 "nominal.blood selects nominal, recursive e2e, and cdylib header suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/generic_recursive_e2e_tests.blood
compiler/emit/cdylib_header_tests.blood
compiler/link/link_tests.blood
compiler/link/nominal_handoff_tests.blood
compiler/link/nominal_pipeline_tests.blood
compiler/link/nominal_tests.blood
EOF
put_file r47 compiler/link/plan_unit/refs_types.blood 'fn rt() -> u32 { 2 }'
commit_all r47 edit-rt
check_select r47 "plan_unit/refs_types.blood selects plan, nominal, recursive e2e, and cdylib header suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/generic_recursive_e2e_tests.blood
compiler/emit/cdylib_header_tests.blood
compiler/link/nominal_tests.blood
compiler/link/plan_nominal_tests.blood
compiler/link/plan_unit_tests.blood
EOF
put_file r47 compiler/link/types.blood 'fn ty() -> u32 { 2 }'
commit_all r47 edit-types
check_select r47 "types.blood selects types, nominal, const_handoff, recursive e2e, and cdylib header suites" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/generic_recursive_e2e_tests.blood
compiler/emit/cdylib_header_tests.blood
compiler/link/const_handoff_tests.blood
compiler/link/link_tests.blood
compiler/link/nominal_tests.blood
compiler/link/types_tests.blood
EOF

# 48. Editing compiler/bir/layout_hash* selects downstream repr_layout and cache_key suites,
# and editing compiler/llvm/runtime/{sigs,needs}.blood selects llvm_r2_ssot_tests.blood.
init_repo r48
put_file r48 compiler/bir/layout_hash.blood 'fn lh() -> u32 { 1 }'
put_file r48 compiler/bir/layout_hash/encode.blood 'fn enc() -> u32 { 1 }'
put_file r48 compiler/bir/layout_hash_tests.blood 'test "lh" {}'
put_file r48 compiler/bir/symbol_id_tests.blood 'test "si" {}'
put_file r48 compiler/emit/cache_key_prop_tests.blood 'test "ck" {}'
put_file r48 compiler/link/repr_layout_tests.blood 'test "lr" {}'
put_file r48 compiler/llvm/repr_layout_tests.blood 'test "vr" {}'
put_file r48 compiler/llvm/runtime/needs.blood 'fn nd() -> u32 { 1 }'
put_file r48 compiler/llvm/runtime/sigs.blood 'fn sg() -> u32 { 1 }'
put_file r48 compiler/llvm/llvm_r2_ssot_tests.blood 'test "r2" {}'
put_file r48 compiler/llvm/llvm_rt_sigs_tests.blood 'test "rs" {}'
put_file r48 compiler/llvm/llvm_sanitizer_tests.blood 'test "sn" {}'
commit_all r48 base
for lh_src in compiler/bir/layout_hash.blood compiler/bir/layout_hash/encode.blood; do
  put_file r48 "$lh_src" 'fn changed() -> u32 { 2 }'
  commit_all r48 "edit-$lh_src"
  check_select r48 "$lh_src selects layout_hash, symbol_id, repr_layout, and cache_key suites" HEAD~1 HEAD 0 <<'EOF'
compiler/bir/layout_hash_tests.blood
compiler/bir/symbol_id_tests.blood
compiler/emit/cache_key_prop_tests.blood
compiler/link/repr_layout_tests.blood
compiler/llvm/repr_layout_tests.blood
EOF
done
for rt_src in compiler/llvm/runtime/needs.blood compiler/llvm/runtime/sigs.blood; do
  put_file r48 "$rt_src" 'fn changed() -> u32 { 2 }'
  commit_all r48 "edit-$rt_src"
  check_select r48 "$rt_src selects rt_sigs, r2_ssot, and sanitizer suites" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_r2_ssot_tests.blood
compiler/llvm/llvm_rt_sigs_tests.blood
compiler/llvm/llvm_sanitizer_tests.blood
EOF
done

# Editing compiler/codegen/runtime_sigs.blood selects its sibling suite and 7
# selected cross-directory caller suites without expanding; an unrelated codegen file does not.
init_repo r_codegen_runtime_sigs
put_file r_codegen_runtime_sigs compiler/codegen/runtime_sigs.blood 'fn rs() -> u32 { 1 }'
put_file r_codegen_runtime_sigs compiler/codegen/other.blood 'fn ot() -> u32 { 1 }'
put_file r_codegen_runtime_sigs compiler/check/sig_node_tests.blood 'test "sn" {}'
put_file r_codegen_runtime_sigs compiler/codegen/runtime_sigs_tests.blood 'test "rs" {}'
put_file r_codegen_runtime_sigs compiler/llvm/ffi_callback_tests.blood 'test "fc" {}'
put_file r_codegen_runtime_sigs compiler/llvm/llvm_r2_ssot_tests.blood 'test "r2" {}'
put_file r_codegen_runtime_sigs compiler/llvm/llvm_rt_sigs_tests.blood 'test "rt" {}'
put_file r_codegen_runtime_sigs compiler/llvm/llvm_sanitizer_tests.blood 'test "sa" {}'
put_file r_codegen_runtime_sigs compiler/llvm/llvm_unit_tests.blood 'test "lu" {}'
put_file r_codegen_runtime_sigs compiler/resolve/items_more_tests.blood 'test "im" {}'
commit_all r_codegen_runtime_sigs base
put_file r_codegen_runtime_sigs compiler/codegen/runtime_sigs.blood 'fn rs() -> u32 { 2 }'
commit_all r_codegen_runtime_sigs edit-runtime-sigs
check_select r_codegen_runtime_sigs \
  "compiler/codegen/runtime_sigs.blood selects sibling and caller suites" HEAD~1 HEAD 0 <<'EOF'
compiler/check/sig_node_tests.blood
compiler/codegen/runtime_sigs_tests.blood
compiler/llvm/ffi_callback_tests.blood
compiler/llvm/llvm_r2_ssot_tests.blood
compiler/llvm/llvm_rt_sigs_tests.blood
compiler/llvm/llvm_sanitizer_tests.blood
compiler/llvm/llvm_unit_tests.blood
compiler/resolve/items_more_tests.blood
EOF
put_file r_codegen_runtime_sigs compiler/codegen/other.blood 'fn ot() -> u32 { 2 }'
commit_all r_codegen_runtime_sigs edit-other
check_select r_codegen_runtime_sigs "compiler/codegen/other.blood selects nothing" \
  HEAD~1 HEAD 0 <<'EOF'
EOF

# 49. Editing compiler/eval/plan.blood, compiler/eval/plan/types.blood,
# compiler/query/stage/sig.blood, or compiler/query/stage/expand.blood selects
# derive_phantom_discard_e2e_tests.blood.
init_repo r49
put_file r49 compiler/eval/plan.blood 'fn pl() -> u32 { 1 }'
put_file r49 compiler/eval/plan/types.blood 'fn pt() -> u32 { 1 }'
put_file r49 compiler/eval/plan/effects.blood 'fn pe() -> u32 { 1 }'
put_file r49 compiler/eval/plan/nodes.blood 'fn pn() -> u32 { 1 }'
put_file r49 compiler/eval/plan_tests.blood 'test "p" {}'
put_file r49 compiler/eval/plan_type_tests.blood 'test "pt" {}'
put_file r49 compiler/eval/plan_effect_tests.blood 'test "pe" {}'
put_file r49 compiler/eval/plan_nodes_tests.blood 'test "pn" {}'
put_file r49 compiler/eval/plan_nodes_more_tests.blood 'test "pnm" {}'
put_file r49 compiler/query/stage/sig.blood 'fn sg() -> u32 { 1 }'
put_file r49 compiler/query/stage/expand.blood 'fn ex() -> u32 { 1 }'
put_file r49 compiler/drive/derive_phantom_discard_e2e_tests.blood 'test "dp" {}'
commit_all r49 base
put_file r49 compiler/eval/plan.blood 'fn changed() -> u32 { 2 }'
commit_all r49 edit-plan
check_select r49 "compiler/eval/plan.blood selects plan_tests and derive_phantom_discard_e2e_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/derive_phantom_discard_e2e_tests.blood
compiler/eval/plan_tests.blood
EOF
put_file r49 compiler/eval/plan/types.blood 'fn changed() -> u32 { 2 }'
commit_all r49 edit-plan-types
check_select r49 "compiler/eval/plan/types.blood selects plan_tests, plan_type_tests, and derive_phantom_discard_e2e_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/derive_phantom_discard_e2e_tests.blood
compiler/eval/plan_tests.blood
compiler/eval/plan_type_tests.blood
EOF
put_file r49 compiler/eval/plan/effects.blood 'fn changed() -> u32 { 2 }'
commit_all r49 edit-plan-effects
check_select r49 "compiler/eval/plan/effects.blood selects plan_effect_tests and plan_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/plan_effect_tests.blood
compiler/eval/plan_tests.blood
EOF
put_file r49 compiler/eval/plan/nodes.blood 'fn changed() -> u32 { 2 }'
commit_all r49 edit-plan-nodes
check_select r49 "compiler/eval/plan/nodes.blood selects plan_nodes_more_tests, plan_nodes_tests, and plan_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/plan_nodes_more_tests.blood
compiler/eval/plan_nodes_tests.blood
compiler/eval/plan_tests.blood
EOF
for qs_src in compiler/query/stage/sig.blood compiler/query/stage/expand.blood; do
  put_file r49 "$qs_src" 'fn changed() -> u32 { 2 }'
  commit_all r49 "edit-$qs_src"
  check_select r49 "$qs_src selects derive_phantom_discard_e2e_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/derive_phantom_discard_e2e_tests.blood
EOF
done

# 50. Editing drive_core linker/toolchain sources also selects link_exec_tests.blood
# (and musl.blood also selects direct_ld_tests.blood, which shares target_elf_machine).
init_repo r50
put_file r50 compiler/drive_core/link_policy.blood 'fn lp() -> u32 { 1 }'
put_file r50 compiler/drive_core/link_policy_tests.blood 'test "lp" {}'
put_file r50 compiler/drive_core/toolchain/direct_ld.blood 'fn dl() -> u32 { 1 }'
put_file r50 compiler/drive_core/toolchain/direct_ld_tests.blood 'test "dl" {}'
put_file r50 compiler/drive_core/toolchain/link_toolchain.blood 'fn lt() -> u32 { 1 }'
put_file r50 compiler/drive_core/toolchain/link_toolchain_tests.blood 'test "lt" {}'
put_file r50 compiler/drive_core/toolchain/lld.blood 'fn lld() -> u32 { 1 }'
put_file r50 compiler/drive_core/toolchain/lld_tests.blood 'test "lld" {}'
put_file r50 compiler/drive_core/toolchain/musl.blood 'fn m() -> u32 { 1 }'
put_file r50 compiler/drive_core/toolchain/musl_tests.blood 'test "m" {}'
put_file r50 compiler/drive_core/toolchain/clang_config_tests.blood 'test "cc" {}'
put_file r50 compiler/drive_core/toolchain/win_lld_tests.blood 'test "wl" {}'
put_file r50 compiler/drive_core/toolchain/link_exec_tests.blood 'test "le" {}'
commit_all r50 base
put_file r50 compiler/drive_core/link_policy.blood 'fn changed() -> u32 { 2 }'
commit_all r50 edit-link_policy
check_select r50 "link_policy.blood selects own suite and link_exec_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/link_policy_tests.blood
compiler/drive_core/toolchain/link_exec_tests.blood
EOF
put_file r50 compiler/drive_core/toolchain/direct_ld.blood 'fn changed() -> u32 { 2 }'
commit_all r50 edit-direct_ld
check_select r50 "direct_ld.blood selects direct_ld, clang_config, link_exec, and lld tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/clang_config_tests.blood
compiler/drive_core/toolchain/direct_ld_tests.blood
compiler/drive_core/toolchain/link_exec_tests.blood
compiler/drive_core/toolchain/lld_tests.blood
EOF
put_file r50 compiler/drive_core/toolchain/link_toolchain.blood 'fn changed() -> u32 { 2 }'
commit_all r50 edit-link_toolchain
check_select r50 "link_toolchain.blood selects clang_config, link_exec, link_toolchain, and win_lld tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/clang_config_tests.blood
compiler/drive_core/toolchain/link_exec_tests.blood
compiler/drive_core/toolchain/link_toolchain_tests.blood
compiler/drive_core/toolchain/win_lld_tests.blood
EOF
put_file r50 compiler/drive_core/toolchain/lld.blood 'fn changed() -> u32 { 2 }'
commit_all r50 edit-lld
check_select r50 "lld.blood selects own suite and link_exec_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/link_exec_tests.blood
compiler/drive_core/toolchain/lld_tests.blood
EOF
put_file r50 compiler/drive_core/toolchain/musl.blood 'fn changed() -> u32 { 2 }'
commit_all r50 "edit-musl"
check_select r50 "musl.blood selects direct_ld, link_exec, musl tests" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/direct_ld_tests.blood
compiler/drive_core/toolchain/link_exec_tests.blood
compiler/drive_core/toolchain/musl_tests.blood
EOF
put_file r50 compiler/drive_core/toolchain/direct_ld_tests.blood 'test "dl2" {}'
commit_all r50 "edit-dl-test"
check_select r50 "direct_ld_tests.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/direct_ld_tests.blood
EOF

# 51. Editing any std/sys/*tls_roots* file selects all three tls_roots test suites
# (POSIX, Darwin, and Windows).
init_repo r51
put_file r51 std/sys/tls_roots.blood 'fn tr() -> u32 { 1 }'
put_file r51 std/sys/darwin_tls_roots.blood 'fn dtr() -> u32 { 1 }'
put_file r51 std/sys/pal/win/tls_roots.blood 'fn wtr() -> u32 { 1 }'
put_file r51 std/sys/tls_roots_tests.blood 'test "t" {}'
put_file r51 std/sys/darwin_tls_roots_tests.blood 'test "dt" {}'
put_file r51 std/sys/pal/win/tls_roots_tests.blood 'test "wt" {}'
commit_all r51 base
for tls_src in std/sys/tls_roots.blood std/sys/darwin_tls_roots.blood std/sys/pal/win/tls_roots.blood; do
  put_file r51 "$tls_src" 'fn changed() -> u32 { 2 }'
  commit_all r51 "edit-$tls_src"
  check_select r51 "$tls_src selects POSIX, Darwin, and Windows tls_roots tests" HEAD~1 HEAD 0 <<'EOF'
std/sys/darwin_tls_roots_tests.blood
std/sys/pal/win/tls_roots_tests.blood
std/sys/tls_roots_tests.blood
EOF
done

# 52. Editing link_proof/prove.blood, link_proof.blood, or lld.blood selects
# compiler/emit/link_proof_compiler_path_tests.blood (while test-only edits stay direct-only).
if git -C "$repo" ls-files --error-unmatch \
  compiler/emit/link_proof_compiler_path_tests.blood >/dev/null 2>&1; then
  printf 'ok   live link_proof_compiler_path_tests.blood target is tracked\n'
  pass=$((pass + 1))
else
  printf 'FAIL: live link_proof_compiler_path_tests.blood target is missing from tracked files\n' >&2
  fail=$((fail + 1))
fi

init_repo r52
put_file r52 compiler/emit/link_proof.blood 'fn lp() -> u32 { 1 }'
put_file r52 compiler/emit/link_proof/prove.blood 'fn pr() -> u32 { 1 }'
put_file r52 compiler/emit/link_proof_tests.blood 'test "lp" {}'
put_file r52 compiler/emit/thinlto_partition_tests.blood 'test "tp" {}'
put_file r52 compiler/emit/link_proof_compiler_path_tests.blood 'test "cp" {}'
put_file r52 compiler/drive_core/toolchain/lld.blood 'fn lld() -> u32 { 1 }'
put_file r52 compiler/drive_core/toolchain/lld_tests.blood 'test "lld" {}'
put_file r52 compiler/drive_core/toolchain/link_exec_tests.blood 'test "le" {}'
commit_all r52 base

put_file r52 compiler/emit/link_proof/prove.blood 'fn pr() -> u32 { 2 }'
commit_all r52 edit-prove
check_select r52 \
  "link_proof/prove.blood selects link_proof_tests, link_proof_compiler_path_tests, thinlto_partition_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/emit/link_proof_compiler_path_tests.blood
compiler/emit/link_proof_tests.blood
compiler/emit/thinlto_partition_tests.blood
EOF

put_file r52 compiler/emit/link_proof.blood 'fn lp() -> u32 { 2 }'
commit_all r52 edit-link-proof
check_select r52 \
  "link_proof.blood selects link_proof_compiler_path_tests and link_proof_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/emit/link_proof_compiler_path_tests.blood
compiler/emit/link_proof_tests.blood
EOF

put_file r52 compiler/drive_core/toolchain/lld.blood 'fn lld() -> u32 { 2 }'
commit_all r52 edit-lld
check_select r52 \
  "lld.blood selects link_exec_tests, lld_tests, and link_proof_compiler_path_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/link_exec_tests.blood
compiler/drive_core/toolchain/lld_tests.blood
compiler/emit/link_proof_compiler_path_tests.blood
EOF

put_file r52 compiler/drive_core/toolchain/lld_tests.blood 'test "lld2" {}'
commit_all r52 edit-lld-tests
check_select r52 "lld_tests.blood edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
compiler/drive_core/toolchain/lld_tests.blood
EOF

# 53. std/ multi-segment -> compiler/std_tests/, real deriver/rand/hash/probe/terminal mappings,
#     kitty_transfer.c via ci-host-test-inputs.tsv, and fail-closed space/quoted path checks.
init_repo r53
put_file r53 tools/ci-host-test-inputs.tsv "$(cat "$repo/tools/ci-host-test-inputs.tsv")"
put_file r53 std/bytes.blood 'fn b() -> u32 { 1 }'
put_file r53 std/bytes_tests.blood 'test "bt" {}'
put_file r53 std/sys/fs/lock.blood 'fn l() -> u32 { 1 }'
put_file r53 std/meta/derive/variants.blood 'fn v() -> u32 { 1 }'
put_file r53 std/meta/json/encode.blood 'fn j() -> u32 { 1 }'
put_file r53 std/bind/pack_derive.blood 'fn p() -> u32 { 1 }'
put_file r53 std/rand.blood 'fn r() -> u32 { 1 }'
put_file r53 std/hash.blood 'fn h() -> u32 { 1 }'
put_file r53 compiler/emit/native/probe/scan.blood 'fn s() -> u32 { 1 }'
put_file r53 compiler/drive/build/product_tests.blood 'test "prod" {}'
put_file r53 pkg/ui/terminal/kitty_transfer.c 'int k = 1;'
put_file r53 pkg/ui/terminal/kitty_transfer_tests.blood 'test "kt" {}'
put_file r53 pkg/ui/terminal/workspaces.blood 'fn w() -> u32 { 1 }'
put_file r53 pkg/ui/terminal/workspace_tests.blood 'test "ws" {}'
put_file r53 pkg/ui/terminal/orphan_tests.blood 'test "orph" {}'
put_file r53 compiler/std_tests/bytes_eq_tests.blood 'test "be" {}'
put_file r53 compiler/std_tests/cov_fs_tests.blood 'test "cf" {}'
put_file r53 compiler/std_tests/sys_read_tests.blood 'test "sr" {}'
put_file r53 compiler/std_tests/derive_strict_edge_tests.blood 'test "ds" {}'
put_file r53 compiler/std_tests/derived_refined_tests.blood 'test "dr" {}'
put_file r53 compiler/std_tests/f32_derive_tests.blood 'test "fd" {}'
put_file r53 compiler/std_tests/json_derive_tests.blood 'test "jd" {}'
put_file r53 compiler/std_tests/random_tests.blood 'test "rt" {}'
put_file r53 compiler/std_tests/random_sys_tests.blood 'test "rs" {}'
put_file r53 compiler/std_tests/blake3_speed_tests.blood 'test "b3" {}'
put_file r53 compiler/std_tests/unrelated_tests.blood 'test "u" {}'
commit_all r53 base

put_file r53 std/bytes.blood 'fn b() -> u32 { 2 }'
commit_all r53 edit-std-bytes
check_select r53 "std/bytes.blood selects bytes_tests and compiler/std_tests/bytes_*" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/bytes_eq_tests.blood
std/bytes_tests.blood
EOF

put_file r53 std/sys/fs/lock.blood 'fn l() -> u32 { 2 }'
commit_all r53 edit-std-sys-fs-lock
check_select r53 "std/sys/fs/lock.blood selects cov_fs_tests and sys_* via multi-segment scan" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/cov_fs_tests.blood
compiler/std_tests/sys_read_tests.blood
EOF

put_file r53 std/meta/derive/variants.blood 'fn v() -> u32 { 2 }'
commit_all r53 edit-std-meta-derive-variants
check_select r53 "std/meta/derive/variants.blood selects derive_*, derived_refined, f32_derive" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/derive_strict_edge_tests.blood
compiler/std_tests/derived_refined_tests.blood
compiler/std_tests/f32_derive_tests.blood
EOF

put_file r53 std/meta/json/encode.blood 'fn j() -> u32 { 2 }'
commit_all r53 edit-std-meta-json-encode
check_select r53 "std/meta/json/encode.blood selects json_*, derived_refined, f32_derive" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/derived_refined_tests.blood
compiler/std_tests/f32_derive_tests.blood
compiler/std_tests/json_derive_tests.blood
EOF

put_file r53 std/bind/pack_derive.blood 'fn p() -> u32 { 2 }'
commit_all r53 edit-std-bind-pack-derive
check_select r53 "std/bind/pack_derive.blood selects derived_refined_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/derived_refined_tests.blood
EOF

put_file r53 std/rand.blood 'fn r() -> u32 { 2 }'
commit_all r53 edit-std-rand
check_select r53 "std/rand.blood selects random_tests and random_sys_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/random_sys_tests.blood
compiler/std_tests/random_tests.blood
EOF

put_file r53 std/hash.blood 'fn h() -> u32 { 2 }'
commit_all r53 edit-std-hash
check_select r53 "std/hash.blood selects blake3_speed_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/std_tests/blake3_speed_tests.blood
EOF

put_file r53 compiler/emit/native/probe/scan.blood 'fn s() -> u32 { 2 }'
commit_all r53 edit-native-probe
check_select r53 "compiler/emit/native/probe/* selects compiler/drive/build/product_tests.blood" HEAD~1 HEAD 0 <<'EOF'
compiler/drive/build/product_tests.blood
EOF

put_file r53 pkg/ui/terminal/kitty_transfer.c 'int k = 2;'
commit_all r53 edit-kitty-c
check_select r53 "pkg/ui/terminal/kitty_transfer.c selects kitty_transfer_tests only via host manifest" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/terminal/kitty_transfer_tests.blood
EOF

put_file r53 pkg/ui/terminal/workspaces.blood 'fn w() -> u32 { 2 }'
commit_all r53 edit-terminal-workspaces
check_select r53 "pkg/ui/terminal/workspaces.blood selects pkg/ui/terminal/workspace_tests.blood" HEAD~1 HEAD 0 <<'EOF'
pkg/ui/terminal/workspace_tests.blood
EOF

put_file r53 std/bytes_tests.blood 'test "bt2" {}'
commit_all r53 edit-std-bytes-test
check_select r53 "std/bytes_tests.blood test-only edit stays direct-only" HEAD~1 HEAD 0 <<'EOF'
std/bytes_tests.blood
EOF

# Fail-closed space and core.quotePath=true non-ASCII regression checks for std_pfx expansion.
init_repo r53_space
put_file r53_space std/bytes.blood 'fn b() -> u32 { 1 }'
put_file r53_space "compiler/std_tests/bytes_bad name_tests.blood" 'test "bad" {}'
commit_all r53_space base
put_file r53_space std/bytes.blood 'fn b() -> u32 { 2 }'
commit_all r53_space edit
check_select r53_space "std_pfx refuses tracked test path with space" HEAD~1 HEAD 2 <<'EOF'
EOF

init_repo r53_utf8
put_file r53_utf8 std/bytes.blood 'fn b() -> u32 { 1 }'
_r53_u8=$(printf 'compiler/std_tests/bytes_caf\303\251_tests.blood')
put_file r53_utf8 "$_r53_u8" 'test "u8" {}'
commit_all r53_utf8 base
put_file r53_utf8 std/bytes.blood 'fn b() -> u32 { 2 }'
commit_all r53_utf8 edit
check_select r53_utf8 "std_pfx refuses quoted non-ASCII tracked test path" HEAD~1 HEAD 2 <<'EOF'
EOF

# 54. compiler/eval consts/schema/meta and std/ pal-win/win_process/json/rt/process mappings.
init_repo r55
put_file r55 compiler/eval/consts.blood 'fn c() -> u32 { 1 }'
put_file r55 compiler/eval/consts_tests.blood 'test "c" {}'
put_file r55 compiler/eval/consts_nominal_dag_tests.blood 'test "nd" {}'
put_file r55 compiler/eval/consts_bake_tests.blood 'test "bk" {}'
put_file r55 compiler/eval/schema/attrs.blood 'fn a() -> u32 { 1 }'
put_file r55 compiler/eval/schema_tests.blood 'test "s" {}'
put_file r55 compiler/eval/schema_attr_key_tests.blood 'test "ak" {}'
put_file r55 compiler/eval/derive_meta_tests.blood 'test "dm" {}'
put_file r55 compiler/eval/reflect_tests.blood 'test "rf" {}'
put_file r55 compiler/eval/interp_host_tests.blood 'test "ih" {}'
put_file r55 std/meta.blood 'fn m() -> u32 { 1 }'
put_file r55 std/meta_tests.blood 'test "m" {}'
put_file r55 std/meta/builder.blood 'fn b() -> u32 { 1 }'
put_file r55 std/sys/pal/win/host.blood 'fn h() -> u32 { 1 }'
put_file r55 std/sys/pal/win/host/random_tests.blood 'test "r" {}'
put_file r55 std/sys/pal/win/fs/mutate.blood 'fn mu() -> u32 { 1 }'
put_file r55 std/sys/pal/win/fs/paths.blood 'fn pa() -> u32 { 1 }'
put_file r55 std/sys/pal/win/fs/extra_tests.blood 'test "e" {}'
put_file r55 std/sys/pal/win/io_tests.blood 'test "io" {}'
put_file r55 std/sys/pal/win/paths_tests.blood 'test "pa" {}'
put_file r55 std/sys/win_process.blood 'fn wp() -> u32 { 1 }'
put_file r55 std/sys/win_process/run.blood 'fn r() -> u32 { 1 }'
put_file r55 std/sys/win_process/read_pipe.blood 'fn rp() -> u32 { 1 }'
put_file r55 std/sys/win_process/drain_race_tests.blood 'test "dr" {}'
put_file r55 std/sys/win_process/pipes_tests.blood 'test "pi" {}'
put_file r55 std/sys/win_process/stream_trunc_tests.blood 'test "st" {}'
put_file r55 std/sys/read_pipe_tests.blood 'test "rp" {}'
put_file r55 std/sys/process.blood 'fn p() -> u32 { 1 }'
put_file r55 std/sys/process_tests.blood 'test "p" {}'
put_file r55 std/sys_host_tests.blood 'test "sh" {}'
put_file r55 std/json/schema.blood 'fn js() -> u32 { 1 }'
put_file r55 std/json/schema_tests.blood 'test "js" {}'
put_file r55 std/json/derive_runtime_tests.blood 'test "dr" {}'
put_file r55 std/rt/buf.blood 'fn rb() -> u32 { 1 }'
put_file r55 std/rt/buf_tests.blood 'test "rb" {}'
put_file r55 std/rt/io_tests.blood 'test "io" {}'
put_file r55 compiler/codegen/sites.blood 'fn si() -> u32 { 1 }'
put_file r55 compiler/llvm/runtime/trap_sites.blood 'fn ts() -> u32 { 1 }'
put_file r55 compiler/llvm/llvm_traps_tests.blood 'test "tr" {}'
commit_all r55 base

put_file r55 compiler/eval/consts.blood 'fn c() -> u32 { 2 }'
commit_all r55 edit-consts
check_select r55 "compiler/eval/consts.blood selects consts, consts_bake, and consts_nominal_dag tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/consts_bake_tests.blood
compiler/eval/consts_nominal_dag_tests.blood
compiler/eval/consts_tests.blood
EOF

put_file r55 compiler/eval/schema/attrs.blood 'fn a() -> u32 { 2 }'
commit_all r55 edit-schema-attrs
check_select r55 "compiler/eval/schema/attrs.blood selects schema_attr_key and schema tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/schema_attr_key_tests.blood
compiler/eval/schema_tests.blood
EOF

put_file r55 std/meta.blood 'fn m() -> u32 { 2 }'
commit_all r55 edit-std-meta
check_select r55 "std/meta.blood selects std/meta_tests plus eval derive_meta and reflect tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/derive_meta_tests.blood
compiler/eval/reflect_tests.blood
std/meta_tests.blood
EOF

put_file r55 std/meta/builder.blood 'fn b() -> u32 { 2 }'
commit_all r55 edit-std-meta-builder
check_select r55 "std/meta/builder.blood selects std/meta_tests and eval interp_host_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/eval/interp_host_tests.blood
std/meta_tests.blood
EOF

put_file r55 std/sys/pal/win/host.blood 'fn h() -> u32 { 2 }'
commit_all r55 edit-win-host
check_select r55 "std/sys/pal/win/host.blood selects pal/win/host/random_tests" HEAD~1 HEAD 0 <<'EOF'
std/sys/pal/win/host/random_tests.blood
EOF

put_file r55 std/sys/pal/win/fs/mutate.blood 'fn mu() -> u32 { 2 }'
commit_all r55 edit-win-fs-mutate
check_select r55 "std/sys/pal/win/fs/mutate.blood selects pal/win/io_tests" HEAD~1 HEAD 0 <<'EOF'
std/sys/pal/win/io_tests.blood
EOF

put_file r55 std/sys/pal/win/fs/paths.blood 'fn pa() -> u32 { 2 }'
commit_all r55 edit-win-fs-paths
check_select r55 "std/sys/pal/win/fs/paths.blood keeps stem match paths_tests plus io_tests" HEAD~1 HEAD 0 <<'EOF'
std/sys/pal/win/io_tests.blood
std/sys/pal/win/paths_tests.blood
EOF

put_file r55 std/sys/pal/win/fs/extra_tests.blood 'test "e2" {}'
commit_all r55 edit-win-fs-test
check_select r55 "std/sys/pal/win/fs/extra_tests.blood stays direct-only" HEAD~1 HEAD 0 <<'EOF'
std/sys/pal/win/fs/extra_tests.blood
EOF

put_file r55 std/sys/win_process.blood 'fn wp() -> u32 { 2 }'
commit_all r55 edit-win-process-root
check_select r55 "std/sys/win_process.blood expands win_process test suites" HEAD~1 HEAD 0 <<'EOF'
std/sys/win_process/drain_race_tests.blood
std/sys/win_process/pipes_tests.blood
std/sys/win_process/stream_trunc_tests.blood
EOF

put_file r55 std/sys/win_process/run.blood 'fn r() -> u32 { 2 }'
commit_all r55 edit-win-process-run
check_select r55 "std/sys/win_process/run.blood expands win_process test suites" HEAD~1 HEAD 0 <<'EOF'
std/sys/win_process/drain_race_tests.blood
std/sys/win_process/pipes_tests.blood
std/sys/win_process/stream_trunc_tests.blood
EOF

put_file r55 std/sys/win_process/read_pipe.blood 'fn rp() -> u32 { 2 }'
commit_all r55 edit-win-process-read-pipe
check_select r55 "std/sys/win_process/read_pipe.blood keeps ancestor std/sys/read_pipe_tests plus win_process suites" HEAD~1 HEAD 0 <<'EOF'
std/sys/read_pipe_tests.blood
std/sys/win_process/drain_race_tests.blood
std/sys/win_process/pipes_tests.blood
std/sys/win_process/stream_trunc_tests.blood
EOF

put_file r55 std/sys/win_process/drain_race_tests.blood 'test "dr2" {}'
commit_all r55 edit-win-process-test
check_select r55 "std/sys/win_process/drain_race_tests.blood stays direct-only" HEAD~1 HEAD 0 <<'EOF'
std/sys/win_process/drain_race_tests.blood
EOF

put_file r55 std/sys/process.blood 'fn p() -> u32 { 2 }'
commit_all r55 edit-std-sys-process
check_select r55 "std/sys/process.blood selects process_tests and std/sys_host_tests" HEAD~1 HEAD 0 <<'EOF'
std/sys/process_tests.blood
std/sys_host_tests.blood
EOF

put_file r55 std/json/schema.blood 'fn js() -> u32 { 2 }'
commit_all r55 edit-std-json-schema
check_select r55 "std/json/schema.blood selects schema_tests and derive_runtime_tests" HEAD~1 HEAD 0 <<'EOF'
std/json/derive_runtime_tests.blood
std/json/schema_tests.blood
EOF

put_file r55 std/rt/buf.blood 'fn rb() -> u32 { 2 }'
commit_all r55 edit-std-rt-buf
check_select r55 "std/rt/buf.blood selects buf_tests and io_tests" HEAD~1 HEAD 0 <<'EOF'
std/rt/buf_tests.blood
std/rt/io_tests.blood
EOF

put_file r55 compiler/codegen/sites.blood 'fn si() -> u32 { 2 }'
commit_all r55 edit-codegen-sites
check_select r55 "compiler/codegen/sites.blood selects std/rt/io_tests" HEAD~1 HEAD 0 <<'EOF'
std/rt/io_tests.blood
EOF

put_file r55 compiler/llvm/runtime/trap_sites.blood 'fn ts() -> u32 { 2 }'
commit_all r55 edit-trap-sites
check_select r55 "compiler/llvm/runtime/trap_sites.blood selects llvm_traps_tests and std/rt/io_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/llvm/llvm_traps_tests.blood
std/rt/io_tests.blood
EOF

# 55. check/syntax/find and bir/cfg/llvm/dev/diag/lint explicit mappings plus compiler/check 2-level folder stem walk.
init_repo r56
for _f in   compiler/eval/scalar.blood   compiler/cfg/emit_bir.blood   compiler/check/expr/scalar.blood   compiler/check/expr/collection.blood   compiler/check/expr/for.blood   compiler/check/sig/type_wf.blood   compiler/check/check/flow.blood   compiler/check/contracts/requires.blood   compiler/check/pattern/refutable.blood   compiler/check/provide/assert.blood   compiler/check/types/obligations/finish.blood   compiler/check/call/materialize.blood   compiler/check/types/generic.blood   compiler/check/types/infer.blood   compiler/check/types/traits/evidence.blood   compiler/resolve/pat.blood   compiler/check/pattern.blood   compiler/syntax/parse/control.blood   compiler/find/replace/template.blood   compiler/bir/symbol_id.blood   compiler/llvm/llvm_unit_rt.blood   compiler/cfg/layer_call.blood   compiler/cfg/expand_cfg/splice.blood   compiler/cfg/lower_bir/core.blood   compiler/llvm/variables.blood   compiler/dev/worker.blood   compiler/dev/cases.blood   compiler/lint/types.blood   compiler/drive/lint/fix_plan.blood   compiler/drive/lint/run.blood   compiler/diag/render/human.blood   compiler/diag/render/human_views.blood   compiler/drive/cli/views.blood   compiler/drive/lint/select.blood
do
  put_file r56 "$_f" 'fn f() -> u32 { 1 }'
done
for _tf in   compiler/eval/interp_scalar_tests.blood   compiler/check/scalar_tests.blood   compiler/check/untyped_lit_hint_tests.blood   compiler/check/untyped_lit_use_tests.blood   compiler/check/array_tests.blood   compiler/check/list_tests.blood   compiler/check/for_tests.blood   compiler/check/sig_tests.blood   compiler/check/default_generic_args_tests.blood   compiler/check/pattern_guard_tests.blood   compiler/check/obligations_tests.blood   compiler/check/aggregate_tests.blood   compiler/check/traits_tests.blood   compiler/check/pattern_bare_tests.blood   compiler/syntax/parse_pat_tests.blood   compiler/syntax/parse_let_mut_tests.blood   compiler/syntax/parse_if_chain_tests.blood   compiler/syntax/parse_while_tests.blood   compiler/syntax/parse_empty_body_tests.blood   compiler/syntax/parse_words_tests.blood   compiler/syntax/parse_repo_tests.blood   compiler/resolve/pat_bare_tests.blood   compiler/find/find_tests.blood   compiler/find/gt_index_tests.blood   compiler/find/replace/extra_tests.blood   compiler/bir/symbol_id_tests.blood   compiler/emit/cache_key_prop_tests.blood   compiler/llvm/llvm_preamble_tests.blood   compiler/llvm/llvm_sanitizer_tests.blood   compiler/llvm/llvm_unit_rt_tests.blood   compiler/cfg/lower_bir_bounds_tests.blood   compiler/cfg/lower_bir/extra_tests.blood   compiler/llvm/llvm_metadata_tests.blood   compiler/dev/channel_tests.blood   compiler/dev/cases_tests.blood   compiler/lint/fixable_tests.blood   compiler/lint/text_push_tests.blood   compiler/drive/cli/eval_dx_tests.blood   compiler/diag/scalpel_tests.blood   compiler/drive/scalpel_tests.blood
do
  put_file r56 "$_tf" 'test "t" {}'
done
commit_all r56 base

_r56_seq=0
while IFS='|' read -r _src _want; do
  [ -n "$_src" ] || continue
  _r56_seq=$((_r56_seq + 1))
  put_file r56 "$_src" "fn f() -> u32 { $((_r56_seq + 1)) }"
  commit_all r56 "edit-$_r56_seq"
  printf '%s\n' "$_want" | tr ' ' '\n' > "$tmp/r56.want"
  check_select r56 "$_src selects expected suites" HEAD~1 HEAD 0 < "$tmp/r56.want"
done <<'CASES'
compiler/eval/scalar.blood|compiler/check/scalar_tests.blood compiler/eval/interp_scalar_tests.blood
compiler/cfg/emit_bir.blood|compiler/check/scalar_tests.blood
compiler/check/expr/scalar.blood|compiler/check/scalar_tests.blood compiler/check/untyped_lit_hint_tests.blood compiler/check/untyped_lit_use_tests.blood
compiler/check/expr/collection.blood|compiler/check/array_tests.blood compiler/check/list_tests.blood
compiler/check/expr/for.blood|compiler/check/for_tests.blood compiler/check/scalar_tests.blood
compiler/check/sig/type_wf.blood|compiler/check/default_generic_args_tests.blood compiler/check/sig_tests.blood
compiler/check/check/flow.blood|compiler/check/pattern_guard_tests.blood
compiler/check/contracts/requires.blood|compiler/check/pattern_guard_tests.blood
compiler/check/pattern/refutable.blood|compiler/check/pattern_guard_tests.blood
compiler/check/provide/assert.blood|compiler/check/pattern_guard_tests.blood
compiler/check/types/obligations/finish.blood|compiler/check/obligations_tests.blood compiler/check/pattern_guard_tests.blood
compiler/check/call/materialize.blood|compiler/check/aggregate_tests.blood
compiler/check/types/generic.blood|compiler/check/aggregate_tests.blood
compiler/check/types/infer.blood|compiler/check/aggregate_tests.blood
compiler/check/types/traits/evidence.blood|compiler/check/aggregate_tests.blood compiler/check/traits_tests.blood
compiler/resolve/pat.blood|compiler/check/pattern_bare_tests.blood compiler/resolve/pat_bare_tests.blood
compiler/check/pattern.blood|compiler/check/pattern_bare_tests.blood
compiler/syntax/parse/control.blood|compiler/resolve/pat_bare_tests.blood compiler/syntax/parse_empty_body_tests.blood compiler/syntax/parse_if_chain_tests.blood compiler/syntax/parse_let_mut_tests.blood compiler/syntax/parse_pat_tests.blood compiler/syntax/parse_while_tests.blood compiler/syntax/parse_words_tests.blood
compiler/find/replace/template.blood|compiler/find/find_tests.blood compiler/find/gt_index_tests.blood
compiler/find/replace/extra_tests.blood|compiler/find/replace/extra_tests.blood
compiler/bir/symbol_id.blood|compiler/bir/symbol_id_tests.blood compiler/emit/cache_key_prop_tests.blood compiler/llvm/llvm_preamble_tests.blood
compiler/llvm/llvm_unit_rt.blood|compiler/llvm/llvm_preamble_tests.blood compiler/llvm/llvm_sanitizer_tests.blood compiler/llvm/llvm_unit_rt_tests.blood
compiler/cfg/layer_call.blood|compiler/cfg/lower_bir_bounds_tests.blood
compiler/cfg/expand_cfg/splice.blood|compiler/cfg/lower_bir_bounds_tests.blood
compiler/cfg/lower_bir.blood|compiler/cfg/lower_bir_bounds_tests.blood
compiler/cfg/lower_bir/core.blood|compiler/cfg/lower_bir_bounds_tests.blood
compiler/cfg/lower_bir/extra_tests.blood|compiler/cfg/lower_bir/extra_tests.blood
compiler/llvm/variables.blood|compiler/llvm/llvm_metadata_tests.blood
compiler/dev/worker.blood|compiler/dev/cases_tests.blood compiler/dev/channel_tests.blood
compiler/dev/cases.blood|compiler/dev/cases_tests.blood compiler/dev/channel_tests.blood
compiler/lint/types.blood|compiler/drive/cli/eval_dx_tests.blood compiler/lint/fixable_tests.blood
compiler/drive/lint/fix_plan.blood|compiler/lint/fixable_tests.blood
compiler/drive/lint/run.blood|compiler/lint/fixable_tests.blood
compiler/diag/render/human.blood|compiler/diag/scalpel_tests.blood
compiler/diag/render/human_views.blood|compiler/diag/scalpel_tests.blood
compiler/drive/cli/views.blood|compiler/drive/scalpel_tests.blood
compiler/drive/lint/select.blood|compiler/lint/text_push_tests.blood
CASES

# 56. drive/drive_core/emit mappings and remaining direct-owner edges.
init_repo r57
for _f in   compiler/drive/cli/rewrite.blood   compiler/drive/cli/rewrite/migration.blood   compiler/drive/lint/graph.blood   compiler/drive/cli/views.blood   compiler/drive/cli.blood   compiler/drive/lint/config.blood   compiler/drive_core/toolchain/clang_config.blood   compiler/drive_core/workspace/locked_cache.blood   compiler/emit/dev/selection.blood   compiler/emit/dev/projection.blood   compiler/emit/cc_digest.blood   compiler/emit/native/probe/paths.blood   compiler/cfg/emit_bir/blocks.blood   compiler/diag/render/highlight.blood
do
  put_file r57 "$_f" 'fn f() -> u32 { 1 }'
done
for _tf in   compiler/drive/cli/rewrite/hints_tests.blood   compiler/drive/cli/rewrite/release_tests.blood   compiler/drive/rewrite_tests.blood   compiler/drive/lint/dead_tests.blood   compiler/drive/scalpel_tests.blood   compiler/drive/session/prepare_readonly_tests.blood   compiler/drive_core/toolchain/clang_config_tests.blood   compiler/drive_core/toolchain/direct_ld_tests.blood   compiler/drive_core/toolchain/link_toolchain_tests.blood   compiler/drive_core/toolchain/lld_tests.blood   compiler/drive_core/toolchain/win_lld_tests.blood   compiler/drive_core/toolchain/link_exec_tests.blood   compiler/drive_core/workspace/lock_tests.blood   compiler/drive_core/workspace/pkg_manifest_tests.blood   compiler/drive_core/workspace/ws_sibling_tests.blood   compiler/drive/packages/fetch_tests.blood   compiler/drive/packages/cli_tests.blood   compiler/emit/cc/toolcache_tests.blood   compiler/emit/link_proof_tests.blood   compiler/emit/darwin_shim_tests.blood   compiler/emit/dev/index_tests.blood   compiler/emit/dev_incremental_tests.blood   compiler/emit/cache_key_prop_tests.blood   compiler/emit/cc_tests.blood   compiler/drive/build/ref_swap_tests.blood   compiler/drive/build/incremental_diff_tests.blood   compiler/drive/build/product_tests.blood   compiler/cfg/lower_bir_bounds_tests.blood   compiler/diag/scalpel_tests.blood
do
  put_file r57 "$_tf" 'test "t" {}'
done
put_file r57 compiler/drive_core/terminal_text.blood 'fn f() -> u32 { 1 }'
put_file r57 compiler/diag/span_tests.blood 'test "t" {}'
put_file r57 compiler/drive_core/snippet_tests.blood 'test "t" {}'
put_file r57 compiler/emit/direct/receipt/verify_tests.blood 'test "t" {}'
commit_all r57 base

_r57_seq=0
while IFS='|' read -r _src _want; do
  [ -n "$_src" ] || continue
  _r57_seq=$((_r57_seq + 1))
  put_file r57 "$_src" "fn f() -> u32 { $((_r57_seq + 1)) }"
  commit_all r57 "edit-$_r57_seq"
  printf '%s\n' "$_want" | tr ' ' '\n' > "$tmp/r57.want"
  check_select r57 "$_src selects expected suites" HEAD~1 HEAD 0 < "$tmp/r57.want"
done <<'CASES'
compiler/drive/cli/rewrite.blood|compiler/drive/cli/rewrite/hints_tests.blood compiler/drive/cli/rewrite/release_tests.blood compiler/drive/rewrite_tests.blood
compiler/drive/cli/rewrite/migration.blood|compiler/drive/cli/rewrite/hints_tests.blood compiler/drive/cli/rewrite/release_tests.blood compiler/drive/rewrite_tests.blood
compiler/drive/cli/rewrite/hints_tests.blood|compiler/drive/cli/rewrite/hints_tests.blood
compiler/drive/lint/graph.blood|compiler/drive/lint/dead_tests.blood
compiler/drive/cli/views.blood|compiler/drive/lint/dead_tests.blood compiler/drive/scalpel_tests.blood
compiler/drive/cli.blood|compiler/drive/lint/dead_tests.blood
compiler/drive/lint/config.blood|compiler/drive/session/prepare_readonly_tests.blood
compiler/drive_core/toolchain/clang_config.blood|compiler/drive_core/toolchain/clang_config_tests.blood compiler/drive_core/toolchain/direct_ld_tests.blood compiler/drive_core/toolchain/link_exec_tests.blood compiler/drive_core/toolchain/link_toolchain_tests.blood compiler/drive_core/toolchain/lld_tests.blood compiler/drive_core/toolchain/win_lld_tests.blood compiler/emit/cc/toolcache_tests.blood compiler/emit/darwin_shim_tests.blood compiler/emit/link_proof_tests.blood
compiler/drive_core/workspace/locked_cache.blood|compiler/drive/packages/cli_tests.blood compiler/drive/packages/fetch_tests.blood compiler/drive_core/workspace/lock_tests.blood compiler/drive_core/workspace/pkg_manifest_tests.blood compiler/drive_core/workspace/ws_sibling_tests.blood
compiler/drive_core/terminal_text.blood|compiler/diag/scalpel_tests.blood compiler/diag/span_tests.blood compiler/drive_core/snippet_tests.blood compiler/emit/direct/receipt/verify_tests.blood
compiler/emit/dev/selection.blood|compiler/emit/dev/index_tests.blood compiler/emit/dev_incremental_tests.blood
compiler/emit/dev/projection.blood|compiler/emit/cache_key_prop_tests.blood compiler/emit/dev/index_tests.blood compiler/emit/dev_incremental_tests.blood
compiler/emit/cc_digest.blood|compiler/drive/build/incremental_diff_tests.blood compiler/drive/build/ref_swap_tests.blood compiler/emit/cache_key_prop_tests.blood compiler/emit/cc_tests.blood
compiler/emit/native/probe/paths.blood|compiler/drive/build/product_tests.blood compiler/emit/darwin_shim_tests.blood
compiler/cfg/emit_bir/blocks.blood|compiler/cfg/lower_bir_bounds_tests.blood
compiler/diag/render/highlight.blood|compiler/diag/scalpel_tests.blood
CASES

# 57. Fail-closed live unmapped-test ratchet over the trees owned by compiler-tests
#     (compiler/, std/, pkg/ui/terminal/) using the real selector and sourced is_test_file()/covered().
sed -n '/^covered() {/,/^}/p; /^is_test_file() {/,/^}/p' "$script" > "$tmp/r54.fns.sh"
git -C "$repo" -c core.quotePath=true ls-files > "$tmp/r54.files"
_r54_fn_rc=0
(
  # shellcheck disable=SC1090
  . "$tmp/r54.fns.sh"
  command -v is_test_file >/dev/null 2>&1 || exit 91
  command -v covered >/dev/null 2>&1 || exit 92
  while IFS= read -r _f; do
    if is_test_file "$_f"; then
      printf '%s\n' "$_f"
    fi
  done < "$tmp/r54.files"
) > "$tmp/r54.all_tests" || _r54_fn_rc=$?

if [ "$_r54_fn_rc" -ne 0 ] || [ ! -s "$tmp/r54.all_tests" ]; then
  printf 'FAIL: live unmapped-test ratchet failed to extract is_test_file()/covered() (rc=%s)\n' "$_r54_fn_rc" >&2
  fail=$((fail + 1))
else
  init_repo r54
  git -C "$tmp/r54" symbolic-ref HEAD refs/heads/main
  {
    printf 'blob\nmark :1\ndata 2\nx\n\n'
    printf 'blob\nmark :2\ndata 2\ny\n\n'
    printf 'blob\nmark :3\ndata %d\n' "$(wc -c < "$repo/tools/ci-host-test-inputs.tsv")"
    cat "$repo/tools/ci-host-test-inputs.tsv"
    printf '\nblob\nmark :4\ndata %d\n' "$(wc -c < "$repo/workspace.blood")"
    cat "$repo/workspace.blood"
    printf '\n'
    printf 'commit refs/heads/main\nmark :10\ncommitter test <test@example.com> 1700000000 +0000\ndata 4\nbase\n'
    awk '
      $0 == "tools/ci-host-test-inputs.tsv" { print "M 100644 :3 " $0; next }
      $0 == "workspace.blood" { print "M 100644 :4 " $0; next }
      { print "M 100644 :1 " $0 }
    ' "$tmp/r54.files"
    printf '\ncommit refs/heads/main\nmark :11\ncommitter test <test@example.com> 1700000001 +0000\ndata 4\nedit\nfrom :10\n'
    awk -v tfile="$tmp/r54.all_tests" '
      FILENAME == tfile { is_t[$0] = 1; next }
      $0 == "tools/ci-host-test-inputs.tsv" || $0 == "workspace.blood" || $0 ~ /\/workspace\.blood$/ || is_t[$0] { next }
      { print "M 100644 :2 " $0 }
    ' "$tmp/r54.all_tests" "$tmp/r54.files"
    printf '\n'
  } | git -C "$tmp/r54" fast-import --quiet

  _r54_sel_rc=0
  (cd "$tmp/r54" && "$test_sh" "$script" HEAD~1 HEAD) > "$tmp/r54.sel" || _r54_sel_rc=$?
  if [ "$_r54_sel_rc" -ne 0 ] || [ ! -s "$tmp/r54.sel" ]; then
    printf 'FAIL: live unmapped-test ratchet selector produced empty output or exited %s\n' "$_r54_sel_rc" >&2
    fail=$((fail + 1))
  else
    awk -v sfile="$tmp/r54.sel" '
      FILENAME == sfile { sel[$0] = 1; next }
      /^(compiler|std|pkg\/ui\/terminal)\// && !sel[$0] { print }
    ' "$tmp/r54.sel" "$tmp/r54.all_tests" > "$tmp/r54.not_sel"
    (
      # shellcheck disable=SC1090
      . "$tmp/r54.fns.sh"
      while IFS= read -r _ut; do
        if ! covered "$_ut"; then printf '%s\n' "$_ut"; fi
      done < "$tmp/r54.not_sel"
    ) > "$tmp/r54.unmapped"

    _r54_c=$(awk '/^compiler\// { n++ } END { print n + 0 }' "$tmp/r54.unmapped")
    _r54_s=$(awk '/^std\// { n++ } END { print n + 0 }' "$tmp/r54.unmapped")
    _r54_t=$(awk '/^pkg\/ui\/terminal\// { n++ } END { print n + 0 }' "$tmp/r54.unmapped")
    # Ratchet ceilings (lower as more suites gain source mappings; never raise).
    _r54_max_c=377
    _r54_max_s=45
    _r54_max_t=3
    if [ "$_r54_c" -le "$_r54_max_c" ] && [ "$_r54_s" -le "$_r54_max_s" ] && [ "$_r54_t" -le "$_r54_max_t" ]; then
      printf 'ok   live unmapped-test ratchet (compiler=%d<=%d std=%d<=%d pkg/ui/terminal=%d<=%d)\n' \
        "$_r54_c" "$_r54_max_c" "$_r54_s" "$_r54_max_s" "$_r54_t" "$_r54_max_t"
      pass=$((pass + 1))
    else
      printf 'FAIL: live unmapped-test ratchet exceeded (compiler=%d/%d std=%d/%d pkg/ui/terminal=%d/%d)\n' \
        "$_r54_c" "$_r54_max_c" "$_r54_s" "$_r54_max_s" "$_r54_t" "$_r54_max_t" >&2
      for _r54_pfx in 'compiler/' 'std/' 'pkg/ui/terminal/'; do
        printf '  unmapped under %s (first 20):\n' "$_r54_pfx" >&2
        grep "^$_r54_pfx" "$tmp/r54.unmapped" | head -n 20 | sed 's/^/    /' >&2 || true
      done
      fail=$((fail + 1))
    fi
  fi
fi

# Blobless --host-input-eres mode (runs without git or workspace-manifest.sh, matching CI scope).
_ere_dir="$tmp/host-eres-isolated"
mkdir -p "$_ere_dir/tools"
cp "$script" "$_ere_dir/tools/ci-select-compiler-tests.sh"
cat > "$_ere_dir/tools/ci-host-test-inputs.tsv" <<'EOF'
# comment
compiler/a_tests.blood	any	site/vendor/landing-base/src/highlight.ts,editors/**
compiler/b_tests.blood	linux	std/**,compiler/**/*.blood
compiler/c_tests.blood	macos	macos/only.txt
EOF
_ere_ok=1
if ! (cd "$_ere_dir" && "$test_sh" tools/ci-select-compiler-tests.sh --os linux --host-input-eres) > "$_ere_dir/linux.ere" 2>"$_ere_dir/linux.err"; then
  printf 'FAIL: --os linux --host-input-eres failed: %s\n' "$(cat "$_ere_dir/linux.err")" >&2
  _ere_ok=0
fi
if [ "$_ere_ok" -eq 1 ]; then
  printf 'site/vendor/landing-base/src/highlight.ts\0' > "$_ere_dir/m1.z"
  printf 'compiler/sub/foo.blood\0' > "$_ere_dir/m2.z"
  printf 'macos/only.txt\0' > "$_ere_dir/m3.z"
  printf 'README.md\0' > "$_ere_dir/m4.z"
  if ! LC_ALL=C grep -aqzE -f "$_ere_dir/linux.ere" -- "$_ere_dir/m1.z" || \
     ! LC_ALL=C grep -aqzE -f "$_ere_dir/linux.ere" -- "$_ere_dir/m2.z" || \
     LC_ALL=C grep -aqzE -f "$_ere_dir/linux.ere" -- "$_ere_dir/m3.z" || \
     LC_ALL=C grep -aqzE -f "$_ere_dir/linux.ere" -- "$_ere_dir/m4.z"; then
    printf 'FAIL: --os linux --host-input-eres produced unexpected EREs:\n%s\n' "$(cat "$_ere_dir/linux.ere")" >&2
    _ere_ok=0
  fi
fi
if [ "$_ere_ok" -eq 1 ]; then
  cat > "$_ere_dir/bad.tsv" <<'EOF'
compiler/a_tests.blood	any	./relative/path.ts
EOF
  _bad_rc=0
  (cd "$_ere_dir" && "$test_sh" tools/ci-select-compiler-tests.sh --os linux --host-input-eres "$_ere_dir/bad.tsv") >/dev/null 2>&1 || _bad_rc=$?
  if [ "$_bad_rc" -ne 2 ]; then
    printf 'FAIL: --host-input-eres expected exit 2 on bad_relpath, got %s\n' "$_bad_rc" >&2
    _ere_ok=0
  fi
fi
if [ "$_ere_ok" -eq 1 ]; then
  printf 'ok   --host-input-eres blobless OS-filtered ERE emission and validation\n'
  pass=$((pass + 1))
else
  fail=$((fail + 1))
fi

init_repo r_ir_derive
put_file r_ir_derive compiler/ir/codes.blood 'fn c() -> u32 { 1 }'
put_file r_ir_derive compiler/ir/diag.blood 'fn d() -> u32 { 1 }'
put_file r_ir_derive compiler/ir/other.blood 'fn o() -> u32 { 1 }'
put_file r_ir_derive compiler/derive/ir_tests.blood 'test "ir" {}'
commit_all r_ir_derive base

put_file r_ir_derive compiler/ir/codes.blood 'fn c() -> u32 { 2 }'
commit_all r_ir_derive edit-codes
check_select r_ir_derive "compiler/ir/codes.blood selects derive/ir_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/derive/ir_tests.blood
EOF

put_file r_ir_derive compiler/ir/diag.blood 'fn d() -> u32 { 2 }'
commit_all r_ir_derive edit-diag
check_select r_ir_derive "compiler/ir/diag.blood selects derive/ir_tests" HEAD~1 HEAD 0 <<'EOF'
compiler/derive/ir_tests.blood
EOF

put_file r_ir_derive compiler/ir/other.blood 'fn o() -> u32 { 2 }'
commit_all r_ir_derive edit-other
check_select r_ir_derive "compiler/ir/other.blood selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

init_repo r_own_placement
put_file r_own_placement compiler/own/types/placement.blood 'fn p() -> u32 { 1 }'
put_file r_own_placement compiler/own/types/other.blood 'fn o() -> u32 { 1 }'
put_file r_own_placement compiler/own/own_tests.blood 'test "o" {}'
put_file r_own_placement compiler/cfg/emit_bir_lendable_tests.blood 'test "l" {}'
put_file r_own_placement compiler/check/call_tests.blood 'test "c" {}'
put_file r_own_placement compiler/check/sig_node_tests.blood 'test "s" {}'
commit_all r_own_placement base

put_file r_own_placement compiler/own/types/placement.blood 'fn p() -> u32 { 2 }'
commit_all r_own_placement edit-placement
check_select r_own_placement "compiler/own/types/placement.blood selects own and callers" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/cfg/emit_bir_lendable_tests.blood
compiler/check/call_tests.blood
compiler/check/sig_node_tests.blood
compiler/own/own_tests.blood
EOF

put_file r_own_placement compiler/own/types/other.blood 'fn o() -> u32 { 2 }'
commit_all r_own_placement edit-other
check_select r_own_placement "compiler/own/types/other.blood selects only own_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/own/own_tests.blood
EOF

init_repo r_walk_intrinsics
put_file r_walk_intrinsics compiler/ir/intrinsics.blood 'fn i() -> u32 { 1 }'
put_file r_walk_intrinsics compiler/ir/intrinsics_tests.blood 'test "i" {}'
put_file r_walk_intrinsics compiler/cfg/cfg_tests.blood 'test "c" {}'
put_file r_walk_intrinsics compiler/derive/walk.blood 'fn w() -> u32 { 1 }'
put_file r_walk_intrinsics compiler/derive/other.blood 'fn o() -> u32 { 1 }'
put_file r_walk_intrinsics compiler/check/cfg_passes_tests.blood 'test "cp" {}'
put_file r_walk_intrinsics compiler/drive/cli/eval_dx_tests.blood 'test "ed" {}'
put_file r_walk_intrinsics compiler/lint/landmines_tests.blood 'test "lm" {}'
put_file r_walk_intrinsics compiler/lint/lint_tests.blood 'test "lt" {}'
put_file r_walk_intrinsics compiler/lint/test_quality_tests.blood 'test "tq" {}'
commit_all r_walk_intrinsics base

put_file r_walk_intrinsics compiler/ir/intrinsics.blood 'fn i() -> u32 { 2 }'
commit_all r_walk_intrinsics edit-intrinsics
check_select r_walk_intrinsics "compiler/ir/intrinsics.blood selects cfg and intrinsics tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/cfg/cfg_tests.blood
compiler/ir/intrinsics_tests.blood
EOF

put_file r_walk_intrinsics compiler/derive/walk.blood 'fn w() -> u32 { 2 }'
commit_all r_walk_intrinsics edit-walk
check_select r_walk_intrinsics "compiler/derive/walk.blood selects mapped caller tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/check/cfg_passes_tests.blood
compiler/drive/cli/eval_dx_tests.blood
compiler/lint/landmines_tests.blood
compiler/lint/lint_tests.blood
compiler/lint/test_quality_tests.blood
EOF

put_file r_walk_intrinsics compiler/derive/other.blood 'fn o() -> u32 { 2 }'
commit_all r_walk_intrinsics edit-other
check_select r_walk_intrinsics "compiler/derive/other.blood selects nothing" HEAD~1 HEAD 0 <<'EOF'
EOF

init_repo r_cfg_place_overlap
put_file r_cfg_place_overlap compiler/cfg/place_overlap.blood 'fn p() -> u32 { 1 }'
put_file r_cfg_place_overlap compiler/cfg/other.blood 'fn o() -> u32 { 1 }'
put_file r_cfg_place_overlap compiler/cfg/cfg_tests.blood 'test "c" {}'
put_file r_cfg_place_overlap compiler/lint/perf_rules_tests.blood 'test "pr" {}'
put_file r_cfg_place_overlap compiler/own/place_overlap_tests.blood 'test "po" {}'
put_file r_cfg_place_overlap compiler/own/plan_hole_tests.blood 'test "ph" {}'
put_file r_cfg_place_overlap compiler/own/plan_tests.blood 'test "pl" {}'
commit_all r_cfg_place_overlap base

put_file r_cfg_place_overlap compiler/cfg/place_overlap.blood 'fn p() -> u32 { 2 }'
commit_all r_cfg_place_overlap edit-place-overlap
check_select r_cfg_place_overlap "compiler/cfg/place_overlap.blood selects cfg and caller tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/cfg/cfg_tests.blood
compiler/lint/perf_rules_tests.blood
compiler/own/place_overlap_tests.blood
compiler/own/plan_hole_tests.blood
compiler/own/plan_tests.blood
EOF

put_file r_cfg_place_overlap compiler/cfg/other.blood 'fn o() -> u32 { 2 }'
commit_all r_cfg_place_overlap edit-other
check_select r_cfg_place_overlap "compiler/cfg/other.blood selects only cfg_tests" \
  HEAD~1 HEAD 0 <<'EOF'
compiler/cfg/cfg_tests.blood
EOF

printf 'ci-select-compiler-tests-test: %d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
