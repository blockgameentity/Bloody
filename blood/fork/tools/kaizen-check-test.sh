#!/bin/sh
# tools/kaizen-check-test.sh - deterministic unit tests for tools/kaizen-check gates.
#
#   sh tools/kaizen-check-test.sh
#
# Each case runs tools/kaizen-check against a throwaway git repo so the real tree is untouched.
# POSIX sh and git only; zero Python.
set -eu
LC_ALL=C; export LC_ALL
unset KAIZEN_PRIVATE_LEAKS BASE_REF FAKE_TODAY
here=$(cd "$(dirname "$0")" && pwd)
tool=$here/kaizen-check
work=$(mktemp -d "${TMPDIR:-/tmp}/kaizen-check-test.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM
real_date=$(command -v date)
fake_bin=$work/bin
mkdir -p "$fake_bin"
cat > "$fake_bin/date" <<EOF
#!/bin/sh
if [ "\$#" -eq 2 ] && [ "\$1" = "-u" ] && [ "\$2" = "+%Y-%m-%d" ] && [ -n "\${FAKE_TODAY:-}" ]; then
    printf '%s\n' "\$FAKE_TODAY"
    exit 0
fi
exec "$real_date" "\$@"
EOF
chmod +x "$fake_bin/date"
PATH="$fake_bin:$PATH"; export PATH
FAKE_TODAY=2026-12-18; export FAKE_TODAY
pass=0
fail=0
out=$work/out
idx=0

ok() { pass=$((pass + 1)); printf 'ok    %s\n' "$1"; }
no() {
    fail=$((fail + 1))
    printf 'FAIL  %s\n' "$1"
    [ ! -s "$out" ] || sed 's/^/        /' "$out"
}

new_repo() {
    unset BASE_REF
    FAKE_TODAY=2026-12-18; export FAKE_TODAY
    idx=$((idx + 1))
    repo=$work/r$idx
    mkdir -p "$repo"
    git -C "$repo" init -q
    git -C "$repo" config user.name "Test"
    git -C "$repo" config user.email "test@example.com"
}

add_files() { # repo dir count prefix
    _r=$1; _d=$2; _n=$3; _p=$4
    mkdir -p "$_r/$_d"
    _i=1
    while [ "$_i" -le "$_n" ]; do
        : > "$_r/$_d/${_p}${_i}.blood"
        _i=$((_i + 1))
    done
    git -C "$_r" add "$_d"
}

expect_ok() { # name [extra-args...]
    _name=$1; shift
    if (cd "$repo" && sh "$tool" "$@" >"$out" 2>&1); then
        ok "$_name"
    else
        no "$_name (expected exit 0)"
    fi
}

expect_ok_grep() { # name needle [extra-args...]
    _name=$1; _needle=$2; shift 2
    if (cd "$repo" && sh "$tool" "$@" >"$out" 2>&1) && grep -qF "$_needle" "$out"; then
        ok "$_name"
    else
        no "$_name (expected exit 0 containing '$_needle')"
    fi
}

expect_fail_grep() { # name needle [extra-args...]
    _name=$1; _needle=$2; shift 2
    if (cd "$repo" && sh "$tool" "$@" >"$out" 2>&1); then
        no "$_name (expected failure, got exit 0)"
    elif grep -qF "$_needle" "$out"; then
        ok "$_name"
    else
        no "$_name (failed without '$_needle')"
    fi
}

expect_fail_grep_not() { # name present absent [extra-args...]
    _name=$1; _present=$2; _absent=$3; shift 3
    if (cd "$repo" && sh "$tool" "$@" >"$out" 2>&1); then
        no "$_name (expected failure, got exit 0)"
    elif grep -qF "$_present" "$out" && ! grep -qF "$_absent" "$out"; then
        ok "$_name"
    else
        no "$_name (expected '$_present' without '$_absent')"
    fi
}

# 1. Clean empty repo without ratchet file passes.
new_repo
expect_ok_grep "empty repo passes" "ok   folder shape (0 dir(s) >60, 0 prefix family(s) pinned)" --strict

# 2. Exactly 40 loose files (no underscores) passes with no warning.
new_repo
add_files "$repo" "pkg/foo" 40 "item"
expect_ok "40 files passes without error" --strict
if grep -qF "warn folder breadth" "$out"; then
    no "40 files should not warn"
else
    ok "40 files prints no breadth warning"
fi

# 3. 41-60 files prints a non-fatal warning and still passes --strict.
new_repo
add_files "$repo" "pkg/foo" 41 "item"
expect_ok_grep "41 files warns and passes --strict" "warn folder breadth 41-60 (1 dir(s)): pkg/foo (41)" --strict

new_repo
add_files "$repo" "pkg/foo" 60 "item"
expect_ok_grep "60 files warns and passes --strict" "pkg/foo (60)" --strict

# 4. Excluded test/manifest/subdir files do not inflate breadth or create prefix families.
new_repo
add_files "$repo" "pkg/foo" 40 "item"
mkdir -p "$repo/pkg/foo/tests" "$repo/pkg/foo/std_tests" "$repo/pkg/foo/examples" "$repo/pkg/foo/refusals"
: > "$repo/workspace.blood"
: > "$repo/pkg/foo/package.blood"
: > "$repo/pkg/foo/tests.blood"
: > "$repo/pkg/foo/dup_a_tests.blood"
: > "$repo/pkg/foo/dup_b_tests.blood"
: > "$repo/pkg/foo/dup_c_test.blood"
: > "$repo/pkg/foo/tests/x_1.blood"
: > "$repo/pkg/foo/std_tests/x_2.blood"
: > "$repo/pkg/foo/examples/x_3.blood"
: > "$repo/pkg/foo/refusals/x_4.blood"
git -C "$repo" add pkg/foo
expect_ok "excluded files do not trigger breadth or prefix" --strict
if grep -qF "warn folder breadth" "$out"; then
    no "excluded files should not trigger breadth warning"
else
    ok "excluded files stay out of 41-60 warning"
fi

# 5. 61 files without ratchet fails; pinned at 61 passes; growing to 62 fails; shrinking to 60 warns stale.
new_repo
add_files "$repo" "pkg/big" 61 "item"
expect_fail_grep "61 files unlisted fails" "breadth  pkg/big: 61 loose non-test .blood files (cap 60, unlisted)" --strict
mkdir -p "$repo/tools"
printf 'breadth\tpkg/big\t-\t61\t# expires: 2027-01-10\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_ok "61 files pinned with inline comment passes" --strict
: > "$repo/pkg/big/item62.blood"
git -C "$repo" add pkg/big/item62.blood
expect_fail_grep "62 files exceeds cap 61" "breadth  pkg/big: 62 loose non-test .blood files (cap 61, +1)" --strict
git -C "$repo" rm -qf pkg/big/item62.blood pkg/big/item61.blood
expect_ok_grep "60 files with cap 61 warns stale" "breadth  pkg/big: now 60 (<= 60; delete cap 61)" --strict
if grep -qF "warn stale folder-shape ratchet (1 entry(s))" "$out"; then
    ok "60 files with cap 61 prints stale warn heading"
else
    no "60 files with cap 61 missing stale warn heading"
fi

# 6. Shrinking 63 -> 62 with cap 63 warns stale and asks to lower to 62.
new_repo
add_files "$repo" "pkg/big" 62 "item"
mkdir -p "$repo/tools"
printf 'breadth\tpkg/big\t-\t63\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_ok_grep "62 files with cap 63 warns stale" "breadth  pkg/big: 62 loose non-test .blood files (cap 63 -> lower to 62)" --strict

# 7. Prefix family: 2 p_* passes; 3 p_* fails; single-char prefix ignored; trailing underscore ignored.
new_repo
mkdir -p "$repo/pkg/net"
: > "$repo/pkg/net/ab_one.blood"
: > "$repo/pkg/net/ab_two.blood"
: > "$repo/pkg/net/c_one.blood"
: > "$repo/pkg/net/c_two.blood"
: > "$repo/pkg/net/c_three.blood"
: > "$repo/pkg/net/_a.blood"
: > "$repo/pkg/net/_b.blood"
: > "$repo/pkg/net/_c.blood"
git -C "$repo" add pkg/net
expect_ok "2-file prefix, 1-char prefix, and leading underscore pass" --strict
: > "$repo/pkg/net/ab_three.blood"
git -C "$repo" add pkg/net/ab_three.blood
expect_fail_grep "3 p_* fails unlisted" "prefix   pkg/net: ab_* = 3 (3 ab_*; unlisted)" --strict
mkdir -p "$repo/tools"
printf 'prefix\tpkg/net\tab\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_ok "3 p_* pinned passes" --strict
: > "$repo/pkg/net/ab_four.blood"
git -C "$repo" add pkg/net/ab_four.blood
expect_fail_grep "4 p_* exceeds cap 3" "prefix   pkg/net: ab_* = 4 (4 ab_*; cap 3, +1)" --strict

# 8. Prefix family: p.blood + 2 p_* fails as count 3; p.blood + 1 p_* passes.
new_repo
mkdir -p "$repo/pkg/net"
: > "$repo/pkg/net/tls.blood"
: > "$repo/pkg/net/tls_a.blood"
git -C "$repo" add pkg/net
expect_ok "p.blood + 1 p_* passes" --strict
: > "$repo/pkg/net/tls_b.blood"
git -C "$repo" add pkg/net/tls_b.blood
expect_fail_grep "p.blood + 2 p_* fails as 3" "prefix   pkg/net: tls_* = 3 (tls.blood + 2 tls_*; unlisted)" --strict
mkdir -p "$repo/tools"
printf 'prefix\tpkg/net\ttls\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_ok "p.blood + 2 p_* pinned at 3 passes" --strict
git -C "$repo" rm -qf pkg/net/tls_b.blood
expect_ok_grep "resolved prefix row warns stale" "prefix   pkg/net: tls_* now 2 (below threshold; delete cap 3)" --strict

# 9. Prefix family: child dir p/ + 2 p_* fails as count 2.
new_repo
mkdir -p "$repo/pkg/net/tls"
: > "$repo/pkg/net/tls/inner.blood"
: > "$repo/pkg/net/tls_a.blood"
: > "$repo/pkg/net/tls_b.blood"
git -C "$repo" add pkg/net
expect_fail_grep "child dir p/ + 2 p_* fails" "prefix   pkg/net: tls_* = 2 (2 tls_* + tls/; unlisted)" --strict
mkdir -p "$repo/tools"
printf 'prefix\tpkg/net\ttls\t2\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_ok "child dir p/ + 2 p_* pinned at 2 passes" --strict

# 10. Files outside std/pkg/compiler/apps are out of scope.
new_repo
mkdir -p "$repo/bench/x"
: > "$repo/bench/x/foo_1.blood"
: > "$repo/bench/x/foo_2.blood"
: > "$repo/bench/x/foo_3.blood"
git -C "$repo" add bench
expect_ok "bench/ prefix family is out of scope" --strict

# 11. Ratchet validation: malformed, duplicate, unsorted, and below-threshold cap.
new_repo
mkdir -p "$repo/tools"
printf 'prefix pkg/a foo 3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_fail_grep "space-separated row rejected" "expected 4 tab-separated columns" --strict

printf 'prefix\tpkg/a\tfoo\t3\nprefix\tpkg/a\tfoo\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_fail_grep "duplicate row rejected" "duplicate entry" --strict

printf 'prefix\tpkg/b\tfoo\t3\nprefix\tpkg/a\tfoo\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_fail_grep "unsorted rows rejected" "out of LC_ALL=C sort order" --strict

printf 'breadth\tpkg/a\t-\t60\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_fail_grep "breadth cap <= 60 rejected" "breadth cap must be > 60" --strict

printf 'prefix\tpkg/a\tfoo_bar\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
expect_fail_grep "prefix containing underscore rejected" "invalid prefix 'foo_bar'" --strict

# 12. --private-leaks-only still exits early on clean repo with shape violation.
new_repo
mkdir -p "$repo/pkg/net"
: > "$repo/pkg/net/ab_1.blood"
: > "$repo/pkg/net/ab_2.blood"
: > "$repo/pkg/net/ab_3.blood"
git -C "$repo" add pkg/net
expect_ok "--private-leaks-only skips folder-shape gate" --private-leaks-only

# 13. Optional private companion ratchet (export-excluded dirs): merged when present,
#     independent per-file sort order, cross-file duplicate rejection, and public-only pass.
new_repo
mkdir -p "$repo/tools" "$repo/pkg/pub" "$repo/apps/priv"
: > "$repo/pkg/pub/aa_1.blood"
: > "$repo/pkg/pub/aa_2.blood"
: > "$repo/pkg/pub/aa_3.blood"
printf 'prefix\tpkg/pub\taa\t3\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv pkg/pub
expect_ok "public-only tree passes without private ratchet" --strict

: > "$repo/apps/priv/bb_1.blood"
: > "$repo/apps/priv/bb_2.blood"
: > "$repo/apps/priv/bb_3.blood"
printf 'prefix\tapps/priv\tbb\t3\n' > "$repo/tools/folder-shape-ratchet-private.tsv"
git -C "$repo" add tools/folder-shape-ratchet-private.tsv apps/priv
expect_ok "private companion ratchet merges and sorts independently" --strict

printf 'prefix\tapps/priv\tbb\t3\nprefix\tpkg/pub\taa\t3\n' > "$repo/tools/folder-shape-ratchet-private.tsv"
git -C "$repo" add tools/folder-shape-ratchet-private.tsv
expect_fail_grep "cross-file duplicate row rejected" "duplicate entry" --strict

printf 'prefix\tapps/priv\tbb\t3\n' > "$repo/tools/folder-shape-ratchet-private.tsv"
git -C "$repo" rm -qf apps/priv/bb_3.blood
git -C "$repo" add tools/folder-shape-ratchet-private.tsv
expect_ok_grep "stale row in private ratchet warns" "warn stale folder-shape ratchet (1 entry(s))" --strict

# 14. Zero-back-compat Layer A: catches @deprecated and explicit slop phrases; allows waivers,
#     backwards-compatible, bare legacy/shim, and test files (except production test runners).
new_repo
mkdir -p "$repo/pkg/foo" "$repo/compiler/drive" "$repo/pkg/brotli"
cat > "$repo/pkg/foo/ok.blood" <<'BLOOD'
/// Maintains backwards-compatible wire format without a shim or legacy marker.
/// External spec compat shim // kaizen:allow-compat
/// Temporary cutover wrapper (compat: expires: 2027-01-10; docs/blood-debt.md row 27)
BLOOD
cat > "$repo/pkg/foo/ok_tests.blood" <<'BLOOD'
/// @deprecated compat shim in a unit test
BLOOD
cat > "$repo/pkg/foo/ok_test.blood" <<'BLOOD'
/// @deprecated compat shim in a _test file
BLOOD
cat > "$repo/pkg/foo/ok_spec.blood" <<'BLOOD'
/// @deprecated compat shim in a _spec file
BLOOD
cat > "$repo/pkg/brotli/brotli.blood" <<'BLOOD'
/// compat shim inside excluded brotli dict
BLOOD
git -C "$repo" add pkg
expect_ok_grep "Layer A allows waivers, backwards-compatible, and test files" "no @deprecated or unwaived back-compat phrases" --strict

printf '/// @deprecated("old")\n' > "$repo/pkg/foo/bad.blood"
git -C "$repo" add pkg/foo/bad.blood
expect_fail_grep "Layer A catches @deprecated" "back-compat phrase or @deprecated in prod .blood" --strict

printf '/// Keep a compat shim here.\n' > "$repo/pkg/foo/bad.blood"
git -C "$repo" add pkg/foo/bad.blood
expect_fail_grep "Layer A catches compat shim" "back-compat phrase or @deprecated in prod .blood" --strict

printf '/// temporary alias for old name\n' > "$repo/pkg/foo/bad.blood"
git -C "$repo" add pkg/foo/bad.blood
expect_fail_grep "Layer A catches temporary alias" "back-compat phrase or @deprecated in prod .blood" --strict

printf '/// compat shim (compat: EXPIRES: 2020-01-01)\n' > "$repo/pkg/foo/bad.blood"
git -C "$repo" add pkg/foo/bad.blood
expect_fail_grep "Layer A rejects uppercase EXPIRES waiver" "back-compat phrase or @deprecated in prod .blood" --strict

git -C "$repo" rm -qf pkg/foo/bad.blood
printf '/// compat shim in a production test runner\n' > "$repo/compiler/drive/cli_verdict_test.blood"
git -C "$repo" add compiler/drive/cli_verdict_test.blood
expect_fail_grep "Layer A includes compiler/drive/cli_verdict_test.blood" "cli_verdict_test.blood" --strict

mkdir -p "$repo/compiler/eval"
git -C "$repo" mv compiler/drive/cli_verdict_test.blood compiler/eval/test_runner.blood
expect_fail_grep "Layer A scans the interpreter test runner" "compiler/eval/test_runner.blood:" --strict

# 15. Zero-back-compat Layer B: B2_* cap enforced on uncommented prod .blood lines (cap 0); ignores
#     hex literals, // comments, and test files; counts cli_verdict_test.blood.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/compiler/drive"
cat > "$repo/pkg/foo/b2.blood" <<'BLOOD'
let hex: u64 = 0xA1B2_C3D4u64
// B2_COMMENT_ONLY
let tail: u64 = 1 // B2_TRAILING_COMMENT
BLOOD
printf 'let t: str = "B2_IN_TEST"\n' > "$repo/pkg/foo/b2_tests.blood"
printf 'let t2: str = "B2_IN_TEST2"\n' > "$repo/pkg/foo/b2_test.blood"
git -C "$repo" add pkg
expect_ok_grep "Layer B passes at cap 0 and ignores hex/comments/tests" "ok   prod .blood B2_* code lines (0 / cap 0)" --strict

printf 'let v1: str = "B2_V1"\n' >> "$repo/pkg/foo/b2.blood"
git -C "$repo" add pkg/foo/b2.blood
expect_fail_grep "Layer B fails above cap 0" "prod .blood B2_* code lines grew (1 > cap 0)" --strict

printf 'let v2: str = "B2_V2"\n' > "$repo/compiler/drive/cli_verdict_test.blood"
git -C "$repo" add compiler/drive/cli_verdict_test.blood
expect_fail_grep "Layer B fails above cap 0 and counts cli_verdict_test.blood" "prod .blood B2_* code lines grew (2 > cap 0)" --strict

git -C "$repo" rm -qf compiler/drive/cli_verdict_test.blood
printf 'let t3: str = "B2_UT"\n' > "$repo/pkg/foo/untracked_tests.blood"
printf 'let v2: str = "B2_UNTRACKED"\n' > "$repo/pkg/foo/untracked_b2.blood"
expect_fail_grep "Layer B counts untracked prod .blood and skips untracked tests" "prod .blood B2_* code lines grew (2 > cap 0)" --strict

# 16. Zero-back-compat Layer C: diff-only guard catches new B2_* (incl. CI/scripts), legacy
#     <compat-noun>, and deprecated outside spec dirs; skips when BASE_REF is unset.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/pkg/http" "$repo/scripts" "$repo/.github/workflows"
printf 'fn base() {}\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
git -C "$repo" commit -qm "base"
git -C "$repo" update-ref refs/remotes/origin/main HEAD

printf 'export B2_BAR=1\n' > "$repo/scripts/run.sh"
printf 'env:\n  B2_CI: 1\n' > "$repo/.github/workflows/ci.yml"
printf '/// legacy fallback path\n' >> "$repo/pkg/foo/a.blood"
printf '/// deprecated helper\n' >> "$repo/pkg/foo/a.blood"
printf '/// deprecated RFC header\n' > "$repo/pkg/http/spec.blood"
git -C "$repo" add pkg scripts .github

expect_ok_grep "Layer C skips when BASE_REF is unset (even if origin/main exists)" "diff-only back-compat check skipped (BASE_REF unset)" --strict

if (cd "$repo" && BASE_REF=no-such-branch sh "$tool" --strict >"$out" 2>&1) \
    && grep -qF "diff-only back-compat check skipped (BASE_REF=no-such-branch not resolvable)" "$out"; then
    ok "Layer C skips when BASE_REF is unresolvable"
else
    no "Layer C should skip when BASE_REF is unresolvable"
fi

# Add the prod .blood B2_* line after the skip checks so Layer B stays clean before testing Layer C.
printf 'let x: str = "B2_FOO"\n' >> "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1); then
    no "Layer C catches new B2_FOO, script/CI B2_*, legacy fallback, deprecated (expected fail)"
elif grep -qF "pkg/foo/a.blood: new B2_* reference:" "$out" \
    && grep -qF "scripts/run.sh: new B2_* reference:" "$out" \
    && grep -qF ".github/workflows/ci.yml: new B2_* reference:" "$out" \
    && grep -qF "pkg/foo/a.blood: new legacy compat phrase:" "$out" \
    && grep -qF "pkg/foo/a.blood: new deprecated note:" "$out" \
    && ! grep -qF "pkg/http/spec.blood" "$out"; then
    ok "Layer C catches new B2_*, legacy fallback, deprecated and allows spec-dir deprecated"
else
    no "Layer C output mismatch"
fi

printf 'fn base() {}\n/// legacy alias for old\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" rm -qf scripts/run.sh .github/workflows/ci.yml
git -C "$repo" add pkg/foo/a.blood
if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1); then
    no "Layer C catches new legacy alias (expected fail)"
elif grep -qF "pkg/foo/a.blood: new legacy compat phrase:" "$out"; then
    ok "Layer C catches new legacy alias"
else
    no "Layer C missing legacy alias message"
fi

mkdir -p "$repo/scripts"
# Waived lines stay out of Layer B (comment/script only, cap 0 on uncommented prod .blood B2_*): test Layer C waivers
# via a waived .blood compat comment plus a waived B2_* export and unset in scripts/.
printf 'fn base() {}\n/// legacy fallback // compat: expires: 2027-01-10 (docs/blood-debt.md row 27)\n' > "$repo/pkg/foo/a.blood"
printf 'unset B2_FOO\nexport B2_WAIVED=1 # compat: expires: 2027-01-10 (docs/blood-debt.md row 27)\n' > "$repo/scripts/clean.sh"
git -C "$repo" add pkg/foo/a.blood scripts/clean.sh
if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1) \
    && grep -qF "no new unwaived back-compat or B2_* in diff vs" "$out"; then
    ok "Layer C allows waived line and unset B2_FOO"
else
    no "Layer C should allow waived line and unset B2_FOO"
fi

printf 'fn base() {}\nlet bad: str = "B2_BYPASS" // compat: EXPIRES: 2020-01-01\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1); then
    no "Layer C rejects uppercase EXPIRES waiver (expected fail)"
elif grep -qF "pkg/foo/a.blood: new B2_* reference:" "$out"; then
    ok "Layer C rejects uppercase EXPIRES waiver"
else
    no "Layer C uppercase EXPIRES waiver output mismatch"
fi

# Git prefixes added lines with +, so this hunk contains a fake +++ header.
printf 'fn base() {}\n++ b/foo_tests.blood\n/// deprecated helper\n' > "$repo/pkg/foo/a.blood"
BASE_REF=main expect_fail_grep "Layer C ignores a fake file header in a hunk" \
    "pkg/foo/a.blood: new deprecated note:" --strict

git -C "$repo" checkout -q HEAD -- pkg/foo/a.blood
git -C "$repo" config core.quotepath true
printf '/// deprecated helper\n' > "$repo/pkg/foo/日本語.blood"
git -C "$repo" add pkg/foo/日本語.blood
BASE_REF=main expect_fail_grep "Layer C scans non-ASCII paths even when Git quotes them" \
    "pkg/foo/日本語.blood: new deprecated note:" --strict

# 17. Check #10 scans non-ignored untracked files, skipping tests, ignored, symlinks, binary, nested repos.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/pkg/nested" "$repo/tools"
printf 'ignored.blood\n' > "$repo/.gitignore"
printf 'fn base() {}\n' > "$repo/pkg/foo/base.blood"
git -C "$repo" add .gitignore pkg/foo/base.blood
git -C "$repo" commit -qm "base"
git -C "$repo" config core.quotepath true
printf '/// @deprecated\nlet t: str = "B2_TEST"\n' > "$repo/pkg/foo/new_tests.blood"
printf '/// @deprecated\nlet i: str = "B2_IGN"\n' > "$repo/pkg/foo/ignored.blood"
printf '/// deprecated\n' > "$repo/pkg/foo/with space_tests.blood"
printf 'B2_BIN\0\n' > "$repo/pkg/foo/bin.blood"
printf 'B2_SELF=1\n' > "$repo/tools/kaizen-check-extra.sh"
ln -s new_tests.blood "$repo/pkg/foo/link.blood"
ln -s /nonexistent "$repo/pkg/foo/dangling.blood"
git -C "$repo/pkg/nested" init -q
printf '/// @deprecated\n' > "$repo/pkg/nested/sub.blood"
BASE_REF=HEAD expect_ok_grep "Check #10 skips untracked tests, ignored, binary, symlinks, excluded, nested repos" \
    "no new unwaived back-compat or B2_* in diff vs" --strict
unset BASE_REF
printf '/// @deprecated("old")\n' > "$repo/pkg/foo/日本語_new.blood"
expect_fail_grep "Layer A catches untracked non-ASCII prod .blood" "pkg/foo/日本語_new.blood:1:" --strict
rm -f "$repo/pkg/foo/日本語_new.blood"
printf 'let x: str = "B2_NEW"\n/// deprecated note\n' > "$repo/pkg/foo/new file.blood"
printf '/// deprecated note\n' > "$repo/pkg/foo/日本語_diff.blood"
BASE_REF=HEAD expect_fail_grep "Layer C catches untracked B2_* in spaced path" "pkg/foo/new file.blood: new B2_* reference:" --strict
BASE_REF=HEAD expect_fail_grep "Layer C catches untracked deprecated in spaced path" "pkg/foo/new file.blood: new deprecated note:" --strict
BASE_REF=HEAD expect_fail_grep "Layer C catches untracked deprecated in non-ASCII path" "pkg/foo/日本語_diff.blood: new deprecated note:" --strict

# 18. Check #5: real calendar-date validation (incl. leap years and leading-zero months/days),
#     past-due rejection, and <=30d horizon enforcement repo-wide.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/tools"
printf '/// compat: expires: 2026-12-18 (today)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_ok_grep "Check #5 accepts today (0d ahead)" "temporary expiry tags valid and within 30d (2026-12-18..2027-01-17)" --strict

printf '/// compat: expires: 2027-01-17 (exact 30d across year boundary)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_ok "Check #5 accepts exact 30d horizon across year rollover" --strict

printf '/// compat: expires: 2027-01-18 (31d ahead)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 rejects 31d horizon" "exceeds 30-day horizon > 2027-01-17" --strict

printf '/// compat: expires: 2099-12-31\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 rejects far-future 2099-12-31 waiver" "exceeds 30-day horizon > 2027-01-17" --strict

printf '/// compat: expires: 2026-12-17\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 rejects yesterday (expired)" "expired < 2026-12-18" --strict

printf '/// compat: expires: 1999-12-31\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 rejects pre-2000 expired date" "expired < 2026-12-18" --strict

for _bad in 2026-02-31 2026-13-01 2026-00-10 2026-01-00 2026-04-31 0000-01-01; do
    printf '/// compat: expires: %s\n' "$_bad" > "$repo/pkg/foo/a.blood"
    git -C "$repo" add pkg/foo/a.blood
    expect_fail_grep "Check #5 rejects invalid calendar date $_bad" "invalid calendar date '$_bad'" --strict
done

for _mal in 2026-2-5 2026-12-209 2026-12-20-1 2026-12 2026-12- 2026-12-20oops 2026-12-20_extra 20261220 2026; do
    printf '/// compat: expires: %s (#42)\n' "$_mal" > "$repo/pkg/foo/a.blood"
    git -C "$repo" add pkg/foo/a.blood
    expect_fail_grep "Check #5 rejects malformed compat date $_mal" "invalid expires date '$_mal'" --strict
done

for _mal_plain in 2026-12 2026-12- 2026-12-20oops; do
    printf '/// expires: %s\n' "$_mal_plain" > "$repo/pkg/foo/a.blood"
    git -C "$repo" add pkg/foo/a.blood
    expect_fail_grep "Check #5 rejects malformed plain expires date $_mal_plain" "invalid expires date '$_mal_plain'" --strict
done

printf '/// expires: 2026-12-20, next\n/// (expires: 2026-12-20)\n/// [expires: 2026-12-20]; `expires: 2026-12-20`.\n/// "expires: 2026-12-20" <expires: 2026-12-20>\n/// compat: expires: YYYY-MM-DD (doc placeholder)\n/// expires: YYYY-MM-DD (doc placeholder)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_ok "Check #5 accepts enclosing punctuation and YYYY-MM-DD placeholders" --strict

printf '/// compat: expires: 2024-02-29\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2024-02-20 expect_ok "Check #5 accepts leap day 2024-02-29" --strict

printf '/// compat: expires: 2026-02-29\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2026-02-20 expect_fail_grep "Check #5 rejects non-leap 2026-02-29" "invalid calendar date '2026-02-29'" --strict

printf '/// compat: expires: 2000-02-29\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2000-02-20 expect_ok "Check #5 accepts 400-year leap day 2000-02-29" --strict

printf '/// compat: expires: 2100-02-29\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2100-02-20 expect_fail_grep "Check #5 rejects 100-year non-leap 2100-02-29" "invalid calendar date '2100-02-29'" --strict

printf '/// compat: expires: 2024-03-02\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2024-02-01 expect_ok "Check #5 leap-year +30d accepts 2024-03-02" --strict
printf '/// compat: expires: 2024-03-03\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2024-02-01 expect_fail_grep "Check #5 leap-year +30d rejects 2024-03-03" "exceeds 30-day horizon > 2024-03-02" --strict

printf '/// compat: expires: 2026-03-03\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2026-02-01 expect_ok "Check #5 non-leap +30d accepts 2026-03-03" --strict
printf '/// compat: expires: 2026-03-04\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2026-02-01 expect_fail_grep "Check #5 non-leap +30d rejects 2026-03-04" "exceeds 30-day horizon > 2026-03-03" --strict

printf '/// compat: expires: 2026-08-09\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
FAKE_TODAY=2026-08-01 expect_ok "Check #5 parses leading-zero 08/09 as decimal" --strict
FAKE_TODAY=2026-12-18

_rc=0
(cd "$repo" && FAKE_TODAY=2026-02-31 sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 2 ] && grep -qF "kaizen-check: invalid UTC date: 2026-02-31" "$out"; then
    ok "Check #5 rejects invalid UTC date from date command (exit 2)"
else
    no "Check #5 invalid UTC date (expected exit 2, got $_rc)"
fi

printf '/// first expires: 2027-01-01 then expires: 2026-02-31\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 catches invalid second expires tag on same line" "invalid calendar date '2026-02-31'" --strict

printf '/// expires: expires: 2099-12-31\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 catches repeated expires label hiding >30d date" "exceeds 30-day horizon > 2027-01-17" --strict

printf '/// expires: expires: 2020-01-01\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 catches repeated expires label hiding expired date" "expired < 2026-12-18" --strict

printf '/// expires: compat: expires: 20261220 (#42)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 preserves compat prefix after ignored expires label" "invalid expires date '20261220'" --strict

printf '/// expires: 0, expires: 2099-12-31\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 catches >30d date after ignored numeric expires field" "exceeds 30-day horizon > 2027-01-17" --strict

printf '/// compat: compat: expires: 20261220 (#42)\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
expect_fail_grep "Check #5 catches repeated compat label before malformed date" "invalid expires date '20261220'" --strict

printf 'let x = Foo { expires: 0 }\nlet y = Bar { expires: 3600 }\nlet z = Baz { expires: 0u64 }\n/// foo_expires: 2099-12-31\n' > "$repo/pkg/foo/a.blood"
printf '/// compat: expires: 2099-12-31 and 2026-02-31\n' > "$repo/tools/kaizen-check-test.sh"
git -C "$repo" add pkg/foo/a.blood tools/kaizen-check-test.sh
expect_ok "Check #5 ignores numeric fields, prefixed identifiers, and tools/kaizen-check-test.sh" --strict

printf '/// expires: 2099-12-31\n' > "$repo/tools/kaizen-check"
git -C "$repo" add tools/kaizen-check
expect_fail_grep "Check #5 still scans tools/kaizen-check itself" "tools/kaizen-check:1:" --strict
git -C "$repo" rm -qf tools/kaizen-check

printf 'prefix\tpkg/a\tfoo\t3\t# expires: 2099-12-31\n' > "$repo/tools/folder-shape-ratchet.tsv"
mkdir -p "$repo/pkg/a"
: > "$repo/pkg/a/foo_1.blood"; : > "$repo/pkg/a/foo_2.blood"; : > "$repo/pkg/a/foo_3.blood"
git -C "$repo" add tools/folder-shape-ratchet.tsv pkg/a
expect_fail_grep "Check #5 rejects plain expires >30d in ratchet file" "exceeds 30-day horizon > 2027-01-17" --strict

# 19. Check #5 scans non-ignored untracked files and skips ignored, binary, symlinks, nested repos.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/pkg/nested"
printf 'ignored.blood\n' > "$repo/.gitignore"
printf '/// compat: expires: 2099-12-31\n' > "$repo/pkg/foo/ignored.blood"
printf 'expires: 2099-12-31\0\n' > "$repo/pkg/foo/bin.blood"
ln -s ignored.blood "$repo/pkg/foo/link.blood"
ln -s /nonexistent "$repo/pkg/foo/dangling.blood"
git -C "$repo/pkg/nested" init -q
printf '/// compat: expires: 2099-12-31\n' > "$repo/pkg/nested/sub.blood"
git -C "$repo" add .gitignore
git -C "$repo" config core.quotepath true
expect_ok "Check #5 skips ignored, binary, symlinks, and nested repos" --strict

printf '/// compat: expires: 2099-12-31\n' > "$repo/pkg/foo/untracked file.blood"
expect_fail_grep "Check #5 catches >30d in untracked spaced path" "pkg/foo/untracked file.blood:1:" --strict
rm -f "$repo/pkg/foo/untracked file.blood"

printf '/// compat: expires: 2026-02-31\n' > "$repo/pkg/foo/日本語.blood"
expect_fail_grep "Check #5 catches invalid date in untracked non-ASCII path" "pkg/foo/日本語.blood:1:" --strict
rm -f "$repo/pkg/foo/日本語.blood"

# 20. Check #5 diff-only debt reference for new/changed compat: expires lines.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/docs"
printf '/// legacy note (compat: expires: 2027-01-10)\nfn keep() {}\n' > "$repo/pkg/foo/existing.blood"
git -C "$repo" add pkg/foo/existing.blood
git -C "$repo" commit -qm "base"
git -C "$repo" update-ref refs/remotes/origin/main HEAD

printf 'fn untouched_ok() {}\n' >> "$repo/pkg/foo/existing.blood"
git -C "$repo" add pkg/foo/existing.blood
BASE_REF=main expect_ok_grep "Check #5 allows untouched pre-existing compat: expires without debt ref" \
    "new compat: expires tags carry a debt reference vs" --strict

printf '/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/new_missing.blood"
git -C "$repo" add pkg/foo/new_missing.blood
unset BASE_REF
expect_ok_grep "Check #5 skips debt-ref check when BASE_REF is unset" \
    "diff-only compat: expires debt-ref check skipped (BASE_REF unset)" --strict
BASE_REF=no-such-branch expect_ok_grep "Check #5 skips debt-ref check when BASE_REF is unresolvable" \
    "diff-only compat: expires debt-ref check skipped (BASE_REF=no-such-branch not resolvable)" --strict
BASE_REF=main expect_fail_grep "Check #5 rejects new compat: expires without debt ref" \
    "pkg/foo/new_missing.blood: /// compat: expires: 2027-01-10" --strict

for _ok in \
    '/// compat: expires: 2027-01-10 (docs/blood-debt.md row 27)' \
    '/// compat: expires: 2027-01-10 (blood-debt row 27)' \
    '/// compat: expires: 2027-01-10 (blood-debt#27)' \
    '/// compat: expires: 2027-01-10 (blood-debt #27)' \
    '/// compat: expires: 2027-01-10 (#42)' \
    '/// compat: expires: 2027-01-10 (debt #42)'; do
    printf '%s\n' "$_ok" > "$repo/pkg/foo/new_missing.blood"
    git -C "$repo" add pkg/foo/new_missing.blood
    BASE_REF=main expect_ok "Check #5 accepts debt ref: $_ok" --strict
done

for _noref in \
    '/// compat: expires: 2027-01-10 (docs/blood-debt.md)' \
    '/// compat: expires: 2027-01-10 (blood-debtXmd row 27)' \
    '/// compat: expires: 2027-01-10 (myblood-debt row 27)' \
    '/// compat: expires: 2027-01-10 (#0)' \
    '/// compat: expires: 2027-01-10 (foo#42)' \
    '/// compat: expires: 2027-01-10 (#42abc)' \
    '# compat: expires: 2027-01-10'; do
    printf '%s\n' "$_noref" > "$repo/pkg/foo/new_missing.blood"
    git -C "$repo" add pkg/foo/new_missing.blood
    BASE_REF=main expect_fail_grep "Check #5 rejects non-debt ref: $_noref" \
        "new compat: expires tag(s) missing debt reference" --strict
done

git -C "$repo" rm -qf pkg/foo/new_missing.blood
printf '/// legacy note (compat: expires: 2027-01-12)\nfn keep() {}\n' > "$repo/pkg/foo/existing.blood"
git -C "$repo" add pkg/foo/existing.blood
BASE_REF=main expect_fail_grep "Check #5 rejects modified compat: expires without debt ref" \
    "pkg/foo/existing.blood:" --strict
git -C "$repo" checkout -q HEAD -- pkg/foo/existing.blood

printf '/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/untracked_missing.blood"
BASE_REF=main expect_fail_grep "Check #5 rejects untracked compat: expires without debt ref" \
    "pkg/foo/untracked_missing.blood:" --strict
rm -f "$repo/pkg/foo/untracked_missing.blood"

printf '| 1 | shim (compat: expires: 2027-01-10) | 1 | done |\n' > "$repo/docs/blood-debt.md"
git -C "$repo" add docs/blood-debt.md
BASE_REF=main expect_ok "Check #5 exempts docs/blood-debt.md from debt-ref self-reference" --strict

printf '++ b/docs/blood-debt.md\n/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/spoof.blood"
git -C "$repo" add pkg/foo/spoof.blood
BASE_REF=main expect_fail_grep "Check #5 ignores fake diff header in hunk" \
    "pkg/foo/spoof.blood:" --strict
git -C "$repo" rm -qf pkg/foo/spoof.blood

printf '/// compat: expires: 2026-12\n' > "$repo/pkg/foo/incomplete.blood"
git -C "$repo" add pkg/foo/incomplete.blood
BASE_REF=main expect_fail_grep "Check #5 flags incomplete compat: expires in debt-ref validator too" \
    "new compat: expires tag(s) missing debt reference" --strict
git -C "$repo" rm -qf pkg/foo/incomplete.blood

printf '/// expires: compat: expires: 2027-01-10\n' > "$repo/pkg/foo/repeat_debt.blood"
BASE_REF=main expect_fail_grep "Check #5 flags untracked repeated-label compat: expires without debt ref" \
    "pkg/foo/repeat_debt.blood:" --strict
git -C "$repo" add pkg/foo/repeat_debt.blood
BASE_REF=main expect_fail_grep "Check #5 flags tracked repeated-label compat: expires without debt ref" \
    "pkg/foo/repeat_debt.blood:" --strict
git -C "$repo" rm -qf pkg/foo/repeat_debt.blood

printf '/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/a:b.blood"
BASE_REF=main expect_fail_grep "Check #5 catches untracked colon path in debt-ref check" \
    "pkg/foo/a:b.blood:" --strict
git -C "$repo" add -- "pkg/foo/a:b.blood"
BASE_REF=main expect_fail_grep "Check #5 catches tracked colon path in debt-ref check" \
    "pkg/foo/a:b.blood:" --strict
git -C "$repo" rm -qf -- "pkg/foo/a:b.blood"
printf '/// compat: expires: 2026-02-31 (#42)\n' > "$repo/pkg/foo/a:b.blood"
expect_fail_grep "Check #5 catches invalid date in untracked colon path" \
    "pkg/foo/a:b.blood:1:" --strict
rm -f "$repo/pkg/foo/a:b.blood"

printf '/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/eq=1.blood"
BASE_REF=main expect_fail_grep "Check #5 catches untracked equals-sign path" \
    "pkg/foo/eq=1.blood:" --strict
rm -f "$repo/pkg/foo/eq=1.blood"

for _kind in quote backslash tab; do
    case "$_kind" in
        quote) _special='q"u.blood' ;;
        backslash) _special='b\s.blood' ;;
        tab) _special=$(printf 't\tb.blood') ;;
    esac
    if printf '/// compat: expires: 2027-01-10\n' > "$repo/pkg/foo/$_special" 2>/dev/null; then
        BASE_REF=main expect_fail_grep "Check #5 catches untracked $_kind path in debt-ref check" \
            "pkg/foo/$_special:" --strict
        git -C "$repo" add -- "pkg/foo/$_special"
        BASE_REF=main expect_fail_grep "Check #5 catches tracked C-quoted $_kind diff path in debt-ref check" \
            "pkg/foo/$_special:" --strict
        git -C "$repo" rm -qf -- "pkg/foo/$_special"
    fi
done
unset BASE_REF

# 21. Shallow-clone BASE_REF fallback: when merge-base fails because HEAD is grafted,
#     a direct parent of HEAD still drives diff-only checks (#5 and #10c) instead of
#     printing "not resolvable", while an unrelated commit stays unresolvable even if
#     referenced as a fake "parent <sha>" line inside the commit message body.
new_repo
up=$repo
mkdir -p "$up/pkg/foo"
printf 'fn base() {}\n' > "$up/pkg/foo/a.blood"
git -C "$up" add pkg/foo/a.blood
git -C "$up" commit -qm "base-1"
printf 'fn base2() {}\n' >> "$up/pkg/foo/a.blood"
git -C "$up" add pkg/foo/a.blood
git -C "$up" commit -qm "base-2"
git -C "$up" branch -M main
main_sha=$(git -C "$up" rev-parse HEAD)

git -C "$up" checkout -q --orphan other
git -C "$up" rm -rfq .
printf 'fn other() {}\n' > "$up/other.blood"
git -C "$up" add other.blood
git -C "$up" commit -qm "unrelated"
other_sha=$(git -C "$up" rev-parse HEAD)

git -C "$up" checkout -q -b feat "$main_sha"
printf '/// legacy fallback path\n/// compat: expires: 2027-01-10\n' >> "$up/pkg/foo/a.blood"
git -C "$up" add pkg/foo/a.blood
git -C "$up" commit -qm "$(printf 'feat\n\nparent %s\n' "$other_sha")"

idx=$((idx + 1))
repo=$work/r$idx
git clone -q --depth=1 --branch=feat "file://$up" "$repo"
git -C "$repo" checkout -q --detach HEAD
git -C "$repo" fetch -q --depth=1 origin main:refs/remotes/origin/main other:refs/remotes/origin/other
if git -C "$repo" merge-base origin/main HEAD >/dev/null 2>&1; then
    no "shallow fixture unexpectedly has a merge-base"
else
    ok "shallow fixture hides merge-base for origin/main"
fi

if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1); then
    no "shallow detached HEAD with BASE_REF=main runs diff-only checks (expected fail)"
elif grep -qF "pkg/foo/a.blood: new legacy compat phrase:" "$out" \
    && grep -qF "new compat: expires tag(s) missing debt reference" "$out" \
    && ! grep -qF "not resolvable" "$out"; then
    ok "shallow detached HEAD resolves direct parent via origin/BASE_REF"
else
    no "shallow detached HEAD with BASE_REF=main output mismatch"
fi

if (cd "$repo" && BASE_REF="$main_sha" sh "$tool" --strict >"$out" 2>&1); then
    no "shallow detached HEAD with raw SHA BASE_REF runs diff-only checks (expected fail)"
elif grep -qF "pkg/foo/a.blood: new legacy compat phrase:" "$out" \
    && grep -qF "new compat: expires tag(s) missing debt reference" "$out" \
    && ! grep -qF "not resolvable" "$out"; then
    ok "shallow detached HEAD resolves direct parent via raw BASE_REF SHA"
else
    no "shallow detached HEAD with raw SHA BASE_REF output mismatch"
fi

BASE_REF="$other_sha" expect_ok_grep "shallow detached HEAD ignores non-parent BASE_REF and body parent header" \
    "diff-only back-compat check skipped (BASE_REF=$other_sha not resolvable)" --strict
unset BASE_REF

# 22. Check #11: std silent-clone ratchet rejects unlisted Clone-bounded pub fn and allows *_cloned.
new_repo
mkdir -p "$repo/std"
printf 'pub fn foo<T: std.Clone>(v: Vec<T>) -> T\n' > "$repo/std/foo.blood"
git -C "$repo" add std/foo.blood
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #11 rejects unlisted silent-clone pub fn (expected failure, got exit 0)"
elif grep -qF "std/foo.blood:1: foo" "$out" && grep -qF "docs/style.md" "$out"; then
    ok "Check #11 rejects unlisted silent-clone pub fn"
else
    no "Check #11 rejects unlisted silent-clone pub fn (output mismatch)"
fi

mkdir -p "$repo/tools"
printf 'std/foo.blood\tfoo\n' > "$repo/tools/std-silent-clone-ratchet.tsv"
git -C "$repo" add tools/std-silent-clone-ratchet.tsv
expect_ok_grep "Check #11 allows pinned silent-clone pub fn" "ok   std silent-clone (1 pub fn(s) pinned)" --strict

printf 'pub fn foo_cloned<T: std.Clone>(v: Vec<T>) -> T\n' > "$repo/std/foo.blood"
git -C "$repo" add std/foo.blood
expect_ok_grep "Check #11 warns on stale ratchet row without failing" "warn stale std silent-clone ratchet (1 entry(s))" --strict

git -C "$repo" rm -qf tools/std-silent-clone-ratchet.tsv
expect_ok_grep "Check #11 allows foo_cloned with std.Clone bound" "ok   std silent-clone (0 pub fn(s) pinned)" --strict

# 23. Check #12: per-directory symbol ratchet (absent, header-only, stripping, boundaries,
#     untracked/ignored/test files, cap/stale, validation, and -private.tsv merge).
new_repo
expect_ok_grep "Check #12 absent TSV passes with 0 entries" "ok   symbol ratchet (0 entries)" --strict

mkdir -p "$repo/tools"
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
# header-only symbol ratchet
# symbol<TAB>dir<TAB>cap

   # indented comment
TSV
git -C "$repo" add tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 header-only TSV passes with 0 entries" "ok   symbol ratchet (0 entries)" --strict

mkdir -p "$repo/pkg/a/sub" "$repo/pkg/ab"
printf 'pkg/a/ignored.blood\n' > "$repo/.gitignore"
cat > "$repo/pkg/a/clean.blood" <<'BLOOD'
// Bytes in line comment
/* Bytes in single-line block comment */
/* multi-line
   Bytes
   std.bytes.Bytes */
let s1 = "Bytes"
let s2 = "escaped \" Bytes \""
let r1 = r"Bytes"
let r2 = r#"Bytes "std.bytes.Bytes" "#
let r3 = br##"Bytes"#still"##
let b1 = b"Bytes"
let blk = """
Bytes
"""
let q1 = quote { Bytes }
let q2 = quote {
    let inner = "}"
    { std.bytes.Bytes }
}
let id1 = MyBytes
let id2 = Bytes2
let id3 = foo_Bytes
let id4 = Bytes_bar
let ok_raw = r#"""#
BLOOD
# Check #2 shares the stripper: raw string holding unsafe must be ignored.
printf 'let raw_u = r#"unsafe .copy()"#\n' > "$repo/pkg/a/raw_ok.blood"
# Ignored file, sibling prefix dir, and tools/kaizen-check* must be excluded.
printf 'let x = Bytes\n' > "$repo/pkg/a/ignored.blood"
printf 'let x = Bytes\n' > "$repo/pkg/ab/sibling.blood"
printf 'let x = Bytes\n' > "$repo/tools/kaizen-check-extra.blood"
printf 'Bytes\tpkg/a\t0\t# keep clean (expires: 2027-01-10)\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add .gitignore pkg/a/clean.blood pkg/a/raw_ok.blood pkg/ab/sibling.blood tools/kaizen-check-extra.blood tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 cap=0 ignores comments/strings/raw/block/quote/identifiers and excluded paths" \
    "ok   symbol ratchet (1 entry)" --strict

# Real code occurrence in tracked file fails cap=0 (even with CRLF and inline space comment).
printf 'let a: std.bytes.Bytes = std.bytes.Bytes.new()\n' > "$repo/pkg/a/use.blood"
git -C "$repo" add pkg/a/use.blood
expect_fail_grep "Check #12 cap=0 fails on added code occurrence" "symbol ratchet regression" --strict
if grep -qF "Bytes	pkg/a: 2 (cap 0, +2)" "$out"; then
    ok "Check #12 regression reports exact symbol, dir, count, cap"
else
    no "Check #12 regression reports exact symbol, dir, count, cap"
fi
expect_ok "Check #12 --warn-only exits 0 on violation" --warn-only
expect_ok "Check #12 --private-leaks-only skips symbol ratchet" --private-leaks-only

# Dotted symbol matches std.bytes.Bytes.new(), Option<...>, (...), x: ..., and non-overlapping a.a.
cat > "$repo/pkg/a/sub/nested_tests.blood" <<'BLOOD'
fn t(x: std.bytes.Bytes) -> Option<std.bytes.Bytes> {
    let y = (std.bytes.Bytes)
    let ov = a.a.a + xa.a.a
}
BLOOD
# Untracked file with '=' and space in name is also scanned.
printf 'let z = Bytes\n' > "$repo/pkg/a/a=1 b.blood"
git -C "$repo" add pkg/a/sub/nested_tests.blood
printf 'Bytes\tpkg/a\t6 # exact with untracked and tests\r\na.a\tpkg/a\t2\nstd.bytes.Bytes\tpkg/a\t5\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 count==cap passes across dotted, non-overlapping, tests, untracked, CRLF, and special filenames" \
    "ok   symbol ratchet (3 entries)" --strict
if grep -qF "warn stale symbol ratchet" "$out"; then
    no "Check #12 exact cap emits no stale warning"
else
    ok "Check #12 exact cap emits no stale warning"
fi

# Nested dirs both count the same file; count < cap warns stale without failing --strict;
# missing dir with cap > 0 warns stale; missing dir with cap == 0 is clean.
printf 'Bytes\tpkg\t8\nBytes\tpkg/a\t10\nBytes\tpkg/missing_zero\t0\nGhost\tpkg/missing_pos\t2\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 count<cap warns stale without failing --strict" \
    "warn stale symbol ratchet (3 entry(s))" --strict
if grep -qF "Bytes	pkg: 7 (cap 8 -> lower to 7)" "$out" \
    && grep -qF "Bytes	pkg/a: 6 (cap 10 -> lower to 6)" "$out" \
    && grep -qF "Ghost	pkg/missing_pos: 0 (cap 2 -> lower to 0)" "$out" \
    && ! grep -qF "missing_zero" "$out"; then
    ok "Check #12 nested dir counts and missing-dir stale lines match"
else
    no "Check #12 nested dir counts and missing-dir stale lines match"
fi

# Private companion ratchet: independent sort order, merges cleanly, works when public absent,
# and rejects cross-file duplicates.
printf 'Bytes\tpkg/ab\t1\n' > "$repo/tools/symbol-ratchet.tsv"
printf 'Bytes\tpkg/a\t6\n' > "$repo/tools/symbol-ratchet-private.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv tools/symbol-ratchet-private.tsv
expect_ok_grep "Check #12 private ratchet merges with independent sort order" \
    "ok   symbol ratchet (2 entries)" --strict

printf 'Bytes\tpkg/ab\t1\n' > "$repo/tools/symbol-ratchet-private.tsv"
git -C "$repo" add tools/symbol-ratchet-private.tsv
expect_fail_grep "Check #12 rejects duplicate (symbol, dir) across public and private" "duplicate entry" --strict

git -C "$repo" rm -qf tools/symbol-ratchet.tsv
printf 'Bytes\tpkg/ab\t1\n' > "$repo/tools/symbol-ratchet-private.tsv"
git -C "$repo" add tools/symbol-ratchet-private.tsv
expect_ok_grep "Check #12 private-only ratchet works without public file" \
    "ok   symbol ratchet (1 entry)" --strict
git -C "$repo" rm -qf tools/symbol-ratchet-private.tsv

# Validation: unsorted, duplicate, wrong column count, invalid symbol, invalid dir, invalid cap.
for spec in \
    'b	pkg/a	0\na	pkg/a	0::out of LC_ALL=C sort order::unsorted rows' \
    'a	pkg/b	0\na	pkg/a	0::out of LC_ALL=C sort order::unsorted dirs for same symbol' \
    'a	pkg/a	0\na	pkg/a	1::duplicate entry::duplicate row' \
    'a pkg/a 0::expected 3 tab-separated columns::space-separated row' \
    'a	pkg/a::expected 3 tab-separated columns::2 columns' \
    'a	pkg/a	0	extra::expected 3 tab-separated columns::4 columns' \
    '	pkg/a	0::invalid symbol::empty symbol' \
    '.Foo	pkg/a	0::invalid symbol::leading dot symbol' \
    'Foo.	pkg/a	0::invalid symbol::trailing dot symbol' \
    'Foo..Bar	pkg/a	0::invalid symbol::double dot symbol' \
    'Foo-Bar	pkg/a	0::invalid symbol::hyphen in symbol' \
    'Foo	/pkg/a	0::invalid directory::leading slash dir' \
    'Foo	pkg/a/	0::invalid directory::trailing slash dir' \
    'Foo	pkg//a	0::invalid directory::empty dir segment' \
    'Foo	.	0::invalid directory::dot dir' \
    'Foo	..	0::invalid directory::dotdot dir' \
    'Foo	pkg/./a	0::invalid directory::inner dot segment' \
    'Foo	pkg/../a	0::invalid directory::inner dotdot segment' \
    'Foo	pkg\a	0::invalid directory::backslash in dir' \
    'Foo	pkg a	0::invalid directory::space in dir' \
    'Foo	pkg/a	::cap must be a non-negative integer::empty cap' \
    'Foo	pkg/a	-1::cap must be a non-negative integer::negative cap' \
    'Foo	pkg/a	+1::cap must be a non-negative integer::plus cap' \
    'Foo	pkg/a	01::cap must be a non-negative integer::leading zero cap' \
    'Foo	pkg/a	abc::cap must be a non-negative integer::non-digit cap'
do
    body=${spec%%::*}
    rest=${spec#*::}
    needle=${rest%%::*}
    label=${rest#*::}
    printf '%s\n' "$body" | sed 's/\\n/\
/g' > "$repo/tools/symbol-ratchet.tsv"
    git -C "$repo" add tools/symbol-ratchet.tsv
    expect_fail_grep "Check #12 rejects $label" "$needle" --strict
done

# Tools dir itself: excluding tools/kaizen-check* does not exclude tools/other.blood.
printf 'let x = Bytes\n' > "$repo/tools/other.blood"
printf 'Bytes\ttools\t1\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/other.blood tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 excludes tools/kaizen-check* while counting other tools/*.blood" \
    "ok   symbol ratchet (1 entry)" --strict

# 24. Shared stripper regression tests: multiline ordinary/byte/C/block strings, nested
#     interpolations (including unescaped quotes and raw-string tokens), split-line quote,
#     multi-file awk state reset, and u64::MAX cap parity.
new_repo
mkdir -p "$repo/tools" "$repo/pkg/ml" "$repo/pkg/interp" "$repo/pkg/qt" "$repo/pkg/reset"
cat > "$repo/pkg/ml/strings.blood" <<'BLOOD'
let s1 = "line1
Bytes
line2"
let s2 = "escaped \"
Bytes
still inside"
let s3 = "escaped backslash and quote \\\"
Bytes
still inside"
let b1 = b"byte1
Bytes
${Bytes}
byte2"
let c1 = c"cstr1
Bytes
${Bytes}
cstr2"
let blk = """
Bytes
$${Bytes}
"""
let ch1 = '"'
let ch2 = '\''
let ch3 = '\\'
let ch4 = '\x41'
let ch5 = '\u{22}'
let closed_bs = "ends with backslash \\"
let after_bs: Bytes = ch1
let after_ch: Bytes = ch5
BLOOD
printf 'Bytes\tpkg/ml\t2\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/ml tools/symbol-ratchet.tsv
expect_ok_grep "Stripper preserves multiline ordinary/byte/C/block strings and escapes" \
    "ok   symbol ratchet (1 entry)" --strict

cat > "$repo/pkg/interp/cases.blood" <<'BLOOD'
let a = "${"r#"}"
let b = "${f("Bytes")}"
let c = "$${Bytes}"
let d = "${Bytes}"
let e = "$$${Bytes}"
let f_in = "${"inner ${Bytes}"}"
let g = "a ${b"x"} ${c"y"} ${r#"}"#} ${b"${"} c"
let h = "${
  "r#"
}"
let i_q = "${quote { Bytes }} ${Bytes}"
let j_q = "${quote}"
let k_q = quote {
    let inner = "${if ok { 1 } else { 2 }}"
    Bytes
}
let blk_i = """
${"r#"}
${Bytes}
$${Bytes}
"""
let tail = Bytes
BLOOD
printf 'Bytes\tpkg/interp\t6\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/interp tools/symbol-ratchet.tsv
expect_ok_grep "Stripper handles nested interpolations, unescaped quotes, and block-string holes" \
    "ok   symbol ratchet (1 entry)" --strict

# Interpolation holding `"r#"` must not swallow subsequent `.copy()` (Check #2) or `Bytes` (Check #12).
cat > "$repo/pkg/interp/bad.blood" <<'BLOOD'
let s = "${"r#"}"
let _ = x.copy()
let _ = Bytes
BLOOD
git -C "$repo" add pkg/interp/bad.blood
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Stripper catches .copy() and Bytes after nested \"r#\" interpolation"
elif grep -qF "pkg/interp/bad.blood:2:let _ = x.copy()" "$out" \
    && grep -qF "Bytes	pkg/interp: 7 (cap 6, +1)" "$out"; then
    ok "Stripper catches .copy() and Bytes after nested \"r#\" interpolation"
else
    no "Stripper catches .copy() and Bytes after nested \"r#\" interpolation (output mismatch)"
fi
git -C "$repo" rm -qf pkg/interp/bad.blood

cat > "$repo/pkg/qt/split.blood" <<'BLOOD'
let q1 = quote
{ Bytes }
let q2 = quote // comment before brace
  { Bytes }
let q3 = quote /* block
   comment */
{ Bytes }
let q4 = quote
    // another comment

{
    let inner = "}"
    Bytes
}
let quote = Bytes
let q5 = quote
Bytes
let q6 = opts.quote
{ Bytes }
BLOOD
printf 'Bytes\tpkg/qt\t3\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/qt tools/symbol-ratchet.tsv
expect_ok_grep "Stripper handles split-line quote (with comments/newlines) without swallowing non-block quote" \
    "ok   symbol ratchet (1 entry)" --strict

# Multi-file awk state reset: file 1 ends with pending quote / unterminated string / line comment.
# Cap at 1 and assert exact count 2 so a broken reset yielding <2 cannot pass via a stale-cap warning.
printf '// Bytes\nlet q = quote\n' > "$repo/pkg/reset/01_a.blood"
printf '{ Bytes }\n// line comment\n' > "$repo/pkg/reset/02_b.blood"
printf '// Bytes\nlet unterm = "oops\n' > "$repo/pkg/reset/03_c.blood"
printf 'let ok = Bytes\n' > "$repo/pkg/reset/04_d.blood"
printf 'Bytes\tpkg/reset\t1\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/reset tools/symbol-ratchet.tsv
expect_fail_grep "Check #12 resets stripper state between files in a single awk invocation" \
    "Bytes	pkg/reset: 2 (cap 1, +1)" --strict

# Header-brace suppression: quote in condition/header or decl position must not swallow the following block.
mkdir -p "$repo/pkg/hdr"
cat > "$repo/pkg/hdr/cases.blood" <<'BLOOD'
fn f(quote: bool, a: bool, s: str, cond: bool, xs: [u64]) {
    if quote
    { let _ = Bytes }
    while quote
    { let _ = Bytes }
    if a && quote
    { let _ = Bytes }
    for x in quote
    { let _ = Bytes }
    match quote
    { _ => Bytes }
    if f(quote { Bytes }) { let _ = Bytes }
    if cond { 1 } else if quote
    { let _ = Bytes } else { 2 }
    if "${quote { Bytes }}" == s { let _ = Bytes }
    match a {
        true if cond => quote { Bytes }
        false => quote { Bytes }
    }
    let _ = "${quote}"
}
fn g() -> quote
{ Bytes }
fn h(quote: bool) requires quote
{ Bytes }
struct quote
{ x: Bytes }
enum quote
{ A(Bytes) }
impl T for quote
{ fn m(x: Bytes) }
fn mline(a: bool, quote: bool) {
    if a
        && quote
    {
        let _ = Bytes
    }
}
struct Unit
const Q = quote { Bytes }
BLOOD
printf 'Bytes\tpkg/hdr\t13\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/hdr tools/symbol-ratchet.tsv
expect_fail_grep "Stripper does not treat quote in condition/decl headers as quote blocks" \
    "Bytes	pkg/hdr: 14 (cap 13, +1)" --strict
cat > "$repo/pkg/hdr/copy_bad.blood" <<'BLOOD'
fn c1(quote: bool) { if quote { x.copy() } }
fn c2(quote: bool) { if quote
{ x.copy() } }
BLOOD
printf 'Bytes\tpkg/hdr\t14\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/hdr/copy_bad.blood tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 catches .copy() inside if quote { ... } (same-line and split-line)"
elif grep -qF "pkg/hdr/copy_bad.blood:1:" "$out" && grep -qF "pkg/hdr/copy_bad.blood:3:" "$out"; then
    ok "Check #2 catches .copy() inside if quote { ... } (same-line and split-line)"
else
    no "Check #2 catches .copy() inside if quote { ... } (output mismatch)"
fi
git -C "$repo" rm -qf pkg/hdr/copy_bad.blood

# Pending quote flush at EOF (trailing LF, no trailing LF, trailing blank+comment, multi-file batch, same-line).
mkdir -p "$repo/pkg/eof_lf" "$repo/pkg/eof_nolf" "$repo/pkg/eof_cmt" "$repo/pkg/eof_b1" "$repo/pkg/eof_b2" "$repo/pkg/eof_same" "$repo/pkg/eof_interp"
printf 'const quote: u64 = 1\nconst X: u64 = quote\n' > "$repo/pkg/eof_lf/a.blood"
printf 'const quote: u64 = 1\nconst X: u64 = quote' > "$repo/pkg/eof_nolf/a.blood"
printf 'const quote: u64 = 1\nconst X: u64 = quote\n\n// trailing comment\n' > "$repo/pkg/eof_cmt/a.blood"
printf 'const quote: u64 = 1\nconst X: u64 = quote\n' > "$repo/pkg/eof_b1/01_a.blood"
printf '{ }\n// quote in comment\n' > "$repo/pkg/eof_b2/02_b.blood"
printf 'const a = quote; const b = quote\n' > "$repo/pkg/eof_same/no_semi.blood"
printf 'const a = quote; const b = quote;\n' > "$repo/pkg/eof_same/semi.blood"
printf 'let s = "${quote}"\n' > "$repo/pkg/eof_interp/a.blood"
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
quote	pkg/eof_b1	1
quote	pkg/eof_b2	0
quote	pkg/eof_cmt	1
quote	pkg/eof_interp	0
quote	pkg/eof_lf	1
quote	pkg/eof_nolf	1
quote	pkg/eof_same	3
TSV
git -C "$repo" add pkg/eof_lf pkg/eof_nolf pkg/eof_cmt pkg/eof_b1 pkg/eof_b2 pkg/eof_same pkg/eof_interp tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #12 flushes pending quote at EOF and across multi-file awk batches"
elif grep -qF "quote	pkg/eof_lf: 2 (cap 1, +1)" "$out" \
    && grep -qF "quote	pkg/eof_nolf: 2 (cap 1, +1)" "$out" \
    && grep -qF "quote	pkg/eof_cmt: 2 (cap 1, +1)" "$out" \
    && grep -qF "quote	pkg/eof_b1: 2 (cap 1, +1)" "$out" \
    && ! grep -qF "quote	pkg/eof_b2:" "$out" \
    && grep -qF "quote	pkg/eof_same: 4 (cap 3, +1)" "$out" \
    && grep -qF "quote	pkg/eof_interp: 1 (cap 0, +1)" "$out"; then
    ok "Check #12 flushes pending quote at EOF and across multi-file awk batches"
else
    no "Check #12 flushes pending quote at EOF and across multi-file awk batches (output mismatch)"
fi
git -C "$repo" rm -qrf pkg/hdr pkg/eof_lf pkg/eof_nolf pkg/eof_cmt pkg/eof_b1 pkg/eof_b2 pkg/eof_same pkg/eof_interp

# R4 regressions: split declarations (P1 #1), operand blocks in headers (P1 #2),
# and constructor-enabled `if quote { ... } is` / match & catch guards (P1 #3).
mkdir -p "$repo/pkg/r4_decl" "$repo/pkg/r4_op" "$repo/pkg/r4_is" "$repo/pkg/r4_eof"
cat > "$repo/pkg/r4_decl/a.blood" <<'BLOOD'
struct
quote { x: Bytes }
fn f() ->
quote { Bytes }
struct
// comment
quote { x: Bytes }
enum
/* block */
quote { x: Bytes }
trait
quote { fn m(x: Bytes) }
service
quote { fn m(x: Bytes) }
impl
quote { fn m(x: Bytes) }
type
quote = Bytes
struct Foo
const Q = quote { Bytes }
fn g() -> i32
const Q2 = quote { Bytes }
struct
/* multi
   line */
quote { x: Bytes }
BLOOD
cat > "$repo/pkg/r4_op/a.blood" <<'BLOOD'
fn op(a: bool, quote: bool, xs: [u64], layer: bool) {
    if { true } && quote { let _ = Bytes }
    while { true } && quote { let _ = Bytes }
    if a && { true } && quote { let _ = Bytes }
    if !{ false } && quote { let _ = Bytes }
    if (true) && { true } && quote { let _ = Bytes }
    if { true } { quote { Bytes } }
    if { quote { Bytes }; true } && quote { let _ = Bytes }
    if {
        true
    } && quote { let _ = Bytes }
    for x in { xs } { quote { Bytes } }
    if a ?? { true } && quote { let _ = Bytes }
    if a? { quote { Bytes } }
    if a is Some(v) { quote { Bytes } }
    if provide { L } { true } && quote { let _ = Bytes }
    if provide { L } { true } { quote { Bytes } }
    if layer { quote { Bytes } }
    if { true } && { false } && quote { let _ = Bytes }
    if a { true } else { quote { Bytes } }
}
fn req(quote: bool) -> i32 requires { true } && quote { Bytes } { }
BLOOD
cat > "$repo/pkg/r4_is/a.blood" <<'BLOOD'
fn is_cases(a: bool, x: u64, y: u64, quote: bool) {
    if quote { Bytes } is _ { }
    if quote {
        Bytes
    } /* c */ is _ { }
    if quote { Bytes } is _ { quote { Bytes } }
    if quote { Bytes } is _ && quote { Bytes } { }
    if quote { Bytes } is_ok
    if quote { Bytes } else { Bytes }
    if quote { Bytes; quote { Bytes } }
    if quote { "} is"; Bytes }
    if quote { /* } is */ Bytes }
    if { true } && quote { Bytes } is _
    if a && { true } && quote { Bytes } is _
    if a is _ && quote { Bytes } is _
    if a && quote { Bytes } is _ { }
    if (a) && quote { Bytes } is _ { }
    if quote { if quote { Bytes } }
    match x { _ if quote { Bytes } is _ => 1 }
    match x { _ if quote { Bytes } == y => 1 }
    match x { _ if { true } && quote { Bytes } => 1 }
    match x { _ => if quote { Bytes } }
    match x { _ => { if quote { Bytes } } _ if quote { Bytes } => 2 }
    match x { _ if (a) => 1, _ if quote { Bytes } => 2 }
    match x {
        _ => 1
        _ if quote { Bytes } => 2
    }
    match x { _ if a && if quote { Bytes } => 1 }
    match x { Foo { a } if quote { Bytes } => 1 }
    try { 1 } catch { _ if quote { Bytes } => 2 }
    if f() catch { _ if quote { Bytes } => true } && quote { Bytes }
}
BLOOD
printf 'if quote { Bytes' > "$repo/pkg/r4_eof/01_a.blood"
printf 'if quote { if quote { Bytes' > "$repo/pkg/r4_eof/02_b.blood"
printf 'if quote { if quote { Bytes } is _ { }' > "$repo/pkg/r4_eof/03_c.blood"
printf 'if quote.foo { Bytes }\n' > "$repo/pkg/r4_eof/04_d.blood"
printf 'if quote' > "$repo/pkg/r4_eof/05_e.blood"
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
Bytes	pkg/r4_decl	8
Bytes	pkg/r4_eof	2
Bytes	pkg/r4_is	13
Bytes	pkg/r4_op	10
quote	pkg/r4_decl	8
quote	pkg/r4_eof	5
quote.foo	pkg/r4_eof	0
TSV
git -C "$repo" add pkg/r4_decl pkg/r4_op pkg/r4_is pkg/r4_eof tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #12 handles split decls, operand blocks, and if-is / match-guard quotes"
elif grep -qF "Bytes	pkg/r4_decl: 9 (cap 8, +1)" "$out" \
    && grep -qF "quote	pkg/r4_decl: 9 (cap 8, +1)" "$out" \
    && grep -qF "Bytes	pkg/r4_op: 11 (cap 10, +1)" "$out" \
    && grep -qF "Bytes	pkg/r4_is: 14 (cap 13, +1)" "$out" \
    && grep -qF "Bytes	pkg/r4_eof: 3 (cap 2, +1)" "$out" \
    && grep -qF "quote	pkg/r4_eof: 6 (cap 5, +1)" "$out" \
    && grep -qF "quote.foo	pkg/r4_eof: 1 (cap 0, +1)" "$out"; then
    ok "Check #12 handles split decls, operand blocks, and if-is / match-guard quotes"
else
    no "Check #12 handles split decls, operand blocks, and if-is / match-guard quotes (output mismatch)"
fi
cat > "$repo/pkg/r4_is/copy_bad.blood" <<'BLOOD'
fn f() ->
quote { x.copy() }
fn g() {
    if { true } && quote { x.copy() }
    while { true } && quote { x.copy() }
    if a && { true } && quote { x.copy() }
    if !{ false } && quote { x.copy() }
    if { true } { quote { x.copy() } }
    if quote {
        x.copy()
    } else {
        y.copy()
    }
    if quote { x.copy() } is_ok
    if quote { "} is"; x.copy() }
    if quote { /* } is */ x.copy() }
    if { true } && quote { x.copy() } is _
    if a.copy() && quote { x.copy() }
    if quote { x.copy() } is _ { }
    match x { _ if quote { x.copy() } == 1 => 1 }
    match x { _ => if quote { x.copy() } }
    match x { _ => { if quote { x.copy() } } _ if quote { x.copy() } => 2 }
    match x { _ if a && if quote { x.copy() } => 1 }
}
if quote { x.copy()
BLOOD
: > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/r4_is/copy_bad.blood tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 reports exact lines for split decls, operand blocks, and speculative if-quote replay"
else
    r4_hits=$(grep -c '^  pkg/r4_is/copy_bad\.blood:' "$out" || true)
    if [ "$r4_hits" = 16 ] \
        && grep -qF "pkg/r4_is/copy_bad.blood:2:" "$out" \
        && grep -qF "pkg/r4_is/copy_bad.blood:10:" "$out" \
        && grep -qF "pkg/r4_is/copy_bad.blood:12:" "$out" \
        && grep -qF "pkg/r4_is/copy_bad.blood:18:" "$out" \
        && [ "$(grep -cF 'pkg/r4_is/copy_bad.blood:18:' "$out")" = 1 ] \
        && ! grep -qF "pkg/r4_is/copy_bad.blood:8:" "$out" \
        && ! grep -qF "pkg/r4_is/copy_bad.blood:19:" "$out" \
        && ! grep -qF "pkg/r4_is/copy_bad.blood:20:" "$out" \
        && grep -qF "pkg/r4_is/copy_bad.blood:25:" "$out"; then
        ok "Check #2 reports exact lines for split decls, operand blocks, and speculative if-quote replay"
    else
        no "Check #2 reports exact lines for split decls, operand blocks, and speculative if-quote replay (hits=$r4_hits)"
    fi
fi
# Cross-file isolation for unclosed speculative if-quote and trailing decl keyword.
mkdir -p "$repo/pkg/r4_x1" "$repo/pkg/r4_x2"
printf 'if quote { Bytes\n' > "$repo/pkg/r4_x1/01_a.blood"
printf '} is _ { }\n' > "$repo/pkg/r4_x2/02_b.blood"
printf 'const X = Bytes\nstruct\n' > "$repo/pkg/r4_x1/03_c.blood"
printf 'quote { Bytes }\n' > "$repo/pkg/r4_x2/04_d.blood"
printf 'Bytes\tpkg/r4_x1\t0\nBytes\tpkg/r4_x2\t0\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add pkg/r4_x1 pkg/r4_x2 tools/symbol-ratchet.tsv
expect_fail_grep "Check #12 isolates unclosed speculative if-quote and split decl across files" \
    "Bytes	pkg/r4_x1: 2 (cap 0, +2)" --strict
if grep -qF "Bytes	pkg/r4_x2:" "$out"; then
    no "Check #12 does not leak prev_decl from file 3 into file 4"
else
    ok "Check #12 does not leak prev_decl from file 3 into file 4"
fi
git -C "$repo" rm -qrf pkg/r4_decl pkg/r4_op pkg/r4_is pkg/r4_eof pkg/r4_x1 pkg/r4_x2

# R5 scanner parity regressions (impl headers, nested match/if, member .is, braced is patterns,
# contextual declaration position, contextual value words, bare control-transfer arm endings).
mkdir -p "$repo/pkg/r5_zero" "$repo/pkg/r5_one" "$repo/pkg/r5_bad"
cat > "$repo/pkg/r5_zero/a.blood" <<'BLOOD'
impl<T> Tr for Box<T> { }
const Q1 = quote { Bytes }
impl<T> Tr for (A, B) { fn m(xs: [u64]) { for x in xs { } } }
const Q2 = quote { Bytes }
impl<T> Tr for [u8; 4] { }
const Q3 = quote { Bytes }
type T = Vec<u64>
impl<T> Tr for Box<T> { }
const Q4 = quote { Bytes }
pub impl<T> Tr for Box<T> { }
const Q5 = quote { Bytes }
fn r5_ok(a: bool, b: bool, x: u64, q: u64, layer: u64, xs: [u64], in: bool, as: bool, is: bool, from: bool, view: bool, pub: bool, copy: bool, quote: bool) {
    if match quote { _ => 1 } is _ { quote { Bytes } }
    if x.is { quote { Bytes } }
    if (x.is) && quote { Bytes } is _ { }
    if x.r#is && quote { Bytes } is _ { }
    if a is Foo { x } { quote { Bytes } }
    if a is .None { quote { Bytes } }
    if a is Foo { x } | Bar { y } { quote { Bytes } }
    if a is Foo | Bar { y } { quote { Bytes } }
    let v = if a is .None { quote { Bytes } } else { 2 }
    let lx = layer
    quote { Bytes }
    layer
    quote { Bytes }
    if in { }
    quote { Bytes }
    if as { }
    quote { Bytes }
    if is { }
    quote { Bytes }
    if continue { }
    quote { Bytes }
    if recur { }
    quote { Bytes }
    if from { }
    quote { Bytes }
    if view { }
    quote { Bytes }
    if pub { }
    quote { Bytes }
    if copy { }
    quote { Bytes }
    for y in xs { quote { Bytes } }
    for in in in { quote { Bytes } }
    for y: Foo<T> in { xs } { quote { Bytes } }
    match x { 0 => return
    _ if quote { Bytes } == q => (), _ => () }
    match x { 0 => break
    _ if quote { Bytes } == q => (), _ => () }
    match x { 0 => continue
    _ if quote { Bytes } == q => (), _ => () }
    match x { 0 => fail
    _ if quote { Bytes } == q => (), _ => () }
    match x { 0 => return { 1 }
    _ if quote { Bytes } == q => (), _ => () }
    match x { 0 => return 1
    _ if quote { Bytes } == q => (), _ => () }
    if return
    { quote { Bytes } }
}
fn r5_req(a: bool, b: bool) requires a ensures b { quote { Bytes } }
fn r5_param(layer: u64) {}
const Q6 = quote { Bytes }
const Q7 =
    layer
    quote { Bytes }
BLOOD
printf 'if a is Foo { x: Bytes' > "$repo/pkg/r5_one/02_eof.blood"
printf 'let x = layer\nquote { Bytes }\n' > "$repo/pkg/r5_zero/03_top_layer.blood"
cat > "$repo/pkg/r5_one/a.blood" <<'BLOOD'
impl<T> Tr for Box<T> { fn m() { for x in quote { Bytes } } }
impl Tr for Foo;
fn f1() { for x in quote { Bytes } }
impl T for quote { fn m(x: Bytes) }
pub
layer
quote { Bytes }
@derive(Copy)
struct
quote { x: Bytes }
@inline
layer
quote { Bytes }
fn f2(impl: u64) {
    impl
    for x in quote { Bytes }
}
const X = quote
struct
quote { x: Bytes }
fn f3(a: bool, quote: bool) {
    if a is Foo { x: Bytes } && quote { Bytes } { }
}
BLOOD
cat > "$repo/pkg/r5_bad/copy_bad.blood" <<'BLOOD'
impl<T> Tr for Box<T> { }
const Q = quote { x.copy() }
struct
quote { x.copy() }
fn g(a: bool, b: bool, x: u64, quote: bool) {
    if match quote { _ => x.copy() } is _ { }
    if match match quote { _ => x.copy() } { _ => 1 } is _ { }
    if match a { _ => 1 } + quote { x.copy() } is _ { }
    if if quote { Bytes } is _ { true } else { false } && quote { x.copy() }
    let ok = if x.is && quote { x.copy() } is _ { 1 } else { 2 }
    if is && quote { x.copy() } is _ { }
    if a is Foo { x } && quote { x.copy() } { }
    if a is .Some { value } && quote { x.copy() } { }
    if a is Foo { x } || quote { x.copy() } { }
    if a is Foo { x: Bar { y } } && quote { x.copy() } { }
    if a is Foo | Bar { y } && quote { x.copy() } { }
    if a is r#Foo { x } && quote { x.copy() } { }
    if a is Foo { x } // note
        && quote { x.copy() } { }
    while a is Foo { x } && quote { x.copy() } { }
    if return { 1 } && quote { x.copy() }
}
BLOOD
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
Bytes	pkg/r5_bad	0
Bytes	pkg/r5_one	10
Bytes	pkg/r5_zero	0
TSV
git -C "$repo" add pkg/r5_zero pkg/r5_one pkg/r5_bad tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 and #12 handle R5 scanner cases"
else
    r5_hits=$(grep -c '^  pkg/r5_bad/copy_bad\.blood:' "$out" || true)
    if [ "$r5_hits" = 15 ] \
        && ! grep -qF "pkg/r5_bad/copy_bad.blood:2:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:4:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:6:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:7:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:8:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:9:" "$out" \
        && ! grep -qF "pkg/r5_bad/copy_bad.blood:10:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:11:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:12:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:13:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:14:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:15:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:16:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:17:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:19:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:20:" "$out" \
        && grep -qF "pkg/r5_bad/copy_bad.blood:21:" "$out" \
        && ! grep -qF "Bytes	pkg/r5_zero:" "$out" \
        && ! grep -qF "Bytes	pkg/r5_bad:" "$out" \
        && grep -qF "Bytes	pkg/r5_one: 11 (cap 10, +1)" "$out"; then
        ok "Check #2 and #12 handle R5 scanner cases"
    else
        no "Check #2 and #12 handle R5 scanner cases (hits=$r5_hits)"
    fi
fi
git -C "$repo" rm -qrf pkg/r5_zero pkg/r5_one pkg/r5_bad

# R6 scanner parity regressions (nested match/operand brace before `is`, `fail is`, contextual
# `for` binders, contextual `namespace` names, nested `quote` patterns inside braced patterns).
mkdir -p "$repo/pkg/r6_zero" "$repo/pkg/r6_one" "$repo/pkg/r6_bad"
cat > "$repo/pkg/r6_zero/a.blood" <<'BLOOD'
namespace quote
const Q0 = quote { Bytes }
fn r6_ok(a: bool, b: bool, x: u64, xs: [u64]) {
    if match a { _ => 1 } is _ && quote { Bytes } is _ { }
    if a && { b } is _ && quote { Bytes } is _ { }
    if match a { _ => 1 }
    is _ && quote { Bytes } is _ { }
    if match a { _ => 1 } /* c */ is _ && quote { Bytes } is _ { }
    if match a { _ => 1 } is _ && match b { _ => 2 } + quote { Bytes } is _ { }
    if match x.0 { _ => 1 } is _ && quote { Bytes } is _ { }
    if fail Foo { quote { Bytes } }
    for fail in xs { }
    quote { Bytes }
    for try in xs { }
    quote { Bytes }
    for provide in xs { }
    quote { Bytes }
    for _ in xs { }
    quote { Bytes }
    for quote in xs { }
    quote { Bytes }
    for (fail, y) in xs { }
    quote { Bytes }
    for Foo { y } in xs { }
    quote { Bytes }
    match a { y if quote { Bytes } is _ => 1 }
    match a { 0 => if b { 1 } else { quote { Bytes } } }
    match a { 0 => try { 1 } catch { _ if quote { Bytes } => 2 } }
}
BLOOD
printf 'namespace catch\nstruct quote { x: Bytes }\n' > "$repo/pkg/r6_one/01_ns_catch.blood"
printf 'namespace a.fail\nstruct quote { x: Bytes }\n' > "$repo/pkg/r6_one/02_ns_fail.blood"
printf 'namespace a.try\nstruct quote { x: Bytes }\n' > "$repo/pkg/r6_one/03_ns_try.blood"
printf 'namespace a.\n  catch\nstruct quote { x: Bytes }\n' > "$repo/pkg/r6_one/04_ns_split.blood"
printf 'namespace a.r#catch\nstruct quote { x: Bytes }\n' > "$repo/pkg/r6_one/05_ns_raw.blood"
printf 'namespace quote\nstruct Foo { x: Bytes }\n' > "$repo/pkg/r6_one/06_ns_quote.blood"
cat > "$repo/pkg/r6_one/07_pat.blood" <<'BLOOD'
fn r6_pat(a: bool, b: bool, ok: bool, xs: [u64]) {
    if fail is Foo { Bytes } && true { }
    if a is Foo { x: quote { Bytes } } { }
    if a is Foo { x: quote { y: Bytes } } && ok { }
    if a is Foo {
        x: quote { Bytes }
    } { }
    match a { Foo { x: quote { Bytes } } => 1 }
    for Foo { x: quote { Bytes } } in xs { }
    match a { quote { Bytes } => 1 }
    if a is Foo { x: (quote { Bytes }, 1) } { }
    if a && { b } is Foo { x: quote { Bytes } } && quote { Bytes } { }
}
BLOOD
printf 'if a is Foo { x: Bytes' > "$repo/pkg/r6_one/08_eof.blood"
cat > "$repo/pkg/r6_bad/copy_bad.blood" <<'BLOOD'
fn r6_bad(a: bool, b: bool, x: u64, quote: bool) {
    if match a { _ => 1 } is _ && quote { x.copy() } is _ { }
    if match a { _ => 1 } + quote { x.copy() } is _ { }
    if match a { _ => 1 } + match b { _ => 2 } is _ && quote { x.copy() } is _ { }
    if match a[0] { _ => 1 } is _ && quote { x.copy() } is _ { }
    if match 1 { _ => 1 } is _ && quote { x.copy() } is _ { }
    if match a { _ => 1 }.is && quote { x.copy() } is _ { }
    if match a { _ => 1 } r#is && quote { x.copy() } is _ { }
    if { b } is _ && quote { x.copy() } is _ { }
    if match a.is { _ => 1 } is _ && quote { x.copy() } is _ { }
    if fail is Foo { x } && quote { x.copy() }
    if fail /* c */ is Foo { x } && quote { x.copy() }
}
BLOOD
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
Bytes	pkg/r6_bad	0
Bytes	pkg/r6_one	15
Bytes	pkg/r6_zero	0
TSV
git -C "$repo" add pkg/r6_zero pkg/r6_one pkg/r6_bad tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 and #12 handle R6 scanner cases"
else
    r6_hits=$(grep -c '^  pkg/r6_bad/copy_bad\.blood:' "$out" || true)
    if [ "$r6_hits" = 9 ] \
        && ! grep -qF "pkg/r6_bad/copy_bad.blood:2:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:3:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:4:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:5:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:6:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:7:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:8:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:9:" "$out" \
        && ! grep -qF "pkg/r6_bad/copy_bad.blood:10:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:11:" "$out" \
        && grep -qF "pkg/r6_bad/copy_bad.blood:12:" "$out" \
        && ! grep -qF "Bytes	pkg/r6_zero:" "$out" \
        && ! grep -qF "Bytes	pkg/r6_bad:" "$out" \
        && grep -qF "Bytes	pkg/r6_one: 16 (cap 15, +1)" "$out"; then
        ok "Check #2 and #12 handle R6 scanner cases"
    else
        no "Check #2 and #12 handle R6 scanner cases (hits=$r6_hits)"
    fi
fi
git -C "$repo" rm -qrf pkg/r6_zero pkg/r6_one pkg/r6_bad

# Dotted `.is` (including trivia-separated `. is`) does not end `if` constructor lookahead, so
# a following `is quote { ... }` pattern stays flagged in Checks #2 and #12 while `a.is && quote { ... } is _`
# is stripped; `..is`, real second `is`, and fast-skip lines after `a.` remain accurate.
mkdir -p "$repo/pkg/dotis_zero" "$repo/pkg/dotis_one" "$repo/pkg/dotis_bad"
cat > "$repo/pkg/dotis_zero/a.blood" <<'BLOOD'
fn dotis_ok(a: bool, x: u64, foo: u64) {
    if a.is && quote { Bytes } is _ { }
    if a. is && quote { Bytes } is _ { }
    let s = "x".
    len()
    quote { Bytes }
}
BLOOD
cat > "$repo/pkg/dotis_one/a.blood" <<'BLOOD'
fn dotis_one(a: bool, quote: bool) {
    if a.is && quote { 1 } is quote { Bytes } { }
    if a. is && quote { 1 } is quote { Bytes } { }
    if a.
    is && quote { 1 } is quote { Bytes } { }
    if a. /* c */ is && quote { 1 } is quote { Bytes } { }
    if a. // c
    is && quote { 1 } is quote { Bytes } { }
    let s = "x".
    len()
    if quote { let b: Bytes = 0 }
    let y = a.
    // comment preserves prev_dot
    quote { v: Bytes }
}
BLOOD
printf 'fn dotis_vt(a: bool) {\n    let y = a.\013\n    quote { v: Bytes }\n    let z = a.\014// c\n    quote { v: Bytes }\n}\n' > "$repo/pkg/dotis_one/vt.blood"
cat > "$repo/pkg/dotis_bad/copy_bad.blood" <<'BLOOD'
fn dotis_bad(a: bool, b: bool, x: u64, y: u64, quote: bool) {
    if a.is && quote { 1 } is quote { x.copy() } { }
    if a. is && quote { 1 } is quote { x.copy() } { }
    if a.
    is && quote { 1 } is quote { x.copy() } { }
    if a. /* c */ is && quote { 1 } is quote { x.copy() } { }
    if a. // c
    is && quote { 1 } is quote { x.copy() } { }
    if match a.is { _ => b } is quote { x } | quote { y.copy() } { }
    if match a. is { _ => b } is quote { x } | quote { y.copy() } { }
    if match a.is { _ => b } is quote { x: quote { x.copy() } } | _ { }
    if a.is is _ && quote { x.copy() } is _ { }
    if a. is is _ && quote { x.copy() } is _ { }
    if a..is && quote { x.copy() } is _ { }
    if a.. is && quote { x.copy() } is _ { }
    if a...is && quote { x.copy() } is _ { }
    let s = "x".
    len()
    quote { x.copy() }
    let s2 = "x".
    len()
    if quote { x.copy() }
    a.
    // comment preserves prev_dot
    quote { x.copy() }
}
BLOOD
printf 'fn dotis_bad_vt(a: bool, x: u64) {\n    let y = a.\013\n    quote { v: x.copy() }\n    let z = a.\014// c\n    quote { v: x.copy() }\n}\n' > "$repo/pkg/dotis_bad/vt_bad.blood"
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
Bytes	pkg/dotis_bad	0
Bytes	pkg/dotis_one	8
Bytes	pkg/dotis_zero	0
TSV
git -C "$repo" add pkg/dotis_zero pkg/dotis_one pkg/dotis_bad tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 and #12 handle dotted-is (incl. trivia) scanner cases"
else
    dotis_hits=$(grep -c '^  pkg/dotis_bad/copy_bad\.blood:' "$out" || true)
    dotis_vt_hits=$(grep -c '^  pkg/dotis_bad/vt_bad\.blood:' "$out" || true)
    if [ "$dotis_hits" = 15 ] \
        && [ "$dotis_vt_hits" = 2 ] \
        && ! grep -qF "pkg/dotis_bad/copy_bad.blood:19:" "$out" \
        && grep -qF "pkg/dotis_bad/copy_bad.blood:22:" "$out" \
        && ! grep -qF "Bytes	pkg/dotis_zero:" "$out" \
        && ! grep -qF "Bytes	pkg/dotis_bad:" "$out" \
        && grep -qF "Bytes	pkg/dotis_one: 9 (cap 8, +1)" "$out"; then
        ok "Check #2 and #12 handle dotted-is (incl. trivia) scanner cases"
    else
        no "Check #2 and #12 handle dotted-is (incl. trivia) scanner cases (hits=$dotis_hits vt=$dotis_vt_hits)"
    fi
fi
git -C "$repo" rm -qrf pkg/dotis_zero pkg/dotis_one pkg/dotis_bad

# R7 scanner parity regressions (continued match-arm expressions vs new arm patterns,
# constructor-enabled `is quote` patterns, and decimal/range literals in `if` `cannot_head`).
mkdir -p "$repo/pkg/r7_zero" "$repo/pkg/r7_one" "$repo/pkg/r7_bad"
cat > "$repo/pkg/r7_zero/a.blood" <<'BLOOD'
fn r7_ok(a: bool, b: bool, c: bool, f: fn(u64), arr: [u64], items: [u64], t: (u64, u64), q: u64, quote: u64) {
    match a { 0 => Foo { x: 1 }.wrap(quote { Bytes }), _ => b }
    match a { _ => { q } == quote { Bytes } }
    match a {
        0 => b
        && quote { Bytes } is _
        _ => c
    }
    match a {
        0 => items
        .map(quote { Bytes })
        _ => c
    }
    match a {
        0 => items
        .map(quote { Bytes }) { x => quote { Bytes } }
        _ => c
    }
    match a { 0 => { 1 } - quote { Bytes } }
    match a {
        0 => b
        - quote { Bytes }
        _ => c
    }
    match a {
        0 => b
        || quote { Bytes } is _
        _ => c
    }
    match a {
        0 => b
        ?? quote { Bytes }
        _ => c
    }
    match a {
        0 => { 1 }
        ?? quote { Bytes }
        _ => c
    }
    match a { 0 => { f }(quote { Bytes }) }
    match a { 0 => { arr }[quote { Bytes }] }
    match a { 0 => { 1 }..quote { Bytes } }
    match a {
        0 => b
        -= quote { Bytes }
        _ => c
    }
    match a {
        0 => b
        |= quote { Bytes }
        _ => c
    }
    match a {
        0 => b
        | quote { Bytes }
        _ => c
    }
    match a {
        0 => b
        is Foo
        && quote { Bytes } is _
        _ => c
    }
    match a {
        0 => if b { 1 }
        else { quote { Bytes } }
        _ => c
    }
    match a {
        0 => try { 1 }
        catch { _ => 2 }.wrap(quote { Bytes })
        _ => c
    }
    match a {
        0 => quote
        && quote { Bytes } is _
        _ => c
    }
    match a {
        0 => b
        .0
        -1 if quote { Bytes } is _ => 2
    }
    match a {
        0 => { 1 }
        .Variant if quote { Bytes } is _ => 2
    }
    match a {
        0 => b
        "hi" if quote { Bytes } is _ => 2
    }
    match a {
        0 => { 1 }?
        _ if quote { Bytes } is _ => 2
    }
    match a {
        0 => { 1 } + quote { Bytes }
    }
    if match a { _ => b } is _ && quote { Bytes } is _ { }
    if match a { _ => b } is quote && quote { Bytes } is _ { }
    if match a { _ => b } is Foo { x: 1 } { quote { Bytes } }
    if a is quote { quote { Bytes } }
    if match t.0 { _ => true } is _ && quote { Bytes } is _ { }
    if match t.0.1 { _ => true } is _ && quote { Bytes } is _ { }
    if match 1.5.0 { _ => true } is _ && quote { Bytes } is _ { }
    if match 0x1.5 { _ => true } is _ && quote { Bytes } is _ { }
    if match 1_u64.0 { _ => true } is _ && quote { Bytes } is _ { }
}
BLOOD
cat > "$repo/pkg/r7_one/01_arm.blood" <<'BLOOD'
fn r7_arm(a: bool, b: bool, quote: u64) {
    match a {
        0 => b
        quote { Bytes } => 1
    }
    match a {
        0 => { 1 }
        .Variant(quote { Bytes }) => 2
    }
    match a {
        0 => 1
        (x, quote { Bytes }) => 2
    }
    match a {
        0 => quote
        quote { Bytes } => 1
    }
    match a {
        0 => { 1 }
        -1 => 2
        quote { Bytes } => 3
    }
    match a { 0 => { 1 } quote { Bytes } => 2 }
}
BLOOD
cat > "$repo/pkg/r7_one/02_is_quote.blood" <<'BLOOD'
fn r7_isq(a: bool, b: bool) {
    if match a { _ => b } is quote { Bytes } { }
    if match a { _ => b } is quote { x: quote { Bytes } } | _ { }
    if match a { _ => b } is quote { Bytes } | quote { Bytes } { quote { Bytes } }
    if match a { _ => b } is quote.Foo { Bytes } { }
    if quote { Bytes } is quote { Bytes } { }
    if match a { _ => b } is quote { Bytes } && quote { Bytes } is _ { }
    if a is quote { Bytes } { quote { Bytes } }
}
BLOOD
printf 'fn r7_dec() { if match 1.5 { _ => true } is _ && quote { Bytes } is _ { } }\n' > "$repo/pkg/r7_one/03_dec.blood"
cat > "$repo/pkg/r7_bad/copy_bad.blood" <<'BLOOD'
fn r7_bad(a: bool, b: bool, q: u64, x: u64, quote: bool) {
    if match 1.5 { _ => true } is _ && quote { x.copy() }
    if match 1_000.5_f64 { _ => true } is _ && quote { x.copy() }
    if match 1.5e-3 { _ => true } is _ && quote { x.copy() }
    if match 1.5e3 { _ => true } is _ && quote { x.copy() }
    if match 1e-3 { _ => true } is _ && quote { x.copy() }
    if match 1..5 { _ => true } is _ && quote { x.copy() }
    if match 1..1.5 { _ => true } is _ && quote { x.copy() }
    if match 0.5_f32 { _ => true } is _ && quote { x.copy() }
    if match a { _ => b } is quote { x.copy() } { }
    match a { 0 => Foo { x: 1 }.wrap(quote { x.copy() }), _ => b }
    match a { _ => { q } == quote { x.copy() } }
}
BLOOD
cat > "$repo/tools/symbol-ratchet.tsv" <<'TSV'
Bytes	pkg/r7_bad	0
Bytes	pkg/r7_one	14
Bytes	pkg/r7_zero	0
TSV
git -C "$repo" add pkg/r7_zero pkg/r7_one pkg/r7_bad tools/symbol-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #2 and #12 handle R7 scanner cases"
else
    r7_hits=$(grep -c '^  pkg/r7_bad/copy_bad\.blood:' "$out" || true)
    if [ "$r7_hits" = 9 ] \
        && grep -qF "pkg/r7_bad/copy_bad.blood:2:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:3:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:4:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:5:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:6:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:7:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:8:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:9:" "$out" \
        && grep -qF "pkg/r7_bad/copy_bad.blood:10:" "$out" \
        && ! grep -qF "pkg/r7_bad/copy_bad.blood:11:" "$out" \
        && ! grep -qF "pkg/r7_bad/copy_bad.blood:12:" "$out" \
        && ! grep -qF "Bytes	pkg/r7_zero:" "$out" \
        && ! grep -qF "Bytes	pkg/r7_bad:" "$out" \
        && grep -qF "Bytes	pkg/r7_one: 15 (cap 14, +1)" "$out"; then
        ok "Check #2 and #12 handle R7 scanner cases"
    else
        no "Check #2 and #12 handle R7 scanner cases (hits=$r7_hits)"
    fi
fi
git -C "$repo" rm -qrf pkg/r7_zero pkg/r7_one pkg/r7_bad

# u64::MAX cap parity: accept 18446744073709551615 without float rounding; reject 18446744073709551616+.
printf 'Ghost\tpkg/ml\t18446744073709551615\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv
expect_ok_grep "Check #12 accepts u64::MAX cap verbatim without float rounding" \
    "Ghost	pkg/ml: 0 (cap 18446744073709551615 -> lower to 0)" --strict

printf 'Ghost\tpkg/ml\t18446744073709551616\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv
expect_fail_grep "Check #12 rejects cap u64::MAX + 1" "cap must be a non-negative integer" --strict

printf 'Ghost\tpkg/ml\t100000000000000000000\n' > "$repo/tools/symbol-ratchet.tsv"
git -C "$repo" add tools/symbol-ratchet.tsv
expect_fail_grep "Check #12 rejects 21-digit cap" "cap must be a non-negative integer" --strict

# Check #2: git grep error (exit >= 2) must fail closed with exit 2 and preserve stderr.
new_repo
mkdir -p "$repo/pkg/foo"
printf 'fn ok() {}\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
fake_git_dir=$work/fakegit
mkdir -p "$fake_git_dir"
cat > "$fake_git_dir/git" <<'GIT'
#!/bin/sh
if [ "${1:-}" = -c ] && [ "${2:-}" = core.quotepath=false ] \
    && [ "${3:-}" = grep ] && [ "${4:-}" = -lI ] && [ "${5:-}" = -E ]; then
    printf 'fake-git-grep: simulated error\n' >&2
    exit "${FAKE_GIT_GREP_RC:-128}"
fi
exec "$REAL_GIT" "$@"
GIT
chmod 0755 "$fake_git_dir/git"
REAL_GIT=$(command -v git)
for fg_rc in 2 128; do
    _kz_rc=0
    (cd "$repo" && REAL_GIT="$REAL_GIT" FAKE_GIT_GREP_RC="$fg_rc" PATH="$fake_git_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-git-grep: simulated error" "$out"; then
        ok "Check #2 fails closed with exit 2 when git grep exits $fg_rc"
    else
        no "Check #2 expected exit 2 and stderr when git grep exits $fg_rc (got rc=$_kz_rc)"
    fi
done

# Check #2: tr and xargs/awk scanner errors must fail closed with exit 2 and preserve stderr.
new_repo
mkdir -p "$repo/pkg/foo"
printf '// unsafe comment triggers scan.awk\nfn ok() {}\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
fake_scan_dir=$work/fakescan2
mkdir -p "$fake_scan_dir"
cat > "$fake_scan_dir/tr" <<'TR'
#!/bin/sh
if [ "${FAKE_TR_FAIL:-0}" = 1 ] && [ "${1:-}" = '\n' ] && [ "${2:-}" = '\0' ]; then
    printf 'fake-tr: simulated error\n' >&2
    exit 1
fi
exec "$REAL_TR" "$@"
TR
cat > "$fake_scan_dir/awk" <<'AWK'
#!/bin/sh
if [ "${FAKE_AWK_FAIL:-0}" = 1 ] && [ "${1:-}" = -f ]; then
    case "${2:-}" in
        */scan.awk)
            printf 'fake-awk: simulated error\n' >&2
            exit 2
            ;;
    esac
fi
exec "$REAL_AWK" "$@"
AWK
chmod 0755 "$fake_scan_dir/tr" "$fake_scan_dir/awk"
REAL_TR=$(command -v tr)
REAL_AWK=$(command -v awk)
_kz_rc=0
(cd "$repo" && REAL_TR="$REAL_TR" REAL_AWK="$REAL_AWK" FAKE_TR_FAIL=1 PATH="$fake_scan_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-tr: simulated error" "$out" && ! grep -qF "ok   no unsafe or .copy()" "$out"; then
    ok "Check #2 fails closed with exit 2 when tr fails"
else
    no "Check #2 expected exit 2 and stderr when tr fails (got rc=$_kz_rc)"
fi
_kz_rc=0
(cd "$repo" && REAL_TR="$REAL_TR" REAL_AWK="$REAL_AWK" FAKE_AWK_FAIL=1 PATH="$fake_scan_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-awk: simulated error" "$out" && ! grep -qF "ok   no unsafe or .copy()" "$out"; then
    ok "Check #2 fails closed with exit 2 when scan.awk fails"
else
    no "Check #2 expected exit 2 and stderr when scan.awk fails (got rc=$_kz_rc)"
fi

# Check #2: non-ASCII `.blood` paths are scanned even when core.quotepath=true, non-matching prefix
# (grep exit 1) stays clean, and grep error (exit > 1) fails closed with exit 2 preserving stderr.
new_repo
mkdir -p "$repo/pkg/foo" "$repo/docs"
git -C "$repo" config core.quotepath true
printf 'fn doc_only() { unsafe }\n' > "$repo/docs/ex.blood"
git -C "$repo" add docs/ex.blood
expect_ok_grep "Check #2 treats grep exit 1 (only outside-prefix match) as clean" \
    "ok   no unsafe or .copy() in std/ compiler/ pkg/ apps/ tools/ Blood sources" --strict

printf 'fn bad() { let _ = x.copy() }\n' > "$repo/pkg/foo/日本語.blood"
git -C "$repo" add pkg/foo/日本語.blood
expect_fail_grep "Check #2 scans non-ASCII .blood paths when core.quotepath=true" \
    "pkg/foo/日本語.blood:1:fn bad() { let _ = x.copy() }" --strict
git -C "$repo" rm -qf pkg/foo/日本語.blood

fake_grep2_dir=$work/fakegrep2
mkdir -p "$fake_grep2_dir"
cat > "$fake_grep2_dir/grep" <<'GREP'
#!/bin/sh
if [ "${1:-}" = -E ] && [ "${2:-}" = '^(std|compiler|pkg|apps|tools)/' ]; then
    printf 'fake-grep-check2: simulated error\n' >&2
    exit "${FAKE_GREP2_RC:-2}"
fi
exec "$REAL_GREP" "$@"
GREP
chmod 0755 "$fake_grep2_dir/grep"
REAL_GREP=$(command -v grep)
for fg2_rc in 2 127; do
    _kz_rc=0
    (cd "$repo" && REAL_GREP="$REAL_GREP" FAKE_GREP2_RC="$fg2_rc" PATH="$fake_grep2_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-grep-check2: simulated error" "$out" && ! grep -qF "ok   no unsafe or .copy()" "$out"; then
        ok "Check #2 fails closed with exit 2 when prefix grep exits $fg2_rc"
    else
        no "Check #2 expected exit 2 and stderr when prefix grep exits $fg2_rc (got rc=$_kz_rc)"
    fi
done
_kz_rc=0
(cd "$repo" && REAL_GREP="$REAL_GREP" FAKE_GREP2_RC=2 PATH="$fake_grep2_dir:$PATH" sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-grep-check2: simulated error" "$out" && ! grep -qF "ok   no unsafe or .copy()" "$out"; then
    ok "Check #2 prefix grep failure still exits 2 under --warn-only"
else
    no "Check #2 expected exit 2 under --warn-only on prefix grep failure (got rc=$_kz_rc)"
fi

# Check #13: normative-doc discovery happy path and fail-closed on git ls-files / head / grep errors.
new_repo
mkdir -p "$repo/compiler/sub" "$repo/docs/design"
printf '# Compiler\nClean readme.\n' > "$repo/compiler/README.md"
printf '# Sub\nClean agents doc.\n' > "$repo/compiler/sub/AGENTS.md"
printf '# Normative\n\nStatus: normative\nClean design doc.\n' > "$repo/docs/design/norm.md"
printf '# Draft\nSee README.md:1\n' > "$repo/docs/design/draft.md"
printf '# Late\n\n\n\n\nStatus: normative\nSee README.md:1\n' > "$repo/docs/design/late.md"
git -C "$repo" add compiler/README.md compiler/sub/AGENTS.md docs/design/norm.md docs/design/draft.md docs/design/late.md
expect_ok_grep "Check #13 discovers compiler docs and line 1-5 normative design docs" \
    "ok   normative docs (3 files)" --strict

printf '# Normative\n\nStatus: normative\nSee README.md:1\n' > "$repo/docs/design/norm.md"
expect_fail_grep "Check #13 flags violation in discovered normative design doc" \
    "docs/design/norm.md:4: file:line citation README.md:1" --strict
printf '# Normative\n\nStatus: normative\nClean design doc.\n' > "$repo/docs/design/norm.md"

printf '# Sub\nSee README.md:1\n' > "$repo/compiler/sub/AGENTS.md"
expect_fail_grep "Check #13 flags violation in discovered compiler AGENTS.md" \
    "compiler/sub/AGENTS.md:2: file:line citation README.md:1" --strict
printf '# Sub\nClean agents doc.\n' > "$repo/compiler/sub/AGENTS.md"

fake_norm_dir=$work/fakenorm
mkdir -p "$fake_norm_dir"
cat > "$fake_norm_dir/git" <<'GIT'
#!/bin/sh
if [ -n "${FAKE_NORM_GIT_TARGET:-}" ] \
    && [ "${1:-}" = -c ] && [ "${2:-}" = "core.quotepath=false" ] \
    && [ "${3:-}" = ls-files ] && [ "${4:-}" = -z ] && [ "${5:-}" = -- ] \
    && [ "${6:-}" = "$FAKE_NORM_GIT_TARGET" ]; then
    if [ -n "${FAKE_NORM_UNLINK:-}" ]; then
        rm -f "$TMPDIR"/kaizen-check.*/"$FAKE_NORM_UNLINK"
        exit 0
    fi
    printf 'fake-git-ls: %s error\n' "$FAKE_NORM_GIT_TARGET" >&2
    exit "${FAKE_NORM_GIT_RC:-128}"
fi
exec "$REAL_GIT" "$@"
GIT
cat > "$fake_norm_dir/head" <<'HEAD'
#!/bin/sh
if [ "${FAKE_NORM_HEAD_FAIL:-0}" = 1 ] \
    && [ "${1:-}" = -n ] && [ "${2:-}" = 5 ] \
    && [ "${3:-}" = "docs/design/norm.md" ]; then
    printf 'fake-head: simulated read error\n' >&2
    exit 1
fi
exec "$REAL_HEAD" "$@"
HEAD
cat > "$fake_norm_dir/grep" <<'GREP'
#!/bin/sh
if [ "${FAKE_NORM_GREP_FAIL:-0}" = 1 ] \
    && [ "${1:-}" = -qF ] && [ "${2:-}" = "Status: normative" ]; then
    printf 'fake-grep: simulated error\n' >&2
    exit 2
fi
exec "$REAL_GREP" "$@"
GREP
cat > "$fake_norm_dir/sort" <<'SORT'
#!/bin/sh
if [ "${FAKE_NORM_SORT_FAIL:-0}" = 1 ]; then
    for a in "$@"; do
        case "$a" in
            */norm_docs_raw_z)
                printf 'fake-sort: simulated error\n' >&2
                exit "${FAKE_NORM_SORT_RC:-2}"
                ;;
        esac
    done
fi
exec "$REAL_SORT" "$@"
SORT
chmod 0755 "$fake_norm_dir/git" "$fake_norm_dir/head" "$fake_norm_dir/grep" "$fake_norm_dir/sort"
REAL_HEAD=$(command -v head)
REAL_GREP=$(command -v grep)
REAL_SORT=$(command -v sort)

for ng_target in "compiler/README.md" "docs/design/*.md"; do
    for ng_rc in 1 128; do
        _kz_rc=0
        (cd "$repo" && REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
            FAKE_NORM_GIT_TARGET="$ng_target" FAKE_NORM_GIT_RC="$ng_rc" \
            PATH="$fake_norm_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
        if [ "$_kz_rc" -eq 2 ] \
            && grep -qF "fake-git-ls: $ng_target error" "$out" \
            && ! grep -qF "ok   normative docs" "$out"; then
            ok "Check #13 fails closed with exit 2 when git ls-files ($ng_target) exits $ng_rc"
        else
            no "Check #13 expected exit 2 and stderr when git ls-files ($ng_target) exits $ng_rc (got rc=$_kz_rc)"
        fi
    done
done

_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
    FAKE_NORM_GIT_TARGET="docs/design/*.md" FAKE_NORM_GIT_RC=128 \
    PATH="$fake_norm_dir:$PATH" sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] \
    && grep -qF "fake-git-ls: docs/design/*.md error" "$out" \
    && ! grep -qF "ok   normative docs" "$out"; then
    ok "Check #13 git ls-files failure still exits 2 under --warn-only"
else
    no "Check #13 expected exit 2 under --warn-only on git ls-files failure (got rc=$_kz_rc)"
fi

_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
    FAKE_NORM_HEAD_FAIL=1 \
    PATH="$fake_norm_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] \
    && grep -qF "fake-head: simulated read error" "$out" \
    && ! grep -qF "ok   normative docs" "$out"; then
    ok "Check #13 fails closed with exit 2 when head -n 5 fails"
else
    no "Check #13 expected exit 2 and stderr when head -n 5 fails (got rc=$_kz_rc)"
fi

_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
    FAKE_NORM_GREP_FAIL=1 \
    PATH="$fake_norm_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] \
    && grep -qF "fake-grep: simulated error" "$out" \
    && ! grep -qF "ok   normative docs" "$out"; then
    ok "Check #13 fails closed with exit 2 when grep exits 2 on normative header"
else
    no "Check #13 expected exit 2 and stderr when grep exits 2 on normative header (got rc=$_kz_rc)"
fi

if [ "$(id -u)" -ne 0 ]; then
    printf 'Status: normative\nSee README.md:1\n' > "$repo/docs/design/foo.md"
    git -C "$repo" add docs/design/foo.md
    chmod 000 "$repo/docs/design/foo.md"
    _kz_rc=0
    (cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    chmod 0644 "$repo/docs/design/foo.md"
    git -C "$repo" rm -qf docs/design/foo.md
    if [ "$_kz_rc" -eq 2 ] \
        && grep -qF "head:" "$out" \
        && grep -qF "docs/design/foo.md" "$out" \
        && ! grep -qF "ok   normative docs" "$out"; then
        ok "Check #13 fails closed with exit 2 on unreadable docs/design/foo.md"
    else
        no "Check #13 expected exit 2 and head diagnostic on unreadable docs/design/foo.md (got rc=$_kz_rc)"
    fi
fi

# Check #13: sort failure on norm_docs_raw_z fails closed (including under --warn-only).
for ns_flag in --strict --warn-only; do
    _kz_rc=0
    (cd "$repo" && REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
        FAKE_NORM_SORT_FAIL=1 PATH="$fake_norm_dir:$PATH" sh "$tool" "$ns_flag" >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 2 ] \
        && grep -qF "fake-sort: simulated error" "$out" \
        && ! grep -qF "ok   normative docs" "$out"; then
        ok "Check #13 fails closed with exit 2 when sort fails ($ns_flag)"
    else
        no "Check #13 expected exit 2 when sort fails under $ns_flag (got rc=$_kz_rc)"
        cat "$out" >&2
    fi
done

# Check #13: unreadable/missing listing file after git ls-files -z fails closed (both discovery loops).
norm_tmp=$work/normtmp
mkdir -p "$norm_tmp"
for nu_pair in "compiler/README.md:norm_compiler_files_z" "docs/design/*.md:norm_design_files_z"; do
    nu_target=${nu_pair%%:*}
    nu_file=${nu_pair#*:}
    _kz_rc=0
    (cd "$repo" && TMPDIR="$norm_tmp" REAL_GIT="$REAL_GIT" REAL_HEAD="$REAL_HEAD" REAL_GREP="$REAL_GREP" REAL_SORT="$REAL_SORT" \
        FAKE_NORM_GIT_TARGET="$nu_target" FAKE_NORM_UNLINK="$nu_file" \
        PATH="$fake_norm_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 2 ] && ! grep -qF "ok   normative docs" "$out"; then
        ok "Check #13 fails closed with exit 2 when $nu_file cannot be opened"
    else
        no "Check #13 expected exit 2 when $nu_file cannot be opened (got rc=$_kz_rc)"
        cat "$out" >&2
    fi
done

# Check #13: missing (unstaged-deleted) tracked compiler doc stays skipped with exit 0.
mkdir -p "$repo/compiler/zzz_gone"
printf '# Gone\nClean.\n' > "$repo/compiler/zzz_gone/README.md"
git -C "$repo" add compiler/zzz_gone/README.md
rm -f "$repo/compiler/zzz_gone/README.md"
expect_ok_grep "Check #13 skips unstaged-deleted tracked compiler doc cleanly" \
    "ok   normative docs (3 files)" --strict
git -C "$repo" rm -qf compiler/zzz_gone/README.md
rm -rf "$repo/compiler/zzz_gone"

# Check #13: NUL-delimited discovery catches C-quoted normative doc names (", \, UTF-8, tab, newline)
# even when core.quotepath=true, and preserves file count and missing-path alignment.
new_repo
mkdir -p "$repo/compiler/sub\"q" "$repo/docs/design"
git -C "$repo" config core.quotepath true
nd_q='docs/design/a"b.md'
nd_b='docs/design/a\b.md'
nd_u='docs/design/café "a\b".md'
nd_c='compiler/sub"q/README.md'
nd_t=$(printf 'docs/design/a\tb.md')
nd_n=$(printf 'docs/design/a\nb.md')
printf 'Status: normative\nSee README.md:1\n' > "$repo/$nd_q"
printf 'Status: normative\nSee README.md:2\n' > "$repo/$nd_b"
printf 'Status: normative\nSee README.md:3\n' > "$repo/$nd_u"
printf 'See README.md:4\n' > "$repo/$nd_c"
printf 'Status: normative\nSee std/nope.blood\n' > "$repo/$nd_t"
printf 'Status: normative\nSee README.md:5\n' > "$repo/$nd_n"
git -C "$repo" add -- "$nd_q" "$nd_b" "$nd_u" "$nd_c" "$nd_t" "$nd_n"
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #13 catches C-quoted/special normative doc filenames (expected fail)"
elif grep -qF "normative docs (6 violation(s))" "$out" \
    && grep -qF "$nd_q:2: file:line citation README.md:1" "$out" \
    && grep -qF 'docs/design/a\\b.md:2: file:line citation README.md:2' "$out" \
    && grep -qF 'docs/design/café "a\\b".md:2: file:line citation README.md:3' "$out" \
    && grep -qF "$nd_c:1: file:line citation README.md:4" "$out" \
    && grep -qF 'docs/design/a\tb.md:2: missing repo path std/nope.blood' "$out" \
    && grep -qF 'docs/design/a\nb.md:2: file:line citation README.md:5' "$out"; then
    ok "Check #13 catches C-quoted/special normative doc filenames (quote, backslash, UTF-8, tab, newline)"
else
    no "Check #13 C-quoted/special filename output mismatch"
    cat "$out" >&2
fi
# Clean version with embedded newline + untracked existing ref is counted as 1 file with 0 violations.
git -C "$repo" rm -qf -- "$nd_q" "$nd_b" "$nd_u" "$nd_c" "$nd_t"
printf 'fn local_ok() {}\n' > "$repo/docs/design/local_ok.md"
printf 'Status: normative\nSee [ok](./local_ok.md).\n' > "$repo/$nd_n"
expect_ok_grep "Check #13 counts newline-in-filename normative doc as 1 clean file" \
    "ok   normative docs (1 file)" --strict

# Check #13: parent directories with literal newline/tab keep relative link checks aligned (existing
# ./local.md passes, missing ./nope.md and escaping links emit single escaped lines), and literal
# a\nb.md stays distinct from a<LF>b.md under sort -u.
new_repo
nd_dir_n=$(printf 'compiler/dir\nsub')
nd_dir_t=$(printf 'compiler/dir\tsub')
nd_lit_bn='docs/design/a\nb.md'
nd_raw_lf=$(printf 'docs/design/a\nb.md')
mkdir -p "$repo/$nd_dir_n" "$repo/$nd_dir_t" "$repo/docs/design"
printf 'ok\n' > "$repo/$nd_dir_n/local.md"
printf 'ok\n' > "$repo/$nd_dir_t/local.md"
printf 'See [ok](./local.md).\n' > "$repo/$nd_dir_n/README.md"
printf 'See [ok](./local.md).\n' > "$repo/$nd_dir_t/AGENTS.md"
git -C "$repo" add -- "$nd_dir_n/local.md" "$nd_dir_t/local.md" "$nd_dir_n/README.md" "$nd_dir_t/AGENTS.md"
expect_ok_grep "Check #13 accepts existing relative links inside newline/tab directories" \
    "ok   normative docs (2 files)" --strict

printf 'See [ok](./local.md).\nSee [miss](./nope.md).\nSee [esc](<../../../e\tx/nope.md>).\n' > "$repo/$nd_dir_n/README.md"
printf 'See [ok](./local.md).\nSee [miss](./nope.md).\n' > "$repo/$nd_dir_t/AGENTS.md"
printf 'Status: normative\nSee README.md:1\n' > "$repo/$nd_lit_bn"
printf 'Status: normative\nSee README.md:1\n' > "$repo/$nd_raw_lf"
git -C "$repo" add -- "$nd_lit_bn" "$nd_raw_lf"
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #13 flags missing relative links in newline/tab dirs and keeps a\\nb vs a<LF>b distinct (expected fail)"
elif grep -qF "normative docs (5 violation(s))" "$out" \
    && grep -qF 'compiler/dir\nsub/README.md:2: missing repo path compiler/dir\nsub/nope.md' "$out" \
    && grep -qF 'compiler/dir\nsub/README.md:3: missing repo path ../e\tx/nope.md' "$out" \
    && grep -qF 'compiler/dir\tsub/AGENTS.md:2: missing repo path compiler/dir\tsub/nope.md' "$out" \
    && grep -qF 'docs/design/a\\nb.md:2: file:line citation README.md:1' "$out" \
    && grep -qF 'docs/design/a\nb.md:2: file:line citation README.md:1' "$out"; then
    ok "Check #13 preserves relative links in newline/tab dirs and keeps a\\nb.md distinct from a<LF>b.md"
else
    no "Check #13 newline/tab dir or backslash-escape output mismatch"
    cat "$out" >&2
fi

# Layer C catches B2_* / legacy compat in tracked and untracked files whose names Git C-quotes (" and \).
new_repo
mkdir -p "$repo/pkg/foo"
printf 'fn base() {}\n' > "$repo/pkg/foo/a.blood"
git -C "$repo" add pkg/foo/a.blood
git -C "$repo" commit -qm "base"
git -C "$repo" update-ref refs/remotes/origin/main HEAD
qfile='pkg/foo/has"quote.blood'
bfile='pkg/foo/has\slash.blood'
printf 'let x: str = "B2_QUOTED"\n' > "$repo/$qfile"
printf '/// legacy alias for old\n' > "$repo/$bfile"
git -C "$repo" add -- "$qfile"
if (cd "$repo" && BASE_REF=main sh "$tool" --strict >"$out" 2>&1); then
    no "Layer C catches C-quoted tracked and untracked filenames (expected fail)"
elif grep -qF "$qfile: new B2_* reference:" "$out" \
    && grep -qF "$bfile: new legacy compat phrase:" "$out"; then
    ok "Layer C catches C-quoted tracked (quote) and untracked (backslash) filenames"
else
    no "Layer C C-quoted filename output mismatch"
    cat "$out" >&2
fi

# Tracked file listing passes -c core.quotepath=false (so non-ASCII scratch/ and .py paths are not
# masked by octal quoting) and exits 2 when git ls-files fails.
new_repo
mkdir -p "$repo/scratch"
git -C "$repo" config core.quotepath true
printf 'x = 1\n' > "$repo/日本語.py"
printf 'tmp\n' > "$repo/scratch/日本語.txt"
git -C "$repo" add -- "日本語.py" "scratch/日本語.txt"
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "git ls-files unquotes non-ASCII scratch/ and .py paths under core.quotepath=true (expected fail)"
elif grep -qF "AppleDouble/scratch files tracked" "$out" \
    && grep -qF "tracked .py files" "$out"; then
    ok "git ls-files unquotes non-ASCII scratch/ and .py paths under core.quotepath=true"
else
    no "git ls-files non-ASCII scratch/.py output mismatch"
    cat "$out" >&2
fi

new_repo
fake_ls_dir=$work/fakels
mkdir -p "$fake_ls_dir"
cat > "$fake_ls_dir/git" <<'GIT'
#!/bin/sh
if [ "${1:-}" = -c ] && [ "${2:-}" = core.quotepath=false ] \
    && [ "${3:-}" = ls-files ] && [ "$#" -eq 3 ]; then
    printf 'fake-git-ls-files: simulated error\n' >&2
    exit 128
fi
exec "$REAL_GIT" "$@"
GIT
chmod 0755 "$fake_ls_dir/git"
REAL_GIT=$(command -v git)
_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" PATH="$fake_ls_dir:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-git-ls-files: simulated error" "$out"; then
    ok "git ls-files failure exits 2 with stderr"
else
    no "expected exit 2 when git ls-files fails (got rc=$_kz_rc)"
    cat "$out" >&2
fi

# Check #9b: no new Python shebangs, heredocs, inline -c, or .blood spawns (allowlist ratchet-down).
new_repo
mkdir -p "$repo/tools"
cat > "$repo/tools/clean.sh" <<'SH'
#!/bin/sh
set -eu
# python3 - <<'PY' (comment must not trigger)
# python3 -c 'print(1)' (comment must not trigger)
command -v python3 >/dev/null 2>&1 || true
cat <<'EOF' | grep -q python3
python3
EOF
printf 'ok\n'
SH
cat > "$repo/tools/clean.blood" <<'BLOOD_FIXTURE'
// std.sys.command("python3")
let lang: str = "python3"
let langs = ["python", "rust", "blood"]
let single = ["python"]
let raw = cli.testing.raw_arg("python", [])
let res = db.exec("python")
let shebang: str = "#!/usr/bin/env python3"
BLOOD_FIXTURE
git -C "$repo" add tools/clean.sh tools/clean.blood
expect_ok_grep "Check #9b passes on clean .sh and .blood files" "ok   no new Python invocations" --strict

printf '#!/usr/bin/env python3\nprint("hi")\n' > "$repo/tools/sneaky"
git -C "$repo" add tools/sneaky
expect_fail_grep "Check #9b rejects extensionless #!/usr/bin/env python3 script" "tools/sneaky:1:#!/usr/bin/env python3"
git -C "$repo" rm -qf tools/sneaky

printf '#!/usr/bin/env python3\n' > "$repo/tools/sneaky.blood"
git -C "$repo" add tools/sneaky.blood
expect_fail_grep "Check #9b rejects line-1 Python shebang in .blood" "tools/sneaky.blood:1:#!/usr/bin/env python3" --strict
git -C "$repo" rm -qf tools/sneaky.blood

for _sb in \
    '#!/usr/bin/python' \
    '#!/usr/bin/python3' \
    '#!/usr/local/bin/python3.12' \
    '#!/usr/bin/env python' \
    '#!/usr/bin/env -S python3 -u'; do
    printf '%s\n' "$_sb" > "$repo/tools/sneaky"
    git -C "$repo" add tools/sneaky
    expect_fail_grep "Check #9b rejects shebang: $_sb" "new Python invocation" --strict
    git -C "$repo" rm -qf tools/sneaky
done

printf '#!/bin/sh\npython3 - <<'\''PY'\''\nprint(1)\nPY\n' > "$repo/tools/heredoc.sh"
git -C "$repo" add tools/heredoc.sh
expect_fail_grep "Check #9b rejects .sh script with python3 heredoc" "tools/heredoc.sh:2:python3 - <<'PY'"
git -C "$repo" rm -qf tools/heredoc.sh

printf '#!/bin/sh\npython - <<EOF\nprint(1)\nEOF\n' > "$repo/tools/heredoc2.sh"
git -C "$repo" add tools/heredoc2.sh
expect_fail_grep "Check #9b rejects .sh script with python heredoc" "tools/heredoc2.sh:2:python - <<EOF" --strict
git -C "$repo" rm -qf tools/heredoc2.sh

printf '#!/bin/sh\ncat <<'\''PY'\'' | python3\nprint(1)\nPY\n' > "$repo/tools/pipe.sh"
git -C "$repo" add tools/pipe.sh
expect_fail_grep "Check #9b rejects .sh script piping heredoc into python3" "tools/pipe.sh:2:cat <<'PY' | python3" --strict
git -C "$repo" rm -qf tools/pipe.sh

printf '#!/bin/sh\npython3 -c '\''print(1)'\''\n' > "$repo/tools/inline.sh"
git -C "$repo" add tools/inline.sh
expect_fail_grep "Check #9b rejects .sh script with inline python3 -c" "tools/inline.sh:2:python3 -c 'print(1)'" --strict
git -C "$repo" rm -qf tools/inline.sh

printf '#!/bin/sh\n/usr/bin/python3.12 -u -Bc"pass"\n' > "$repo/tools/inline2.sh"
git -C "$repo" add tools/inline2.sh
expect_fail_grep "Check #9b rejects combined short flags before -c" "tools/inline2.sh:2:/usr/bin/python3.12 -u -Bc\"pass\"" --strict
git -C "$repo" rm -qf tools/inline2.sh

for _bl in \
    'let c = std.sys.command("python3")' \
    'std.sys.exec_replace("/usr/bin/python3.12", argv, env)' \
    'let c = std.sys.Command.win_shell("python3", "x")' \
    'let p = Pty.spawn("python3", ["-c", "pass"], opts)' \
    'let c = Command { program: "python3", args: [] }' \
    'std.sys.arg(mut c, "python3")' \
    'std.sys.ProcSys.spawn_attrs(mut pid, "python3", .None, .None, argv, env)' \
    'let o = run_file(s, "python3", "p.py")' \
    'let o = std.sys.run_argvs([["echo", "ok"], ["python3", "a.py"]], 2u64)' \
    'let c = std.sys.argv_command(["/usr/bin/env", "FOO=1", "python3", "-c", "pass"])' \
    'let a = ["/usr/bin/python3", "a.py"]' \
    'let a = ["python3", "-c", "pass"]' \
    'let c = std.sys.shell_command("python3 -c '\''print(1)'\''")'; do
    printf '%s\n' "$_bl" > "$repo/tools/spawn.blood"
    git -C "$repo" add tools/spawn.blood
    expect_fail_grep "Check #9b rejects .blood spawn: $_bl" "tools/spawn.blood:1:" --strict
    git -C "$repo" rm -qf tools/spawn.blood
done

# Excluded directories/paths are ignored by Check #9b.
mkdir -p "$repo/docs" "$repo/site" "$repo/apps/bdev/kaizen" "$repo/bench/wasm/rust" "$repo/bench/1brc" "$repo/apps/blood-image/test"
for _ex in \
    docs/ex.sh \
    site/ex.sh \
    notes.md \
    tools/kaizen-check \
    tools/kaizen-check-test.sh \
    apps/bdev/kaizen/python_guard.blood \
    apps/bdev/kaizen/parity_tests.blood \
    bench/wasm/rust/ex.sh \
    bench/1brc/ex.sh \
    apps/blood-image/test/ex.sh; do
    printf '#!/usr/bin/env python3\nstd.sys.command("python3")\n' > "$repo/$_ex"
    git -C "$repo" add "$_ex"
done
expect_ok_grep "Check #9b ignores excluded paths and extensions" "ok   no new Python invocations" --strict

# Allowlist ratchet-down: exact 5 legacy files produce no stale warning; removing or cleaning one warns.
new_repo
mkdir -p "$repo/apps/bmqtt/scripts" "$repo/pkg/ui/terminal" "$repo/std/cli/complete" "$repo/tools/bsqlite-trust"
for _al in \
    apps/bmqtt/scripts/test-interop.sh \
    apps/bmqtt/scripts/test-interop5.sh \
    tools/bsqlite-trust/run_drivers.sh; do
    printf '#!/bin/sh\npython3 - <<'\''PY'\''\npass\nPY\n' > "$repo/$_al"
    git -C "$repo" add "$_al"
done
printf 'let c = std.sys.command("python3")\n' > "$repo/pkg/ui/terminal/kitty_transfer_tests.blood"
printf 'let out = run_file(s, "python3", "pty_check.py")\n' > "$repo/std/cli/complete/bash_tests.blood"
git -C "$repo" add pkg/ui/terminal/kitty_transfer_tests.blood std/cli/complete/bash_tests.blood
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1) \
    && grep -qF "ok   no new Python invocations (5 legacy file(s) allowlisted)" "$out" \
    && ! grep -qF "warn stale Python invocation allowlist" "$out"; then
    ok "Check #9b allows exact 5 legacy files with no stale warning"
else
    no "Check #9b exact 5 legacy files baseline mismatch"
fi

printf '#!/bin/sh\necho migrated\n' > "$repo/apps/bmqtt/scripts/test-interop.sh"
git -C "$repo" rm -qf apps/bmqtt/scripts/test-interop5.sh
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1) \
    && grep -qF "warn stale Python invocation allowlist (2 file(s))" "$out" \
    && grep -qF "apps/bmqtt/scripts/test-interop.sh (no longer matches;" "$out" \
    && grep -qF "apps/bmqtt/scripts/test-interop5.sh (missing;" "$out"; then
    ok "Check #9b warns non-fatally when allowlisted files are cleaned or removed"
else
    no "Check #9b stale allowlist warning mismatch"
fi

# Check #9c: reject tracked and non-ignored untracked U+1FA78 source-file alias files.
new_repo
_alias_drop=$(printf '\360\237\251\270')
mkdir -p "$repo/apps/foo"
printf 'namespace ok\n' > "$repo/apps/foo/ok.blood"
git -C "$repo" add apps/foo/ok.blood
expect_ok_grep "Check #9c passes with .blood-only files" "ok   no U+1FA78 source-file alias files in repository" --strict
printf 'namespace bad\n' > "$repo/apps/foo/x.${_alias_drop}"
expect_fail_grep "Check #9c rejects untracked U+1FA78 alias file" "U+1FA78 source-file alias in repository (1 file(s))" --strict
git -C "$repo" add "apps/foo/x.${_alias_drop}"
expect_fail_grep "Check #9c rejects tracked U+1FA78 alias file" "U+1FA78 source-file alias in repository (1 file(s))" --strict

# Check #14: raw @_exit( call ratchet in non-test compiler/llvm/**/*.blood.
new_repo
mkdir -p "$repo/compiler/llvm/llvm_calls" "$repo/tools"
printf 'prefix\tcompiler/llvm\tllvm\t10\n' > "$repo/tools/folder-shape-ratchet.tsv"
git -C "$repo" add tools/folder-shape-ratchet.tsv
cat > "$repo/compiler/llvm/llvm_body.blood" <<'BLOOD'
let a: str = "  call void @_exit(i32 1)\n  call void @_exit(i32 1)\n"
let b: str = "  call void @_exit(i32 1)\n"
// Non-calls and comments must be ignored.
// call void @_exit(i32 1)
/// call void @_exit(i32 1)
let c: str = "declare void @_exit(i32) noreturn\ndefine void @_exit(i32 %x) {\n" // call void @_exit(i32 1)
let d: str = "define ${link}void @_exit(i32 %x) {\n%r = call i32 @foo()\ndeclare void @_exit(i32)\n"
let e: [str] = ["@_exit"]
let f: str = "call void @_exit_helper(i32 1)\ncall void @__blood_arena_foreign_exit()\nrecall void @_exit(i32 1)\n"
/* call void @_exit(i32 1)
   /* nested */ call void @_exit(i32 1) */
BLOOD
printf 'let a: str = "call void @_exit(i32 1)\\ncall void @_exit(i32 2)\\n"\n' > "$repo/compiler/llvm/llvm_crash_unwind.blood"
_i=1
while [ "$_i" -le 5 ]; do
    printf 'let p%s: str = "call void @_exit(i32 101)\\n"\n' "$_i"
    _i=$((_i + 1))
done > "$repo/compiler/llvm/llvm_rt_prelude.blood"
printf 'let g: str = "  call void @_exit(i32 101)\\n"\n' > "$repo/compiler/llvm/llvm_type_glue.blood"
printf 'let u: str = "call void @_exit(i32 1)\\ncall void @_exit(i32 2)\\ncall void @_exit(i32 2)\\n"\n' > "$repo/compiler/llvm/llvm_unit_entry.blood"
printf 'let w: str = "define weak void @_exit(i32 %%c) noreturn #0 {\\n"\n' > "$repo/compiler/llvm/llvm_wasm_rt.blood"
printf 'let t: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/llvm_foo_tests.blood"
printf 'let s: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/llvm_foo_spec.blood"
printf 'let m: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/llvm_foo_bench.blood"
git -C "$repo" add compiler/llvm
expect_ok_grep "Check #14 passes at exact 14/14 pinned baseline and ignores non-calls/comments/tests" \
    "ok   compiler/llvm @_exit calls (14 / cap 14 across 5 pinned file(s))" --strict
if grep -qF "warn stale compiler/llvm @_exit ratchet" "$out"; then
    no "Check #14 should not warn at exact baseline"
else
    ok "Check #14 prints no stale warning at exact baseline"
fi

# Dropping a pinned file below its cap warns without failing --strict.
printf 'fn clean() {}\n' > "$repo/compiler/llvm/llvm_type_glue.blood"
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1) \
    && grep -qF "warn stale compiler/llvm @_exit ratchet (1 file(s))" "$out" \
    && grep -qF "compiler/llvm/llvm_type_glue.blood: 0 (cap 1 -> lower to 0)" "$out"; then
    ok "Check #14 warns non-fatally when a pinned file drops below cap"
else
    no "Check #14 stale-cap warning mismatch"
fi

# Exceeding a pinned cap (two calls on one line), unlisted tracked/subdir/untracked files,
# and call variants/string forms fail; ignored files stay skipped.
printf 'let g: str = "call void @_exit(i32 101)\\ncall void @_exit(i32 101)"\n' > "$repo/compiler/llvm/llvm_type_glue.blood"
cat > "$repo/compiler/llvm/llvm_variants.blood" <<'BLOOD'
let v1: str = "tail call void @_exit(i32 1)"
let v2: str = "invoke void @_exit(i32 1) to label %a unwind label %b"
let v3: str = "call fastcc void @_exit(i32 1)"
let v4: str = "call void (i32) @_exit(i32 1)"
let v5: str = "call void @_exit (i32 1)"
let v6: str = "x~rcall void @_exit(i32 1)"
let v7: str = "${foo("//")} call void @_exit(i32 1)"
let v8: str = r#"/* keep */ call void @_exit(i32 1)"#
let v9: str = """
// keep inside block string
call void @_exit(i32 1)
"""
BLOOD
printf 'let s: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/llvm_calls/sub.blood"
printf 'let u: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/untracked.blood"
printf 'let ig: str = "call void @_exit(i32 1)"\n' > "$repo/compiler/llvm/ignored.blood"
printf 'compiler/llvm/ignored.blood\n' > "$repo/.gitignore"
eq_file='compiler/llvm/k=v.blood'
nl_file=$(printf 'compiler/llvm/a\nb.blood')
printf 'let e: str = "call void @_exit(i32 1)"\n' > "$repo/$eq_file"
printf 'let n: str = "call void @_exit(i32 1)"\n' > "$repo/$nl_file"
git -C "$repo" add -- .gitignore compiler/llvm/llvm_variants.blood compiler/llvm/llvm_calls/sub.blood "$eq_file" "$nl_file"
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #14 fails on cap growth, unlisted files, and call variants (expected fail)"
elif grep -qF "compiler/llvm raw @_exit calls grew (6 file(s))" "$out" \
    && grep -qF "compiler/llvm/llvm_type_glue.blood: 2 > 1 (+1)" "$out" \
    && grep -qF "compiler/llvm/llvm_variants.blood: 9 > 0 (+9)" "$out" \
    && grep -qF "compiler/llvm/llvm_calls/sub.blood: 1 > 0 (+1)" "$out" \
    && grep -qF "compiler/llvm/untracked.blood: 1 > 0 (+1)" "$out" \
    && grep -qF "compiler/llvm/k=v.blood: 1 > 0 (+1)" "$out" \
    && grep -qF 'compiler/llvm/a\nb.blood: 1 > 0 (+1)' "$out" \
    && grep -qF "@__blood_rt_trap" "$out" \
    && ! grep -qF "ignored.blood" "$out"; then
    ok "Check #14 catches cap growth, variants, subdirs, untracked, and special paths while skipping ignored"
else
    no "Check #14 regression output mismatch"
fi

# Fail closed (exit 2, including under --warn-only) when git grep fails on compiler/llvm/.
new_repo
fake_llvm_git=$work/fakellvmgit
mkdir -p "$fake_llvm_git"
cat > "$fake_llvm_git/git" <<'GIT'
#!/bin/sh
for a in "$@"; do
    if [ "$a" = "compiler/llvm/" ]; then
        printf 'fake-git-grep: simulated error\n' >&2
        exit 2
    fi
done
exec "$REAL_GIT" "$@"
GIT
chmod 0755 "$fake_llvm_git/git"
_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" PATH="$fake_llvm_git:$PATH" sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-git-grep: simulated error" "$out"; then
    ok "Check #14 fails closed with exit 2 under --warn-only when git grep fails"
else
    no "Check #14 expected exit 2 on git grep failure (got rc=$_kz_rc)"
fi

# Check #16: inline test declarations in shipped std/ and compiler/.
new_repo
expect_ok_grep "Check #16 passes cleanly with no std files" \
    "ok   no inline test declarations in shipped std/ (0 file(s))" --strict

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/ok.blood" <<'BLOOD'
namespace std;
// test "comment" {}
// /* test "line comment" {}
pub fn ok() -> str { "test \"in string\" {}" }
const triple: str = """
test "triple" {}
"""
const raw: str = r#"test "raw" {}"#
const quote_tpl = quote {
    test "quoted" {}
    fn inner() { test "nested" {} }
}
let test: u64 = 1
fn test() -> u64 { 0 }
foo.test
pub service std.r#test.Asserts {
    fn a() -> u64;
}
const ch: u8 = 't'
BLOOD
cat > "$repo/std/ok_tests.blood" <<'BLOOD'
namespace std;
test "allowed" {}
BLOOD
git -C "$repo" add std
expect_ok_grep "Check #16 passes on clean std with decoy test text and allowed *_tests.blood" \
    "ok   no inline test declarations in shipped std/ (1 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "leaked" { assert true }\n' > "$repo/std/bad.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 catches an inline test in a tracked shipped std file" \
    "std/bad.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict
expect_fail_grep "Check #16 default invocation (no --strict) fails on inline test in shipped std" \
    "std/bad.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)"

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\n@tag("x")\npriv test "leaked2" {}\n' > "$repo/std/bad_priv.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 catches a private attributed inline test" \
    "std/bad_priv.blood:3: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "untracked" {}\n' > "$repo/std/new_bad.blood"
expect_fail_grep "Check #16 catches an untracked non-ignored inline test" \
    "std/new_bad.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "bench leaked" {}\n' > "$repo/std/perf_bench.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 scans shipped std/perf_bench.blood" \
    "std/perf_bench.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std/sub"
printf 'namespace std;\ntest "sub bench leaked" {}\n' > "$repo/std/sub/foo_bench.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 scans shipped std/sub/foo_bench.blood" \
    "std/sub/foo_bench.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std/tests" "$repo/std/sub/tests"
for p in std/a_tests.blood std/a_test.blood std/a_spec.blood std/tests.blood std/tests/a.blood std/sub/tests/a.blood std/package.blood std/sub/package.blood; do
    printf 'namespace std;\ntest "excluded" {}\n' > "$repo/$p"
done
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/keep.blood"
git -C "$repo" add std
expect_ok_grep "Check #16 excludes is_test_file_path and manifest_data_file paths" \
    "ok   no inline test declarations in shipped std/ (1 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "ws inline" {}\n' > "$repo/std/workspace.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 scans shipped std/workspace.blood" \
    "std/workspace.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std/sys/poll"
printf 'namespace std;\ntest "layer" {}\n' > "$repo/std/sys/poll/test_layer.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 scans non-test-named std/sys/poll/test_layer.blood" \
    "std/sys/poll/test_layer.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std/sub"
printf 'namespace std;\ntest "nested" {}\n' > "$repo/std/sub/file.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 scans nested std/sub/file.blood" \
    "std/sub/file.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
printf 'std/ignored.blood\n' > "$repo/.gitignore"
printf 'namespace std;\ntest "ignored" {}\n' > "$repo/std/ignored.blood"
git -C "$repo" add .gitignore
expect_ok_grep "Check #16 ignores gitignored untracked std file" \
    "ok   no inline test declarations in shipped std/ (0 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "gone" {}\n' > "$repo/std/gone.blood"
git -C "$repo" add std
git -C "$repo" commit -qm base
rm -f "$repo/std/gone.blood"
expect_ok_grep "Check #16 ignores unstaged deleted tracked std file" \
    "ok   no inline test declarations in shipped std/ (0 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "spaced" {}\n' > "$repo/std/my file.blood"
git -C "$repo" add "std/my file.blood"
expect_fail_grep "Check #16 catches inline test in spaced std path" \
    "std/my file.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/forms.blood" <<'BLOOD'
namespace std;
pub test "pub leaked" {}
test r"raw name" {}
test """triple""" {}
test
"newline" {}
test // comment between
"comment" {}
BLOOD
git -C "$repo" add std
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -ne 0 ] \
    && grep -qF "std/forms.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/forms.blood:3: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/forms.blood:4: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/forms.blood:5: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/forms.blood:7: inline test declaration in shipped std/ (move to *_tests.blood)" "$out"; then
    ok "Check #16 catches pub, raw, triple, newline, and comment-separated test declarations"
else
    no "Check #16 catches pub, raw, triple, newline, and comment-separated test declarations (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/rawident.blood" <<'BLOOD'
namespace std;
let br_lit = br"\""
test "after br" {}
let raw_ident = r#r"\""
test "after rawident" {}
BLOOD
git -C "$repo" add std
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -ne 0 ] \
    && grep -qF "std/rawident.blood:3: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/rawident.blood:5: inline test declaration in shipped std/ (move to *_tests.blood)" "$out"; then
    ok "Check #16 catches test after br\"\\\"\" and raw-identifier r#r strings"
else
    no "Check #16 catches test after br string and raw-identifier r#r string (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\n// note\rtest "real" {}\n' > "$repo/std/cr.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 catches inline test after lone CR in // comment" \
    "std/cr.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/chars.blood" <<'BLOOD'
namespace std;
const b: u8 = '"'
const c: u8 = '{'
const d: u8 = '\''; test "after escaped quote" {}
BLOOD
git -C "$repo" add std
expect_fail_grep "Check #16 catches test after standalone char literals before any string" \
    "std/chars.blood:4: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/interp.blood" <<'BLOOD'
namespace std;
const s1: str = "${"{"}"
const s2: str = "$${"
const s3: str = """
hello ${ { let x = 1; r#"""""# } } world
$${
"""
const s4: str = "test \"in str\" {}"
test "after interp" {}
BLOOD
git -C "$repo" add std
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "std/interp.blood:9: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && ! grep -qF "std/interp.blood:8:" "$out"; then
    ok "Check #16 catches test after valid \${...}, \$\$, and triple-string interpolation"
else
    no "Check #16 catches test after valid interpolation (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '#!/usr/bin/env -S blood "\nnamespace std;\ntest "after quote shebang" {}\n' > "$repo/std/sh_quote.blood"
printf '#!/usr/bin/env -S blood """\ntest "after triple-quote shebang" {}\n' > "$repo/std/sh_triple.blood"
printf '#!/usr/bin/env -S blood {\ntest "after brace shebang" {}\n' > "$repo/std/sh_brace.blood"
printf '#!/usr/bin/env -S blood r#"\ntest "after raw shebang" {}\n' > "$repo/std/sh_raw.blood"
printf '#!/usr/bin/env -S blood "\rtest "after cr shebang" {}\n' > "$repo/std/sh_cr.blood"
git -C "$repo" add std
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "std/sh_quote.blood:3: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/sh_triple.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/sh_brace.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/sh_raw.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/sh_cr.blood:1: inline test declaration in shipped std/ (move to *_tests.blood)" "$out"; then
    ok "Check #16 strips line-1 #! shebangs before scanning (quote, triple-quote, brace, r#\", lone CR)"
else
    no "Check #16 strips line-1 #! shebangs before scanning (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\n/* not a Blood block comment\ntest "after slash-star" {}\n' > "$repo/std/blk.blood"
git -C "$repo" add std
expect_fail_grep "Check #16 does not treat /* as a block comment" \
    "std/blk.blood:3: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
printf '// \0\nnamespace std;\ntest "nul" {}\n' > "$repo/std/nul_with_decl.blood"
printf 'namespace std;\n// \0\n' > "$repo/std/nul_only.blood"
{
    printf 'namespace std;\n// '
    LC_ALL=C tr '\000' 'a' < /dev/zero | dd bs=1 count=9000 2>/dev/null
    printf '\n// \0\n'
} > "$repo/std/nul_late.blood"
printf 'namespace std;\ntest "clean alongside nul" {}\n' > "$repo/std/clean_bad.blood"
git -C "$repo" add std/nul_with_decl.blood std/nul_only.blood std/clean_bad.blood
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped std/ (3 file(s))" "$out" \
    && grep -qF "std/nul_with_decl.blood: NUL byte in shipped std/ (1 byte(s); Check #16 refuses NUL bytes)" "$out" \
    && ! grep -qF "std/nul_with_decl.blood:3:" "$out" \
    && grep -qF "std/nul_only.blood: NUL byte in shipped std/ (1 byte(s); Check #16 refuses NUL bytes)" "$out" \
    && grep -qF "std/nul_late.blood: NUL byte in shipped std/ (1 byte(s); Check #16 refuses NUL bytes)" "$out" \
    && grep -qF "FAIL inline test declaration in shipped std/ (1 line(s))" "$out" \
    && grep -qF "std/clean_bad.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && ! grep -qF "ok   no inline test declarations in shipped std/" "$out"; then
    ok "Check #16 flags NUL bytes in shipped std/ (with test, without test, and untracked past 8 KiB)"
else
    no "Check #16 flags NUL bytes in shipped std/ (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '// \0\ntest "nul" {}\n' > "$repo/std/only_nul.blood"
git -C "$repo" add std/only_nul.blood
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped std/ (1 file(s))" "$out" \
    && ! grep -qF "FAIL inline test declaration" "$out" \
    && ! grep -qF "std/only_nul.blood:2:" "$out"; then
    ok "Check #16 skips candidate scan when every shipped std/ file has NUL bytes"
else
    no "Check #16 skips candidate scan when every shipped std/ file has NUL bytes (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '// \0\ntest "dirty" {}\n' > "$repo/std/clean_1.blood"
printf 'namespace std;\ntest "clean glob" {}\n' > "$repo/std/clean_[1].blood"
printf 'namespace std;\ntest "clean untracked" {}\n' > "$repo/std/clean_untracked.blood"
GIT_LITERAL_PATHSPECS=1 git -C "$repo" add -- std/clean_1.blood 'std/clean_[1].blood'
_rc=0
(cd "$repo" && GIT_GLOB_PATHSPECS=1 sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped std/ (1 file(s))" "$out" \
    && grep -qF "std/clean_1.blood: NUL byte in shipped std/ (1 byte(s); Check #16 refuses NUL bytes)" "$out" \
    && ! grep -qF "std/clean_1.blood:2:" "$out" \
    && grep -qF "FAIL inline test declaration in shipped std/ (2 line(s))" "$out" \
    && grep -qF "std/clean_[1].blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out" \
    && grep -qF "std/clean_untracked.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" "$out"; then
    ok "Check #16 uses literal pathspecs for clean candidates alongside NUL files with GIT_GLOB_PATHSPECS=1"
else
    no "Check #16 uses literal pathspecs for clean candidates alongside NUL files with GIT_GLOB_PATHSPECS=1 (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '// \0\n' > "$repo/std/nul.blood"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/clean_ok.blood"
git -C "$repo" add std/nul.blood std/clean_ok.blood
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped std/ (1 file(s))" "$out" \
    && ! grep -qF "FAIL inline test declaration" "$out"; then
    ok "Check #16 accepts git grep exit 1 on clean candidates alongside NUL files"
else
    no "Check #16 accepts git grep exit 1 on clean candidates alongside NUL files (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/ok.blood"
printf 'namespace std;\n// \0\n' > "$repo/std/ok_tests.blood"
git -C "$repo" add std
expect_ok_grep "Check #16 ignores NUL bytes in excluded *_tests.blood files" \
    "ok   no inline test declarations in shipped std/ (1 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf '*.blood binary\n' > "$repo/.gitattributes"
printf 'namespace std;\ntest "hidden by attr" {}\n' > "$repo/std/attr_bin.blood"
git -C "$repo" add .gitattributes std
expect_fail_grep "Check #16 scans NUL-free std files marked binary in .gitattributes" \
    "std/attr_bin.blood:2: inline test declaration in shipped std/ (move to *_tests.blood)" --strict

new_repo
mkdir -p "$repo/std"
cat > "$repo/std/plain.blood" <<'BLOOD'
namespace std;
let test: u64 = 1
fn test() -> u64 { 0 }
foo.test
test b"not a test name"
test c"also not a test name"
BLOOD
git -C "$repo" add std
expect_ok_grep "Check #16 ignores decoy test identifiers and plain b/c strings after test" \
    "ok   no inline test declarations in shipped std/ (1 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\ntest "awk fail" {}\n' > "$repo/std/bad.blood"
git -C "$repo" add std
fake_std_awk=$work/fakestdawk
mkdir -p "$fake_std_awk"
cat > "$fake_std_awk/awk" <<'AWKWRAP'
#!/bin/sh
for a in "$@"; do
    case "$a" in
        *std_inline_scan.awk)
            printf 'fake-awk: simulated std error\n' >&2
            exit 2
            ;;
    esac
done
exec "$REAL_AWK" "$@"
AWKWRAP
chmod 0755 "$fake_std_awk/awk"
REAL_AWK=$(command -v awk)
_kz_rc=0
(cd "$repo" && REAL_AWK="$REAL_AWK" PATH="$fake_std_awk:$PATH" sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-awk: simulated std error" "$out"; then
    ok "Check #16 fails closed with exit 2 under --warn-only when awk fails"
else
    no "Check #16 expected exit 2 on awk failure (got rc=$_kz_rc)"
fi

# Check #16: pathspec env vars must not break clean-candidate scanning alongside NUL files.
new_repo
mkdir -p "$repo/std"
printf '// \0\ntest "dirty" {}\n' > "$repo/std/clean_1.blood"
printf 'namespace std;\ntest "glob" {}\n' > "$repo/std/clean_[1].blood"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/clean_ok.blood"
GIT_LITERAL_PATHSPECS=1 git -C "$repo" add -- std/clean_1.blood 'std/clean_[1].blood' std/clean_ok.blood
for _ps_var in GIT_NOGLOB_PATHSPECS GIT_ICASE_PATHSPECS; do
    _kz_rc=0
    (cd "$repo" && env "$_ps_var=1" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 1 ] \
        && grep -qF "FAIL NUL byte in shipped std/ (1 file(s))" "$out" \
        && grep -qF "std/clean_[1].blood:2: inline test declaration in shipped std/" "$out" \
        && ! grep -qF "fatal:" "$out"; then
        ok "Check #16 unsets $_ps_var alongside NUL files"
    else
        no "Check #16 expected $_ps_var to be unset alongside NUL files (rc=$_kz_rc)"
    fi
done

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/ok.blood"
git -C "$repo" add std/ok.blood
for _ps_var in GIT_GLOB_PATHSPECS GIT_NOGLOB_PATHSPECS GIT_ICASE_PATHSPECS; do
    _kz_rc=0
    (cd "$repo" && env "$_ps_var=1" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
    if [ "$_kz_rc" -eq 0 ] \
        && grep -qF "ok   no inline test declarations in shipped std/ (1 file(s))" "$out" \
        && ! grep -qF "fatal:" "$out"; then
        ok "Check #16 unsets $_ps_var for no-NUL std/ scan"
    else
        no "Check #16 expected exit 0 with $_ps_var unset on no-NUL std/ scan (rc=$_kz_rc)"
    fi
done

# Check #16: candidate git grep exit 2 must fail closed on both branches.
REAL_GIT=${REAL_GIT:-$(command -v git)}
REAL_SH=$(command -v sh)
fake_std_grep=$work/fake_std_grep_git
mkdir -p "$fake_std_grep"
cat > "$fake_std_grep/git" <<'GIT'
#!/bin/sh
if [ "${1:-}" = -c ] && [ "${2:-}" = core.quotepath=false ] \
    && [ "${3:-}" = grep ] && [ "${4:-}" = --untracked ] \
    && [ "${5:-}" = --no-textconv ] && [ "${6:-}" = -z ] \
    && [ "${7:-}" = -la ] && [ "${8:-}" = -w ] \
    && [ "${9:-}" = -F ] && [ "${10:-}" = test ]; then
    printf 'fake-std-grep: simulated error\n' >&2
    exit 2
fi
exec "$REAL_GIT" "$@"
GIT
chmod 0755 "$fake_std_grep/git"

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" PATH="$fake_std_grep:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-std-grep: simulated error" "$out"; then
    ok "Check #16 fails closed with exit 2 when candidate git grep fails on no-NUL branch"
else
    no "Check #16 expected exit 2 when candidate git grep fails on no-NUL branch (rc=$_kz_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '// \0\n' > "$repo/std/nul.blood"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/clean.blood"
git -C "$repo" add std/nul.blood std/clean.blood
_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" PATH="$fake_std_grep:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-std-grep: simulated error" "$out"; then
    ok "Check #16 fails closed with exit 2 when candidate git grep fails alongside NUL files"
else
    no "Check #16 expected exit 2 when candidate git grep fails alongside NUL files (rc=$_kz_rc)"
fi

# Check #16: std_inline_cand_z redirection-open failure must exit 2, not mask as git grep no-match.
fake_std_cand=$work/fake_std_cand_sh
mkdir -p "$fake_std_cand"
cat > "$fake_std_cand/sh" <<'SHWRAP'
#!/bin/sh
if [ "${1:-}" = "-u" ] && [ "${2:-}" = "-c" ]; then
    case "${3:-}" in
        *std_inline_cand_z*)
            rm -f "$5/std_inline_cand_z" && mkdir "$5/std_inline_cand_z" && : > "$FAKE_SH_HIT" || exit 99
            ;;
    esac
fi
exec "$REAL_SH" "$@"
SHWRAP
chmod 0755 "$fake_std_cand/sh"

new_repo
mkdir -p "$repo/std"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
_cand_hit=$work/std_cand_hit; rm -f "$_cand_hit"
_kz_rc=0
(cd "$repo" && FAKE_SH_HIT="$_cand_hit" REAL_SH="$REAL_SH" PATH="$fake_std_cand:$PATH" "$REAL_SH" "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && [ -f "$_cand_hit" ] && ! grep -qF "ok   no inline test declarations" "$out"; then
    ok "Check #16 fails closed with exit 2 on std_inline_cand_z redirection failure on no-NUL branch"
else
    no "Check #16 expected exit 2 on std_inline_cand_z redirection failure on no-NUL branch (rc=$_kz_rc)"
fi

new_repo
mkdir -p "$repo/std"
printf '// \0\n' > "$repo/std/nul.blood"
printf 'namespace std;\npub fn ok() -> u64 { 1 }\n' > "$repo/std/clean.blood"
git -C "$repo" add std/nul.blood std/clean.blood
_cand_hit=$work/std_cand_hit; rm -f "$_cand_hit"
_kz_rc=0
(cd "$repo" && FAKE_SH_HIT="$_cand_hit" REAL_SH="$REAL_SH" PATH="$fake_std_cand:$PATH" "$REAL_SH" "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && [ -f "$_cand_hit" ] && ! grep -qF "ok   no inline test declarations" "$out"; then
    ok "Check #16 fails closed with exit 2 on std_inline_cand_z redirection failure alongside NUL files"
else
    no "Check #16 expected exit 2 on std_inline_cand_z redirection failure alongside NUL files (rc=$_kz_rc)"
fi

# Check #16: compiler/ parity (shipped compiler modules, excluded test/manifest paths, and
# Check #10's reserved `*_test.blood` runner path).
new_repo
expect_ok_grep "Check #16 passes cleanly with no compiler files" \
    "ok   no inline test declarations in shipped compiler/ (0 file(s))" --strict

new_repo
mkdir -p "$repo/compiler/tests" "$repo/compiler/codec/tests" "$repo/compiler/syntax" "$repo/compiler/sub"
for p in compiler/a_tests.blood compiler/a_test.blood compiler/a_spec.blood compiler/tests.blood compiler/syntax/tests.blood compiler/tests/a.blood compiler/codec/tests/a.blood compiler/package.blood compiler/sub/package.blood; do
    printf 'namespace compiler;\ntest "excluded" {}\n' > "$repo/$p"
done
printf 'namespace compiler;\n// \0\n' > "$repo/compiler/nul_tests.blood"
printf 'namespace compiler;\npub fn ok() -> u64 { 1 }\n' > "$repo/compiler/keep.blood"
printf 'namespace compiler;\ntest "ignored" {}\n' > "$repo/compiler/ignored.blood"
printf 'namespace compiler;\ntest "gone" {}\n' > "$repo/compiler/gone.blood"
printf 'compiler/ignored.blood\n' > "$repo/.gitignore"
git -C "$repo" add .gitignore compiler
rm "$repo/compiler/gone.blood"
expect_ok_grep "Check #16 excludes compiler test, manifest, gitignored, and deleted files" \
    "ok   no inline test declarations in shipped compiler/ (1 file(s))" --strict

new_repo
mkdir -p "$repo/compiler/sub" "$repo/compiler/eval" "$repo/compiler/drive"
printf 'namespace compiler;\ntest "tracked" {}\n' > "$repo/compiler/bad.blood"
printf 'namespace compiler;\ntest "nested" {}\n' > "$repo/compiler/sub/nested.blood"
printf 'namespace compiler;\ntest "ws" {}\n' > "$repo/compiler/workspace.blood"
printf 'namespace blood.eval;\ntest "runner1" {}\n' > "$repo/compiler/eval/test_runner.blood"
printf 'namespace blood.drive;\ntest "runner2" {}\n' > "$repo/compiler/drive/cli_verdict_test.blood"
printf 'namespace compiler;\ntest "other test" {}\n' > "$repo/compiler/eval/other_test.blood"
git -C "$repo" add compiler
printf 'namespace compiler;\ntest "untracked" {}\n' > "$repo/compiler/untracked.blood"
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "ok   no inline test declarations in shipped std/ (0 file(s))" "$out" \
    && grep -qF "FAIL inline test declaration in shipped compiler/ (6 line(s))" "$out" \
    && grep -qF "compiler/bad.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && grep -qF "compiler/sub/nested.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && grep -qF "compiler/workspace.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && grep -qF "compiler/eval/test_runner.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && grep -qF "compiler/drive/cli_verdict_test.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && grep -qF "compiler/untracked.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && ! grep -qF "compiler/eval/other_test.blood" "$out" \
    && ! grep -qF "ok   no inline test declarations in shipped compiler/" "$out"; then
    ok "Check #16 catches tracked, untracked, workspace.blood, and reserved *_test runner inline tests in compiler/"
else
    no "Check #16 expected 6 inline test hits in compiler/ (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/compiler"
printf '// \0\ntest "nul" {}\n' > "$repo/compiler/nul_1.blood"
printf 'namespace compiler;\ntest "glob" {}\n' > "$repo/compiler/clean_[1].blood"
printf 'namespace compiler;\n// \0\n' > "$repo/compiler/ok_tests.blood"
GIT_LITERAL_PATHSPECS=1 git -C "$repo" add -- compiler/nul_1.blood 'compiler/clean_[1].blood' compiler/ok_tests.blood
_rc=0
(cd "$repo" && GIT_GLOB_PATHSPECS=1 sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped compiler/ (1 file(s))" "$out" \
    && grep -qF "compiler/nul_1.blood: NUL byte in shipped compiler/ (1 byte(s); Check #16 refuses NUL bytes)" "$out" \
    && ! grep -qF "compiler/nul_1.blood:2:" "$out" \
    && grep -qF "FAIL inline test declaration in shipped compiler/ (1 line(s))" "$out" \
    && grep -qF "compiler/clean_[1].blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)" "$out" \
    && ! grep -qF "ok   no inline test declarations in shipped compiler/" "$out"; then
    ok "Check #16 flags NUL bytes and glob-named inline tests in compiler/ while skipping *_tests.blood NUL"
else
    no "Check #16 expected NUL and glob-named hit in compiler/ (rc=$_rc)"
fi

new_repo
mkdir -p "$repo/compiler"
printf 'namespace compiler;\npub fn ok() -> u64 { 1 }\n' > "$repo/compiler/a.blood"
git -C "$repo" add compiler/a.blood
_kz_rc=0
(cd "$repo" && REAL_GIT="$REAL_GIT" PATH="$fake_std_grep:$PATH" sh "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-std-grep: simulated error" "$out" \
    && ! grep -qF "ok   no inline test declarations in shipped compiler/" "$out"; then
    ok "Check #16 fails closed with exit 2 when candidate git grep fails on compiler/"
else
    no "Check #16 expected exit 2 when candidate git grep fails on compiler/ (rc=$_kz_rc)"
fi

fake_comp_cand=$work/fake_comp_cand_sh
mkdir -p "$fake_comp_cand"
cat > "$fake_comp_cand/sh" <<'SHWRAP'
#!/bin/sh
if [ "${1:-}" = "-u" ] && [ "${2:-}" = "-c" ]; then
    case "${3:-}" in
        *compiler_inline_cand_z*)
            rm -f "$5/compiler_inline_cand_z" && mkdir "$5/compiler_inline_cand_z" && : > "$FAKE_SH_HIT" || exit 99
            ;;
    esac
fi
exec "$REAL_SH" "$@"
SHWRAP
chmod 0755 "$fake_comp_cand/sh"
_cand_hit=$work/comp_cand_hit; rm -f "$_cand_hit"
_kz_rc=0
(cd "$repo" && FAKE_SH_HIT="$_cand_hit" REAL_SH="$REAL_SH" PATH="$fake_comp_cand:$PATH" "$REAL_SH" "$tool" --strict >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && [ -f "$_cand_hit" ] && ! grep -qF "ok   no inline test declarations in shipped compiler/" "$out"; then
    ok "Check #16 fails closed with exit 2 on compiler_inline_cand_z redirection failure"
else
    no "Check #16 expected exit 2 on compiler_inline_cand_z redirection failure (rc=$_kz_rc)"
fi

new_repo
mkdir -p "$repo/compiler"
_nl_clean=$(printf 'compiler/ok\nline.blood')
printf 'namespace compiler;\npub fn ok() -> u64 { 1 }\n' > "$repo/$_nl_clean"
GIT_LITERAL_PATHSPECS=1 git -C "$repo" add -- "$_nl_clean"
expect_ok_grep "Check #16 counts a newline-containing filename as 1 file" \
    "ok   no inline test declarations in shipped compiler/ (1 file(s))" --strict
_nl_bad=$(printf 'compiler/bad\nline.blood')
_nl_nul=$(printf 'compiler/nul\nline.blood')
printf 'namespace compiler;\ntest "nl" {}\n' > "$repo/$_nl_bad"
printf '// \0\ntest "nl_nul" {}\n' > "$repo/$_nl_nul"
GIT_LITERAL_PATHSPECS=1 git -C "$repo" add -- "$_nl_bad" "$_nl_nul"
_rc=0
(cd "$repo" && sh "$tool" --strict >"$out" 2>&1) || _rc=$?
if [ "$_rc" -eq 1 ] \
    && grep -qF "FAIL NUL byte in shipped compiler/ (1 file(s))" "$out" \
    && grep -qF '  compiler/nul\nline.blood: NUL byte in shipped compiler/ (1 byte(s); Check #16 refuses NUL bytes)' "$out" \
    && grep -qF "FAIL inline test declaration in shipped compiler/ (1 line(s))" "$out" \
    && grep -qF '  compiler/bad\nline.blood:2: inline test declaration in shipped compiler/ (move to *_tests.blood)' "$out"; then
    ok "Check #16 escapes newline-containing filenames and keeps exact counts"
else
    no "Check #16 expected escaped newline-containing diagnostics and counts (rc=$_rc)"
fi

# Check #17: dual-accept shim ratchet.
new_repo
expect_ok_grep "Check #17 empty repo passes with 0 shims" \
    "ok   dual-accept shims (0 / cap 0 across 0 file(s))" --strict

new_repo
mkdir -p "$repo/std"
printf 'let a = "Dual-Accept" // dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
expect_fail_grep "Check #17 unlisted tracked Dual-Accept fails hard" \
    "std/a.blood (2, unlisted; cap 0)" --strict

new_repo
mkdir -p "$repo/std"
printf 'Dual-Accept\n' > "$repo/std/untracked.blood"
expect_fail_grep "Check #17 unlisted untracked Dual-Accept fails hard" \
    "std/untracked.blood (1, unlisted; cap 0)" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
cat > "$repo/tools/dual-accept-ratchet.tsv" <<'TSV'
# header-only comments and blank lines are ignored

  # indented comment
std/a.blood	1	b123	# exact cap with trailing comment
TSV
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_ok_grep "Check #17 exact cap passes --strict" \
    "ok   dual-accept shims (1 / cap 1 across 1 file(s))" --strict
if grep -qF "warn stale dual-accept ratchet" "$out"; then
    no "Check #17 exact cap should not warn stale"
else
    ok "Check #17 exact cap emits no stale warning"
fi

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'Dual-Accept dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
printf 'std/a.blood\t1\tb123\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_fail_grep "Check #17 over-cap file counts both occurrences on one line" \
    "std/a.blood (2 > cap 1)" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
printf 'std/a.blood\t2\tb456\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_ok_grep "Check #17 under-cap warns stale and still passes --strict" \
    "warn stale dual-accept ratchet (1 entry(s))" --strict
if grep -qF "std/a.blood (1 < cap 2, b456)" "$out"; then
    ok "Check #17 stale line names file, count, cap, and task"
else
    no "Check #17 stale line names file, count, cap, and task"
fi

new_repo
mkdir -p "$repo/std"
printf 'dual-accept\n' > "$repo/std/a b.blood"
expect_fail_grep "Check #17 handles filenames with spaces" \
    "std/a b.blood (1, unlisted; cap 0)" --strict

new_repo
mkdir -p "$repo/std"
printf 'std/ignored.blood\n' > "$repo/.gitignore"
printf 'dual-accept\n' > "$repo/std/ignored.blood"
git -C "$repo" add .gitignore
expect_ok_grep "Check #17 ignores git-ignored untracked files" \
    "ok   dual-accept shims (0 / cap 0 across 0 file(s))" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/a.blood"
printf 'dual-accept\n' > "$repo/tools/README.md"
printf 'dual-accept\n' > "$repo/tools/kaizen-check-test.sh"
printf 'dual-accept\n' > "$repo/tools/kaizen-check"
git -C "$repo" add std/a.blood tools
printf '# Dual-Accept\nstd/a.blood\t1\tb123\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_ok_grep "Check #17 excludes tools/kaizen-check and tools/kaizen-check-test.sh, tools/README.md, and the ratchet itself" \
    "ok   dual-accept shims (1 / cap 1 across 1 file(s))" --strict

new_repo
mkdir -p "$repo/tools"
for spec in \
    'std/a.blood\t1::expected 3 tab-separated columns::2 columns (missing task)' \
    'std/a.blood\t1\tfoo::task must match b[1-9][0-9]*::bad task foo' \
    'std/a.blood\t1\tb0::task must match b[1-9][0-9]*::bad task b0' \
    'std/a.blood\t0\tb1::cap must be a positive integer::cap 0' \
    'std/a.blood\tx\tb1::cap must be a positive integer::non-numeric cap' \
    'std/a.blood\t01\tb1::cap must be a positive integer::leading-zero cap' \
    'std/a.blood 1 b1::expected 3 tab-separated columns::space-separated row' \
    'std/a.blood\t1\tb1\nstd/a.blood\t1\tb2::duplicate file::duplicate file' \
    'std/b.blood\t1\tb1\nstd/a.blood\t1\tb2::out of LC_ALL=C sort order::unsorted files' \
    '../escape.blood\t1\tb1::invalid file::dotdot path' \
    '/abs.blood\t1\tb1::invalid file::absolute path' \
    'std/./a.blood\t1\tb1::invalid file::dot segment' \
    'std//a.blood\t1\tb1::invalid file::empty segment' \
    'std/a b.blood\t1\tb1::invalid file::space in path' \
    'std/a\\b.blood\t1\tb1::invalid file::backslash in path' \
    'tools/kaizen-check\t1\tb1::invalid file::excluded tools/kaizen-check' \
    'tools/kaizen-check-test.sh\t1\tb1::invalid file::excluded kaizen-check-test.sh' \
    'tools/dual-accept-ratchet.tsv\t1\tb1::invalid file::excluded ratchet file' \
    'tools/README.md\t1\tb1::invalid file::excluded tools/README.md' \
    'docs/foo.md\t1\tb1::invalid file::out-of-scope path' \
    'std/a.blood\t999999999999999999999\tb1::cap out of range::oversized cap' \
    'std/a.blood\t9007199254740992\tb1::cap out of range::16-digit cap above 2^53-1' \
    'std/a.blood\t9007199254740991\tb1\nstd/b.blood\t1\tb2::cumulative cap out of range::cumulative cap above 2^53-1'
do
    body=${spec%%::*}
    rest=${spec#*::}
    needle=${rest%%::*}
    label=${rest#*::}
    printf '%b\n' "$body" > "$repo/tools/dual-accept-ratchet.tsv"
    git -C "$repo" add tools/dual-accept-ratchet.tsv
    expect_fail_grep "Check #17 rejects $label" "$needle" --strict
done

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
printf 'std/a.blood\t1\tb1\000evil\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_fail_grep "Check #17 rejects NUL byte inside ratchet" \
    "malformed tools/dual-accept-ratchet.tsv (contains NUL byte)" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
dd if=/dev/zero bs=8000 count=1 2>/dev/null | tr '\000' a > "$repo/std/nul8k.blood"
printf '\000dual-accept\n' >> "$repo/std/nul8k.blood"
git -C "$repo" add std/nul8k.blood
expect_fail_grep "Check #17 rejects NUL byte at offset >= 8000 before dual-accept" \
    "std/nul8k.blood (contains NUL byte; cannot safely count dual-accept)" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
dd if=/dev/zero bs=8000 count=1 2>/dev/null | tr '\000' a > "$repo/std/nul8k.blood"
printf '\000dual-accept\n' >> "$repo/std/nul8k.blood"
printf 'dual-accept\n' > "$repo/std/other.blood"
printf 'std/nul8k.blood\t1\tb1\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add std/nul8k.blood std/other.blood tools/dual-accept-ratchet.tsv
if (cd "$repo" && sh "$tool" --strict >"$out" 2>&1); then
    no "Check #17 keeps prior fail-closed violation alongside unlisted file (expected failure)"
elif grep -qF "std/nul8k.blood (contains NUL byte; cannot safely count dual-accept)" "$out" \
    && grep -qF "std/other.blood (1, unlisted; cap 0)" "$out" \
    && ! grep -qF "warn stale dual-accept ratchet" "$out"; then
    ok "Check #17 keeps prior fail-closed violation alongside unlisted file without stale warning"
else
    no "Check #17 keeps prior fail-closed violation alongside unlisted file (missing violation or spurious stale warn)"
fi

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/10.blood"
printf 'dual-accept\n' > "$repo/std/2.blood"
git -C "$repo" add std/10.blood std/2.blood
printf 'std/10.blood\t1\tb1\nstd/2.blood\t1\tb2\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_ok_grep "Check #17 orders numeric-looking paths as strings (10 before 2)" \
    "ok   dual-accept shims (2 / cap 2 across 2 file(s))" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/10.blood"
printf 'dual-accept\n' > "$repo/std/2.blood"
git -C "$repo" add std/10.blood std/2.blood
printf 'std/2.blood\t1\tb1\nstd/10.blood\t1\tb2\n' > "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_fail_grep "Check #17 rejects string-unsorted numeric-looking paths (2 before 10)" \
    "out of LC_ALL=C sort order (std/10.blood after std/2.blood)" --strict

new_repo
mkdir -p "$repo/std"
printf 'Dual-Accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
expect_ok "Check #17 --private-leaks-only exits early with 0 despite unlisted Dual-Accept" --private-leaks-only

new_repo
mkdir -p "$repo/std" "$repo/tools"
printf 'dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
printf 'std/a.blood\t1\tb123\n' > "$repo/real-ratchet.tsv"
ln -s ../real-ratchet.tsv "$repo/tools/dual-accept-ratchet.tsv"
git -C "$repo" add tools/dual-accept-ratchet.tsv
expect_fail_grep "Check #17 rejects symlinked ratchet" \
    "tools/dual-accept-ratchet.tsv is a symlink (must be a regular file)" --strict

new_repo
mkdir -p "$repo/std" "$repo/tools/dual-accept-ratchet.tsv"
printf 'dual-accept\n' > "$repo/std/a.blood"
git -C "$repo" add std/a.blood
expect_fail_grep "Check #17 rejects non-regular ratchet path (directory)" \
    "tools/dual-accept-ratchet.tsv is not a regular file" --strict

# Check #18: docs drift. `drift_repo` is a small tree that passes; each case breaks something.
drift_repo() {
    new_repo
    mkdir -p "$repo/docs/guide" "$repo/tools" "$repo/pkg/foo" "$repo/pkg/ui/app" "$repo/compiler/drive"
    printf 'namespace ui.app.guide\n' > "$repo/pkg/ui/app/guide_tests.blood"
    printf '# Docs\n\n[a](a.md)\n' > "$repo/docs/README.md"
    printf '# A\n\nThe genesis.k2 file.\n' > "$repo/docs/a.md"
    printf '# Guides\n\n[x](x.md)\n\n```blood\nfn z() {}\n```\n' > "$repo/docs/guide/README.md"
    printf '# X\n\n```blood\nfn one() -> u64 {\n    1\n}\n```\n\n```blood\nPackage {\n    name: "app"\n}\n```\n' > "$repo/docs/guide/x.md"
    printf 'namespace docs.guide.x\n\nfn one() -> u64 {\n    1\n}\n' > "$repo/docs/guide/examples_tests.blood"
    printf '# id\nx\t110\tX\tAll about x\n' > "$repo/docs/guide/topics.tsv"
    printf '# Packages\n\n- `foo`: Foo\n' > "$repo/pkg/README.md"
    printf 'Package {\n    name: "foo"\n}\n' > "$repo/pkg/foo/package.blood"
    printf '# cap\ndocs/README.md\t100\ndocs/a.md\t100\ndocs/guide/README.md\t100\npkg/README.md\t100\n' > "$repo/tools/docs-budget.tsv"
    drift_gen
    git -C "$repo" add docs tools pkg compiler
}

# What `bdev gen-guide` writes for the one card.
drift_gen() {
    {
        printf '        GuideTopicInfo { id: r#"x"#, title: r#"X"#, summary: r#"All about x"# },\n'
        printf 'priv const GUIDE_DOC_X: str = r#"'
        cat "$repo/docs/guide/x.md"
        printf '"#\n'
    } > "$repo/compiler/drive/guide_data.blood"
}

drift_stale="not what compiler/drive/guide_data.blood has; run bdev gen-guide --out compiler/drive/guide_data.blood"
drift_code="this code is not in docs/guide/examples_tests.blood or pkg/ui/app/guide_tests.blood"

drift_repo
expect_ok_grep "Check #18 passes a clean tree and lower-case k2 file names" "ok   docs drift (5 pages)" --strict

drift_repo
printf 'The K2 store.\nModel B\nA SystemClock.\n' >> "$repo/docs/a.md"
expect_fail_grep "Check #18 flags K2" "docs/a.md:4: retired term K2" --strict
expect_fail_grep "Check #18 flags Model B" "docs/a.md:5: retired term Model B" --strict
expect_fail_grep "Check #18 flags SystemClock" "docs/a.md:6: retired term SystemClock" --strict

drift_repo
printf '# B\n' > "$repo/docs/b.md"
printf '# Y\n' > "$repo/docs/guide/y.md"
printf '[ba](ba.md)\n' >> "$repo/docs/README.md"
mv "$repo/docs/a.md" "$repo/docs/ba.md"
printf '# A\n' > "$repo/docs/a.md"
sed '/^\[a\]/d' "$repo/docs/README.md" > "$repo/x.tmp" && mv "$repo/x.tmp" "$repo/docs/README.md"
git -C "$repo" add docs
expect_fail_grep "Check #18 flags a page with no cap" "docs/b.md: no size cap in tools/docs-budget.tsv" --strict
expect_fail_grep "Check #18 flags a page the index leaves out" "docs/b.md: not listed in docs/README.md" --strict
expect_fail_grep "Check #18 needs a link to the whole file name" "docs/a.md: not listed in docs/README.md" --strict
expect_fail_grep "Check #18 flags a card with no topics.tsv row" "docs/guide/y.md: no size cap in docs/guide/topics.tsv" --strict
expect_fail_grep "Check #18 flags an unlisted guide card" "docs/guide/y.md: not listed in docs/guide/README.md" --strict

drift_repo
printf 'docs/a.md\t10\n' >> "$repo/tools/docs-budget.tsv"
printf 'x\t10\tX\tAll about x\n' > "$repo/docs/guide/topics.tsv"
expect_fail_grep "Check #18 flags a page over its cap" "docs/a.md: 26 bytes (cap 10)" --strict
expect_fail_grep "Check #18 flags a card over its cap" "docs/guide/x.md: 86 bytes (cap 10)" --strict

drift_repo
printf '# A' > "$repo/docs/a.md"
printf '# Docs\n\n[a](a.md#a)\n' > "$repo/docs/README.md"
printf 'docs/a.md\t3\n' >> "$repo/tools/docs-budget.tsv"
expect_ok "Check #18 counts real bytes and takes a link to a heading" --strict
printf 'docs/gone.md\t3\n' >> "$repo/tools/docs-budget.tsv"
expect_fail_grep "Check #18 flags a cap without a page" "docs/gone.md: has a size cap but no page" --strict

drift_repo
: > "$repo/docs/a.md"
expect_fail_grep "Check #18 flags an empty page" "docs/a.md: empty page" --strict

drift_repo
sed 's/    1/    2/' "$repo/docs/guide/x.md" > "$repo/x.tmp" && mv "$repo/x.tmp" "$repo/docs/guide/x.md"
drift_gen
expect_fail_grep "Check #18 flags guide code that CI doesn't compile" "docs/guide/x.md:3: $drift_code" --strict

drift_repo
printf '# X\n\n````markdown\n```blood\nfn two() {}\n```\n````\n\n~~~blood\nfn two() {}\n~~~\n\n```blood\nfn one() -> u64 {\n' > "$repo/docs/guide/x.md"
drift_gen
expect_fail_grep "Check #18 reads tilde fences" "docs/guide/x.md:9: $drift_code" --strict
expect_fail_grep "Check #18 flags an unclosed code block" "docs/guide/x.md:13: unclosed code block" --strict
expect_fail_grep "Check #18 skips code quoted in a longer fence" "docs drift (2 problem(s))" --strict

drift_repo
printf 'More.\n' >> "$repo/docs/guide/x.md"
expect_fail_grep "Check #18 flags a card that grew" "docs/guide/x.md: $drift_stale" --strict
sed '9,$d' "$repo/docs/guide/x.md" > "$repo/x.tmp" && mv "$repo/x.tmp" "$repo/docs/guide/x.md"
expect_fail_grep "Check #18 flags a card that lost its end" "docs/guide/x.md: $drift_stale" --strict

drift_repo
git -C "$repo" rm -qf docs/guide/x.md
printf '# Guides\n' > "$repo/docs/guide/README.md"
printf '# id\n' > "$repo/docs/guide/topics.tsv"
expect_fail_grep "Check #18 flags a deleted card that still ships" "docs/guide (0 cards): $drift_stale" --strict

drift_repo
printf 'x\t100\tX\tMore about x\n' > "$repo/docs/guide/topics.tsv"
expect_fail_grep "Check #18 flags a changed summary" "docs/guide/topics.tsv:1: $drift_stale" --strict
printf 'x\t100\tY\tAll about x\n' > "$repo/docs/guide/topics.tsv"
expect_fail_grep "Check #18 flags a changed title" "docs/guide/topics.tsv:1: $drift_stale" --strict

drift_repo
printf '# X\n<!-- include: docs/a.md -->\n"#\n' > "$repo/docs/guide/x.md"
{
    printf 'GuideTopicInfo { id: r#"x"#, title: r#"X"#, summary: r#"All about x"# },\npriv const GUIDE_DOC_X: str = r##"# X\n'
    cat "$repo/docs/a.md"
    printf '"#\n"##\n'
} > "$repo/compiler/drive/guide_data.blood"
expect_ok "Check #18 follows an include and longer raw strings" --strict
printf '# X\n\n```blood\n<!-- include: docs/code.txt -->\n```\n' > "$repo/docs/guide/x.md"
printf 'fn two() {}\n' > "$repo/docs/code.txt"
expect_fail_grep "Check #18 reads included code" "docs/guide/x.md:3: $drift_code" --strict
printf '# X\n<!-- include: docs/none.md -->\n' > "$repo/docs/guide/x.md"
expect_fail_grep "Check #18 flags an include it can't read" "docs/guide/x.md:2: cannot include docs/none.md" --strict

drift_repo
sed 's/^    1$/  1/' "$repo/docs/guide/examples_tests.blood" > "$repo/x.tmp" && mv "$repo/x.tmp" "$repo/docs/guide/examples_tests.blood"
expect_ok "Check #18 ignores indentation in guide code" --strict

drift_repo
mkdir -p "$repo/pkg/foo/sub" "$repo/pkg/bar"
printf 'Package { name: "foo.sub" }\n' > "$repo/pkg/foo/sub/package.blood"
printf 'Package {\n    deps: [\n        Dep { name: "foo" }\n    ]\n}\n' > "$repo/pkg/bar/package.blood"
printf 'Not a row: `foo.sub`.\n- `baz`: for `foo`, `foo.sub`\n' >> "$repo/pkg/README.md"
git -C "$repo" add pkg
expect_fail_grep "Check #18 flags a package missing from pkg/README.md" "pkg/README.md: no row for package foo.sub" --strict
expect_fail_grep "Check #18 flags a row without a package" "pkg/README.md: no package baz" --strict
expect_fail_grep "Check #18 flags a manifest it can't read" "pkg/bar/package.blood: cannot read the package name" --strict

drift_repo
rm "$repo/tools/docs-budget.tsv"
expect_fail_grep "Check #18 fails closed without its cap file" "tools/docs-budget.tsv: missing" --strict

new_repo
mkdir -p "$repo/tools"
awk 'BEGIN { for (i = 0; i < 70; i++) printf "x" }' > "$repo/AGENTS.md"
printf 'AGENTS.md\t64\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add AGENTS.md tools/docs-budget.tsv
expect_fail_grep "Check #13 reads the AGENTS.md cap from tools/docs-budget.tsv" "AGENTS.md: 70 bytes (cap 64, +6)" --strict
printf 'AGENTS.md\t128\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add tools/docs-budget.tsv
expect_ok_grep "Check #13 accepts AGENTS.md under a raised tools/docs-budget.tsv cap" "ok   normative docs (1 file)" --strict
awk 'BEGIN { for (i = 0; i < 8200; i++) printf "x" }' > "$repo/AGENTS.md"
printf 'AGENTS.md\t9000\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add AGENTS.md tools/docs-budget.tsv
expect_ok_grep "Check #13 accepts AGENTS.md over 8192 bytes when its cap is raised" "ok   normative docs (1 file)" --strict

new_repo
mkdir -p "$repo/tools"
awk 'BEGIN { for (i = 0; i < 120; i++) printf "x" }' > "$repo/AGENTS.md"
printf 'AGENTS.md\t0100\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add AGENTS.md tools/docs-budget.tsv
expect_fail_grep "Check #13 strips leading zeros from the AGENTS.md cap" "AGENTS.md: 120 bytes (cap 100, +20)" --strict

new_repo
mkdir -p "$repo/tools"
awk 'BEGIN { for (i = 0; i < 8200; i++) printf "x" }' > "$repo/AGENTS.md"
printf 'AGENTS.md\t08192\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add AGENTS.md tools/docs-budget.tsv
expect_fail_grep "Check #13 strips leading zeros from a cap above 1000" "AGENTS.md: 8200 bytes (cap 8192, +8)" --strict

drift_repo
git -C "$repo" rm -q --cached -r .
expect_fail_grep "Check #18 fails closed when docs pages are untracked" "docs/README.md: no tracked docs pages found" --strict

new_repo
mkdir -p "$repo/docs/guide" "$repo/tools" "$repo/pkg/ui/app" "$repo/compiler/drive"
: > "$repo/docs/README.md"
printf '# G\n' > "$repo/docs/guide/README.md"
printf 'x\t110\tX\tAll about x\n' > "$repo/docs/guide/topics.tsv"
printf 'fn z() {}\n' > "$repo/docs/guide/examples_tests.blood"
printf 'namespace ui.app.guide\n' > "$repo/pkg/ui/app/guide_tests.blood"
printf 'priv const GUIDE_DOC_X: str = ""\n' > "$repo/compiler/drive/guide_data.blood"
printf '# Packages\n' > "$repo/pkg/README.md"
printf 'docs/README.md\t100\n' > "$repo/tools/docs-budget.tsv"
git -C "$repo" add docs/README.md
expect_fail_grep_not "Check #18 flags an empty docs/README.md without claiming no pages" "docs/README.md: empty page" "no tracked docs pages found" --strict

drift_repo
printf 'uses K2\n' > "$repo/docs/note.txt"
printf '# X\n<!-- include: docs/note.txt -->\n' > "$repo/docs/guide/x.md"
{
    printf '        GuideTopicInfo { id: r#"x"#, title: r#"X"#, summary: r#"All about x"# },\n'
    printf 'priv const GUIDE_DOC_X: str = r#"# X\n'
    cat "$repo/docs/note.txt"
    printf '"#\n'
} > "$repo/compiler/drive/guide_data.blood"
expect_fail_grep "Check #18 flags retired terms in an include expansion" "docs/guide/x.md:2: retired term K2" --strict

drift_repo
printf 'clean\n' > "$repo/docs/K2.txt"
printf '# X\n<!-- include: docs/K2.txt -->\n' > "$repo/docs/guide/x.md"
{
    printf '        GuideTopicInfo { id: r#"x"#, title: r#"X"#, summary: r#"All about x"# },\n'
    printf 'priv const GUIDE_DOC_X: str = r#"# X\nclean\n'
    printf '"#\n'
} > "$repo/compiler/drive/guide_data.blood"
git -C "$repo" add docs
expect_fail_grep "Check #18 flags a retired term in an include directive" "docs/guide/x.md:2: retired term K2" --strict

drift_repo
printf 'Model B\nA SystemClock.\n' > "$repo/docs/note.txt"
printf '# X\n<!-- include: docs/note.txt -->\n' > "$repo/docs/guide/x.md"
{
    printf '        GuideTopicInfo { id: r#"x"#, title: r#"X"#, summary: r#"All about x"# },\n'
    printf 'priv const GUIDE_DOC_X: str = r#"# X\n'
    cat "$repo/docs/note.txt"
    printf '"#\n'
} > "$repo/compiler/drive/guide_data.blood"
expect_fail_grep "Check #18 flags Model B in an include expansion" "docs/guide/x.md:2: retired term Model B" --strict
expect_fail_grep "Check #18 flags SystemClock in an include expansion" "docs/guide/x.md:2: retired term SystemClock" --strict

new_repo
expect_ok_grep "Check #18 skips a tree without docs/README.md" "ok   docs drift (no docs/README.md)" --strict

# Check #7 discovers compiler/**/package.blood and pkg/**/package.blood (skipping hidden
# dirs and symlinked roots, catching dangling symlinks, and exiting 2 on find/sort errors),
# and stage-bootstrap-ws.sh handles nested members cleanly.
new_repo
mkdir -p "$repo/tools" "$repo/std" "$repo/compiler/syntax" "$repo/compiler/.hidden" "$repo/pkg/ui/sub"
printf 'Package { name: "std" }\n' > "$repo/std/package.blood"
printf 'Package { name: "blood", deps: [Dep { name: "blood.syntax" }] }\n' > "$repo/compiler/package.blood"
printf 'Package { name: "blood.syntax", deps: [Dep { name: "ui.sub" }] }\n' > "$repo/compiler/syntax/package.blood"
printf 'Package { name: "ui.sub" }\n' > "$repo/pkg/ui/sub/package.blood"
: > "$repo/compiler/.hidden/package.blood"
printf 'std\ncompiler\ncompiler/syntax\npkg/ui/sub\n' > "$repo/tools/bootstrap-members.txt"
expect_ok_grep "Check #7 discovers compiler/** and nested pkg/** bootstrap closure" "tools/bootstrap-members.txt matches compiler bootstrap closure (4 packages)" --strict

printf 'std\ncompiler\npkg/ui/sub\n' > "$repo/tools/bootstrap-members.txt"
expect_fail_grep "Check #7 detects missing compiler subpackage in bootstrap-members.txt" "+compiler/syntax" --strict

printf 'std\ncompiler\ncompiler/syntax\npkg/ui/sub\n' > "$repo/tools/bootstrap-members.txt"
mkdir -p "$repo/compiler/bad"
ln -s nope "$repo/compiler/bad/package.blood"
expect_fail_grep "Check #7 fails on dangling compiler subpackage manifest symlink" "missing or empty manifest: compiler/bad/package.blood" --strict
rm -rf "$repo/compiler/bad"

# Check #7 fails closed with exit 2 (even under --warn-only) when find fails.
_boot_fake_find="$work/boot-fake-find"
mkdir -p "$_boot_fake_find"
cat > "$_boot_fake_find/find" <<'EOF'
#!/bin/sh
printf 'fake-find-check7: simulated I/O error
' >&2
exit 1
EOF
chmod +x "$_boot_fake_find/find"
_kz_rc=0
(cd "$repo" && PATH="$_boot_fake_find:$PATH" sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
if [ "$_kz_rc" -eq 2 ] && grep -qF "fake-find-check7: simulated I/O error" "$out"; then
    ok "Check #7 find failure exits 2 under --warn-only with stderr preserved"
else
    no "Check #7 expected exit 2 under --warn-only when find fails (got rc=$_kz_rc)"
fi

# Check #7 rejects embedded newlines in discovered manifest paths with exit 2.
_nl_dir="$repo/pkg/package.blood
pkg"
mkdir -p "$_nl_dir"
printf 'broken{\n' > "$_nl_dir/package.blood"
_kz_rc=0
(cd "$repo" && sh "$tool" --warn-only >"$out" 2>&1) || _kz_rc=$?
rm -rf "$_nl_dir"
if [ "$_kz_rc" -eq 2 ] && grep -qF "newline in package path" "$out"; then
    ok "Check #7 fails closed with exit 2 on embedded newline in package path"
else
    no "Check #7 expected exit 2 on embedded newline in package path (got rc=$_kz_rc)"
fi

# Check #7 does not descend into a symlinked pkg root.
new_repo
_boot_outside="$work/boot-outside"
rm -rf "$_boot_outside"
mkdir -p "$_boot_outside/escape" "$repo/tools" "$repo/std" "$repo/compiler"
printf 'broken{\n' > "$_boot_outside/escape/package.blood"
ln -s "$_boot_outside" "$repo/pkg"
printf 'Package { name: "std" }\n' > "$repo/std/package.blood"
printf 'Package { name: "blood" }\n' > "$repo/compiler/package.blood"
printf 'std\ncompiler\n' > "$repo/tools/bootstrap-members.txt"
expect_ok_grep "Check #7 does not descend into symlinked pkg root" "tools/bootstrap-members.txt matches compiler bootstrap closure (2 packages)" --strict

# stage-bootstrap-ws.sh: nested members in forward/reverse order and sibling prefixes do not nest
# and produce a dynamic workspace.blood listing exact members.
_ws_src="$work/boot-stage-src"
_ws_dst="$work/boot-stage-dst"
_ws_rev="$work/boot-stage-rev"
rm -rf "$_ws_src" "$_ws_dst" "$_ws_rev"
mkdir -p "$_ws_src/tools" "$_ws_src/std" "$_ws_src/compiler/syntax" "$_ws_src/pkg/core/sub" "$_ws_src/pkg/foo" "$_ws_src/pkg/foobar"
cp "$here/stage-bootstrap-ws.sh" "$_ws_src/tools/stage-bootstrap-ws.sh"
printf 'Package { name: "root" }\n' > "$_ws_src/package.blood"
printf 'Package { name: "std" }\n' > "$_ws_src/std/package.blood"
printf 'Package { name: "blood" }\n' > "$_ws_src/compiler/package.blood"
printf 'Package { name: "blood.syntax" }\n' > "$_ws_src/compiler/syntax/package.blood"
printf 'Package { name: "core" }\n' > "$_ws_src/pkg/core/package.blood"
printf 'Package { name: "core.sub" }\n' > "$_ws_src/pkg/core/sub/package.blood"
printf 'Package { name: "foo" }\n' > "$_ws_src/pkg/foo/package.blood"
printf 'Package { name: "foobar" }\n' > "$_ws_src/pkg/foobar/package.blood"
printf 'std\ncompiler\ncompiler/syntax\npkg/core\npkg/core/sub\npkg/foo\npkg/foobar\n' > "$_ws_src/tools/bootstrap-members.txt"
: > "$out"
if sh "$_ws_src/tools/stage-bootstrap-ws.sh" "$_ws_dst" "$_ws_src" >"$out" 2>&1 \
    && [ -f "$_ws_dst/compiler/syntax/package.blood" ] \
    && [ ! -e "$_ws_dst/compiler/syntax/syntax" ] \
    && [ -f "$_ws_dst/pkg/core/sub/package.blood" ] \
    && [ ! -e "$_ws_dst/pkg/core/sub/sub" ] \
    && [ -f "$_ws_dst/pkg/foo/package.blood" ] \
    && [ -f "$_ws_dst/pkg/foobar/package.blood" ] \
    && [ "$(cat "$_ws_dst/workspace.blood")" = 'Workspace { members: ["std", "compiler", "compiler/syntax", "pkg/core", "pkg/core/sub", "pkg/foo", "pkg/foobar"] }' ]; then
    ok "stage-bootstrap-ws.sh avoids cp nesting and emits dynamic workspace.blood"
else
    no "stage-bootstrap-ws.sh avoids cp nesting and emits dynamic workspace.blood"
fi
printf 'compiler/syntax\ncompiler\nstd\n' > "$_ws_src/tools/bootstrap-members.txt"
: > "$out"
if sh "$_ws_src/tools/stage-bootstrap-ws.sh" "$_ws_rev" "$_ws_src" >"$out" 2>&1 \
    && [ -f "$_ws_rev/compiler/syntax/package.blood" ] \
    && [ ! -e "$_ws_rev/compiler/compiler" ] \
    && [ ! -e "$_ws_rev/compiler/syntax/syntax" ] \
    && [ "$(cat "$_ws_rev/workspace.blood")" = 'Workspace { members: ["compiler/syntax", "compiler", "std"] }' ]; then
    ok "stage-bootstrap-ws.sh handles child-before-ancestor order without nesting"
else
    no "stage-bootstrap-ws.sh handles child-before-ancestor order without nesting"
fi

printf '\n%s passed, %s failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
