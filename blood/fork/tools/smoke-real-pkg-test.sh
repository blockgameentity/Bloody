#!/bin/sh
# tools/smoke-real-pkg-test.sh - regression tests for tools/smoke-real-pkg.sh timing fail-closed parsing.
set -eu
LC_ALL=C
export LC_ALL

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
script=$repo/tools/smoke-real-pkg.sh
test_sh=${SMOKE_REAL_PKG_SH:-sh}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/smoke-real-pkg-test.XXXXXX")
cleanup() { rm -rf "$tmp" || :; }
trap cleanup EXIT
trap 'cleanup; trap - HUP EXIT; kill -HUP $$' HUP
trap 'cleanup; trap - INT EXIT; kill -INT $$' INT
trap 'cleanup; trap - TERM EXIT; kill -TERM $$' TERM

# Extract time_stats() verbatim from the production script.
fn_file=$tmp/time_stats.sh
awk '/^time_stats\(\)/ { on = 1 } on { print } on && /^}$/ { exit }' "$script" > "$fn_file"
[ -s "$fn_file" ] || { printf 'FAIL could not extract time_stats()\n' >&2; exit 1; }

pass=0
fail=0

run_stats() {
    flag=$1
    file=$2
    "$test_sh" -c 'time_flag=$1; . "$2"; time_stats "$3"' _ "$flag" "$fn_file" "$file"
}

expect_ok() {
    label=$1 flag=$2 want=$3 file=$tmp/in.time
    cat > "$file"
    rc=0
    got=$(run_stats "$flag" "$file" 2>"$tmp/err") || rc=$?
    if [ "$rc" -eq 0 ] && [ "$got" = "$want" ]; then
        pass=$((pass + 1))
        printf 'ok   %s\n' "$label"
    else
        fail=$((fail + 1))
        printf 'FAIL %s: rc=%s got=%s want=%s\n' "$label" "$rc" "$got" "$want" >&2
        cat "$tmp/err" >&2
    fi
}

expect_fail() {
    label=$1 flag=$2 file=$3
    rc=0
    got=$(run_stats "$flag" "$file" 2>"$tmp/err") || rc=$?
    if [ "$rc" -ne 0 ] && [ -z "$got" ]; then
        pass=$((pass + 1))
        printf 'ok   %s\n' "$label"
    else
        fail=$((fail + 1))
        printf 'FAIL %s: expected non-zero empty output, got rc=%s out=%s\n' "$label" "$rc" "$got" >&2
    fi
}

# Darwin (-l) valid cases
expect_ok "darwin zero wall and 1 MiB" -l "0 1" <<'EOF'
        0.00 real         0.00 user         0.00 sys
             1048576  maximum resident set size
EOF

expect_ok "darwin fractional wall and 50 MiB" -l "1234 50" <<'EOF'
        1.234 real        0.50 user         0.10 sys
            52428800  maximum resident set size
EOF

# GNU (-v) valid cases
expect_ok "gnu m:ss.cc zero wall and 1 MiB" -v "0 1" <<'EOF'
	Elapsed (wall clock) time (h:mm:ss or m:ss): 0:00.00
	Maximum resident set size (kbytes): 1024
EOF

expect_ok "gnu h:mm:ss.c and 20 MiB" -v "3723400 20" <<'EOF'
	Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03.4
	Maximum resident set size (kbytes): 20480
EOF

# Missing file
rm -f "$tmp/missing.time"
expect_fail "darwin missing file" -l "$tmp/missing.time"
expect_fail "gnu missing file" -v "$tmp/missing.time"

# Empty file
: > "$tmp/empty.time"
expect_fail "darwin empty file" -l "$tmp/empty.time"
expect_fail "gnu empty file" -v "$tmp/empty.time"

# Garbage
printf 'unexpected output\n' > "$tmp/garbage.time"
expect_fail "darwin garbage" -l "$tmp/garbage.time"
expect_fail "gnu garbage" -v "$tmp/garbage.time"

# Missing RSS / missing wall
printf '        0.50 real\n' > "$tmp/d_norss.time"
expect_fail "darwin missing rss" -l "$tmp/d_norss.time"
printf '             1048576  maximum resident set size\n' > "$tmp/d_nowall.time"
expect_fail "darwin missing wall" -l "$tmp/d_nowall.time"

printf '\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:01.00\n' > "$tmp/g_norss.time"
expect_fail "gnu missing rss" -v "$tmp/g_norss.time"
printf '\tMaximum resident set size (kbytes): 1024\n' > "$tmp/g_nowall.time"
expect_fail "gnu missing wall" -v "$tmp/g_nowall.time"

# Non-numeric / malformed fields
printf '        abc real\n             1048576  maximum resident set size\n' > "$tmp/d_badwall.time"
expect_fail "darwin non-numeric wall" -l "$tmp/d_badwall.time"
printf '        0.50 real\n             abc  maximum resident set size\n' > "$tmp/d_badrss.time"
expect_fail "darwin non-numeric rss" -l "$tmp/d_badrss.time"

printf '\tElapsed (wall clock) time (h:mm:ss or m:ss): 12\n\tMaximum resident set size (kbytes): 1024\n' > "$tmp/g_bad1.time"
expect_fail "gnu single-field elapsed" -v "$tmp/g_bad1.time"
printf '\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:2:3:4\n\tMaximum resident set size (kbytes): 1024\n' > "$tmp/g_bad2.time"
expect_fail "gnu four-field elapsed" -v "$tmp/g_bad2.time"
printf '\tElapsed (wall clock) time (h:mm:ss or m:ss): 1.5:02\n\tMaximum resident set size (kbytes): 1024\n' > "$tmp/g_bad3.time"
expect_fail "gnu fractional minutes" -v "$tmp/g_bad3.time"
printf '\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:01.00\n\tMaximum resident set size (kbytes): 12k\n' > "$tmp/g_badrss.time"
expect_fail "gnu non-numeric rss" -v "$tmp/g_badrss.time"

# End-to-end fail-closed check: stub /usr/bin/time with a version that emits nothing to -o.
stub_time=$tmp/stub-time
cat > "$stub_time" <<'EOF'
#!/bin/sh
if [ "${1:-}" = "--version" ]; then
    printf 'GNU time (stub)\n'
    exit 0
fi
# Skip -l/-v and -o <file> without writing timing data.
shift 3
exec "$@"
EOF
chmod +x "$stub_time"

fake_blood=$tmp/fake-blood
cat > "$fake_blood" <<'EOF'
#!/bin/sh
printf 'ok: 0 lint findings\n'
exit 0
EOF
chmod +x "$fake_blood"

fake_pkg=$tmp/fake-pkg
mkdir -p "$fake_pkg"
printf 'Package { name: "fake" src: "." }\n' > "$fake_pkg/package.blood"

patched=$tmp/smoke-real-pkg-patched.sh
sed "s|/usr/bin/time|$stub_time|g" "$script" > "$patched"

rc=0
"$test_sh" "$patched" --min-passed 0 "$fake_blood" "$fake_pkg" > "$tmp/e2e.out" 2>&1 || rc=$?
if [ "$rc" -eq 1 ] && grep -q 'missing or unparsed wall time; missing or unparsed peak RSS' "$tmp/e2e.out" && ! grep -q '  ok$' "$tmp/e2e.out"; then
    pass=$((pass + 1))
    printf 'ok   end-to-end missing time file fails closed\n'
else
    fail=$((fail + 1))
    printf 'FAIL end-to-end missing time file: rc=%s\n' "$rc" >&2
    cat "$tmp/e2e.out" >&2
fi

printf 'smoke-real-pkg-test: %d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
