#!/bin/sh
# bench/tests/manifest_test.sh — self-tests for the remaining shell benchmark harnesses:
# bench/bsqlite/run.sh, bench/bsqlite/build.sh and bench/blood-test/run.sh.
# The manifest checker, unified runner and CLI suite live in blood-dev now (blood-dev
# bench-validate, bench-run and bench-cli-suite); apps/bdev/bench/{run,cli}/*_tests.blood cover them, and the bench-receipts
# workflow runs blood-dev bench-validate on the real manifest.
set -u
unset CDPATH

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd) || exit 2
BENCH_DIR=$(cd "$SCRIPT_DIR/.." && pwd) || exit 2
REPO=$(cd "$BENCH_DIR/.." && pwd) || exit 2

command -v jq >/dev/null 2>&1 || { printf 'SKIP/FAIL: jq not found\n' >&2; exit 2; }

WORK=$(mktemp -d "${TMPDIR:-/tmp}/bench-manifest-test.XXXXXX") || exit 2
trap 'rm -rf "$WORK"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

PASS=0
FAIL=0

ok() {
    PASS=$((PASS + 1))
    printf 'PASS %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf 'FAIL %s: %s\n' "$1" "$2" >&2
}

# 1. bsqlite/run.sh and bsqlite/build.sh argument validation and report classification.
if sh "$BENCH_DIR/bsqlite/run.sh" --rounds 0 >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/run.sh rejects --rounds 0" "exited 0"
else
    ok "bsqlite/run.sh rejects --rounds 0"
fi

if sh "$BENCH_DIR/bsqlite/run.sh" --mutex bogus >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/run.sh rejects invalid --mutex" "exited 0"
else
    ok "bsqlite/run.sh rejects invalid --mutex"
fi

# bsqlite/run.sh --selftest must reject unrelated worker crash (HARNESS FAILED without del_ro_count mismatch)
mkdir -p "$WORK/fake-bsq"
: >"$WORK/fake-bsq/libbsqlite.so"
printf '#!/bin/sh\nexit 0\n' >"$WORK/fake-bsq/bench_v2_bsqlite"
printf '#!/bin/sh\nexit 0\n' >"$WORK/fake-bsq/bench_v2_sqlite"
printf '#!/bin/sh\nprintf "FAIL: engine=bsqlite round=1: worker exited with code 127\\nFAIL: vacuum_delete_40k engine=bsqlite round=1: missing\\nHARNESS FAILED: 2 error(s).\\n" >&2\nexit 3\n' >"$WORK/fake-bsq/bench_v2_driver"
chmod +x "$WORK/fake-bsq/bench_v2_bsqlite" "$WORK/fake-bsq/bench_v2_sqlite" "$WORK/fake-bsq/bench_v2_driver"
if sh "$BENCH_DIR/bsqlite/run.sh" --selftest --out-dir "$WORK/fake-bsq" >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/run.sh --selftest rejects unrelated crash" "exited 0"
else
    ok "bsqlite/run.sh --selftest rejects unrelated crash"
fi

# bsqlite/run.sh classifies worker launch crash as error (not parity_failed), even with missing vacuum_delete_40k
rc=0
sh "$BENCH_DIR/bsqlite/run.sh" --rounds 1 --out-dir "$WORK/fake-bsq" --out "$WORK/fake-crash.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -ne 0 ] && jq -e '.status == "error" and .parity.ok == false and .parity.mismatches == 0' "$WORK/fake-crash.json" >/dev/null 2>&1; then
    ok "bsqlite/run.sh reports worker launch crash as error"
else
    fail "bsqlite/run.sh reports worker launch crash as error" "rc=$rc json=$(cat "$WORK/fake-crash.json" 2>/dev/null)"
fi

# bsqlite/run.sh rejects VERIFIED row-count mismatch (does not emit parity.ok: true)
cat >"$WORK/fake-bsq/bench_v2_driver" <<'EOF'
#!/bin/sh
printf 'VERIFIED: 2 cells x 4 engines x 1 rounds: 8 digests matched\n'
printf 'workload\tfamily\trole\trw\tbsqlite_med\tbsqlite_min\tsq_stock_med\tsq_stock_min\tsq_tuned_med\tsq_tuned_min\tsq_mmap_med\tsq_mmap_min\tdigest\n' >"$BENCH_BSQLITE_TSV"
printf 'only_one\tPK\trow\tread\t10\t10\t20\t20\t20\t20\t20\t20\t0123456789abcdef\n' >>"$BENCH_BSQLITE_TSV"
exit 0
EOF
chmod +x "$WORK/fake-bsq/bench_v2_driver"
rc=0
sh "$BENCH_DIR/bsqlite/run.sh" --rounds 1 --out-dir "$WORK/fake-bsq" --out "$WORK/fake-badtsv.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -ne 0 ] && jq -e '.status == "error" and .parity.ok == false' "$WORK/fake-badtsv.json" >/dev/null 2>&1; then
    ok "bsqlite/run.sh rejects TSV row-count mismatch"
else
    fail "bsqlite/run.sh rejects TSV row-count mismatch" "rc=$rc json=$(cat "$WORK/fake-badtsv.json" 2>/dev/null)"
fi

# bsqlite/run.sh isolates LC_ALL=C under comma-decimal locale
cat >"$WORK/fake-bsq/bench_v2_driver" <<'EOF'
#!/bin/sh
printf 'VERIFIED: 1 cells x 4 engines x 1 rounds: 4 digests matched\n'
printf 'workload\tfamily\trole\trw\tbsqlite_med\tbsqlite_min\tsq_stock_med\tsq_stock_min\tsq_tuned_med\tsq_tuned_min\tsq_mmap_med\tsq_mmap_min\tdigest\n' >"$BENCH_BSQLITE_TSV"
printf 'one\tPK\trow\tread\t10.0\t10.0\t15.0\t15.0\t20.0\t20.0\t25.0\t25.0\t0123456789abcdef\n' >>"$BENCH_BSQLITE_TSV"
exit 0
EOF
chmod +x "$WORK/fake-bsq/bench_v2_driver"
if LC_ALL=de_DE.UTF-8 sh "$BENCH_DIR/bsqlite/run.sh" --rounds 1 --out-dir "$WORK/fake-bsq" --out "$WORK/fake-loc.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .parity.ok == true and .families[0].ratio_stock == 1.5' "$WORK/fake-loc.json" >/dev/null 2>&1; then
    ok "bsqlite/run.sh handles LC_ALL=de_DE.UTF-8 cleanly"
else
    fail "bsqlite/run.sh handles LC_ALL=de_DE.UTF-8 cleanly" "$(cat "$WORK/err" "$WORK/fake-loc.json" 2>/dev/null)"
fi

# bsqlite/run.sh rejects leading-zero --rounds and empty --out-dir
if sh "$BENCH_DIR/bsqlite/run.sh" --rounds 03 >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/run.sh rejects --rounds 03" "exited 0"
else
    ok "bsqlite/run.sh rejects --rounds 03"
fi
if sh "$BENCH_DIR/bsqlite/run.sh" --out-dir '' --rounds 1 >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/run.sh rejects empty --out-dir" "exited 0"
else
    ok "bsqlite/run.sh rejects empty --out-dir"
fi
if sh "$BENCH_DIR/bsqlite/build.sh" --out-dir '' >"$WORK/out" 2>"$WORK/err"; then
    fail "bsqlite/build.sh rejects empty --out-dir" "exited 0"
else
    ok "bsqlite/build.sh rejects empty --out-dir"
fi

# 2. blood-test/run.sh CLI validation, std-store sealing, timeouts, profile probes and rival probes.
# blood-test runner CLI validation (empty, duplicate, wildcard, leading-zero --runs)
for bad_args in "--cases ," "--cases toml-warm,toml-warm" "--cases '*'" "--runs 08"; do
    rc=0
    # shellcheck disable=SC2086
    sh "$REPO/bench/blood-test/run.sh" --blood "$REPO/bench/blood-test/run.sh" $bad_args >"$WORK/out" 2>"$WORK/err" || rc=$?
    if [ "$rc" -eq 2 ]; then
        ok "blood-test/run.sh rejects $bad_args (exit 2)"
    else
        fail "blood-test/run.sh rejects $bad_args" "rc=$rc err=$(cat "$WORK/err")"
    fi
done

# 11. Exported BLOOD_BIN / BLOOD_UTF8_LOCALE are not self-unset, and omitted --std-store auto-seals HEAD std/
cat >"$WORK/fake-blood.sh" <<'STUB'
#!/bin/sh
if [ "$1" = "-V" ]; then
    if [ "${STUB_HANG_VER:-0}" = "1" ]; then exec sleep 10; fi
    printf 'blood 0.0.0-stub\n'
    exit 0
fi
if [ "$1" = "build" ] && [ "$2" = "--std-store" ]; then
    [ "${BLOOD_STD_STORE:-}" = "0" ] && [ -f std/package.blood ] && [ -f workspace.blood ] || exit 9
    mkdir -p -- "$3"
    if [ "${STUB_SYSROOT_DIR:-0}" = "1" ]; then
        mkdir -p -- "$3/sysroot.k2"
    else
        printf 'k2\n' >"$3/sysroot.k2"
    fi
    exit 0
fi
for a in "$@"; do
    if [ "$a" = "--self-profile" ] && [ -n "${STUB_PROF_BAD:-}" ]; then
        if [ "$STUB_PROF_BAD" = "exit" ]; then exit 7; fi
        printf 'ok listed=0 picked=59 executed=59 passed=59 failed=0 skipped=0 refused=0 cached=0\n'
        printf 'peak rss: 99.0 MiB\n'
        exit 0
    fi
done
if [ "${STUB_SLEEP:-0}" = "1" ]; then exec sleep 10; fi
if [ "${STUB_FAIL_PRIME:-0}" = "1" ] && [ -f "wh_prime.blood" ]; then exit 9; fi
printf 'ok listed=0 picked=60 executed=60 passed=60 failed=0 skipped=0 refused=0 cached=0\n'
STUB
chmod +x "$WORK/fake-blood.sh"
if env BLOOD_STD_STORE= BLOOD_BIN=/nonexistent/blood BLOOD_UTF8_LOCALE=C.UTF-8 BLOOD_VER=stale \
    sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-stub.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].counts.passed == 60 and .rows[0].profile_status == "ok" and .policy.std_store_source == "sealed-head" and .policy.timeout_enforced == true' "$WORK/bt-stub.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh ignores exported BLOOD_* during scrub and auto-seals HEAD std-store"
else
    fail "blood-test/run.sh exported BLOOD_* / auto-seal" "$(cat "$WORK/out" "$WORK/err")"
fi
rc=0
env BLOOD_STD_STORE= STUB_SYSROOT_DIR=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-sdir.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -f "$WORK/bt-sdir.json" ]; then
    ok "blood-test/run.sh rejects sealed std-store whose sysroot.k2 is a directory"
else
    fail "blood-test/run.sh sysroot.k2 directory" "rc=$rc err=$(cat "$WORK/err")"
fi
# 11b. Blocked SIGALRM inherited from parent still triggers --timeout 1 via timer.pl
if command -v perl >/dev/null 2>&1; then
    mkdir -p "$WORK/stub-std"; printf 'k2\n' >"$WORK/stub-std/sysroot.k2"
    rc=0
    env STUB_SLEEP=1 perl -MPOSIX -e 'POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new(POSIX::SIGALRM())); exec @ARGV'         sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --timeout 1 --no-table --out "$WORK/bt-balrm.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
    if [ "$rc" -eq 1 ] && jq -e '.status == "error" and (.rows[0].error | contains("exited 124"))' "$WORK/bt-balrm.json" >/dev/null 2>&1; then
        ok "blood-test/run.sh enforces --timeout 1 even when SIGALRM is inherited blocked"
    else
        fail "blood-test/run.sh blocked SIGALRM timeout" "rc=$rc json=$(cat "$WORK/bt-balrm.json" 2>/dev/null) err=$(cat "$WORK/err")"
    fi
fi

# 12. Profile probe mismatch / non-zero exit fails the row instead of attaching mismatched RSS
mkdir -p "$WORK/stub-std"; printf 'k2\n' >"$WORK/stub-std/sysroot.k2"
rc=0
env STUB_PROF_BAD=count sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-pbad.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.status == "parity_failed" and .parity.ok == false and .rows[0].status == "parity_failed" and .rows[0].profile_status == "parity_failed" and .rows[0].peak_rss_mib == null' "$WORK/bt-pbad.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh rejects mismatched --self-profile probe counts (parity_failed, null RSS)"
else
    fail "blood-test/run.sh profile probe count mismatch" "rc=$rc json=$(cat "$WORK/bt-pbad.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
rc=0
env STUB_PROF_BAD=exit sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-perr.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.status == "error" and .rows[0].status == "error" and .rows[0].profile_status == "error" and .rows[0].peak_rss_mib == null' "$WORK/bt-perr.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh records non-zero --self-profile probe exit as error"
else
    fail "blood-test/run.sh profile probe exit error" "rc=$rc json=$(cat "$WORK/bt-perr.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 13. Timeout enforcement (including on hanging `blood -V` and measured command) writes report and exits 1
rc=0
env STUB_HANG_VER=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --timeout 1 --no-table --out "$WORK/bt-hver.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.status == "error" and any(.errors[]; .case == "blood-version")' "$WORK/bt-hver.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh bounds hanging blood -V with --timeout and still writes report"
else
    fail "blood-test/run.sh hanging blood -V" "rc=$rc json=$(cat "$WORK/bt-hver.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
rc=0
env STUB_SLEEP=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --timeout 1 --no-table --out "$WORK/bt-to.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.status == "error" and (.rows[0].error | contains("exited 124"))' "$WORK/bt-to.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh enforces --timeout 1 on measured command (exit 124)"
else
    fail "blood-test/run.sh timeout enforcement" "rc=$rc json=$(cat "$WORK/bt-to.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 14. Broken rival wrapper printing to stdout and exiting non-zero is skipped (broken), not error
mkdir -p "$WORK/fake-bin"
for t in sh env jq awk git tar mktemp rm cp mkdir mv chmod tr head tail cut sort uname date cat printf dirname wc sleep perl sysctl nproc locale; do
    tp=$(command -v "$t" 2>/dev/null || true)
    [ -n "$tp" ] && ln -sf "$tp" "$WORK/fake-bin/$t"
done
cat >"$WORK/fake-bin/zig" <<'ZIG'
#!/bin/sh
printf 'error: no zig toolchain configured\n'
exit 1
ZIG
chmod +x "$WORK/fake-bin/zig"
cat >"$WORK/fake-blood-rival.sh" <<'RSTUB'
#!/bin/sh
if [ "$1" = "-V" ]; then printf 'blood 0.0.0-stub\n'; exit 0; fi
st_dir=$(dirname -- "$0")/rb-state
mkdir -p -- "$st_dir"
is_filter=0
for a in "$@"; do if [ "$a" = "-k" ]; then is_filter=1; fi; done
if [ "$is_filter" -eq 1 ]; then
    printf 'ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0 cached=0\n'
    exit 0
fi
if [ "$3" = "load" ]; then exit 0; fi
if [ -f "$st_dir/$2.primed" ]; then
    printf 'ok listed=0 picked=51 executed=0 passed=51 failed=0 skipped=0 refused=0 cached=51\n'
else
    mkdir -p -- "$(dirname -- "$st_dir/$2.primed")"
    : >"$st_dir/$2.primed"
    printf 'ok listed=0 picked=51 executed=51 passed=51 failed=0 skipped=0 refused=0 cached=0\n'
fi
RSTUB
chmod +x "$WORK/fake-blood-rival.sh"
if env PATH="$WORK/fake-bin" sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-rival.sh" --std-store "$WORK/stub-std" --cases rivals --runs 1 --no-table --out "$WORK/bt-rv.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and any(.rivals[]; .name == "zig" and .available == false and .reason == "broken")' "$WORK/bt-rv.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh skips broken rival printing stdout + exit 1 (does not fail report)"
else
    fail "blood-test/run.sh broken rival probe" "out=$(cat "$WORK/out") err=$(cat "$WORK/err") json=$(cat "$WORK/bt-rv.json" 2>/dev/null)"
fi

# 15. --warm-home validation, prime success, and prime-failure fallback
rc=0
env BENCH_BLOOD_TEST_WARM_HOME=2 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --cases toml-cold-noload >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 2 ]; then
    ok "blood-test/run.sh rejects invalid BENCH_BLOOD_TEST_WARM_HOME (exit 2)"
else
    fail "blood-test/run.sh invalid BENCH_BLOOD_TEST_WARM_HOME" "rc=$rc err=$(cat "$WORK/err")"
fi
if sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --warm-home --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-wh-ok.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .policy.warm_home == true and .rows[0].home_mode == "warm"' "$WORK/bt-wh-ok.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --warm-home reports warm_home=true and home_mode=warm when prime succeeds"
else
    fail "blood-test/run.sh --warm-home prime ok" "json=$(cat "$WORK/bt-wh-ok.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
if env STUB_FAIL_PRIME=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood.sh" --std-store "$WORK/stub-std" --warm-home --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-wh-fail.json" >"$WORK/out" 2>"$WORK/err" \
    && grep -q 'falling back to fresh HOMEs for cold cases' "$WORK/err" \
    && ! grep -q 'first cold run may be unprimed' "$WORK/err" \
    && jq -e '.status == "ok" and .policy.warm_home == false and .rows[0].home_mode == "fresh"' "$WORK/bt-wh-fail.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --warm-home prime failure logs fresh-HOME fallback and sets policy.warm_home=false"
else
    fail "blood-test/run.sh --warm-home prime fail" "json=$(cat "$WORK/bt-wh-fail.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 16-21. Dedicated stub for profile scraping, --dev-stats, --fsync-probe, pkg/verify, batch-12, self-edit-build
cat >"$WORK/fake-blood-ext.sh" <<'ESTUB'
#!/bin/sh
set -eu
if [ "${1:-}" = "-V" ]; then
    printf 'blood 0.0.0-stub\n'
    exit 0
fi
st_dir=$(dirname -- "$0")/ext-state
mkdir -p -- "$st_dir"
db=
out_bin=
is_prof=0
is_load=0
is_build=0
is_filter=0
prev=
for a in "$@"; do
    if [ "$prev" = "--db" ]; then db=$a; fi
    if [ "$prev" = "-o" ]; then out_bin=$a; fi
    case $a in
        --self-profile) is_prof=1 ;;
        load) is_load=1 ;;
        build) is_build=1 ;;
        -k) is_filter=1 ;;
    esac
    prev=$a
done
db_key=$(printf '%s' "$db" | tr -c 'A-Za-z0-9._-' '_')

if [ -n "${STUB_DEV_STATS_MODE:-}" ]; then
    if [ "$is_prof" -eq 0 ] || [ "$is_build" -eq 1 ]; then
        if [ -n "${BLOOD_DEV_STATS:-}" ]; then
            printf 'BLOOD_DEV_STATS leaked on non-test-probe invocation\n' >&2
            exit 19
        fi
    else
        if [ -z "${BLOOD_DEV_STATS:-}" ]; then
            printf 'BLOOD_DEV_STATS missing on test profile probe\n' >&2
            exit 18
        fi
        case $STUB_DEV_STATS_MODE in
            sidecar) printf 'decline=foo\ndecline=bar\ndecline=foo\n' >"$BLOOD_DEV_STATS.declines" ;;
            fallback) printf 'ok=1\nok=2 decline=baz\n' >"$BLOOD_DEV_STATS" ;;
            fallback_empty) printf 'ok=1\n' >"$BLOOD_DEV_STATS" ;;
            none) ;;
        esac
    fi
fi

check_verify_ws() {
    [ -d "pkg/verify" ] && [ -f "workspace.blood" ] && grep -Fq '"pkg/verify"' workspace.blood
}

check_batch12_files() {
    for n in 00 01 02 03 04 05 06 07 08 09 10; do
        [ -f "m$n.blood" ] || return 1
    done
    [ -f "m11_tests.blood" ]
}

emit_profile() {
    [ "$is_prof" -eq 1 ] || return 0
    case ${STUB_PROF_MODE:-} in
        table)
            printf 'peak rss: 42.5 MiB\n'
            printf 'profile: total 100.0 ms, unattributed 7.25 ms\n'
            printf 'stage        ms      %% calls   avg   p50   max\n'
            printf 'check      12.50   12.5%%    10  1.25  1.00  3.00\n'
            printf 'emit       20.00   20.0%%     5  4.00  4.00  6.00\n'
            printf 'custom_x    3.50    3.5%%     1  3.50  3.50  3.50\n'
            ;;
        legacy)
            printf 'peak rss: 31.0 MiB\n'
            printf 'check   11.25   50%%\n'
            printf 'link    4.50    20%%\n'
            ;;
    esac
}

if [ "$is_load" -eq 1 ]; then
    if [ "${STUB_REQUIRE_VERIFY:-0}" = "1" ]; then check_verify_ws || exit 21; fi
    if [ -f "package.blood" ] && grep -Fq 'name: "batch12"' package.blood; then
        check_batch12_files || exit 22
    fi
    : >"$st_dir/$db_key.loaded"
    exit 0
fi

if [ "$is_build" -eq 1 ]; then
    [ -f "compiler/drive/cli.blood" ] || exit 23
    if [ -f "$st_dir/$db_key.built" ]; then
        grep -Eq '^    let _ = [0-9]+u64$' compiler/drive/cli.blood || exit 24
    else
        : >"$st_dir/$db_key.built"
    fi
    if [ -n "$out_bin" ]; then : >"$out_bin"; fi
    emit_profile
    exit 0
fi

if [ "${STUB_REQUIRE_VERIFY:-0}" = "1" ]; then
    check_verify_ws || exit 21
    if [ -d "apps/bjq" ]; then
        printf 'ok listed=0 picked=500 executed=500 passed=500 failed=0 skipped=0 refused=0 cached=0\n'
    else
        printf 'ok listed=0 picked=400 executed=400 passed=400 failed=0 skipped=0 refused=0 cached=0\n'
    fi
elif [ -f "package.blood" ] && grep -Fq 'name: "batch12"' package.blood; then
    check_batch12_files || exit 22
    if [ "$is_filter" -eq 1 ]; then
        printf 'ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0 cached=0\n'
    elif [ -f "$st_dir/$db_key.primed" ]; then
        if [ "${STUB_BATCH_UNWARM:-0}" = "1" ]; then
            printf 'ok listed=0 picked=12 executed=1 passed=12 failed=0 skipped=0 refused=0 cached=11\n'
        else
            printf 'ok listed=0 picked=12 executed=0 passed=12 failed=0 skipped=0 refused=0 cached=12\n'
        fi
    else
        : >"$st_dir/$db_key.primed"
        printf 'ok listed=0 picked=12 executed=12 passed=12 failed=0 skipped=0 refused=0 cached=0\n'
    fi
else
    printf 'ok listed=0 picked=60 executed=60 passed=60 failed=0 skipped=0 refused=0 cached=0\n'
fi
emit_profile
ESTUB
chmod +x "$WORK/fake-blood-ext.sh"

# 16. parse_blood_profile stage-table scraping (+ unattributed) and legacy fallback
if env STUB_PROF_MODE=table sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-ptab.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].peak_rss_mib == 42.5 and .rows[0].phases_ms.check == 12.5 and .rows[0].phases_ms.emit == 20 and .rows[0].phases_ms.custom_x == 3.5 and .rows[0].phases_ms.unattributed == 7.25 and .rows[0].phases_ms.link == null and .rows[0].phases_ms.dispatch == null and (.host | has("fsync_probe") | not)' "$WORK/bt-ptab.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh scrapes full --self-profile stage table plus unattributed (and omits fsync_probe by default)"
else
    fail "blood-test/run.sh stage-table scraping" "json=$(cat "$WORK/bt-ptab.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
if env STUB_PROF_MODE=legacy sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-pleg.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].peak_rss_mib == 31 and .rows[0].phases_ms.check == 11.25 and .rows[0].phases_ms.link == 4.5 and .rows[0].phases_ms.emit == null and (.rows[0].phases_ms | has("unattributed") | not)' "$WORK/bt-pleg.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh falls back to legacy --self-profile lines when no stage table is emitted"
else
    fail "blood-test/run.sh legacy profile scraping" "json=$(cat "$WORK/bt-pleg.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 17. --dev-stats sets BLOOD_DEV_STATS only on untimed test probes and parses sidecar/fallback/empty/absent
if env STUB_DEV_STATS_MODE=sidecar sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --dev-stats --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-ds-sc.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].dev_declines == { count: 3, lines: ["decline=foo", "decline=bar"], complete: true, source: "declines_sidecar" }' "$WORK/bt-ds-sc.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --dev-stats reads .declines sidecar (deduplicated, complete=true, probe-only)"
else
    fail "blood-test/run.sh --dev-stats sidecar" "json=$(cat "$WORK/bt-ds-sc.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
if env STUB_DEV_STATS_MODE=fallback sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --dev-stats --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-ds-fb.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].dev_declines == { count: 1, lines: ["ok=2 decline=baz"], complete: false, source: "last_stats_line" }' "$WORK/bt-ds-fb.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --dev-stats falls back to BLOOD_DEV_STATS decline= lines (complete=false)"
else
    fail "blood-test/run.sh --dev-stats fallback" "json=$(cat "$WORK/bt-ds-fb.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
if env STUB_DEV_STATS_MODE=fallback_empty sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --dev-stats --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-ds-fe.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].dev_declines == { count: 0, lines: [], complete: false, source: "last_stats_line" }' "$WORK/bt-ds-fe.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --dev-stats emits count=0 when BLOOD_DEV_STATS has no decline= lines"
else
    fail "blood-test/run.sh --dev-stats fallback_empty" "json=$(cat "$WORK/bt-ds-fe.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
if env STUB_DEV_STATS_MODE=none sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --dev-stats --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-ds-no.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and (.rows[0] | has("dev_declines") | not)' "$WORK/bt-ds-no.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh --dev-stats omits dev_declines when neither file is written"
else
    fail "blood-test/run.sh --dev-stats none" "json=$(cat "$WORK/bt-ds-no.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 18. --fsync-probe attaches 50-sample host.fsync_probe stats when perl is available
if command -v perl >/dev/null 2>&1; then
    if sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --fsync-probe --cases toml-cold-noload --runs 1 --no-table --out "$WORK/bt-fsync.json" >"$WORK/out" 2>"$WORK/err" \
        && jq -e '.status == "ok" and .host.fsync_probe.samples == 50 and (.host.fsync_probe.median_ms | type == "number") and (.host.fsync_probe.p95_ms | type == "number")' "$WORK/bt-fsync.json" >/dev/null 2>&1; then
        ok "blood-test/run.sh --fsync-probe attaches 50-sample host.fsync_probe"
    else
        fail "blood-test/run.sh --fsync-probe" "json=$(cat "$WORK/bt-fsync.json" 2>/dev/null) err=$(cat "$WORK/err")"
    fi
fi

# 19. bsed-cold and bjq-cold stage pkg/verify in the generated workspace
if env STUB_REQUIRE_VERIFY=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases bsed-cold,bjq-cold --runs 1 --no-table --out "$WORK/bt-ver.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and ([.rows[].status] == ["ok", "ok"]) and ([.rows[].counts.passed] == [400, 500])' "$WORK/bt-ver.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh stages pkg/verify for bsed-cold and bjq-cold"
else
    fail "blood-test/run.sh pkg/verify staging" "json=$(cat "$WORK/bt-ver.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 20. batch-12-cold, batch-12-warm, and batch-12-edit-1 stage 12 files and enforce count contracts
rm -rf "$WORK/ext-state"
if sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases batch-12-cold,batch-12-warm,batch-12-edit-1 --runs 1 --no-table --out "$WORK/bt-b12.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and (.rows | map({name, kind, status, p: .counts.passed, e: .counts.executed, c: .counts.cached}) == [
        {name: "batch-12-cold", kind: "cold-noload", status: "ok", p: 12, e: 12, c: 0},
        {name: "batch-12-warm", kind: "warm-load", status: "ok", p: 12, e: 0, c: 12},
        {name: "batch-12-edit-1", kind: "edit-1", status: "ok", p: 1, e: 1, c: 0}
    ])' "$WORK/bt-b12.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh stages 12-file batch12 and validates cold/warm/edit-1 contracts"
else
    fail "blood-test/run.sh batch-12-*" "json=$(cat "$WORK/bt-b12.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
rm -rf "$WORK/ext-state"
rc=0
env STUB_BATCH_UNWARM=1 sh "$REPO/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases batch-12-warm --runs 1 --no-table --out "$WORK/bt-b12-bad.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.status == "parity_failed" and .rows[0].status == "parity_failed"' "$WORK/bt-b12-bad.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh flags batch-12-warm executing >0 tests as parity_failed"
else
    fail "blood-test/run.sh batch-12-warm parity failure" "rc=$rc json=$(cat "$WORK/bt-b12-bad.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 21. self-edit-build (present and missing compiler/drive/cli.blood) in a minimal staging repo
rm -rf "$WORK/ext-state" "$WORK/se-repo"
mkdir -p "$WORK/se-repo/bench/blood-test" "$WORK/se-repo/compiler/drive"
cp -- "$REPO/bench/blood-test/run.sh" "$WORK/se-repo/bench/blood-test/run.sh"
printf 'pub fn main() -> u8 {\n    0u8\n}\n' >"$WORK/se-repo/compiler/drive/cli.blood"
if env STUB_PROF_MODE=table STUB_DEV_STATS_MODE=sidecar sh "$WORK/se-repo/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --dev-stats --cases self-edit-build --runs 1 --no-table --out "$WORK/bt-se-ok.json" >"$WORK/out" 2>"$WORK/err" \
    && jq -e '.status == "ok" and .rows[0].name == "self-edit-build" and .rows[0].kind == "self-edit-build" and .rows[0].status == "ok" and .rows[0].home_mode == "warm" and .rows[0].counts == { passed: null, executed: null, cached: null, failed: null, refused: null } and .rows[0].phases_ms.custom_x == 3.5 and (.rows[0] | has("dev_declines") | not)' "$WORK/bt-se-ok.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh runs self-edit-build with all-null counts and skips BLOOD_DEV_STATS on build probes"
else
    fail "blood-test/run.sh self-edit-build ok" "json=$(cat "$WORK/bt-se-ok.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi
rm -f "$WORK/se-repo/compiler/drive/cli.blood"
rc=0
sh "$WORK/se-repo/bench/blood-test/run.sh" --blood "$WORK/fake-blood-ext.sh" --std-store "$WORK/stub-std" --cases self-edit-build --runs 1 --no-table --out "$WORK/bt-se-skip.json" >"$WORK/out" 2>"$WORK/err" || rc=$?
if [ "$rc" -eq 1 ] && jq -e '.rows[0].status == "skipped" and .rows[0].home_mode == null and .rows[0].counts == { passed: null, executed: null, cached: null, failed: null, refused: null }' "$WORK/bt-se-skip.json" >/dev/null 2>&1; then
    ok "blood-test/run.sh skips self-edit-build with null home_mode when compiler/drive/cli.blood is absent"
else
    fail "blood-test/run.sh self-edit-build missing" "rc=$rc json=$(cat "$WORK/bt-se-skip.json" 2>/dev/null) err=$(cat "$WORK/err")"
fi

# 22. Every case ID printed by blood-test/run.sh --list is documented in bench/blood-test/README.md
sh "$REPO/bench/blood-test/run.sh" --list | awk '{print $1}' >"$WORK/bt-cases.txt"
bt_bt='`'
bt_missing=
while IFS= read -r bt_cid; do
    [ -n "$bt_cid" ] || continue
    if ! grep -Fq -- "${bt_bt}${bt_cid}${bt_bt}" "$REPO/bench/blood-test/README.md"; then
        bt_missing="${bt_missing:+$bt_missing }$bt_cid"
    fi
done <"$WORK/bt-cases.txt"
if [ -s "$WORK/bt-cases.txt" ] && [ -z "$bt_missing" ]; then
    ok "bench/blood-test/README.md documents every case ID from run.sh --list"
else
    fail "bench/blood-test/README.md missing run.sh --list case IDs" "missing=${bt_missing:-<empty list>}"
fi

# 23. bench/io-uring/{build,run}.sh syntax, argument validation, and README workload list
if sh -n "$BENCH_DIR/io-uring/build.sh" && sh -n "$BENCH_DIR/io-uring/run.sh"; then
    ok "io-uring/{build,run}.sh pass sh -n"
else
    fail "io-uring/{build,run}.sh pass sh -n" "syntax error"
fi

iu_expect_usage() {
    iu_label=$1
    iu_needle=$2
    shift 2
    iu_rc=0
    "$@" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
    if [ "$iu_rc" -eq 2 ] && grep -Fq -- "$iu_needle" "$WORK/err"; then
        ok "$iu_label"
    else
        fail "$iu_label" "rc=$iu_rc expected 2 matching '$iu_needle'; stderr=$(cat "$WORK/err")"
    fi
}

iu_expect_usage "io-uring/build.sh rejects --bogus" "unknown option" sh "$BENCH_DIR/io-uring/build.sh" --bogus

mkdir -p "$WORK/iu-unowned"
printf 'keep\n' >"$WORK/iu-unowned/file"
iu_expect_usage "io-uring/build.sh rejects unowned non-empty STAGE_DIR" "not owned by build.sh" env STAGE_DIR="$WORK/iu-unowned" sh "$BENCH_DIR/io-uring/build.sh" check

mkdir -p "$WORK/iu-sym-target/std" "$WORK/iu-sym-stage"
printf 'sentinel\n' >"$WORK/iu-sym-target/std/keep"
printf 'io-uring-bench-stage-v1\n' >"$WORK/iu-sym-stage/.io-uring-bench-stage"
ln -s "$WORK/iu-sym-target" "$WORK/iu-sym-stage/ws"
iu_expect_usage "io-uring/build.sh rejects symlinked STAGE_DIR/ws" "must not be a symlink" env STAGE_DIR="$WORK/iu-sym-stage" sh "$BENCH_DIR/io-uring/build.sh" check
if [ -f "$WORK/iu-sym-target/std/keep" ]; then
    ok "io-uring/build.sh leaves symlinked STAGE_DIR/ws target intact"
else
    fail "io-uring/build.sh leaves symlinked STAGE_DIR/ws target intact" "sentinel deleted"
fi

mkdir -p "$WORK/iu-db-target" "$WORK/iu-db-stage/db"
printf 'keep-head\n' >"$WORK/iu-db-target/HEAD"
printf 'io-uring-bench-stage-v1\n' >"$WORK/iu-db-stage/.io-uring-bench-stage"
ln -s "$WORK/iu-db-target" "$WORK/iu-db-stage/db/k2"
iu_expect_usage "io-uring/build.sh rejects symlinked STAGE_DIR/db/k2" "must not contain symlinks" env STAGE_DIR="$WORK/iu-db-stage" sh "$BENCH_DIR/io-uring/build.sh" check
if [ "$(cat "$WORK/iu-db-target/HEAD")" = "keep-head" ]; then
    ok "io-uring/build.sh leaves symlinked STAGE_DIR/db/k2 target intact"
else
    fail "io-uring/build.sh leaves symlinked STAGE_DIR/db/k2 target intact" "HEAD modified"
fi
iu_expect_usage "io-uring/build.sh rejects STAGE_DIR inside repo" "inside the repository" env STAGE_DIR="$REPO/bench/io-uring/out-stage-test" sh "$BENCH_DIR/io-uring/build.sh" check

mkdir -p "$WORK/iu-lp/a/stage" "$WORK/iu-lp/b/sub" "$WORK/iu-lp/b/stage/ws/std"
printf 'io-uring-bench-stage-v1\n' >"$WORK/iu-lp/a/stage/.io-uring-bench-stage"
printf 'sentinel\n' >"$WORK/iu-lp/b/stage/ws/std/keep"
ln -s "$WORK/iu-lp/b/sub" "$WORK/iu-lp/a/link"
iu_expect_usage "io-uring/build.sh resolves symlink-parent/.. physically (existing)" "not owned by build.sh" env STAGE_DIR="$WORK/iu-lp/a/link/../stage" sh "$BENCH_DIR/io-uring/build.sh" check
ln -s "$REPO/bench/io-uring" "$WORK/iu-lp/repo-link"
iu_expect_usage "io-uring/build.sh resolves symlink-parent/.. physically (missing)" "inside the repository" env STAGE_DIR="$WORK/iu-lp/repo-link/../out-stage-test" sh "$BENCH_DIR/io-uring/build.sh" check
if [ -f "$WORK/iu-lp/b/stage/ws/std/keep" ]; then
    ok "io-uring/build.sh leaves symlink-parent/.. target intact"
else
    fail "io-uring/build.sh leaves symlink-parent/.. target intact" "sentinel deleted"
fi

if [ "$(id -u)" -ne 0 ]; then
    mkdir -p "$WORK/iu-noread/ws/std"
    printf 'sentinel\n' >"$WORK/iu-noread/ws/std/keep"
    chmod 0300 "$WORK/iu-noread"
    iu_expect_usage "io-uring/build.sh rejects unreadable STAGE_DIR" "not readable" env STAGE_DIR="$WORK/iu-noread" sh "$BENCH_DIR/io-uring/build.sh" check
    chmod 0700 "$WORK/iu-noread"
    if [ -f "$WORK/iu-noread/ws/std/keep" ]; then
        ok "io-uring/build.sh leaves unreadable STAGE_DIR contents intact"
    else
        fail "io-uring/build.sh leaves unreadable STAGE_DIR contents intact" "sentinel deleted"
    fi
fi

while IFS='|' read -r iu_args iu_msg; do
    [ -n "$iu_args" ] || continue
    # shellcheck disable=SC2086
    iu_expect_usage "io-uring/run.sh rejects $iu_args" "$iu_msg" sh "$BENCH_DIR/io-uring/run.sh" $iu_args
done <<'EOF'
--rounds 0|--rounds must be >= 1
--tier bogus|unknown --tier
--workloads nope|unknown workload in --workloads
--workloads http_app,|no empty entries
--workloads http_app,http_app|duplicate workload
--require-uring nope|unknown workload in --require-uring
--require-uring=|--require-uring must not be empty
--conns=|--conns must not be empty
--server-cpus=|--server-cpus must not be empty
--workloads http_exchange --require-uring http_app|not in --workloads
--conns 70000|--conns must be <= 65536
--conns 08|without leading zeros
--warmup 00|without leading zeros
--server-cpus 0;id|taskset CPU list
--max-load abc|--max-load must be a non-negative number
--max-load .|--max-load must be a non-negative number
--unknown|unknown argument
EOF
iu_expect_usage 'io-uring/run.sh rejects --require-uring ""' "--require-uring must not be empty" sh "$BENCH_DIR/io-uring/run.sh" --require-uring ""
iu_expect_usage "io-uring/run.sh rejects --workloads '*'" "unknown workload in --workloads: '*'" sh "$BENCH_DIR/io-uring/run.sh" --workloads '*'

if [ "$(uname -s)" = "Linux" ] && command -v jq >/dev/null 2>&1; then
    iu_fake="$WORK/iu-fake-bin"
    cat >"$iu_fake" <<'EOF'
#!/bin/sh
set -eu
sub=$1; shift
case "$sub" in
    probe)
        printf '{"linux":true,"uring_available":true}\n'
        ;;
    serve)
        rf=""
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --ready-file) rf=$2; shift 2 ;;
                *) shift ;;
            esac
        done
        case "${IU_FAKE_SRV:-sleep}" in
            exit)
                printf 'READY port=12345\n' >"$rf.tmp"
                mv "$rf.tmp" "$rf"
                exit 0
                ;;
            epoll1)
                exec "$IU_EPOLL_HOLD" "$rf"
                ;;
            sleep)
                printf 'READY port=12345\n' >"$rf.tmp"
                mv "$rf.tmp" "$rf"
                exec sleep 30
                ;;
        esac
        ;;
    load)
        wl="http_exchange"
        conns=16
        threads=2
        streams=16
        warmup=200
        reqs=10
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --workload) wl=$2; shift 2 ;;
                --conns) conns=$2; shift 2 ;;
                --threads) threads=$2; shift 2 ;;
                --streams) streams=$2; shift 2 ;;
                --warmup) warmup=$2; shift 2 ;;
                --requests) reqs=$2; shift 2 ;;
                *) shift ;;
            esac
        done
        if [ "$threads" -gt "$conns" ]; then threads=$conns; fi
        if [ "$wl" != "grpc_unary" ]; then streams=1; fi
        if [ "${IU_FAKE_SRV:-sleep}" = "exit" ]; then sleep 0.05; fi
        mode=${IU_FAKE_CLI:-ok}
        if [ "$mode" = "fail_second" ]; then
            cnt=$(cat "$IU_FAKE_CNT" 2>/dev/null || printf '0')
            cnt=$((cnt + 1))
            printf '%s\n' "$cnt" >"$IU_FAKE_CNT"
            if [ "$cnt" -gt 2 ]; then mode="exec_err"; else mode="ok"; fi
        fi
        case "$mode" in
            ok)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":%s,"completed":%s,"errors":0,"elapsed_ns":1000000,"rps":100,"p50_us":10,"p95_us":20,"p99_us":30,"min_us":5,"max_us":40,"digest":"0000000000000001","expected_digest":"0000000000000001","outcome":"ok","parity_ok":true,"error":null}\n' "$wl" "$conns" "$threads" "$streams" "$warmup" "$reqs" "$reqs"
                ;;
            exec_err)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":%s,"completed":1,"errors":1,"elapsed_ns":1000000,"rps":999999,"p50_us":999,"p95_us":999,"p99_us":999,"min_us":999,"max_us":999,"digest":"0000000000000000","expected_digest":"0000000000000001","outcome":"error","parity_ok":false,"error":"timed out"}\n' "$wl" "$conns" "$threads" "$streams" "$warmup" "$reqs"
                exit 1
                ;;
            parity_err)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":%s,"completed":1,"errors":1,"elapsed_ns":1000000,"rps":999999,"p50_us":999,"p95_us":999,"p99_us":999,"min_us":999,"max_us":999,"digest":"0000000000000002","expected_digest":"0000000000000001","outcome":"parity_failed","parity_ok":false,"error":"mismatch"}\n' "$wl" "$conns" "$threads" "$streams" "$warmup" "$reqs"
                exit 1
                ;;
            missing_digest)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":%s,"completed":%s,"errors":0,"elapsed_ns":1,"rps":1,"p50_us":1,"p95_us":1,"p99_us":1,"min_us":1,"max_us":1,"outcome":"ok","parity_ok":true}\n' "$wl" "$conns" "$threads" "$streams" "$warmup" "$reqs" "$reqs"
                ;;
            newline_digest)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":%s,"completed":%s,"errors":0,"elapsed_ns":1,"rps":1,"p50_us":1,"p95_us":1,"p99_us":1,"min_us":1,"max_us":1,"digest":"0000000000000001\\njunk","expected_digest":"0000000000000001\\njunk","outcome":"ok","parity_ok":true}\n' "$wl" "$conns" "$threads" "$streams" "$warmup" "$reqs" "$reqs"
                ;;
            wrong_reqs)
                printf '{"workload":"%s","conns":%s,"threads":%s,"streams":%s,"warmup":%s,"requests":0,"completed":0,"errors":0,"elapsed_ns":1,"rps":1,"p50_us":1,"p95_us":1,"p99_us":1,"min_us":1,"max_us":1,"digest":"0000000000000001","expected_digest":"0000000000000001","outcome":"ok","parity_ok":true}\n' "$wl" "$conns" "$threads" "$streams" "$warmup"
                ;;
            wrong_cfg)
                printf '{"workload":"%s","conns":1,"threads":1,"streams":1,"warmup":0,"requests":%s,"completed":%s,"errors":0,"elapsed_ns":1,"rps":1,"p50_us":1,"p95_us":1,"p99_us":1,"min_us":1,"max_us":1,"digest":"0000000000000001","expected_digest":"0000000000000001","outcome":"ok","parity_ok":true}\n' "$wl" "$reqs" "$reqs"
                ;;
        esac
        ;;
esac
EOF
    chmod +x "$iu_fake"

    iu_rc=0
    IU_FAKE_SRV=exit sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-dead.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
    if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].status == "error" and .workloads[0].fallback_to_poll == null and .workloads[0].uring.actual_backends == ["unknown"] and (.trials | all(.server_alive == false and .backend_verified == false)) and .workloads[0].uring.median_rps == null and .workloads[0].parity_ok == null and .parity.mismatches == 0 and .parity.incomplete == 1 and .parity.ok == false' "$WORK/iu-dead.json" >/dev/null 2>&1; then
        ok "io-uring/run.sh flags exited server as error (not fallback)"
    else
        fail "io-uring/run.sh flags exited server as error (not fallback)" "rc=$iu_rc"
    fi

    iu_rc=0
    IU_FAKE_SRV=sleep sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-nofd.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
    if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].status == "error" and .workloads[0].uring.actual_backends == ["unknown"] and .workloads[0].uring.median_rps == null and .workloads[0].parity_ok == null and .parity.mismatches == 0 and .parity.incomplete == 1 and .parity.ok == false' "$WORK/iu-nofd.json" >/dev/null 2>&1; then
        ok "io-uring/run.sh flags live server with 0 reactor fds as error (not fallback)"
    else
        fail "io-uring/run.sh flags live server with 0 reactor fds as error (not fallback)" "rc=$iu_rc"
    fi

    iu_rc=0
    IU_FAKE_SRV=sleep IU_FAKE_CLI=exec_err sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-exec.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
    if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].status == "error" and .workloads[0].parity_ok == null and .parity.mismatches == 0 and .parity.incomplete == 1 and .workloads[0].poll.median_rps == null' "$WORK/iu-exec.json" >/dev/null 2>&1; then
        ok "io-uring/run.sh classifies client execution error as error (not parity_failed)"
    else
        fail "io-uring/run.sh classifies client execution error as error (not parity_failed)" "rc=$iu_rc"
    fi

    iu_rc=0
    IU_FAKE_SRV=sleep IU_FAKE_CLI=parity_err sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-par.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
    if [ "$iu_rc" -eq 1 ] && jq -e '.status == "parity_failed" and .workloads[0].status == "parity_failed" and .workloads[0].parity_ok == false and .parity.mismatches == 1 and .workloads[0].poll.median_rps == null' "$WORK/iu-par.json" >/dev/null 2>&1; then
        ok "io-uring/run.sh classifies parity mismatch as parity_failed and excludes it from medians"
    else
        fail "io-uring/run.sh classifies parity mismatch as parity_failed and excludes it from medians" "rc=$iu_rc"
    fi

    for iu_bad_cli in missing_digest newline_digest wrong_reqs wrong_cfg; do
        iu_rc=0
        IU_FAKE_SRV=sleep IU_FAKE_CLI="$iu_bad_cli" sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-$iu_bad_cli.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
        if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and (.trials | length) == 0 and .parity.mismatches == 0 and .parity.incomplete == 1 and .parity.ok == false' "$WORK/iu-$iu_bad_cli.json" >/dev/null 2>&1; then
            ok "io-uring/run.sh rejects malformed client report ($iu_bad_cli)"
        else
            fail "io-uring/run.sh rejects malformed client report ($iu_bad_cli)" "rc=$iu_rc"
        fi
    done

    if command -v cc >/dev/null 2>&1; then
        cat >"$WORK/iu-epoll.c" <<'EOF'
#include <stdio.h>
#include <sys/epoll.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int fd = epoll_create1(0);
    if (fd < 0) return 1;
    char tmp[4096];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", argv[1]) >= (int)sizeof(tmp)) return 1;
    FILE *f = fopen(tmp, "w");
    if (!f) return 1;
    if (fputs("READY port=12345\n", f) == EOF) return 1;
    if (fclose(f) != 0) return 1;
    if (rename(tmp, argv[1]) != 0) return 1;
    for (;;) pause();
}
EOF
        if cc "$WORK/iu-epoll.c" -o "$WORK/iu-epoll-hold" 2>/dev/null; then
            iu_rc=0
            IU_FAKE_SRV=epoll1 IU_EPOLL_HOLD="$WORK/iu-epoll-hold" sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --shards 2 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-partial.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
            if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].status == "error" and .workloads[0].uring.actual_backends == ["partial"] and .workloads[0].fallback_to_poll == null and .workloads[0].parity_ok == null and .parity.mismatches == 0 and .parity.incomplete == 1 and .parity.ok == false' "$WORK/iu-partial.json" >/dev/null 2>&1; then
                ok "io-uring/run.sh flags partial shard reactor fds as error"
            else
                fail "io-uring/run.sh flags partial shard reactor fds as error" "rc=$iu_rc"
            fi

            iu_rc=0
            IU_FAKE_SRV=epoll1 IU_EPOLL_HOLD="$WORK/iu-epoll-hold" sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 1 --shards 1 --workloads http_exchange --require-uring http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-req-fb.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
            if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].status == "fallback_error" and .workloads[0].poll.ok_runs == 1 and .workloads[0].poll.median_rps == 100 and .workloads[0].uring.runs == 1 and .workloads[0].uring.ok_runs == 0 and .workloads[0].uring.median_rps == null and .workloads[0].uring.epoll_fds == 1 and .workloads[0].ratio_uring_over_poll == null and (.trials | length) == 2' "$WORK/iu-req-fb.json" >/dev/null 2>&1; then
                ok "io-uring/run.sh excludes --require-uring fallback trials from uring medians"
            else
                fail "io-uring/run.sh excludes --require-uring fallback trials from uring medians" "rc=$iu_rc"
            fi

            iu_rc=0
            printf '0\n' >"$WORK/iu-cnt"
            IU_FAKE_SRV=epoll1 IU_EPOLL_HOLD="$WORK/iu-epoll-hold" IU_FAKE_CLI=fail_second IU_FAKE_CNT="$WORK/iu-cnt" sh "$BENCH_DIR/io-uring/run.sh" --tier smoke --rounds 2 --shards 1 --workloads http_exchange --requests 10 --bin "$iu_fake" --no-table --out "$WORK/iu-excl.json" >"$WORK/out" 2>"$WORK/err" || iu_rc=$?
            if [ "$iu_rc" -eq 1 ] && jq -e '.status == "error" and .workloads[0].poll.runs == 2 and .workloads[0].poll.ok_runs == 1 and .workloads[0].poll.median_rps == 100 and .workloads[0].uring.median_rps == 100 and .parity.mismatches == 0 and .parity.incomplete == 1' "$WORK/iu-excl.json" >/dev/null 2>&1; then
                ok "io-uring/run.sh excludes failed trials from performance medians"
            else
                fail "io-uring/run.sh excludes failed trials from performance medians" "rc=$iu_rc"
            fi
        fi
    fi
fi

sh "$BENCH_DIR/io-uring/run.sh" --list >"$WORK/iu-cases.txt"
iu_missing=
while IFS= read -r iu_cid; do
    [ -n "$iu_cid" ] || continue
    if ! grep -Fq -- "${bt_bt}${iu_cid}${bt_bt}" "$REPO/bench/io-uring/README.md"; then
        iu_missing="${iu_missing:+$iu_missing }$iu_cid"
    fi
done <"$WORK/iu-cases.txt"
if [ -s "$WORK/iu-cases.txt" ] && [ -z "$iu_missing" ]; then
    ok "bench/io-uring/README.md documents every workload ID from run.sh --list"
else
    fail "bench/io-uring/README.md missing run.sh --list workload IDs" "missing=${iu_missing:-<empty list>}"
fi

printf 'summary: %s passed, %s failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
