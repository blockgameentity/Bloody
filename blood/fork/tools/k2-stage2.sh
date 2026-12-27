#!/bin/sh
# tools/k2-stage2 - the Stage-2 gate with K2 as the DEFAULT driver: this commit's compiler builds
# itself, and the binary it builds compiles, runs and tests a fresh app of its own.
#
#   tools/k2-stage2.sh STAGE1_BINARY WORK_DIR
#
# STAGE1_BINARY is the compiler this commit built from the seed. Everything this gate claims holds
# inside ONE `bdev receipt run --gate k2.selfbuild.stage2`, so the receipt's log carries the
# evidence: typed JSON receipts (`route`, `ok`, counts), the `query files=` K2 witness for both
# generations, the new binary's version, and a fresh app that exits 37. A later step must never be
# able to hand a PASS to a run that fell back to the legacy driver.
set -eu
LC_ALL=C; export LC_ALL
stage1=${1:?usage: tools/k2-stage2.sh STAGE1_BINARY WORK_DIR}
work=${2:?usage: tools/k2-stage2.sh STAGE1_BINARY WORK_DIR}
mkdir -p "$work"
work=$(CDPATH='' cd -- "$work" && pwd)
# Resolve a relative BLOOD_OBJ_CACHE against the caller's cwd (matching compiler/drive_core/host.blood
# env_value_disabled: trimmed exact lowercase "0", "off", or "none") before any subshell changes directory.
if [ -n "${BLOOD_OBJ_CACHE:-}" ]; then
    oc_trim=$(BLOOD_OBJ_CACHE_RAW=$BLOOD_OBJ_CACHE awk 'BEGIN { s = ENVIRON["BLOOD_OBJ_CACHE_RAW"]; sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s); printf "%s", s }')
    case $oc_trim in
        '' | 0 | off | none | /*) ;;
        *)
            caller_pwd=$(pwd)
            if [ "$caller_pwd" = / ]; then
                BLOOD_OBJ_CACHE=/$oc_trim
            else
                BLOOD_OBJ_CACHE=$caller_pwd/$oc_trim
            fi
            export BLOOD_OBJ_CACHE
            ;;
    esac
fi
stage2=$work/blood-stage2
app=$work/app
appdb=$work/app-store
stdstore=$work/std-store

say() { printf 'k2-stage2: %s\n' "$*"; }
die() { printf 'k2-stage2: %s\n' "$*" >&2; exit 1; }

# Hard peak-RSS ceiling on `stage2-build` (Decision #103, mirroring tools/smoke-real-pkg.sh).
# Override with BLOOD_MAX_STAGE2_RSS_GIB (positive GiB, default 14 = 15032385536 bytes).
# Ratchet roadmap: 14 GiB -> <= 5 GiB -> <= 2.5 GiB -> <= 1.5 GiB.
max_rss_gib=${BLOOD_MAX_STAGE2_RSS_GIB:-14}
case $max_rss_gib in
    '' | *[!0-9.]* | *.*.* | .) die "BLOOD_MAX_STAGE2_RSS_GIB must be a positive number: $max_rss_gib" ;;
esac
max_rss_bytes=$(awk -v g="$max_rss_gib" 'BEGIN { b = g * 1073741824; if (b < 1) exit 1; printf "%.0f\n", b }') ||
    die "BLOOD_MAX_STAGE2_RSS_GIB must be a positive number: $max_rss_gib"

# k2_build [--self-profile] TAG BINARY DB ENTRY OUT [CWD]: a profiled `--json build` on the default
# route. The JSON must be an ok `query-v2` receipt, OUT must be an executable, and the profile
# (stderr) must carry the K2 `query files=` witness. `--self-profile` adds `--self-profile-json`:
# one `{"profile":1,"mode":"on",...}` line (wall time, stages, peak RSS) joins the witness text on
# stderr. `bdev receipt measure` projects it after the gate; `stage2-build` also enforces the
# `BLOOD_MAX_STAGE2_RSS_GIB` peak-RSS ceiling via `check_peak_rss`.
#
# The log block `k2-stage2: reports TAG`, TAG.json, TAG.profile, then a newline and
# `k2-stage2: end-reports TAG` on its own line, is what `measure` matches the saved files against
# byte for byte, so the self-build's numbers are never read from another build and a saved file
# that was deleted or truncated afterwards never matches.
k2_build() {
    prof=
    if [ "$1" = --self-profile ]; then prof=--self-profile-json; shift; fi
    tag=$1 bin=$2 db=$3 entry=$4 out=$5 cwd=${6:-.}
    rc=0
    ( cd "$cwd" && BLOOD_QUERY_PROFILE=1 BLOOD_LIBLLVM_TRACE="${prof:+1}" "$bin" --db "$db" --json ${prof:+"$prof"} build "$entry" -o "$out" ) \
        >"$work/$tag.json" 2>"$work/$tag.profile" || rc=$?
    say "reports $tag"
    cat "$work/$tag.json"
    cat "$work/$tag.profile" >&2
    printf '\nk2-stage2: end-reports %s\n' "$tag"
    [ "$rc" -eq 0 ] || die "$tag: build exited $rc"
    # The K2 build answers with its query receipt (`route`, `ok`, counts); the artifact is the file.
    jq -e '.ok == true and .route == "query-v2"' "$work/$tag.json" >/dev/null ||
        die "$tag: the build JSON is not an ok query-v2 receipt"
    [ -x "$out" ] || die "$tag: the build reported ok but wrote no executable at $out"
    grep -q '^query files=' "$work/$tag.profile" ||
        die "$tag: no 'query files=' line, so the legacy driver built this"
}

# k2_test TAG WANT_EXIT ARGS...: one `--json test` in the app. The receipt must be a typed
# `query-v2` row and the process must exit as asked.
k2_test() {
    tag=$1 want=$2
    shift 2
    rc=0
    ( cd "$app" && "$stage2" --db "$appdb" --json test "$@" ) >"$work/$tag.json" 2>"$work/$tag.err" || rc=$?
    cat "$work/$tag.json"
    cat "$work/$tag.err" >&2
    [ "$rc" -eq "$want" ] || die "$tag: test exited $rc, want $want"
    jq -e '.route == "query-v2"' "$work/$tag.json" >/dev/null || die "$tag: not a query-v2 test receipt"
}

# check_peak_rss TAG: read positive `peak_rss_bytes` (preferring self-profile-v1 over the v2 build
# report, matching `bdev receipt`) and fail if it exceeds `max_rss_bytes`.
check_peak_rss() {
    tag=$1
    peak_rss_bytes=$(jq -R -r 'fromjson? | objects | select(.profile == 1 and .mode == "on") | .peak_rss_bytes | select(type == "number" and . > 0) | floor' "$work/$tag.profile" 2>/dev/null | head -n 1 || true)
    if [ -z "$peak_rss_bytes" ]; then
        peak_rss_bytes=$(jq -r '.peak_rss_bytes | select(type == "number" and . > 0) | floor' "$work/$tag.json" 2>/dev/null || true)
    fi
    case $peak_rss_bytes in
        '' | 0 | *[!0-9]*) die "$tag: missing positive peak_rss_bytes in profile and build report" ;;
    esac
    read -r rss_mib max_mib rss_gib <<EOF
$(awk -v b="$peak_rss_bytes" -v m="$max_rss_bytes" 'BEGIN { printf "%.0f %.0f %.2f\n", int(b / 1048576 + 0.5), int(m / 1048576 + 0.5), b / 1073741824 }')
EOF
    say "$tag: peak RSS ${rss_mib} MiB / ${max_mib} MiB (${rss_gib} GiB / ${max_rss_gib} GiB, ${peak_rss_bytes} / ${max_rss_bytes} bytes)"
    awk -v b="$peak_rss_bytes" -v m="$max_rss_bytes" 'BEGIN { exit !(b <= m) }' ||
        die "$tag: peak RSS ${rss_mib} MiB > ${max_mib} MiB (${rss_gib} GiB > ${max_rss_gib} GiB, ${peak_rss_bytes} > ${max_rss_bytes} bytes; override with BLOOD_MAX_STAGE2_RSS_GIB)"
}

say "Stage 1 builds Stage 2 on the default route"
# Only the self-build is self-profiled: it is the build whose peak RAM and wall time CI tracks.
k2_build --self-profile stage2-build "$stage1" "$work/k2-store" blood.drive.main "$stage2"
check_peak_rss stage2-build
# stage2-build above uses any caller-supplied BLOOD_OBJ_CACHE; the fresh-app and smoke-test builds
# below disable it so they do not export scratch app or EmitPurpose.Test .o blobs into a caller's
# shared object cache (e.g. obj-cache-s2).
BLOOD_OBJ_CACHE=0; export BLOOD_OBJ_CACHE
"$stage2" --version

say "Stage 2 seals its own K2 sysroot from this checkout's std/"
# A standalone app outside the checkout has no std/ of its own: it mounts this sysroot, so the
# gate proves Stage 2 can both seal and mount the K2 standard library with the selector unset.
"$stage2" build --std-store "$stdstore" || die "Stage 2 could not seal its K2 sysroot"
[ -f "$stdstore/sysroot.k2" ] || die "the sealed sysroot holds no K2 manifest (sysroot.k2)"
BLOOD_STD_STORE=$stdstore; export BLOOD_STD_STORE

say "Stage 2 builds and runs a fresh app that exits 37"
mkdir -p "$app/src"
printf '%s\n' 'Package { name: "app", src: "src", entry: "app.main" }' \
  >"$app/package.blood"
printf '%s\n' 'namespace app;' 'pub fn main() -> u8 { 37 }' >"$app/src/main.blood"
# A helper's Asserts requirement is implicit at a test root. Exercise both outcomes:
# refusing the body and silently dropping the failed assertion are both regressions.
printf '%s\n' 'namespace app;' \
    'fn expect_exit(got: u8, expected: u8) needs { std.r#test.Asserts } { assert got == expected }' >"$app/src/expect.blood"
printf '%s\n' 'namespace app;' 'test "k2 stage2: main answers 37" { expect_exit(main(), 37) }' >"$app/src/main_tests.blood"
printf '%s\n' 'namespace app;' \
    'test "k2 stage2: a deliberate failure" { expect_exit(main(), 0) }' >"$app/src/fail_tests.blood"
k2_build app-build "$stage2" "$appdb" app.main "$app/app.bin" "$app"
rc=0
"$app/app.bin" || rc=$?
say "fresh app exited $rc (want 37)"
[ "$rc" -eq 37 ] || die "fresh app exited $rc, want 37"

say "Stage 2 runs one passing test, one failing test and an empty selection"
k2_test test-pass 0 src/main_tests.blood
jq -e '.ok == true and .executed == 1 and .passed == 1 and .failed == 0 and .refused == 0 and .skipped == 0' "$work/test-pass.json" >/dev/null ||
    die "the passing test did not execute and pass exactly once"
k2_test test-fail 1 src/fail_tests.blood
jq -e '.ok == false and .executed == 1 and .passed == 0 and .failed == 1 and .refused == 0 and .skipped == 0' "$work/test-fail.json" >/dev/null ||
    die "the failing test did not execute and fail exactly once"
k2_test test-empty 2 -k no-such-k2-stage2-test
jq -e '.ok == false and .executed == 0 and .refused >= 1' "$work/test-empty.json" >/dev/null ||
    die "an empty selection was not refused"

say "A refused edit leaves the accepted K2 head unchanged"
head_before=$(cat "$appdb/k2/HEAD")
cp "$app/src/main.blood" "$work/main.blood.good"
printf '%s\n' 'namespace app;' 'pub fn main() -> u8 { "not a u8" }' >"$app/src/main.blood"
rc=0
( cd "$app" && "$stage2" --db "$appdb" check ) || rc=$?
[ "$rc" -eq 1 ] || die "a type error was answered with exit $rc, want 1"
[ "$(cat "$appdb/k2/HEAD")" = "$head_before" ] || die "a refused edit advanced the accepted K2 head"
cp "$work/main.blood.good" "$app/src/main.blood"

say "Restoring the good source still builds and exits 37"
k2_build app-build-restored "$stage2" "$appdb" app.main "$app/app1.bin" "$app"
rc=0
"$app/app1.bin" || rc=$?
[ "$rc" -eq 37 ] || die "the restored app exited $rc, want 37"

say "pass"
