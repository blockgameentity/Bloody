#!/bin/sh
# tools/smoke-real-pkg.sh — the real-package latency, memory and verdict-cache gate.
#
#   tools/smoke-real-pkg.sh [options] <blood> <package-dir>
#
#   --show SYMBOL      symbol for `show --sig` (default: toml.parse)
#   --vm-filter TEXT   `-k` filter for the `--engine vm` smoke (default: TOML 1.1)
#   --min-passed N     least number of tests a cold run must pass (default: 60)
#
# Copies <package-dir> into a temporary directory (the checkout is never touched) and drives the
# six verbs a user hits on every edit against one fresh `--db` store:
#
#   check      cold, then warm
#   show       `show --sig SYMBOL` names the symbol's signature
#   map        `map --sig` lists the package's public surface
#   lint       cold, then warm: `0 lint findings`, exit 0
#   test       cold: passed >= N, failed=0, refused=0
#              warm: executed=0, cached == passed, failed=0, refused=0
#              warm --json: every picked test is tier Pure and cached (a test that loses
#              TestTier.Pure is never cached, so the warm loop silently pays for every test again)
#   test --engine vm -k TEXT
#              the VM still executes and passes a fixed handful of tests (no cache answer)
#
# Every step runs under /usr/bin/time (`-l` on macOS, GNU `-v` on Linux) and must stay under a
# wall-clock and peak-RSS ceiling. The ceilings are deliberately loose — several times the
# measured cost on a slow CI runner — so runner noise never fails the gate, while the 10-100x
# warm-loop, memory or cache regressions it exists for (v0.0.3) always do. The table it prints is
# the evidence; a failed step also prints the tail of its output.
#
# The compiler runs with HOME and TMPDIR inside the temporary directory and every BLOOD_*
# variable unset except BLOOD_STD_STORE, BLOOD_THREADS and BLOOD_JOBS, so a
# developer's store, branch or route override cannot leak in. A release binary finds its bundled
# std-store; a freshly built one needs BLOOD_STD_STORE (`blood build --std-store DIR`).
#
# Exit status: 0 every step passed, 1 a step failed, 2 bad usage or a missing tool.
set -u
LC_ALL=C
export LC_ALL

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf 'smoke-real-pkg: %s\n' "$*" >&2
    exit 2
}

show_sym=toml.parse
vm_filter='TOML 1.1'
min_passed=60
while [ $# -gt 0 ]; do
    case $1 in
        --show | --vm-filter | --min-passed)
            [ $# -ge 2 ] || die "$1 needs a value"
            case $1 in
                --show) show_sym=$2 ;;
                --vm-filter) vm_filter=$2 ;;
                --min-passed) min_passed=$2 ;;
            esac
            shift 2
            ;;
        -h | --help) usage; exit 0 ;;
        --) shift; break ;;
        -*) printf 'smoke-real-pkg: unknown option %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
        *) break ;;
    esac
done
[ $# -eq 2 ] || { usage >&2; exit 2; }
case $min_passed in '' | *[!0-9]*) die "--min-passed must be a number: $min_passed" ;; esac

blood=$1
pkg_src=$2
[ -f "$blood" ] && [ -x "$blood" ] || die "not an executable: $blood"
[ -f "$pkg_src/package.blood" ] || die "no package.blood in $pkg_src"
blood=$(CDPATH='' cd "$(dirname "$blood")" && pwd)/$(basename "$blood") || die "cannot resolve $blood"

if [ "$(uname -s)" = Darwin ]; then
    time_flag=-l
elif /usr/bin/time --version 2>&1 | grep -q 'GNU'; then
    time_flag=-v
else
    die "needs GNU time at /usr/bin/time for wall time and peak RSS (apt-get install time)"
fi

if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in
        /*) tmp_base=$(CDPATH='' cd -P -- "$TMPDIR" && pwd -P) ;;
        *)  tmp_base=$(CDPATH='' cd -P -- "./$TMPDIR" && pwd -P) ;;
    esac || die "cannot resolve TMPDIR: $TMPDIR"
else
    tmp_base=/tmp
fi
work=$(mktemp -d "$tmp_base/blood-real-pkg.XXXXXX") || die "cannot create a temporary directory"
work=$(CDPATH='' cd -P -- "$work" && pwd -P) || die "cannot resolve temporary directory"
cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    chmod -R u+rwX "$work" 2>/dev/null || :
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$work/home" "$work/tmp"
cp -R "$pkg_src" "$work/pkg" || die "cannot copy $pkg_src"
pkg=$work/pkg
db=$work/db

fails=0
step=0
table=$work/table
printf '%-22s %4s %9s %9s %8s %8s  %s\n' step rc wall_ms max_ms rss_mib max_mib verdict > "$table"

# The `/usr/bin/time` report in $1 as "<wall ms> <peak rss MiB>".
time_stats() {
    [ -f "$1" ] || return 1
    if [ "$time_flag" = -l ]; then
        awk '
            / real / && !have_wall && $1 ~ /^[0-9]+(\.[0-9]+)?$/ { wall = $1; have_wall = 1 }
            /maximum resident set size/ && !have_rss && $1 ~ /^[0-9]+$/ { rss = $1; have_rss = 1 }
            END {
                if (!have_wall || !have_rss) exit 1
                printf "%d %d\n", wall * 1000 + 0.5, rss / 1048576 + 0.5
            }
        ' "$1"
    else
        awk '
            /Elapsed \(wall clock\) time/ && !have_wall {
                v = $NF; n = split(v, p, ":"); s = 0
                if (n >= 2 && n <= 3) {
                    ok = 1
                    for (i = 1; i <= n; i++) {
                        pat = (i < n) ? "^[0-9]+$" : "^[0-9]+(\\.[0-9]+)?$"
                        if (p[i] !~ pat) { ok = 0; break }
                        s = s * 60 + p[i]
                    }
                    if (ok) { wall = s; have_wall = 1 }
                }
            }
            /Maximum resident set size/ && !have_rss && $NF ~ /^[0-9]+$/ { rss = $NF; have_rss = 1 }
            END {
                if (!have_wall || !have_rss) exit 1
                printf "%d %d\n", wall * 1000 + 0.5, rss / 1024 + 0.5
            }
        ' "$1"
    fi
}

scrub_env() {
    for v in $(env | sed -n 's/^\(BLOOD_[A-Za-z0-9_]*\)=.*/\1/p'); do
        case $v in
            BLOOD_STD_STORE | BLOOD_THREADS | BLOOD_JOBS) ;;
            *) unset "$v" ;;
        esac
    done
    HOME=$work/home TMPDIR=$work/tmp XDG_CACHE_HOME=$work/home/.cache
    export HOME TMPDIR XDG_CACHE_HOME
}

# run LABEL MAX_MS MAX_MIB -- blood-args...: run one timed step; leaves its output in $out, its
# exit status in $rc, and records the row. The verdict is decided by the caller through `check`.
run() {
    label=$1 max_ms=$2 max_mib=$3
    shift 4
    step=$((step + 1))
    out=$work/step$step.out
    tfile=$work/step$step.time
    rc=0
    (
        trap - EXIT HUP INT TERM
        cd "$pkg" || exit 2
        scrub_env
        exec /usr/bin/time "$time_flag" -o "$tfile" "$blood" --db "$db" "$@"
    ) > "$out" 2>&1 || rc=$?
    wall_ms=''
    rss_mib=''
    why=
    if stats=$(time_stats "$tfile" 2>/dev/null); then
        read -r wall_ms rss_mib <<EOF
$stats
EOF
    fi
    case $wall_ms in
        '' | *[!0-9]*)
            wall_ms='?'
            why="missing or unparsed wall time"
            ;;
        *)
            [ "$wall_ms" -le "$max_ms" ] || why="wall ${wall_ms} ms > ${max_ms} ms"
            ;;
    esac
    case $rss_mib in
        '' | *[!0-9]*)
            rss_mib='?'
            why="${why:+$why; }missing or unparsed peak RSS"
            ;;
        *)
            [ "$rss_mib" -le "$max_mib" ] || why="${why:+$why; }peak RSS ${rss_mib} MiB > ${max_mib} MiB"
            ;;
    esac
}

# want CONDITION-MESSAGE: add a failed expectation to the current step.
want() { why="${why:+$why; }$1"; }

# Close the current step: print its row, and its output tail when it failed.
finish() {
    if [ -z "$why" ]; then
        verdict=ok
    else
        verdict="FAIL: $why"
        fails=$((fails + 1))
    fi
    printf '%-22s %4s %9s %9s %8s %8s  %s\n' "$label" "$rc" "$wall_ms" "$max_ms" "$rss_mib" "$max_mib" "$verdict" >> "$table"
    if [ -n "$why" ]; then
        printf '== %s FAILED: %s\n' "$label" "$why"
        tail -n 20 "$out" | sed 's/^/   | /'
    fi
}

# The NAME=<n> count from the last test summary line of $out, or empty.
count() {
    grep -E '(^|[ ])picked=[0-9]+' "$out" | tail -n 1 | sed -n -e "s/^$1=\([0-9][0-9]*\).*/\1/p" -e "s/.*[ ]$1=\([0-9][0-9]*\).*/\1/p"
}

# Assert a clean test summary: failed=0 refused=0, exit 0.
want_clean_tests() {
    [ "$rc" -eq 0 ] || want "exit $rc"
    p=$(count passed) f=$(count failed) r=$(count refused) e=$(count executed) c=$(count cached)
    [ -n "$p" ] || { want "no test summary line"; return; }
    [ "$f" = 0 ] || want "failed=$f"
    [ "$r" = 0 ] || want "refused=$r"
}

summary_line() {
    grep -E '(^|[ ])picked=[0-9]+' "$out" | tail -n 1
}

printf 'smoke-real-pkg: %s\n' "$( (trap - EXIT HUP INT TERM; scrub_env; exec "$blood" --version) 2>&1 | head -n 1)"
printf 'smoke-real-pkg: package %s (copied to a temporary directory, fresh --db)\n' "$pkg_src"

# check, cold and warm
run 'check (cold)' 60000 1024 -- check
[ "$rc" -eq 0 ] || want "exit $rc"
grep -q '^ok' "$out" || want "no ok line"
finish
run 'check (warm)' 1500 512 -- check
[ "$rc" -eq 0 ] || want "exit $rc"
grep -q '^ok' "$out" || want "no ok line"
finish

# show --sig SYMBOL
run "show --sig" 1500 512 -- show --sig "$show_sym"
[ "$rc" -eq 0 ] || want "exit $rc"
short=${show_sym##*.}
grep -Eq "fn ${short}[(<]" "$out" || want "no signature for fn $short"
finish

# map --sig
run 'map --sig' 1500 512 -- map --sig
[ "$rc" -eq 0 ] || want "exit $rc"
n=$(grep -c 'pub fn ' "$out")
[ "$n" -ge 10 ] || want "only $n pub fn signatures"
finish

# lint, cold and warm
for phase in cold warm; do
    if [ "$phase" = cold ]; then run 'lint (cold)' 30000 512 -- lint; else run 'lint (warm)' 1500 512 -- lint; fi
    [ "$rc" -eq 0 ] || want "exit $rc"
    grep -q '0 lint findings' "$out" || want "not '0 lint findings'"
    finish
done

# test, cold: every test executes and passes
run 'test (cold)' 120000 1536 -- test
want_clean_tests
cold_passed=${p:-0}
cold_skipped=$(count skipped); cold_skipped=${cold_skipped:-0}
[ "$cold_passed" -ge "$min_passed" ] || want "passed=$cold_passed < $min_passed"
[ "${e:-x}" = "$cold_passed" ] || want "executed=${e:-?} != passed=$cold_passed"
finish
cold_summary=$(summary_line)

# test, warm: nothing executes, every verdict comes from the cache
run 'test (warm)' 1500 512 -- test
want_clean_tests
[ "${e:-x}" = 0 ] || want "executed=${e:-?}, want 0"
[ "${c:-x}" = "${p:-y}" ] || want "cached=${c:-?} != passed=${p:-?}"
[ "${p:-0}" = "$cold_passed" ] || want "passed=${p:-?} != cold passed=$cold_passed"
finish
warm_summary=$(summary_line)

# test, warm, --json: the cache answers because every test is tier Pure
run 'test (warm, --json)' 1500 512 -- --json test
[ "$rc" -eq 0 ] || want "exit $rc"
tiers=$(grep -o '"tier":"[A-Za-z]*"' "$out" | sort | uniq -c | awk '{ sub(/"tier":/, "", $2); gsub(/"/, "", $2); printf "%s%s=%s", sep, $2, $1; sep = " " }')
total=$(grep -o '"tier":"' "$out" | wc -l | tr -d ' ')
pure=$(grep -o '"tier":"Pure"' "$out" | wc -l | tr -d ' ')
hits=$(grep -o '"cached":true' "$out" | wc -l | tr -d ' ')
[ "$total" = "$cold_passed" ] || want "$total test choices, cold run passed $cold_passed"
[ "$pure" = "$total" ] || want "tiers $tiers: only $pure/$total Pure"
[ "$hits" = "$total" ] || want "only $hits/$total choices cached"
grep -q '"executed":0,' "$out" || want "executed != 0"
finish

# test --list .: package tests only, never std-store tests mounted for resolution
run 'test --list .' 15000 512 -- test --list .
[ "$rc" -eq 0 ] || want "exit $rc"
listed=$(count listed) picked=$(count picked) skipped=$(count skipped)
[ "${listed:-x}" = "$cold_passed" ] || want "listed=${listed:-?} != cold passed=$cold_passed"
[ "${picked:-x}" = "$cold_passed" ] || want "picked=${picked:-?} != cold passed=$cold_passed"
[ "${skipped:-x}" = "$cold_skipped" ] || want "skipped=${skipped:-?} != cold skipped=$cold_skipped"
if grep -Eq '^(skipped )?std\.' "$out"; then want "listed a std.* test from mounted std-store"; fi
finish

# test --engine vm: the VM itself still runs a fixed handful of tests
run 'test --engine vm' 15000 1024 -- test --engine vm -k "$vm_filter"
want_clean_tests
[ "${e:-0}" -ge 1 ] || want "executed=${e:-?}, want >= 1"
[ "${e:-x}" = "${p:-y}" ] || want "executed=${e:-?} != passed=${p:-?}"
finish
vm_summary=$(summary_line)

printf '\n'
cat "$table"
printf '\n'
printf 'cold test: %s\n' "$cold_summary"
printf 'warm test: %s\n' "$warm_summary"
printf 'warm tiers: %s (cached %s/%s)\n' "${tiers:-none}" "$hits" "$total"
printf 'vm smoke (-k %s): %s\n' "$vm_filter" "$vm_summary"

if [ "$fails" -ne 0 ]; then
    printf 'smoke-real-pkg: FAIL (%s step(s))\n' "$fails"
    exit 1
fi
printf 'smoke-real-pkg: ok (%s steps)\n' "$step"
