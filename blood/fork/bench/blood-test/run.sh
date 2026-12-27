#!/bin/sh
# bench/blood-test/run.sh — real-world `blood test` latency, RSS, phase-breakdown, and
# optional head-to-head rival benchmark harness (POSIX sh + awk + jq, zero Python;
# uses `date +%s%N` on Linux/GNU or `perl` `Time::HiRes` on macOS for sub-second timing).
#
#   sh bench/blood-test/run.sh [options]
set -eu
unset CDPATH

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd) || exit 2
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd) || exit 2
CALLER_CWD=$(pwd) || exit 2

BT_BLOOD_BIN=${BLOOD:-}
case "${BLOOD_STD_STORE:-}" in
    '' | 0) STD_STORE= ;;
    *) STD_STORE=$BLOOD_STD_STORE ;;
esac
RUNS=3
PROFILE=${BENCH_BLOOD_TEST_PROFILE:-default}
CASES_ARG=${BENCH_BLOOD_TEST_CASES:-}
WITH_RIVALS=${BENCH_BLOOD_TEST_RIVALS:-0}
KEEP_ENV=0
TIMEOUT_SEC=300
TIMEOUT_EXPLICIT=0
CARGO_JOBS=
OUT_FILE=
SHOW_TABLE=1
LIST_ONLY=0
EDIT_SEQ=1000
WARM_HOME=${BENCH_BLOOD_TEST_WARM_HOME:-0}
RECORD_DEV_STATS=0
WITH_FSYNC_PROBE=0
RB_DEV_STATS=

usage() {
    cat <<'USAGE'
usage: sh bench/blood-test/run.sh [options]

options:
  --blood PATH          blood compiler binary (default: $BLOOD or `blood` on PATH)
  --std-store DIR       std-store path (default: $BLOOD_STD_STORE; else sealed from HEAD std/)
  --runs N              timed repeats per case (default: 3, no leading zeros)
  --profile NAME        quick | default | full (default: default)
                          quick:   toml (cold-load/warm/edit-1/edit-ws),
                                   bwc (cold-noload/warm-noload/warm-load/edit-1)
                          default: quick + toml-cold-noload + bwc-cold-load +
                                   bsed (cold/warm/edit-1)
                          full:    default + bjq (cold/warm/edit-1) + rivals
  --cases CSV           comma-separated case IDs (overrides --profile; no empty/dups)
  --rivals              append matched 51-test head-to-head rival suite
                        (blood, cargo, go, zig, bun; uninstalled rivals auto-skip)
  --cargo-jobs N        optional CARGO_BUILD_JOBS override for cargo rival
  --keep-env            keep caller BLOOD_* / B2_* env vars (default: scrub all
                        except BLOOD_STD_STORE for true zero-flag measurement)
  --warm-home           reuse one shared warm HOME across cold-noload/cold-load runs
                        (default: fresh HOME per cold repeat; also
                        BENCH_BLOOD_TEST_WARM_HOME=0|1)
  --dev-stats           record direct-backend decline reasons on untimed test
                        probes only (never during timed runs or build probes;
                        BLOOD_DEV_STATS bypasses the build-product cache;
                        direct probes without a .declines sidecar report
                        complete: false)
  --fsync-probe         attach a 50-sample fsync latency probe to host.fsync_probe
  --timeout SEC         per-command timeout in seconds (default: 300)
  --out FILE|-          write JSON report to FILE (or `-` for stdout)
  --no-table            suppress terminal summary table on stderr
  --list                list all case IDs and exit
  -h, --help            show this help

notes:
  - Timed invocations run WITHOUT `--self-profile` so instrumentation never skews wall
    time; peak RSS and per-phase timings are collected in a separate untimed run.
  - All environment scrubbing happens outside the timed interval.
  - `edit-1` modifies a single line inside a filtered probe test against a stable helper
    (measuring filtered test-source edit latency, not production-code invalidation).
  - `edit-ws` inserts a comment right after the `namespace` line (shifting every span).
USAGE
}

die() { printf 'bench/blood-test: %s\n' "$*" >&2; exit 2; }
note() { printf 'bench/blood-test: %s\n' "$*" >&2; }

to_abs() {
    case $1 in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$CALLER_CWD" "$1" ;;
    esac
}

is_pos_int() {
    case $1 in
        '' | 0* | *[!0-9]*) return 1 ;;
    esac
    [ "$1" -ge 1 ]
}

safe_rm() {
    [ -e "$1" ] || [ -L "$1" ] || return 0
    chmod -R u+w -- "$1" 2>/dev/null || true
    rm -rf -- "$1" 2>/dev/null || true
}

list_cases() {
    cat <<'CASES'
toml-cold-noload   pkg/toml (pure): fresh DB, no prior load/check
toml-cold-load     pkg/toml (pure): fresh DB, after `blood load .`
toml-warm          pkg/toml (pure): unchanged repeat (requires 0 executed)
toml-edit-1        pkg/toml: 1-line filtered test-source edit (requires 1 executed)
toml-edit-ws       pkg/toml: top-of-file comment edit (requires 0 executed)
bwc-cold-noload    apps/bwc (mixed pure + host): fresh DB, no load/check
bwc-warm-noload    apps/bwc: unchanged repeat, no load/check (read-only cache cliff)
bwc-cold-load      apps/bwc: fresh DB, after `blood load .`
bwc-warm-load      apps/bwc: unchanged repeat, after `blood load .`
bwc-edit-1         apps/bwc: 1-line filtered test-source edit
bsed-cold          apps/bsed + pkg/regex + pkg/verify: fresh DB, post-load
bsed-warm          apps/bsed + pkg/regex + pkg/verify: unchanged repeat
bsed-edit-1        apps/bsed + pkg/regex + pkg/verify: 1-line filtered test-source edit
bjq-cold           apps/bjq + pkg/regex + pkg/verify: fresh DB, post-load
bjq-warm           apps/bjq + pkg/regex + pkg/verify: unchanged repeat
bjq-edit-1         apps/bjq + pkg/regex + pkg/verify: 1-line filtered test-source edit
batch-12-cold      batch12 (12-file pure package): fresh DB, no prior load/check
batch-12-warm      batch12: unchanged repeat, after `blood load .` (requires 0 executed)
batch-12-edit-1    batch12: 1-line filtered test-source edit
self-edit-build    compiler self-edit build (--dev): clean staged copy, 1-line delta rebuild
rivals             51-test matched fixture: blood vs cargo, go, zig, bun (cold/warm/edit)
CASES
}

is_known_case() {
    case $1 in
        toml-cold-noload | toml-cold-load | toml-warm | toml-edit-1 | toml-edit-ws | \
        bwc-cold-noload | bwc-warm-noload | bwc-cold-load | bwc-warm-load | bwc-edit-1 | \
        bsed-cold | bsed-warm | bsed-edit-1 | \
        bjq-cold | bjq-warm | bjq-edit-1 | \
        batch-12-cold | batch-12-warm | batch-12-edit-1 | \
        self-edit-build | \
        rivals) return 0 ;;
        *) return 1 ;;
    esac
}

while [ $# -gt 0 ]; do
    case $1 in
        --blood) [ $# -ge 2 ] || die "--blood needs a value"; BT_BLOOD_BIN=$2; shift 2 ;;
        --blood=*) BT_BLOOD_BIN=${1#*=}; shift ;;
        --std-store) [ $# -ge 2 ] || die "--std-store needs a value"; STD_STORE=$2; shift 2 ;;
        --std-store=*) STD_STORE=${1#*=}; shift ;;
        --runs) [ $# -ge 2 ] || die "--runs needs a value"; RUNS=$2; shift 2 ;;
        --runs=*) RUNS=${1#*=}; shift ;;
        --profile) [ $# -ge 2 ] || die "--profile needs a value"; PROFILE=$2; shift 2 ;;
        --profile=*) PROFILE=${1#*=}; shift ;;
        --cases) [ $# -ge 2 ] || die "--cases needs a value"; CASES_ARG=$2; shift 2 ;;
        --cases=*) CASES_ARG=${1#*=}; shift ;;
        --cargo-jobs) [ $# -ge 2 ] || die "--cargo-jobs needs a value"; CARGO_JOBS=$2; shift 2 ;;
        --cargo-jobs=*) CARGO_JOBS=${1#*=}; shift ;;
        --rivals) WITH_RIVALS=1; shift ;;
        --keep-env) KEEP_ENV=1; shift ;;
        --warm-home) WARM_HOME=1; shift ;;
        --dev-stats) RECORD_DEV_STATS=1; shift ;;
        --fsync-probe) WITH_FSYNC_PROBE=1; shift ;;
        --timeout) [ $# -ge 2 ] || die "--timeout needs a value"; TIMEOUT_SEC=$2; TIMEOUT_EXPLICIT=1; shift 2 ;;
        --timeout=*) TIMEOUT_SEC=${1#*=}; TIMEOUT_EXPLICIT=1; shift ;;
        --out) [ $# -ge 2 ] || die "--out needs a value"; OUT_FILE=$2; shift 2 ;;
        --out=*) OUT_FILE=${1#*=}; shift ;;
        --no-table) SHOW_TABLE=0; shift ;;
        --list) LIST_ONLY=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option: $1 (try --help)" ;;
    esac
done

if [ "$LIST_ONLY" -eq 1 ]; then
    list_cases
    exit 0
fi

is_pos_int "$RUNS" || die "--runs must be a positive integer without leading zeros (got: $RUNS)"
is_pos_int "$TIMEOUT_SEC" || die "--timeout must be a positive integer without leading zeros (got: $TIMEOUT_SEC)"
if [ -n "$CARGO_JOBS" ]; then
    is_pos_int "$CARGO_JOBS" || die "--cargo-jobs must be a positive integer without leading zeros (got: $CARGO_JOBS)"
fi
case $WITH_RIVALS in
    0 | 1) ;;
    *) die "BENCH_BLOOD_TEST_RIVALS must be 0 or 1 (got: $WITH_RIVALS)" ;;
esac
case $WARM_HOME in
    0 | 1) ;;
    *) die "BENCH_BLOOD_TEST_WARM_HOME must be 0 or 1 (got: $WARM_HOME)" ;;
esac
case $PROFILE in
    quick | default | full) ;;
    *) die "unknown --profile: $PROFILE (expected quick, default, or full)" ;;
esac

command -v jq >/dev/null 2>&1 || die "required command not found: jq"
command -v awk >/dev/null 2>&1 || die "required command not found: awk"

if [ -z "$BT_BLOOD_BIN" ]; then
    BT_BLOOD_BIN=$(command -v blood 2>/dev/null || true)
else
    case $BT_BLOOD_BIN in
        */*) ;;
        *) BT_BLOOD_BIN=$(command -v "$BT_BLOOD_BIN" 2>/dev/null || true) ;;
    esac
fi
[ -n "$BT_BLOOD_BIN" ] || die "no blood compiler found (pass --blood or set BLOOD)"
BT_BLOOD_BIN=$(to_abs "$BT_BLOOD_BIN")
[ -f "$BT_BLOOD_BIN" ] && [ -x "$BT_BLOOD_BIN" ] || die "blood compiler is not an executable file: $BT_BLOOD_BIN"

STD_STORE_SOURCE=
if [ -n "$STD_STORE" ]; then
    STD_STORE=$(to_abs "$STD_STORE")
    [ -d "$STD_STORE" ] || die "std-store directory not found: $STD_STORE"
    [ -f "$STD_STORE/sysroot.k2" ] && [ -s "$STD_STORE/sysroot.k2" ] || die "std-store missing K2 manifest (sysroot.k2): $STD_STORE"
    STD_STORE_SOURCE=explicit
fi

if [ -n "$OUT_FILE" ] && [ "$OUT_FILE" != "-" ]; then
    OUT_FILE=$(to_abs "$OUT_FILE")
    [ ! -d "$OUT_FILE" ] || die "--out points to an existing directory: $OUT_FILE"
fi

# Validate and normalize case list before running anything (globbing disabled).
SELECTED_CASES=
if [ -n "$CASES_ARG" ]; then
    PROFILE=custom
    set -f
    bt_rest=$CASES_ARG
    while :; do
        case $bt_rest in
            *,*)
                bt_c=${bt_rest%%,*}
                bt_rest=${bt_rest#*,}
                bt_more=1
                ;;
            *)
                bt_c=$bt_rest
                bt_rest=
                bt_more=0
                ;;
        esac
        [ -n "$bt_c" ] || die "empty case ID in --cases: $CASES_ARG"
        is_known_case "$bt_c" || die "unknown case ID: $bt_c (run with --list)"
        case " $SELECTED_CASES " in
            *" $bt_c "*) die "duplicate case ID in --cases: $bt_c" ;;
        esac
        SELECTED_CASES=${SELECTED_CASES:+"$SELECTED_CASES "}"$bt_c"
        [ "$bt_more" -eq 1 ] || break
    done
    set +f
    [ -n "$SELECTED_CASES" ] || die "no cases selected"
else
    case $PROFILE in
        quick)
            SELECTED_CASES="toml-cold-load toml-warm toml-edit-1 toml-edit-ws bwc-cold-noload bwc-warm-noload bwc-warm-load bwc-edit-1"
            ;;
        default)
            SELECTED_CASES="toml-cold-noload toml-cold-load toml-warm toml-edit-1 toml-edit-ws bwc-cold-noload bwc-warm-noload bwc-cold-load bwc-warm-load bwc-edit-1 bsed-cold bsed-warm bsed-edit-1"
            ;;
        full)
            SELECTED_CASES="toml-cold-noload toml-cold-load toml-warm toml-edit-1 toml-edit-ws bwc-cold-noload bwc-warm-noload bwc-cold-load bwc-warm-load bwc-edit-1 bsed-cold bsed-warm bsed-edit-1 bjq-cold bjq-warm bjq-edit-1"
            WITH_RIVALS=1
            ;;
    esac
fi

# Prefer a single-process `perl` `CLOCK_MONOTONIC` wrapper (avoids billing `perl` startup per
# sample and avoids non-monotonic `CLOCK_REALTIME`), with `date +%s%N` as fallback.
HAS_PERL_TIMER=0
if command -v perl >/dev/null 2>&1; then
    if perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -MPOSIX=setpgid -e 'exit 0' 2>/dev/null; then
        HAS_PERL_TIMER=1
    fi
fi

CLOCK_MODE=
if [ "$HAS_PERL_TIMER" -eq 1 ]; then
    CLOCK_MODE=perl_mono
else
    bt_tprobe=$(date +%s%N 2>/dev/null || true)
    case $bt_tprobe in
        *[!0-9]* | '') ;;
        *)
            if [ "${#bt_tprobe}" -ge 12 ]; then
                CLOCK_MODE=date_ns
            fi
            ;;
    esac
fi
[ -n "$CLOCK_MODE" ] || die "no sub-second clock available (need perl Time::HiRes or date +%s%N)"

TIMEOUT_BIN=
TIMEOUT_KILL=0
TIMEOUT_ENFORCED=0
if command -v timeout >/dev/null 2>&1; then
    TIMEOUT_BIN=$(command -v timeout)
    TIMEOUT_KILL=1
    TIMEOUT_ENFORCED=1
elif command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN=$(command -v gtimeout)
    TIMEOUT_KILL=1
    TIMEOUT_ENFORCED=1
elif [ "$HAS_PERL_TIMER" -eq 1 ]; then
    TIMEOUT_ENFORCED=1
else
    if [ "$TIMEOUT_EXPLICIT" -eq 1 ]; then
        die "--timeout ${TIMEOUT_SEC}s cannot be enforced (need timeout, gtimeout, or perl)"
    fi
    note "warning: neither timeout, gtimeout, nor perl found; --timeout ${TIMEOUT_SEC}s cannot be enforced"
fi

probe_timeout_sec() {
    if [ "$TIMEOUT_SEC" -lt 30 ]; then printf '%s\n' "$TIMEOUT_SEC"; else printf '30\n'; fi
}

now_ns() {
    date +%s%N
}

# Sets LAST_MS or returns 1 if the clock jumped backwards or output was non-numeric.
compute_elapsed_ms() {
    case $1 in '' | *[!0-9]*) return 1 ;; esac
    case $2 in '' | *[!0-9]*) return 1 ;; esac
    LAST_MS=$(LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { if (b < a) exit 1; printf "%.3f\n", (b - a) / 1000000.0 }') || return 1
    return 0
}

host_cpus() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.ncpu 2>/dev/null || printf '1\n'
    else
        printf '1\n'
    fi
}

# Optional 50-sample fsync latency probe (perl Time::HiRes monotonic + IO::Handle::sync).
# Flushes before every sync so each timed iteration fsyncs 4 KiB of dirty data; uses a
# nearest-rank 95th percentile and always removes the probe file even on failure.
fsync_probe_json() {
    fsp_file=$WORK/tmp/fsync-probe.bin
    rm -f -- "$fsp_file"
    command -v perl >/dev/null 2>&1 || return 1
    fsp_rc=0
    fsp_out=$(perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -MPOSIX=ceil -MIO::Handle -e '
        my ($path, $n) = @ARGV;
        open(my $fh, ">", $path) or die $!;
        binmode($fh);
        my $buf = "x" x 4096;
        my @t;
        for (my $i = 0; $i < $n; $i++) {
            my $t0 = clock_gettime(CLOCK_MONOTONIC);
            $fh->print($buf) or die $!;
            $fh->flush or die $!;
            $fh->sync or die $!;
            my $t1 = clock_gettime(CLOCK_MONOTONIC);
            push @t, ($t1 - $t0) * 1000.0;
        }
        close($fh);
        unlink($path);
        @t = sort { $a <=> $b } @t;
        my $m = scalar @t;
        my $med = ($m % 2) ? $t[int($m / 2)] : ($t[$m / 2 - 1] + $t[$m / 2]) / 2.0;
        my $p95_idx = ceil(0.95 * $m) - 1;
        $p95_idx = 0 if $p95_idx < 0;
        $p95_idx = $m - 1 if $p95_idx > $m - 1;
        my $p95 = $t[$p95_idx];
        printf "%.3f %.3f\n", $med, $p95;
    ' "$fsp_file" 50 2>/dev/null) || fsp_rc=$?
    rm -f -- "$fsp_file"
    [ "$fsp_rc" -eq 0 ] || return 1
    fsp_med=$(printf '%s\n' "$fsp_out" | awk '{print $1}')
    fsp_p95=$(printf '%s\n' "$fsp_out" | awk '{print $2}')
    case $fsp_med in '' | *[!0-9.]* | .* | *. | *.*.*) return 1 ;; esac
    case $fsp_p95 in '' | *[!0-9.]* | .* | *. | *.*.*) return 1 ;; esac
    jq -cn --argjson med "$fsp_med" --argjson p95 "$fsp_p95" \
        '{ samples: 50, median_ms: $med, p95_ms: $p95 }'
}

# Resolve a UTF-8 LC_CTYPE for Blood test runs (apps/bwc -m tests require UTF-8),
# keeping LC_ALL=C scoped strictly to our awk/sort calls.
pick_utf8_locale() {
    pu_cur=${LC_ALL:-${LC_CTYPE:-${LANG:-}}}
    case $pu_cur in
        *[Uu][Tt][Ff]-8* | *[Uu][Tt][Ff]8*) printf '%s\n' "$pu_cur"; return 0 ;;
    esac
    if command -v locale >/dev/null 2>&1; then
        pu_list=$(locale -a 2>/dev/null || true)
        for pu_cand in C.UTF-8 C.utf8 en_US.UTF-8 en_US.utf8; do
            if printf '%s\n' "$pu_list" | grep -Fxq "$pu_cand"; then
                printf '%s\n' "$pu_cand"
                return 0
            fi
        done
    fi
    printf 'C.UTF-8\n'
}
BT_UTF8_LOCALE=$(pick_utf8_locale)

# Normalize TMPDIR to an absolute path so `cd` never shifts workspace/db paths.
TMP_ROOT=${TMPDIR:-/tmp}
TMP_ROOT=$(to_abs "$TMP_ROOT")
mkdir -p -- "$TMP_ROOT"
WORK=$(mktemp -d "${TMP_ROOT%/}/blood-test-bench.XXXXXX") || die "cannot create temp dir"
cleanup() {
    safe_rm "$WORK"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# Precompute env-scrub list ONCE outside all timed regions.
SCRUB_BLOOD_FILE=$WORK/scrub-blood.list
: >"$SCRUB_BLOOD_FILE"
if [ "$KEEP_ENV" -eq 0 ]; then
    LC_ALL=C env | LC_ALL=C awk -F= '/^(BLOOD|B2)_[A-Za-z0-9_]*=/ { print $1 }' >"$SCRUB_BLOOD_FILE"
fi
SCRUB_RIVAL_FILE=$WORK/scrub-rival.list
LC_ALL=C env | LC_ALL=C awk -F= '/^(RUSTFLAGS|RUSTC_WRAPPER|RUSTC_WORKSPACE_WRAPPER|CARGO_ENCODED_RUSTFLAGS|CARGO_BUILD_JOBS|GOFLAGS|GOENV|GOWORK|LD_PRELOAD|DYLD_INSERT_LIBRARIES)=/ { print $1 }' >"$SCRUB_RIVAL_FILE"

# Preserve installed toolchain locations explicitly when isolating rival HOME dirs.
ORIG_PATH=$PATH
ORIG_RUSTUP_HOME=${RUSTUP_HOME:-${HOME:-}/.rustup}
ORIG_CARGO_HOME=${CARGO_HOME:-${HOME:-}/.cargo}
ORIG_GOROOT=${GOROOT:-}

ROWS_FILE=$WORK/rows.jsonl
ERRORS_FILE=$WORK/errors.jsonl
PARITY_FAILS_FILE=$WORK/parity-fails.jsonl
RIVALS_FILE=$WORK/rivals.jsonl
: >"$ROWS_FILE"; : >"$ERRORS_FILE"; : >"$PARITY_FAILS_FILE"; : >"$RIVALS_FILE"
mkdir -p -- "$WORK/bases" "$WORK/src" "$WORK/logs" "$WORK/stats" "$WORK/ws" "$WORK/db" "$WORK/h" "$WORK/tmp" "$WORK/rsrc" "$WORK/rws" "$WORK/rdb" "$WORK/rh" "$WORK/rcache"
if [ "$WARM_HOME" -eq 1 ]; then
    SHARED_WARM_HOME=$WORK/h/shared-warm
    mkdir -p -- "$SHARED_WARM_HOME/.cache" "$SHARED_WARM_HOME/tmp"
    WARM_HOME_OK=1
else
    SHARED_WARM_HOME=
    WARM_HOME_OK=0
fi
STEP_ID=0

TIMER_PL=
if [ "$HAS_PERL_TIMER" -eq 1 ]; then
    TIMER_PL=$WORK/tmp/timer.pl
    cat >"$TIMER_PL" <<'PERL'
use strict;
use warnings;
use Time::HiRes qw(clock_gettime CLOCK_MONOTONIC);
use POSIX qw(:sys_wait_h setpgid);

my ($tfile, $sec, @cmd) = @ARGV;
$sec = defined($sec) ? int($sec) : 0;
die "timer.pl: missing command\n" unless @cmd;

my %sig_num = (
    INT  => POSIX::SIGINT(),
    TERM => POSIX::SIGTERM(),
    HUP  => POSIX::SIGHUP(),
    ALRM => POSIX::SIGALRM(),
    CHLD => POSIX::SIGCHLD(),
);

# Block and install intent-only handlers BEFORE fork so no signal can interrupt setup,
# terminate the supervisor mid-teardown, or fire after `waitpid` reaps the child.
my $alrm_fired = 0;
my $cancel_sig;
my $block_set = POSIX::SigSet->new(values %sig_num);
my $old_mask  = POSIX::SigSet->new();
POSIX::sigprocmask(POSIX::SIG_BLOCK(), $block_set, $old_mask) or die "timer.pl: sigprocmask: $!\n";

POSIX::sigaction($sig_num{ALRM}, POSIX::SigAction->new(sub { $alrm_fired = 1; }, $block_set, 0))
    or die "timer.pl: sigaction ALRM: $!\n";
POSIX::sigaction($sig_num{CHLD}, POSIX::SigAction->new(sub { }, $block_set, 0))
    or die "timer.pl: sigaction CHLD: $!\n";
for my $sig (qw(INT TERM HUP)) {
    POSIX::sigaction($sig_num{$sig}, POSIX::SigAction->new(sub { $cancel_sig = $sig unless defined $cancel_sig; }, $block_set, 0))
        or die "timer.pl: sigaction $sig: $!\n";
}

my $wait_mask = POSIX::SigSet->new();
POSIX::sigprocmask(POSIX::SIG_SETMASK(), undef, $wait_mask) or die "timer.pl: read mask: $!\n";
$wait_mask->delset($_) for values %sig_num;
# Preserve caller's blocked signals except the five we atomically await in sigsuspend.
my $dfl = POSIX::SigAction->new('DEFAULT');

my $t0 = clock_gettime(CLOCK_MONOTONIC);
my $pid = fork();
die "timer.pl: fork: $!\n" unless defined $pid;
if ($pid == 0) {
    eval { setpgid(0, 0) };
    for my $n (values %sig_num) { POSIX::sigaction($n, $dfl); }
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask);
    exec { $cmd[0] } @cmd or do {
        my $e = $!;
        warn "exec $cmd[0]: $e\n";
        POSIX::_exit($e == POSIX::ENOENT() ? 127 : 126);
    };
}
my $in_pgroup = eval { defined(setpgid($pid, $pid)) || $! == POSIX::EACCES() || $! == POSIX::EPERM() } ? 1 : 0;
alarm($sec) if $sec > 0;

my $timed_out = 0;
my $sent_term = 0;
my $sent_kill = 0;
my $status = 0;
while (1) {
    my $r = waitpid($pid, WNOHANG());
    if ($r == $pid) {
        $status = $?;
        last;
    }
    if ($r < 0 && $! != POSIX::EINTR()) {
        $status = 1 << 8;
        last;
    }
    if (defined($cancel_sig) && !$sent_term) {
        $sent_term = 1;
        $alrm_fired = 0;
        kill 'TERM', -$pid if $in_pgroup;
        kill 'TERM', $pid;
        alarm(5);
    } elsif ($alrm_fired && !$sent_term) {
        $timed_out = 1;
        $sent_term = 1;
        $alrm_fired = 0;
        kill 'TERM', -$pid if $in_pgroup;
        kill 'TERM', $pid;
        alarm(5);
    } elsif ($alrm_fired && $sent_term && !$sent_kill) {
        $sent_kill = 1;
        $alrm_fired = 0;
        kill 'KILL', -$pid if $in_pgroup;
        kill 'KILL', $pid;
    }
    POSIX::sigsuspend($wait_mask);
}
alarm(0);
my $t1 = clock_gettime(CLOCK_MONOTONIC);

# Signals remain blocked and the direct child is no longer owned; never signal positive $pid.
if ($in_pgroup && ($timed_out || defined($cancel_sig))) {
    kill 'KILL', -$pid;
}

if (defined($tfile) && length($tfile) && !defined($cancel_sig)) {
    my $dt = $t1 - $t0;
    if ($dt >= 0 && open my $fh, '>', $tfile) {
        printf $fh "%.3f\n", $dt * 1000.0;
        close $fh;
    }
}

if (defined($cancel_sig)) {
    my $sn = $sig_num{$cancel_sig};
    my $one = POSIX::SigSet->new($sn);
    if (POSIX::sigaction($sn, $dfl) && POSIX::sigprocmask(POSIX::SIG_UNBLOCK(), $one)) {
        kill $cancel_sig, $$;
    }
    exit 128 + $sn;
}
if ($timed_out) { exit 124; }
if (WIFEXITED($status)) { exit WEXITSTATUS($status); }
if (WIFSIGNALED($status)) { exit 128 + WTERMSIG($status); }
exit 1;
PERL
fi

USE_GIT_ARCHIVE=0
CORPUS_COMMIT=
CORPUS_OID=
bt_is_git=0
if [ -e "$REPO/.git" ]; then
    bt_is_git=1
elif command -v git >/dev/null 2>&1 && [ "$(git -C "$REPO" rev-parse --is-inside-work-tree 2>/dev/null || true)" = "true" ]; then
    bt_is_git=1
fi
if [ "$bt_is_git" -eq 1 ]; then
    command -v git >/dev/null 2>&1 || die "git metadata present in $REPO but git is not installed"
    CORPUS_OID=$(git -C "$REPO" rev-parse --verify 'HEAD^{commit}') || die "failed to resolve git HEAD commit in $REPO"
    CORPUS_COMMIT=$(git -C "$REPO" rev-parse --short=12 "$CORPUS_OID") || die "failed to abbreviate $CORPUS_OID"
    USE_GIT_ARCHIVE=1
fi

# Copy only clean committed HEAD files (via git archive) into $2, or fallback to tar excluding caches.
copy_tree_clean() {
    ct_rel=$1; ct_dst=$2
    mkdir -p -- "$ct_dst"
    ct_tar=$(mktemp "${WORK}/tmp/stage.XXXXXX.tar")
    if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then
        git -C "$REPO" archive --format=tar "$CORPUS_OID" -- "$ct_rel" >"$ct_tar" || { rm -f -- "$ct_tar"; die "git archive $CORPUS_COMMIT failed for $ct_rel"; }
        tar -xf "$ct_tar" -C "$ct_dst" --strip-components="$(printf '%s' "$ct_rel" | awk -F/ '{print NF}')"
    else
        (cd -- "$REPO/$ct_rel" && tar -cf "$ct_tar" --exclude='.blood' --exclude='.git' --exclude='target' --exclude='*.base' .)
        tar -xf "$ct_tar" -C "$ct_dst"
    fi
    rm -f -- "$ct_tar"
}

stage_pkg() {
    sp_key=$1
    sp_dst=$WORK/src/$sp_key
    [ ! -d "$sp_dst" ] || return 0
    case $sp_key in
        toml)
            copy_tree_clean "pkg/toml" "$sp_dst"
            cp -- "$sp_dst/edit_fmt_tests.blood" "$WORK/bases/toml.base"
            ;;
        bwc)
            copy_tree_clean "apps/bwc" "$sp_dst"
            cp -- "$sp_dst/bwc_tests.blood" "$WORK/bases/bwc.base"
            ;;
        bsed)
            copy_tree_clean "pkg/verify" "$sp_dst/pkg/verify"
            copy_tree_clean "pkg/regex" "$sp_dst/pkg/regex"
            copy_tree_clean "apps/bsed" "$sp_dst/apps/bsed"
            printf 'Workspace { members: ["pkg/verify", "pkg/regex", "apps/bsed"] }\n' >"$sp_dst/workspace.blood"
            cp -- "$sp_dst/apps/bsed/bsed_tests.blood" "$WORK/bases/bsed.base"
            ;;
        bjq)
            copy_tree_clean "pkg/verify" "$sp_dst/pkg/verify"
            copy_tree_clean "pkg/regex" "$sp_dst/pkg/regex"
            copy_tree_clean "apps/bjq" "$sp_dst/apps/bjq"
            printf 'Workspace { members: ["pkg/verify", "pkg/regex", "apps/bjq"] }\n' >"$sp_dst/workspace.blood"
            cp -- "$sp_dst/apps/bjq/builtins_tests.blood" "$WORK/bases/bjq.base"
            ;;
        batch12)
            mkdir -p -- "$sp_dst"
            printf 'Package {\n    name: "batch12"\n    src: "."\n}\n' >"$sp_dst/package.blood"
            sp_i=0
            while [ "$sp_i" -le 10 ]; do
                sp_nn=$(printf '%02d' "$sp_i")
                sp_exp=$((100 + sp_i))
                printf 'namespace batch12;\n\npub fn m%s_val(x: u64) -> u64 { x + %su64 }\ntest "batch12_m%s" { assert m%s_val(100u64) == %su64 }\n' \
                    "$sp_nn" "$sp_i" "$sp_nn" "$sp_nn" "$sp_exp" >"$sp_dst/m$sp_nn.blood"
                sp_i=$((sp_i + 1))
            done
            printf 'namespace batch12;\n\npub fn m11_val(x: u64) -> u64 { x + 11u64 }\ntest "batch12_m11" { assert m11_val(1u64) == 12u64 }\n' >"$sp_dst/m11_tests.blood"
            cp -- "$sp_dst/m11_tests.blood" "$WORK/bases/batch12.base"
            ;;
        *) die "unknown package key: $sp_key" ;;
    esac
}

edit_target_for() {
    case $1 in
        toml) printf '%s/edit_fmt_tests.blood\n' "$2" ;;
        bwc) printf '%s/bwc_tests.blood\n' "$2" ;;
        bsed) printf '%s/apps/bsed/bsed_tests.blood\n' "$2" ;;
        bjq) printf '%s/apps/bjq/builtins_tests.blood\n' "$2" ;;
        batch12) printf '%s/m11_tests.blood\n' "$2" ;;
    esac
}

pkg_label_for() {
    case $1 in
        toml) printf 'pkg/toml\n' ;;
        bwc) printf 'apps/bwc\n' ;;
        bsed) printf 'apps/bsed+pkg/regex+pkg/verify\n' ;;
        bjq) printf 'apps/bjq+pkg/regex+pkg/verify\n' ;;
        batch12) printf 'batch12-12files\n' ;;
    esac
}

# Compute exact deterministic LCG vector: fold_sum(seed)
lcg_expected() {
    LC_ALL=C awk -v seed="$1" 'BEGIN {
        v = seed % 65536;
        for (i = 0; i < 64; i++) v = (v * 1664525 + 1013904223) % 65536;
        n = seed + 10;
        t = int((n * (n + 1)) / 2);
        printf "%d\n", (v * 31 + t * 17) % 65536;
    }'
}

# Rewrite target test file from private $WORK/bases/<key>.base (never storing .base inside ws).
# Uses a stable helper + single-line probe test so `edit-1` modifies strictly ONE line.
# For `edit-ws`, inserts the comment right after the `namespace` line (shifting every span).
write_probe() {
    wp_base=$1; wp_file=$2; wp_seed=$3; wp_top_comment=${4:-}
    wp_exp=$(lcg_expected "$wp_seed")
    wp_tmp=$(mktemp "${WORK}/tmp/probe.XXXXXX")
    {
        if [ -n "$wp_top_comment" ]; then
            awk -v c="$wp_top_comment" '
                !done && /^namespace / { print; print "// " c; done = 1; next }
                { print }
                END { if (!done) print "// " c }
            ' "$wp_base"
        else
            cat -- "$wp_base"
        fi
        printf '\npriv fn blood_bench_fold(seed: u64) -> u64 {\n'
        printf '    let v: u64 = seed %% 65536u64\n'
        printf '    let i: u64 = 0u64\n'
        printf '    while i < 64u64 { v = (v * 1664525u64 + 1013904223u64) %% 65536u64; i = i + 1u64 }\n'
        printf '    let n: u64 = seed + 10u64\n'
        printf '    (v * 31u64 + ((n * (n + 1u64)) / 2u64) * 17u64) %% 65536u64\n'
        printf '}\n'
        printf 'test "blood_bench_probe" { assert blood_bench_fold(%su64) == %su64 }\n' "$wp_seed" "$wp_exp"
    } >"$wp_tmp"
    mv -f -- "$wp_tmp" "$wp_file"
}

probe_byte_offset() {
    LC_ALL=C awk '
        BEGIN { off = 0 }
        /test "blood_bench_probe"/ { print off; found = 1; exit }
        { off += length($0) + 1 }
        END { if (!found) print -1 }
    ' "$1"
}

ws_comment_for() {
    LC_ALL=C awk -v n="$1" 'BEGIN {
        s = "bench-ws-" n "-"
        pad = (n % 97) + 1
        for (i = 0; i < pad; i++) s = s "."
        print s
    }'
}

clone_ws() {
    safe_rm "$2"
    cp -R -- "$WORK/src/$1" "$2"
}

run_bounded() {
    rt_sec=$1; shift
    if [ "$HAS_PERL_TIMER" -eq 1 ] && [ -n "$TIMER_PL" ] && [ -f "$TIMER_PL" ]; then
        exec perl "$TIMER_PL" "" "$rt_sec" "$@"
    elif [ -n "$TIMEOUT_BIN" ]; then
        if [ "$TIMEOUT_KILL" -eq 1 ]; then
            exec "$TIMEOUT_BIN" -k 5 "$rt_sec" "$@"
        else
            exec "$TIMEOUT_BIN" "$rt_sec" "$@"
        fi
    else
        exec "$@"
    fi
}

exec_with_timeout() {
    run_bounded "$TIMEOUT_SEC" "$@"
}

read_elapsed_ms() {
    LAST_MS=
    [ -s "$1" ] || return 0
    if [ "$CLOCK_MODE" = "perl_mono" ]; then
        IFS= read -r rem_v <"$1" || return 0
        case $rem_v in
            '' | *[!0-9.]* | .* | *. | *.*.*) LAST_MS= ;;
            *) LAST_MS=$rem_v ;;
        esac
    else
        read -r rem_a rem_b <"$1" || return 0
        compute_elapsed_ms "$rem_a" "$rem_b" || LAST_MS=
    fi
}

# Seal a HEAD-matched std-store when neither --std-store nor BLOOD_STD_STORE was supplied, so
# staged HEAD packages never run against an older compiler seed's incompatible std-store.
ensure_std_store() {
    [ -z "$STD_STORE" ] || return 0
    es_has_std=0
    if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then
        es_ls=$(git -C "$REPO" ls-tree --name-only "$CORPUS_OID" -- std/package.blood) || die "git ls-tree failed for std/package.blood at $CORPUS_COMMIT"
        [ -n "$es_ls" ] && es_has_std=1
    elif [ -f "$REPO/std/package.blood" ]; then
        es_has_std=1
    fi
    if [ "$es_has_std" -eq 1 ]; then
        es_src=$WORK/std-src
        es_out=$WORK/std-store
        es_home=$WORK/h/std-seal
        es_log=$WORK/logs/std-seal.log
        safe_rm "$es_src"; safe_rm "$es_out"; safe_rm "$es_home"
        mkdir -p -- "$es_src" "$es_home/.cache" "$es_home/tmp"
        copy_tree_clean "std" "$es_src/std"
        if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then
            es_pkg=$(git -C "$REPO" ls-tree --name-only "$CORPUS_OID" -- package.blood) || die "git ls-tree failed for package.blood at $CORPUS_COMMIT"
            if [ -n "$es_pkg" ]; then
                git -C "$REPO" show "${CORPUS_OID}:package.blood" >"$es_src/package.blood" || die "git show failed for package.blood at $CORPUS_COMMIT"
            fi
        elif [ -f "$REPO/package.blood" ]; then
            cp -- "$REPO/package.blood" "$es_src/package.blood"
        fi
        printf 'Workspace { members: ["std"] }\n' >"$es_src/workspace.blood"
        note "sealing HEAD std-store into $es_out"
        es_rc=0
        (
            cd -- "$es_src" || exit 2
            if [ "$KEEP_ENV" -eq 0 ]; then
                while IFS= read -r es_v; do
                    [ -n "$es_v" ] && unset "$es_v"
                done <"$SCRUB_BLOOD_FILE"
            fi
            unset LD_PRELOAD DYLD_INSERT_LIBRARIES LC_ALL 2>/dev/null || true
            BLOOD_STD_STORE=0
            HOME=$es_home
            TMPDIR=$es_home/tmp
            XDG_CACHE_HOME=$es_home/.cache
            export BLOOD_STD_STORE HOME TMPDIR XDG_CACHE_HOME
            run_bounded "$TIMEOUT_SEC" "$BT_BLOOD_BIN" build --std-store "$es_out"
        ) >"$es_log" 2>&1 || es_rc=$?
        safe_rm "$es_src"; safe_rm "$es_home"
        if [ "$es_rc" -ne 0 ] || [ ! -f "$es_out/sysroot.k2" ] || [ ! -s "$es_out/sysroot.k2" ]; then
            printf 'blood-test: failed to seal HEAD std-store (rc=%s): %s\n' "$es_rc" "$(log_tail "$es_log")" >&2
            exit 1
        fi
        STD_STORE=$es_out
        if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then STD_STORE_SOURCE=sealed-head; else STD_STORE_SOURCE=sealed-worktree; fi
        return 0
    fi
    es_sib="$(dirname -- "$BT_BLOOD_BIN")/std-store"
    if [ -d "$es_sib" ] && [ -f "$es_sib/sysroot.k2" ] && [ -s "$es_sib/sysroot.k2" ]; then
        STD_STORE=$es_sib
        STD_STORE_SOURCE=sibling
        return 0
    fi
    die "no --std-store supplied, no std/ in repo, and no sibling std-store next to $BT_BLOOD_BIN"
}

# Run $BT_BLOOD_BIN with environment prepared BEFORE the timer starts.
# Sets LAST_RC and LAST_MS (empty on clock error).
run_blood() {
    rb_cwd=$1; rb_db=$2; rb_log=$3; rb_home=$4
    shift 4
    mkdir -p -- "$rb_home/.cache" "$rb_home/tmp"
    rb_tfile=$WORK/tmp/t-$STEP_ID.txt
    rm -f -- "$rb_tfile"
    LAST_RC=0
    (
        cd -- "$rb_cwd" || exit 2
        if [ "$KEEP_ENV" -eq 0 ]; then
            while IFS= read -r rb_v; do
                [ -n "$rb_v" ] && unset "$rb_v"
            done <"$SCRUB_BLOOD_FILE"
        fi
        unset LD_PRELOAD DYLD_INSERT_LIBRARIES LC_ALL 2>/dev/null || true
        if [ -n "$STD_STORE" ]; then
            BLOOD_STD_STORE=$STD_STORE
            export BLOOD_STD_STORE
        fi
        if [ -n "${RB_DEV_STATS:-}" ]; then
            unset BLOOD_DEV_CAPTURE_PID 2>/dev/null || true
            BLOOD_DEV_STATS=$RB_DEV_STATS
            export BLOOD_DEV_STATS
        elif [ "$RECORD_DEV_STATS" -eq 1 ]; then
            unset BLOOD_DEV_STATS 2>/dev/null || true
        fi
        HOME=$rb_home
        TMPDIR=$rb_home/tmp
        XDG_CACHE_HOME=$rb_home/.cache
        LC_CTYPE=$BT_UTF8_LOCALE
        LANG=$BT_UTF8_LOCALE
        export HOME TMPDIR XDG_CACHE_HOME LC_CTYPE LANG
        if [ "$CLOCK_MODE" = "perl_mono" ]; then
            exec perl "$TIMER_PL" "$rb_tfile" "$TIMEOUT_SEC" "$BT_BLOOD_BIN" --db "$rb_db" "$@" >"$rb_log" 2>&1
        fi
        rb_t0=$(now_ns)
        rb_rc=0
        (exec_with_timeout "$BT_BLOOD_BIN" --db "$rb_db" "$@") >"$rb_log" 2>&1 || rb_rc=$?
        rb_t1=$(now_ns)
        printf '%s %s\n' "$rb_t0" "$rb_t1" >"$rb_tfile"
        exit "$rb_rc"
    ) || LAST_RC=$?
    read_elapsed_ms "$rb_tfile"
}

# Run an untimed --self-profile probe. --dev-stats routes the compiler's BLOOD_DEV_STATS
# sidecars to a per-probe path; timed runs never set BLOOD_DEV_STATS.
LAST_PROFILE_STATS=
run_profile_probe() {
    LAST_PROFILE_STATS=
    if [ "$RECORD_DEV_STATS" -eq 1 ]; then
        rpp_stats=$WORK/tmp/dev-stats-$STEP_ID
        rm -f -- "$rpp_stats" "$rpp_stats.miss" "$rpp_stats.declines" "$rpp_stats.runner"
        LAST_PROFILE_STATS=$rpp_stats
        RB_DEV_STATS=$rpp_stats
    else
        RB_DEV_STATS=
    fi
    run_blood "$@"
    RB_DEV_STATS=
}

# Strictly parse anchored `ok listed=...` / `listed=...` summary line (no eval!).
# Returns 0 if a complete valid summary line was found; 1 otherwise.
parse_blood_summary() {
    P_LISTED=; P_PICKED=; P_EXECUTED=; P_PASSED=; P_FAILED=; P_SKIPPED=; P_REFUSED=; P_CACHED=
    pbs_out=$(LC_ALL=C awk '
        /^(ok )?listed=[0-9]+ / {
            ok=1; l=-1; pk=-1; ex=-1; pa=-1; fa=-1; sk=-1; rf=-1; ca=0;
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^listed=[0-9]+$/)   l  = substr($i, 8) + 0;
                if ($i ~ /^picked=[0-9]+$/)   pk = substr($i, 8) + 0;
                if ($i ~ /^executed=[0-9]+$/) ex = substr($i, 10) + 0;
                if ($i ~ /^passed=[0-9]+$/)   pa = substr($i, 8) + 0;
                if ($i ~ /^failed=[0-9]+$/)   fa = substr($i, 8) + 0;
                if ($i ~ /^skipped=[0-9]+$/)  sk = substr($i, 9) + 0;
                if ($i ~ /^refused=[0-9]+$/)  rf = substr($i, 9) + 0;
                if ($i ~ /^cached=[0-9]+$/)   ca = substr($i, 8) + 0;
            }
            if (l >= 0 && pk >= 0 && ex >= 0 && pa >= 0 && fa >= 0 && sk >= 0 && rf >= 0) {
                found=1; fl=l; fpk=pk; fex=ex; fpa=pa; ffa=fa; fsk=sk; frf=rf; fca=ca;
            }
        }
        END {
            if (!found) exit 1;
            printf "%d %d %d %d %d %d %d %d\n", fl, fpk, fex, fpa, ffa, fsk, frf, fca;
        }
    ' "$1") || return 1
    read -r P_LISTED P_PICKED P_EXECUTED P_PASSED P_FAILED P_SKIPPED P_REFUSED P_CACHED <<EOF
$pbs_out
EOF
    return 0
}

# Parse `--self-profile` output from an untimed probe log (null when absent).
parse_blood_profile() {
    PR_RSS=null; PR_CHECK=null; PR_EMIT=null; PR_LINK=null; PR_TEST_RUN=null; PR_SELECT=null; PR_DISPATCH=null
    PR_STAGES_JSON='{}'
    pbp_out=$(LC_ALL=C awk '
        BEGIN { rss="null"; chk="null"; emit="null"; lnk="null"; tr="null"; sel="null"; disp="null"; saw_table=0; }
        /^peak rss:[ \t]+[0-9]+(\.[0-9]+)?[ \t]+MiB/ { rss = sprintf("%.2f", $3 + 0) }
        /^stage[ \t]+ms[ \t]+%[ \t]+calls/ { saw_table = 1 }
        /^check[ \t]+[0-9]+(\.[0-9]+)?[ \t]/    { leg["check"]    = sprintf("%.3f", $2 + 0) }
        /^emit[ \t]+[0-9]+(\.[0-9]+)?[ \t]/     { leg["emit"]     = sprintf("%.3f", $2 + 0) }
        /^link[ \t]+[0-9]+(\.[0-9]+)?[ \t]/     { leg["link"]     = sprintf("%.3f", $2 + 0) }
        /^test_run[ \t]+[0-9]+(\.[0-9]+)?[ \t]/ { leg["test_run"] = sprintf("%.3f", $2 + 0) }
        /^select[ \t]+[0-9]+(\.[0-9]+)?[ \t]/   { leg["select"]   = sprintf("%.3f", $2 + 0) }
        /^dispatch[ \t]+[0-9]+(\.[0-9]+)?[ \t]/ { leg["dispatch"] = sprintf("%.3f", $2 + 0) }
        END {
            if (!saw_table) {
                if (leg["check"]    != "") chk  = leg["check"]
                if (leg["emit"]     != "") emit = leg["emit"]
                if (leg["link"]     != "") lnk  = leg["link"]
                if (leg["test_run"] != "") tr   = leg["test_run"]
                if (leg["select"]   != "") sel  = leg["select"]
                if (leg["dispatch"] != "") disp = leg["dispatch"]
            }
            printf "%s %s %s %s %s %s %s\n", rss, chk, emit, lnk, tr, sel, disp
        }
    ' "$1") || return 1
    read -r PR_RSS PR_CHECK PR_EMIT PR_LINK PR_TEST_RUN PR_SELECT PR_DISPATCH <<EOF
$pbp_out
EOF
    pbp_stages=$(LC_ALL=C awk '
        BEGIN { unatt = ""; in_table = 0; saw_table = 0; n = 0; }
        /^profile: .*unattributed [0-9]+(\.[0-9]+)? ms/ {
            for (i = 1; i <= NF; i++) {
                if ($i == "unattributed") {
                    v = $(i + 1)
                    if (v ~ /^[0-9]+(\.[0-9]+)?$/) { unatt = sprintf("%.3f", v + 0) }
                    break
                }
            }
        }
        /^stage[ \t]+ms[ \t]+%[ \t]+calls/ {
            in_table = 1; saw_table = 1
            split("", stages); n = 0
            next
        }
        in_table {
            if (/^[a-z][a-z0-9_]*[ \t]+[0-9]+(\.[0-9]+)?[ \t]+[0-9]+(\.[0-9]+)?%?[ \t]+[0-9]+[ \t]+[0-9]+(\.[0-9]+)?[ \t]+[0-9]+(\.[0-9]+)?[ \t]/) {
                if (!($1 in stages)) order[++n] = $1
                stages[$1] = sprintf("%.3f", $2 + 0)
                next
            }
            in_table = 0
        }
        /^check[ \t]+[0-9]+(\.[0-9]+)?[ \t]/    { leg["check"]    = sprintf("%.3f", $2 + 0); next }
        /^emit[ \t]+[0-9]+(\.[0-9]+)?[ \t]/     { leg["emit"]     = sprintf("%.3f", $2 + 0); next }
        /^link[ \t]+[0-9]+(\.[0-9]+)?[ \t]/     { leg["link"]     = sprintf("%.3f", $2 + 0); next }
        /^test_run[ \t]+[0-9]+(\.[0-9]+)?[ \t]/ { leg["test_run"] = sprintf("%.3f", $2 + 0); next }
        /^select[ \t]+[0-9]+(\.[0-9]+)?[ \t]/   { leg["select"]   = sprintf("%.3f", $2 + 0); next }
        /^dispatch[ \t]+[0-9]+(\.[0-9]+)?[ \t]/ { leg["dispatch"] = sprintf("%.3f", $2 + 0); next }
        END {
            if (saw_table) {
                for (i = 1; i <= n; i++) printf "%s\t%s\n", order[i], stages[order[i]]
            } else {
                if (leg["check"]    != "") printf "check\t%s\n", leg["check"]
                if (leg["emit"]     != "") printf "emit\t%s\n", leg["emit"]
                if (leg["link"]     != "") printf "link\t%s\n", leg["link"]
                if (leg["test_run"] != "") printf "test_run\t%s\n", leg["test_run"]
                if (leg["select"]   != "") printf "select\t%s\n", leg["select"]
                if (leg["dispatch"] != "") printf "dispatch\t%s\n", leg["dispatch"]
            }
            if (unatt != "") printf "unattributed\t%s\n", unatt
        }
    ' "$1") || pbp_stages=
    if [ -n "$pbp_stages" ]; then
        PR_STAGES_JSON=$(printf '%s\n' "$pbp_stages" | jq -Rn '
            reduce inputs as $l ({}; ($l | split("\t")) as $p | . + {($p[0]): ($p[1] | tonumber)})
        ' 2>/dev/null) || PR_STAGES_JSON='{}'
    fi
    if [ -z "$PR_STAGES_JSON" ] || ! printf '%s' "$PR_STAGES_JSON" | jq -e 'type == "object"' >/dev/null 2>&1; then
        PR_STAGES_JSON='{}'
    fi
    return 0
}

reset_profile_metrics() {
    PR_STATUS=skipped; PR_ERR=
    PR_RSS=null; PR_CHECK=null; PR_EMIT=null; PR_LINK=null; PR_TEST_RUN=null; PR_SELECT=null; PR_DISPATCH=null
    PR_STAGES_JSON='{}'
    PR_HOME_MODE=null
    PR_DEV_DECLINES_JSON=null
}

# Collect direct-backend decline reasons from the untimed probe when --dev-stats is active;
# otherwise leave PR_DEV_DECLINES_JSON null. Reads the `.declines` sidecar when it has at
# least one non-blank line (`source: "declines_sidecar"`, `complete: true`); otherwise
# filters `decline=` lines from the BLOOD_DEV_STATS stats file (`source: "last_stats_line"`,
# `complete: false`, since the compiler overwrites that single-line stats file on each call
# when it does not write a .declines sidecar). Emits null when neither file has content.
# `count` is total decline lines and `lines` is unique decline lines.
collect_dev_declines() {
    PR_DEV_DECLINES_JSON=null
    [ "$RECORD_DEV_STATS" -eq 1 ] || return 0
    [ -n "${LAST_PROFILE_STATS:-}" ] || return 0
    cdd_raw=
    cdd_source=
    cdd_complete=false
    if [ -s "$LAST_PROFILE_STATS.declines" ]; then
        cdd_raw=$(LC_ALL=C awk 'NF > 0 { print }' "$LAST_PROFILE_STATS.declines")
        if [ -n "$cdd_raw" ]; then
            cdd_source=declines_sidecar
            cdd_complete=true
        fi
    fi
    if [ -z "$cdd_source" ] && [ -s "$LAST_PROFILE_STATS" ]; then
        cdd_raw=$(grep 'decline=' "$LAST_PROFILE_STATS" || true)
        cdd_source=last_stats_line
        cdd_complete=false
    fi
    if [ -z "$cdd_source" ]; then
        PR_DEV_DECLINES_JSON=null
        return 0
    fi
    PR_DEV_DECLINES_JSON=$(printf '%s\n' "$cdd_raw" | jq -Rs --arg src "$cdd_source" --argjson cmp "$cdd_complete" '
        split("\n") | map(select(length > 0)) as $all
        | {
            count: ($all | length),
            lines: (reduce $all[] as $x ([]; if (. | index($x)) == null then . + [$x] else . end)),
            complete: $cmp,
            source: $src
          }
    ' 2>/dev/null) || PR_DEV_DECLINES_JSON=null
    if [ -z "$PR_DEV_DECLINES_JSON" ] || ! printf '%s' "$PR_DEV_DECLINES_JSON" | jq -e 'type == "object"' >/dev/null 2>&1; then
        PR_DEV_DECLINES_JSON=null
    fi
    return 0
}

# Verify the untimed `--self-profile` probe exited 0 and matched the timed workload's counts
# before attaching RSS/phase metrics. Sets PR_STATUS ("ok" | "error" | "parity_failed") and PR_ERR.
verify_and_parse_profile() {
    vp_log=$1; vp_rc=$2; vp_wp=$3; vp_we=$4; vp_wc=$5
    reset_profile_metrics
    if [ "$vp_rc" -ne 0 ]; then
        PR_STATUS=error
        PR_ERR="profile probe exited $vp_rc: $(log_tail "$vp_log")"
        return 1
    fi
    if ! parse_blood_summary "$vp_log"; then
        PR_STATUS=parity_failed
        PR_ERR="profile probe missing summary: $(log_tail "$vp_log")"
        return 1
    fi
    if [ "$P_LISTED" -ne 0 ] || [ "$P_FAILED" -ne 0 ] || [ "$P_REFUSED" -ne 0 ] \
        || [ "$P_PASSED" -ne "$vp_wp" ] || [ "$P_EXECUTED" -ne "$vp_we" ] || [ "$P_CACHED" -ne "$vp_wc" ]; then
        PR_STATUS=parity_failed
        PR_ERR="profile probe expected $vp_wp/$vp_we/$vp_wc (listed=0 failed=0 refused=0), got $P_PASSED/$P_EXECUTED/$P_CACHED (listed=$P_LISTED failed=$P_FAILED refused=$P_REFUSED)"
        return 1
    fi
    parse_blood_profile "$vp_log" || true
    collect_dev_declines
    PR_STATUS=ok
    return 0
}

stats_wall() {
    if [ ! -s "$1" ]; then
        printf 'null null null\n'
        return
    fi
    LC_ALL=C sort -n "$1" | LC_ALL=C awk '
        { a[NR] = $1 + 0 }
        END {
            if (NR == 0) { printf "null null null\n"; exit }
            if (NR % 2 == 1) med = a[(NR + 1) / 2];
            else med = (a[NR / 2] + a[NR / 2 + 1]) / 2.0;
            printf "%.3f %.3f %.3f\n", med, a[1], a[NR];
        }
    '
}

log_tail() {
    if [ -s "$1" ]; then
        tail -n 3 "$1" | tr '\n' ' ' | tr -s '[:space:]' ' '
    fi
}

# Emit one row. Execution errors go to $ERRORS_FILE; parity mismatches go to $PARITY_FAILS_FILE.
emit_row() {
    er_name=$1; er_tool=$2; er_pkg=$3; er_kind=$4; er_status=$5
    er_runs=$6; er_wfile=$7
    er_passed=$8; er_exec=$9
    shift 9
    er_cached=$1; er_failed=$2; er_refused=$3
    er_rss=$4; er_chk=$5; er_emit=$6; er_lnk=$7; er_tr=$8; er_sel=$9
    shift 9
    er_disp=$1; er_err=${2:-}
    er_pst=${PR_STATUS:-skipped}
    er_perr=${PR_ERR:-}
    er_hmode=null
    case ${PR_HOME_MODE:-} in
        fresh | warm) er_hmode=$(jq -Rn --arg s "$PR_HOME_MODE" '$s') ;;
    esac
    er_stages=${PR_STAGES_JSON:-}
    if [ -z "$er_stages" ] || ! printf '%s' "$er_stages" | jq -e 'type == "object"' >/dev/null 2>&1; then
        er_stages='{}'
    fi
    er_ddecl=${PR_DEV_DECLINES_JSON:-}
    if [ -z "$er_ddecl" ] || ! printf '%s' "$er_ddecl" | jq -e 'type == "object"' >/dev/null 2>&1; then
        er_ddecl=null
    fi

    read -r er_med er_min er_max <<STAT
$(stats_wall "$er_wfile")
STAT
    er_samples=
    if [ -s "$er_wfile" ]; then
        er_samples=$(LC_ALL=C awk '{printf "%s%s", (NR>1?",":""), $1}' "$er_wfile")
    fi

    jq -cn \
        --arg name "$er_name" \
        --arg tool "$er_tool" \
        --arg pkg "$er_pkg" \
        --arg kind "$er_kind" \
        --arg status "$er_status" \
        --arg err "$er_err" \
        --arg pst "$er_pst" \
        --arg perr "$er_perr" \
        --argjson runs "$er_runs" \
        --argjson med "$er_med" \
        --argjson min "$er_min" \
        --argjson max "$er_max" \
        --argjson rss "$er_rss" \
        --argjson chk "$er_chk" \
        --argjson emit "$er_emit" \
        --argjson lnk "$er_lnk" \
        --argjson tr "$er_tr" \
        --argjson sel "$er_sel" \
        --argjson disp "$er_disp" \
        --argjson passed "$er_passed" \
        --argjson executed "$er_exec" \
        --argjson cached "$er_cached" \
        --argjson failed "$er_failed" \
        --argjson refused "$er_refused" \
        --argjson samples "[$er_samples]" \
        --argjson hmode "$er_hmode" \
        --argjson stages "$er_stages" \
        --argjson ddecl "$er_ddecl" \
        '{
            name: $name, tool: $tool, package: $pkg, kind: $kind, status: $status,
            runs: $runs, median_ms: $med, min_ms: $min, max_ms: $max,
            peak_rss_mib: $rss,
            profile_status: $pst,
            home_mode: $hmode,
            phases_ms: ({ check: $chk, emit: $emit, link: $lnk, test_run: $tr, select: $sel, dispatch: $disp } + $stages),
            counts: { passed: $passed, executed: $executed, cached: $cached, failed: $failed, refused: $refused },
            samples_ms: $samples
        } + (if $err != "" then { error: $err } else {} end)
          + (if $perr != "" then { profile_error: $perr } else {} end)
          + (if $ddecl != null then { dev_declines: $ddecl } else {} end)' >>"$ROWS_FILE"

    if [ "$er_status" = "parity_failed" ]; then
        jq -cn --arg name "$er_name" --arg err "$er_err" '{ case: $name, error: $err }' >>"$PARITY_FAILS_FILE"
    elif [ "$er_status" = "error" ]; then
        jq -cn --arg name "$er_name" --arg err "$er_err" '{ case: $name, error: $err }' >>"$ERRORS_FILE"
    fi
}

min_passed_for() {
    case $1 in
        toml) printf '60\n' ;;
        bwc)  printf '50\n' ;;
        bsed) printf '400\n' ;;
        bjq)  printf '500\n' ;;
        batch12) printf '12\n' ;;
    esac
}

# Validate Blood summary counts against mode contract. Sets CHECK_ERR on failure.
check_blood_counts() {
    cb_pkg=$1; cb_mode=$2
    CHECK_ERR=
    if [ "$P_LISTED" -ne 0 ] || [ "$P_FAILED" -ne 0 ] || [ "$P_REFUSED" -ne 0 ]; then
        CHECK_ERR="listed=$P_LISTED failed=$P_FAILED refused=$P_REFUSED passed=$P_PASSED"
        return 1
    fi
    if [ "$((P_EXECUTED + P_CACHED))" -ne "$P_PASSED" ]; then
        CHECK_ERR="executed($P_EXECUTED)+cached($P_CACHED) != passed($P_PASSED)"
        return 1
    fi
    case $cb_mode in
        edit-1)
            if [ "$P_PASSED" -ne 1 ] || [ "$P_EXECUTED" -ne 1 ] || [ "$P_CACHED" -ne 0 ]; then
                CHECK_ERR="edit-1 expected 1/1/0, got $P_PASSED/$P_EXECUTED/$P_CACHED"
                return 1
            fi
            ;;
        edit-ws)
            if [ "$P_PASSED" -ne 1 ] || [ "$P_EXECUTED" -ne 0 ] || [ "$P_CACHED" -ne 1 ]; then
                CHECK_ERR="edit-ws expected 1/0/1, got $P_PASSED/$P_EXECUTED/$P_CACHED"
                return 1
            fi
            ;;
        cold-noload | cold-load)
            cb_min=$(min_passed_for "$cb_pkg")
            if [ "$P_PASSED" -lt "$cb_min" ] || [ "$P_EXECUTED" -ne "$P_PASSED" ] || [ "$P_CACHED" -ne 0 ]; then
                CHECK_ERR="cold expected >=$cb_min all executed, got $P_PASSED/$P_EXECUTED/$P_CACHED"
                return 1
            fi
            ;;
        warm-load)
            cb_min=$(min_passed_for "$cb_pkg")
            if [ "$P_PASSED" -lt "$cb_min" ]; then
                CHECK_ERR="warm expected passed>=$cb_min, got $P_PASSED"
                return 1
            fi
            if [ "$P_EXECUTED" -ne 0 ]; then
                case $cb_pkg in
                    toml)
                        CHECK_ERR="toml-warm expected executed=0, got $P_PASSED/$P_EXECUTED/$P_CACHED"
                        return 1
                        ;;
                    batch12)
                        CHECK_ERR="batch-12-warm expected executed=0, got $P_PASSED/$P_EXECUTED/$P_CACHED"
                        return 1
                        ;;
                esac
            fi
            ;;
        warm-noload)
            cb_min=$(min_passed_for "$cb_pkg")
            if [ "$P_PASSED" -lt "$cb_min" ]; then
                CHECK_ERR="warm-noload expected passed>=$cb_min, got $P_PASSED"
                return 1
            fi
            ;;
    esac
    return 0
}

run_blood_case() {
    rc_id=$1; rc_pkg=$2; rc_mode=$3
    rc_wfile=$WORK/stats/$rc_id.wall
    : >"$rc_wfile"
    stage_pkg "$rc_pkg"
    rc_base=$WORK/bases/$rc_pkg.base
    rc_label=$(pkg_label_for "$rc_pkg")
    rc_status=ok; rc_err=; rc_done=0
    rc_exp_passed=; rc_exp_exec=; rc_exp_cached=; rc_prev_off=-1
    rc_passed=null; rc_exec=null; rc_cached=null; rc_failed=null; rc_refused=null
    reset_profile_metrics

    rc_sws=$WORK/ws/$rc_id-shared; rc_sdb=$WORK/db/$rc_id-shared; rc_shm=$WORK/h/$rc_id-shared
    case $rc_mode in
        warm-noload)
            clone_ws "$rc_pkg" "$rc_sws"; safe_rm "$rc_sdb"; safe_rm "$rc_shm"
            STEP_ID=$((STEP_ID + 1)); rc_plog=$WORK/logs/prime-$STEP_ID.log
            run_blood "$rc_sws" "$rc_sdb" "$rc_plog" "$rc_shm" test
            if [ "$LAST_RC" -ne 0 ]; then
                rc_status=error; rc_err="prime exited $LAST_RC: $(log_tail "$rc_plog")"
            elif ! parse_blood_summary "$rc_plog"; then
                rc_status=parity_failed; rc_err="prime missing summary: $(log_tail "$rc_plog")"
            elif ! check_blood_counts "$rc_pkg" "cold-noload"; then
                rc_status=parity_failed; rc_err="prime: $CHECK_ERR"
            else
                rc_exp_passed=$P_PASSED
            fi
            ;;
        warm-load | edit-1 | edit-ws)
            clone_ws "$rc_pkg" "$rc_sws"; safe_rm "$rc_sdb"; safe_rm "$rc_shm"
            if [ "$rc_mode" = "edit-1" ] || [ "$rc_mode" = "edit-ws" ]; then
                rc_ef=$(edit_target_for "$rc_pkg" "$rc_sws")
                write_probe "$rc_base" "$rc_ef" 1000
                rc_prev_off=$(probe_byte_offset "$rc_ef")
            fi
            STEP_ID=$((STEP_ID + 1)); rc_llog=$WORK/logs/load-$STEP_ID.log
            run_blood "$rc_sws" "$rc_sdb" "$rc_llog" "$rc_shm" load .
            if [ "$LAST_RC" -ne 0 ]; then
                rc_status=error; rc_err="prime load exited $LAST_RC: $(log_tail "$rc_llog")"
            else
                STEP_ID=$((STEP_ID + 1)); rc_plog=$WORK/logs/prime-$STEP_ID.log
                if [ "$rc_mode" = "edit-1" ] || [ "$rc_mode" = "edit-ws" ]; then
                    run_blood "$rc_sws" "$rc_sdb" "$rc_plog" "$rc_shm" test -k blood_bench_probe
                    rc_pmode=edit-1
                else
                    run_blood "$rc_sws" "$rc_sdb" "$rc_plog" "$rc_shm" test
                    rc_pmode=cold-load
                fi
                if [ "$LAST_RC" -ne 0 ]; then
                    rc_status=error; rc_err="prime test exited $LAST_RC: $(log_tail "$rc_plog")"
                elif ! parse_blood_summary "$rc_plog"; then
                    rc_status=parity_failed; rc_err="prime missing summary: $(log_tail "$rc_plog")"
                elif ! check_blood_counts "$rc_pkg" "$rc_pmode"; then
                    rc_status=parity_failed; rc_err="prime: $CHECK_ERR"
                else
                    rc_exp_passed=$P_PASSED
                fi
            fi
            ;;
    esac

    # Timed runs: NO --self-profile (pure uninstrumented wall clock).
    if [ "$rc_status" = "ok" ]; then
        rc_i=1
        while [ "$rc_i" -le "$RUNS" ]; do
            STEP_ID=$((STEP_ID + 1))
            rc_log=$WORK/logs/$rc_id-$rc_i.log
            rc_active_log=$rc_log
            case $rc_mode in
                cold-noload)
                    rc_ws=$WORK/ws/$rc_id-$rc_i; rc_db=$WORK/db/$rc_id-$rc_i
                    if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then
                        rc_hm=$SHARED_WARM_HOME
                    else
                        rc_hm=$WORK/h/$rc_id-$rc_i; safe_rm "$rc_hm"
                    fi
                    clone_ws "$rc_pkg" "$rc_ws"; safe_rm "$rc_db"
                    run_blood "$rc_ws" "$rc_db" "$rc_log" "$rc_hm" test
                    safe_rm "$rc_ws"; safe_rm "$rc_db"
                    [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ] || safe_rm "$rc_hm"
                    ;;
                cold-load)
                    rc_ws=$WORK/ws/$rc_id-$rc_i; rc_db=$WORK/db/$rc_id-$rc_i
                    if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then
                        rc_hm=$SHARED_WARM_HOME
                    else
                        rc_hm=$WORK/h/$rc_id-$rc_i; safe_rm "$rc_hm"
                    fi
                    clone_ws "$rc_pkg" "$rc_ws"; safe_rm "$rc_db"
                    rc_cllog=$WORK/logs/cload-$STEP_ID.log
                    run_blood "$rc_ws" "$rc_db" "$rc_cllog" "$rc_hm" load .
                    if [ "$LAST_RC" -ne 0 ]; then
                        rc_active_log=$rc_cllog
                    else
                        run_blood "$rc_ws" "$rc_db" "$rc_log" "$rc_hm" test
                    fi
                    safe_rm "$rc_ws"; safe_rm "$rc_db"
                    [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ] || safe_rm "$rc_hm"
                    ;;
                warm-noload | warm-load)
                    run_blood "$rc_sws" "$rc_sdb" "$rc_log" "$rc_shm" test
                    ;;
                edit-1)
                    EDIT_SEQ=$((EDIT_SEQ + 1))
                    write_probe "$rc_base" "$(edit_target_for "$rc_pkg" "$rc_sws")" "$EDIT_SEQ"
                    run_blood "$rc_sws" "$rc_sdb" "$rc_log" "$rc_shm" test -k blood_bench_probe
                    ;;
                edit-ws)
                    EDIT_SEQ=$((EDIT_SEQ + 1))
                    rc_ef=$(edit_target_for "$rc_pkg" "$rc_sws")
                    write_probe "$rc_base" "$rc_ef" 1000 "$(ws_comment_for "$EDIT_SEQ")"
                    rc_new_off=$(probe_byte_offset "$rc_ef")
                    if [ "$rc_new_off" -le 0 ] || [ "$rc_new_off" -eq "$rc_prev_off" ]; then
                        rc_status=error; rc_err="run $rc_i edit-ws failed to shift probe byte offset ($rc_prev_off -> $rc_new_off)"
                        break
                    fi
                    rc_prev_off=$rc_new_off
                    run_blood "$rc_sws" "$rc_sdb" "$rc_log" "$rc_shm" test -k blood_bench_probe
                    ;;
            esac

            if [ "$LAST_RC" -ne 0 ]; then
                rc_status=error; rc_err="run $rc_i exited $LAST_RC: $(log_tail "$rc_active_log")"
                break
            fi
            if [ -z "$LAST_MS" ]; then
                rc_status=error; rc_err="run $rc_i invalid/negative clock sample"
                break
            fi
            if ! parse_blood_summary "$rc_log"; then
                rc_status=parity_failed; rc_err="run $rc_i missing summary: $(log_tail "$rc_log")"
                break
            fi
            rc_passed=$P_PASSED; rc_exec=$P_EXECUTED; rc_cached=$P_CACHED
            rc_failed=$P_FAILED; rc_refused=$P_REFUSED
            if ! check_blood_counts "$rc_pkg" "$rc_mode"; then
                rc_status=parity_failed; rc_err="run $rc_i: $CHECK_ERR"
                break
            fi
            if [ -z "$rc_exp_passed" ]; then
                rc_exp_passed=$P_PASSED
            elif [ "$P_PASSED" -ne "$rc_exp_passed" ]; then
                rc_status=parity_failed; rc_err="run $rc_i passed count drifted ($rc_exp_passed -> $P_PASSED)"
                break
            fi
            if [ -z "$rc_exp_exec" ]; then
                rc_exp_exec=$P_EXECUTED; rc_exp_cached=$P_CACHED
            elif [ "$P_EXECUTED" -ne "$rc_exp_exec" ] || [ "$P_CACHED" -ne "$rc_exp_cached" ]; then
                rc_status=parity_failed; rc_err="run $rc_i executed/cached split drifted ($rc_exp_exec/$rc_exp_cached -> $P_EXECUTED/$P_CACHED)"
                break
            fi
            printf '%s\n' "$LAST_MS" >>"$rc_wfile"
            rc_done=$((rc_done + 1))
            rc_i=$((rc_i + 1))
        done
    fi

    # Separate UNTIMED profile probe for RSS + phase breakdown; verify exit status and counts match.
    if [ "$rc_status" = "ok" ]; then
        STEP_ID=$((STEP_ID + 1))
        rc_prof=$WORK/logs/prof-$rc_id.log
        rc_pload_ok=1
        case $rc_mode in
            cold-noload)
                rc_ws=$WORK/ws/$rc_id-p; rc_db=$WORK/db/$rc_id-p
                if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then
                    rc_hm=$SHARED_WARM_HOME
                else
                    rc_hm=$WORK/h/$rc_id-p; safe_rm "$rc_hm"
                fi
                clone_ws "$rc_pkg" "$rc_ws"; safe_rm "$rc_db"
                run_profile_probe "$rc_ws" "$rc_db" "$rc_prof" "$rc_hm" --self-profile test
                safe_rm "$rc_ws"; safe_rm "$rc_db"
                [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ] || safe_rm "$rc_hm"
                ;;
            cold-load)
                rc_ws=$WORK/ws/$rc_id-p; rc_db=$WORK/db/$rc_id-p
                if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then
                    rc_hm=$SHARED_WARM_HOME
                else
                    rc_hm=$WORK/h/$rc_id-p; safe_rm "$rc_hm"
                fi
                rc_pllog=$WORK/logs/pload-$STEP_ID.log
                clone_ws "$rc_pkg" "$rc_ws"; safe_rm "$rc_db"
                run_blood "$rc_ws" "$rc_db" "$rc_pllog" "$rc_hm" load .
                if [ "$LAST_RC" -eq 0 ]; then
                    run_profile_probe "$rc_ws" "$rc_db" "$rc_prof" "$rc_hm" --self-profile test
                else
                    rc_pload_ok=0
                    reset_profile_metrics
                    PR_STATUS=error
                    PR_ERR="profile probe load exited $LAST_RC: $(log_tail "$rc_pllog")"
                fi
                safe_rm "$rc_ws"; safe_rm "$rc_db"
                [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ] || safe_rm "$rc_hm"
                ;;
            warm-noload | warm-load)
                run_profile_probe "$rc_sws" "$rc_sdb" "$rc_prof" "$rc_shm" --self-profile test
                ;;
            edit-1)
                EDIT_SEQ=$((EDIT_SEQ + 1))
                write_probe "$rc_base" "$(edit_target_for "$rc_pkg" "$rc_sws")" "$EDIT_SEQ"
                run_profile_probe "$rc_sws" "$rc_sdb" "$rc_prof" "$rc_shm" --self-profile test -k blood_bench_probe
                ;;
            edit-ws)
                EDIT_SEQ=$((EDIT_SEQ + 1))
                write_probe "$rc_base" "$(edit_target_for "$rc_pkg" "$rc_sws")" 1000 "$(ws_comment_for "$EDIT_SEQ")"
                run_profile_probe "$rc_sws" "$rc_sdb" "$rc_prof" "$rc_shm" --self-profile test -k blood_bench_probe
                ;;
        esac
        if [ "$rc_pload_ok" -eq 1 ]; then
            verify_and_parse_profile "$rc_prof" "$LAST_RC" "$rc_passed" "$rc_exec" "$rc_cached" || true
        fi
        if [ "$PR_STATUS" != "ok" ]; then
            rc_status=$PR_STATUS
            rc_err=$PR_ERR
        fi
    fi

    case $rc_mode in
        cold-noload | cold-load)
            if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then PR_HOME_MODE=warm; else PR_HOME_MODE=fresh; fi
            ;;
        warm-noload | warm-load | edit-1 | edit-ws)
            PR_HOME_MODE=warm
            ;;
        *) PR_HOME_MODE=fresh ;;
    esac
    safe_rm "$rc_sws"; safe_rm "$rc_sdb"; safe_rm "$rc_shm"
    emit_row "$rc_id" "blood" "$rc_label" "$rc_mode" "$rc_status" "$rc_done" "$rc_wfile" \
        "$rc_passed" "$rc_exec" "$rc_cached" "$rc_failed" "$rc_refused" \
        "$PR_RSS" "$PR_CHECK" "$PR_EMIT" "$PR_LINK" "$PR_TEST_RUN" "$PR_SELECT" "$PR_DISPATCH" "$rc_err"
}

# ------------------------------------------------------------------ Head-to-head rivals (51 pure tests)
# Uses independent precomputed LCG expected constants (no tautologies!).

gen_rival_blood() {
    gb_dir=$1; mkdir -p -- "$gb_dir"
    cat >"$gb_dir/package.blood" <<'PKG'
Package {
    name: "rbench"
    src: "."
}
PKG
    cat >"$gb_dir/lib.blood" <<'LIB'
namespace rbench;

pub fn lcg_step(x: u64) -> u64 { (x * 1664525u64 + 1013904223u64) % 65536u64 }
pub fn lcg_n(seed: u64, n: u64) -> u64 {
    let v: u64 = seed % 65536u64
    let i: u64 = 0u64
    while i < n { v = lcg_step(v); i = i + 1u64 }
    v
}
pub fn tri(n: u64) -> u64 { (n * (n + 1u64)) / 2u64 }
pub fn mix2(a: u64, b: u64) -> u64 { (a * 31u64 + b * 17u64) % 65536u64 }
pub fn fold_sum(seed: u64) -> u64 { mix2(lcg_n(seed, 64u64), tri(seed + 10u64)) }
LIB
    {
        printf 'namespace rbench;\n\n'
        gb_i=1
        while [ "$gb_i" -le 50 ]; do
            gb_e=$(lcg_expected "$gb_i")
            printf 'test "case_%02d" { assert fold_sum(%du64) == %su64 }\n' "$gb_i" "$gb_i" "$gb_e"
            gb_i=$((gb_i + 1))
        done
    } >"$WORK/bases/rival-blood.base"
    write_rival_probe_blood "$gb_dir/lib_tests.blood" 1000
}

write_rival_probe_blood() {
    wb_e=$(lcg_expected "$2")
    wb_t=$(mktemp "${WORK}/tmp/rp.XXXXXX")
    { cat -- "$WORK/bases/rival-blood.base"; printf 'test "blood_bench_probe" { assert fold_sum(%su64) == %su64 }\n' "$2" "$wb_e"; } >"$wb_t"
    mv -f -- "$wb_t" "$1"
}

gen_rival_rust() {
    gr_dir=$1; mkdir -p -- "$gr_dir/src"
    cat >"$gr_dir/Cargo.toml" <<'TOML'
[package]
name = "rbench"
version = "0.1.0"
edition = "2021"
TOML
    cat >"$gr_dir/src/lib.rs" <<'RS'
pub fn lcg_step(x: u64) -> u64 { (x * 1664525 + 1013904223) % 65536 }
pub fn lcg_n(seed: u64, n: u64) -> u64 {
    let mut v = seed % 65536;
    for _ in 0..n { v = lcg_step(v); }
    v
}
pub fn tri(n: u64) -> u64 { (n * (n + 1)) / 2 }
pub fn mix2(a: u64, b: u64) -> u64 { (a * 31 + b * 17) % 65536 }
pub fn fold_sum(seed: u64) -> u64 { mix2(lcg_n(seed, 64), tri(seed + 10)) }
#[cfg(test)] mod tests { include!("cases.rs"); }
RS
    {
        printf 'use super::*;\n'
        gr_i=1
        while [ "$gr_i" -le 50 ]; do
            gr_e=$(lcg_expected "$gr_i")
            printf '#[test] fn case_%02d() { assert_eq!(fold_sum(%d), %s); }\n' "$gr_i" "$gr_i" "$gr_e"
            gr_i=$((gr_i + 1))
        done
    } >"$WORK/bases/rival-cargo.base"
    write_rival_probe_rust "$gr_dir/src/cases.rs" 1000
}

write_rival_probe_rust() {
    wr_e=$(lcg_expected "$2")
    wr_t=$(mktemp "${WORK}/tmp/rp.XXXXXX")
    { cat -- "$WORK/bases/rival-cargo.base"; printf '#[test] fn blood_bench_probe() { assert_eq!(fold_sum(%s), %s); }\n' "$2" "$wr_e"; } >"$wr_t"
    mv -f -- "$wr_t" "$1"
}

gen_rival_go() {
    gg_dir=$1; mkdir -p -- "$gg_dir"
    printf 'module rbench\n\ngo 1.21\n' >"$gg_dir/go.mod"
    cat >"$gg_dir/bench.go" <<'GO'
package rbench
func LcgStep(x uint64) uint64 { return (x*1664525 + 1013904223) % 65536 }
func LcgN(seed, n uint64) uint64 {
	v := seed % 65536
	for i := uint64(0); i < n; i++ { v = LcgStep(v) }
	return v
}
func Tri(n uint64) uint64 { return (n * (n + 1)) / 2 }
func Mix2(a, b uint64) uint64 { return (a*31 + b*17) % 65536 }
func FoldSum(seed uint64) uint64 { return Mix2(LcgN(seed, 64), Tri(seed+10)) }
GO
    {
        printf 'package rbench\nimport "testing"\n'
        gg_i=1
        while [ "$gg_i" -le 50 ]; do
            gg_e=$(lcg_expected "$gg_i")
            printf 'func TestCase%02d(t *testing.T) { if FoldSum(%d) != %s { t.Fatal("bad") } }\n' "$gg_i" "$gg_i" "$gg_e"
            gg_i=$((gg_i + 1))
        done
    } >"$gg_dir/bench_test.go"
    write_rival_probe_go "$gg_dir/probe_test.go" 1000
}

write_rival_probe_go() {
    wg_e=$(lcg_expected "$2")
    wg_t=$(mktemp "${WORK}/tmp/rp.XXXXXX")
    printf 'package rbench\nimport "testing"\nfunc TestBloodBenchProbe(t *testing.T) { if FoldSum(%s) != %s { t.Fatal("bad") } }\n' "$2" "$wg_e" >"$wg_t"
    mv -f -- "$wg_t" "$1"
}

gen_rival_zig() {
    gz_dir=$1; mkdir -p -- "$gz_dir"
    {
        cat <<'ZIG'
const std = @import("std");
fn lcgStep(x: u64) u64 { return (x * 1664525 + 1013904223) % 65536; }
fn lcgN(seed: u64, n: u64) u64 {
    var v: u64 = seed % 65536;
    var i: u64 = 0;
    while (i < n) : (i += 1) v = lcgStep(v);
    return v;
}
fn tri(n: u64) u64 { return (n * (n + 1)) / 2; }
fn mix2(a: u64, b: u64) u64 { return (a * 31 + b * 17) % 65536; }
fn foldSum(seed: u64) u64 { return mix2(lcgN(seed, 64), tri(seed + 10)); }
ZIG
        gz_i=1
        while [ "$gz_i" -le 50 ]; do
            gz_e=$(lcg_expected "$gz_i")
            printf 'test "case_%02d" { try std.testing.expectEqual(@as(u64, %s), foldSum(%d)); }\n' "$gz_i" "$gz_e" "$gz_i"
            gz_i=$((gz_i + 1))
        done
    } >"$WORK/bases/rival-zig.base"
    write_rival_probe_zig "$gz_dir/lib.zig" 1000
}

write_rival_probe_zig() {
    wz_e=$(lcg_expected "$2")
    wz_t=$(mktemp "${WORK}/tmp/rp.XXXXXX")
    { cat -- "$WORK/bases/rival-zig.base"; printf 'test "blood_bench_probe" { try std.testing.expectEqual(@as(u64, %s), foldSum(%s)); }\n' "$wz_e" "$2"; } >"$wz_t"
    mv -f -- "$wz_t" "$1"
}

gen_rival_bun() {
    gn_dir=$1; mkdir -p -- "$gn_dir"
    {
        cat <<'JS'
import { test, expect } from "bun:test";
const lcgStep = (x) => (x * 1664525 + 1013904223) % 65536;
const lcgN = (seed, n) => { let v = seed % 65536; for (let i = 0; i < n; i++) v = lcgStep(v); return v; };
const tri = (n) => (n * (n + 1)) / 2;
const mix2 = (a, b) => (a * 31 + b * 17) % 65536;
const foldSum = (seed) => mix2(lcgN(seed, 64), tri(seed + 10));
JS
        gn_i=1
        while [ "$gn_i" -le 50 ]; do
            gn_e=$(lcg_expected "$gn_i")
            printf 'test("case_%02d", () => { expect(foldSum(%d)).toBe(%s); });\n' "$gn_i" "$gn_i" "$gn_e"
            gn_i=$((gn_i + 1))
        done
    } >"$WORK/bases/rival-bun.base"
    write_rival_probe_bun "$gn_dir/lib.test.js" 1000
}

write_rival_probe_bun() {
    wn_e=$(lcg_expected "$2")
    wn_t=$(mktemp "${WORK}/tmp/rp.XXXXXX")
    { cat -- "$WORK/bases/rival-bun.base"; printf 'test("blood_bench_probe", () => { expect(foldSum(%s)).toBe(%s); });\n' "$2" "$wn_e"; } >"$wn_t"
    mv -f -- "$wn_t" "$1"
}

# Symmetric rival execution with isolated HOME/TMPDIR and scrubbed tool overrides.
run_rival_cmd() {
    rrc_cwd=$1; rrc_log=$2; rrc_home=$3
    shift 3
    mkdir -p -- "$rrc_home/.cache" "$rrc_home/tmp"
    rrc_tfile=$WORK/tmp/rt-$STEP_ID.txt
    rm -f -- "$rrc_tfile"
    LAST_RC=0
    (
        cd -- "$rrc_cwd" || exit 2
        while IFS= read -r rrc_v; do
            [ -n "$rrc_v" ] && unset "$rrc_v"
        done <"$SCRUB_RIVAL_FILE"
        if [ "$RECORD_DEV_STATS" -eq 1 ]; then
            unset BLOOD_DEV_STATS 2>/dev/null || true
        fi
        PATH=$ORIG_PATH
        HOME=$rrc_home
        TMPDIR=$rrc_home/tmp
        XDG_CACHE_HOME=$rrc_home/.cache
        RUSTUP_HOME=$ORIG_RUSTUP_HOME
        CARGO_HOME=$ORIG_CARGO_HOME
        GOTOOLCHAIN=local
        GOPROXY=off
        export PATH HOME TMPDIR XDG_CACHE_HOME RUSTUP_HOME CARGO_HOME GOTOOLCHAIN GOPROXY
        if [ -n "$ORIG_GOROOT" ]; then GOROOT=$ORIG_GOROOT; export GOROOT; fi
        if [ -n "$CARGO_JOBS" ]; then CARGO_BUILD_JOBS=$CARGO_JOBS; export CARGO_BUILD_JOBS; fi
        if [ "$CLOCK_MODE" = "perl_mono" ]; then
            exec perl "$TIMER_PL" "$rrc_tfile" "$TIMEOUT_SEC" "$@" >"$rrc_log" 2>&1
        fi
        rrc_t0=$(now_ns)
        rrc_rc=0
        (exec_with_timeout "$@") >"$rrc_log" 2>&1 || rrc_rc=$?
        rrc_t1=$(now_ns)
        printf '%s %s\n' "$rrc_t0" "$rrc_t1" >"$rrc_tfile"
        exit "$rrc_rc"
    ) || LAST_RC=$?
    read_elapsed_ms "$rrc_tfile"
}

# Parse actual rival test counts. Sets RV_PASSED, RV_EXEC, RV_CACHED, RV_FAILED.
parse_rival_log() {
    prl_tool=$1; prl_log=$2; prl_want=$3; prl_probe=${4:-}; prl_allow_cached=${5:-0}
    RV_PASSED=null; RV_EXEC=null; RV_CACHED=null; RV_FAILED=null
    CHECK_ERR=
    case $prl_tool in
        cargo)
            prl_o=$(LC_ALL=C awk '
                /^test result: (ok|FAILED)\. [0-9]+ passed; [0-9]+ failed;/ {
                    n++; p=$4+0; f=$6+0;
                }
                END { if (n == 1) printf "%d %d\n", p, f; else exit 1 }
            ' "$prl_log") || { CHECK_ERR="missing/ambiguous cargo summary"; return 1; }
            read -r RV_PASSED RV_FAILED <<EOF
$prl_o
EOF
            RV_EXEC=$RV_PASSED; RV_CACHED=0
            if [ -n "$prl_probe" ] && ! grep -Fq "test tests::blood_bench_probe ... ok" "$prl_log"; then
                CHECK_ERR="cargo did not run blood_bench_probe"; return 1
            fi
            ;;
        go)
            prl_o=$(jq -rs --arg probe "$prl_probe" '
                ([.[] | select(.Test != null and .Action == "pass")] | length) as $tp
                | ([.[] | select(.Test != null and .Action == "fail")] | length) as $tf
                | ([.[] | select(.Test == null and ((.Action == "pass" and .Cached == true) or (.Action == "output" and ((.Output // "") | test("^ok\\s+.*\\(cached\\)")))))] | length) as $cached
                | ([.[] | select(.Test == null and .Action == "fail")] | length) as $pf
                | ($probe == "" or any(.[]?; .Test == $probe and .Action == "pass")) as $hasp
                | "\($tp) \($tf + $pf) \($cached) \($hasp)"
            ' "$prl_log" 2>/dev/null) || { CHECK_ERR="invalid go test -json output"; return 1; }
            read -r prl_tp prl_tf prl_ca prl_hp <<EOF
$prl_o
EOF
            RV_FAILED=$prl_tf
            RV_PASSED=$prl_tp
            if [ "$prl_ca" -ge 1 ]; then
                if [ "$prl_allow_cached" -ne 1 ]; then
                    CHECK_ERR="go unexpectedly returned cached result"; return 1
                fi
                RV_EXEC=0; RV_CACHED=$prl_tp
            else
                RV_EXEC=$prl_tp; RV_CACHED=0
            fi
            if [ "$prl_hp" != "true" ]; then
                CHECK_ERR="go did not report passing $prl_probe"; return 1
            fi
            ;;
        zig)
            prl_o=$(LC_ALL=C awk '
                /^All [0-9]+ tests passed\.$/ { n++; p=$2+0; f=0 }
                /^[0-9]+ passed; [0-9]+ skipped; [0-9]+ failed\./ { n++; p=$1+0; f=$5+0 }
                END { if (n >= 1) printf "%d %d\n", p, f; else exit 1 }
            ' "$prl_log") || { CHECK_ERR="missing zig test summary"; return 1; }
            read -r RV_PASSED RV_FAILED <<EOF
$prl_o
EOF
            RV_EXEC=$RV_PASSED; RV_CACHED=0
            ;;
        bun)
            prl_o=$(LC_ALL=C awk '
                BEGIN { p=-1; f=-1 }
                { gsub(/\033\[[0-9;]*[A-Za-z]/, "") }
                /^[ \t]*[0-9]+[ \t]+pass$/ { p = $1 + 0 }
                /^[ \t]*[0-9]+[ \t]+fail$/ { f = $1 + 0 }
                END { if (p >= 0 && f >= 0) printf "%d %d\n", p, f; else exit 1 }
            ' "$prl_log") || { CHECK_ERR="missing bun test summary"; return 1; }
            read -r RV_PASSED RV_FAILED <<EOF
$prl_o
EOF
            RV_EXEC=$RV_PASSED; RV_CACHED=0
            ;;
    esac
    if [ "$RV_FAILED" -ne 0 ] || [ "$RV_PASSED" -ne "$prl_want" ]; then
        CHECK_ERR="$prl_tool expected passed=$prl_want failed=0, got passed=$RV_PASSED failed=$RV_FAILED"
        return 1
    fi
    return 0
}

probe_rival_version() {
    prv_name=$1
    PRV_STATE=absent; PRV_VER=
    command -v "$prv_name" >/dev/null 2>&1 || return 1
    PRV_STATE=broken
    prv_tsec=$(probe_timeout_sec)
    prv_out=$WORK/tmp/prv-$prv_name.out
    rm -f -- "$prv_out"
    prv_rc=0
    case $prv_name in
        cargo) (run_bounded "$prv_tsec" cargo --version) >"$prv_out" 2>/dev/null || prv_rc=$? ;;
        go)    (run_bounded "$prv_tsec" env GOTOOLCHAIN=local go version) >"$prv_out" 2>/dev/null || prv_rc=$? ;;
        zig)   (run_bounded "$prv_tsec" zig version) >"$prv_out" 2>/dev/null || prv_rc=$? ;;
        bun)   (run_bounded "$prv_tsec" bun --version) >"$prv_out" 2>/dev/null || prv_rc=$? ;;
    esac
    if [ "$prv_rc" -eq 0 ] && [ -s "$prv_out" ]; then
        IFS= read -r PRV_VER <"$prv_out" || true
    fi
    rm -f -- "$prv_out"
    if [ "$prv_rc" -eq 0 ] && [ -n "$PRV_VER" ]; then
        PRV_STATE=ok
        return 0
    fi
    return 1
}

run_blood_rival_pair() {
    rbp_tag=$1     # "" (raw, primed with `blood test`) | "postload-" (primed with `blood load .` + `blood test`)
    rbp_do_load=$2 # 0 | 1

    # Prime a dedicated fresh workspace/DB per mode so `edit` is never influenced by `RUNS` warm
    # iterations or the post-warm `--self-profile` probe.
    for rb_kind in warm edit; do
        rb_rname="rival-50-${rb_kind}-${rbp_tag}blood"
        rb_wf=$WORK/stats/$rb_rname.wall; : >"$rb_wf"
        rb_st=ok; rb_err=; rb_done=0
        rb_pa=null; rb_ex=null; rb_ca=null; rb_fa=null; rb_rf=null
        reset_profile_metrics
        rb_w=$WORK/rws/blood-${rbp_tag}${rb_kind}; rb_d=$WORK/rdb/blood-${rbp_tag}${rb_kind}; rb_h=$WORK/rh/blood-${rbp_tag}${rb_kind}
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"; cp -R -- "$WORK/rsrc/blood" "$rb_w"
        if [ "$rbp_do_load" -eq 1 ]; then
            STEP_ID=$((STEP_ID + 1))
            rb_llog=$WORK/logs/rv-bload-$STEP_ID.log
            run_blood "$rb_w" "$rb_d" "$rb_llog" "$rb_h" load .
            if [ "$LAST_RC" -ne 0 ]; then
                rb_st=error; rb_err="load rc=$LAST_RC: $(log_tail "$rb_llog")"
            fi
        fi
        if [ "$rb_st" = "ok" ]; then
            STEP_ID=$((STEP_ID + 1))
            rb_prlog=$WORK/logs/rv-bprime-$STEP_ID.log
            run_blood "$rb_w" "$rb_d" "$rb_prlog" "$rb_h" test
            if [ "$LAST_RC" -ne 0 ]; then
                rb_st=error; rb_err="prime rc=$LAST_RC: $(log_tail "$rb_prlog")"
            elif ! parse_blood_summary "$rb_prlog"; then
                rb_st=parity_failed; rb_err="prime missing summary: $(log_tail "$rb_prlog")"
            elif [ "$P_LISTED" -ne 0 ] || [ "$P_PASSED" -ne 51 ] || [ "$P_EXECUTED" -ne 51 ] || [ "$P_CACHED" -ne 0 ] || [ "$P_FAILED" -ne 0 ] || [ "$P_REFUSED" -ne 0 ]; then
                rb_pa=$P_PASSED; rb_ex=$P_EXECUTED; rb_ca=$P_CACHED; rb_fa=$P_FAILED; rb_rf=$P_REFUSED
                rb_st=parity_failed; rb_err="prime expected 51/51/0 (listed=0 failed=0 refused=0), got $P_PASSED/$P_EXECUTED/$P_CACHED (listed=$P_LISTED failed=$P_FAILED refused=$P_REFUSED)"
            fi
        fi
        rb_i=1
        while [ "$rb_st" = "ok" ] && [ "$rb_i" -le "$RUNS" ]; do
            STEP_ID=$((STEP_ID + 1)); rb_log=$WORK/logs/rv-$rb_rname-$rb_i.log
            if [ "$rb_kind" = "warm" ]; then
                run_blood "$rb_w" "$rb_d" "$rb_log" "$rb_h" test
                rb_want=51; rb_want_ex=0; rb_want_ca=51
            else
                EDIT_SEQ=$((EDIT_SEQ + 1))
                write_rival_probe_blood "$rb_w/lib_tests.blood" "$EDIT_SEQ"
                run_blood "$rb_w" "$rb_d" "$rb_log" "$rb_h" test -k blood_bench_probe
                rb_want=1; rb_want_ex=1; rb_want_ca=0
            fi
            if [ "$LAST_RC" -ne 0 ]; then rb_st=error; rb_err="rc=$LAST_RC: $(log_tail "$rb_log")"; break; fi
            [ -n "$LAST_MS" ] || { rb_st=error; rb_err="invalid clock sample"; break; }
            if ! parse_blood_summary "$rb_log"; then rb_st=parity_failed; rb_err="missing summary"; break; fi
            rb_pa=$P_PASSED; rb_ex=$P_EXECUTED; rb_ca=$P_CACHED; rb_fa=$P_FAILED; rb_rf=$P_REFUSED
            if [ "$P_LISTED" -ne 0 ] || [ "$P_PASSED" -ne "$rb_want" ] || [ "$P_EXECUTED" -ne "$rb_want_ex" ] || [ "$P_CACHED" -ne "$rb_want_ca" ] || [ "$P_FAILED" -ne 0 ] || [ "$P_REFUSED" -ne 0 ]; then
                rb_st=parity_failed; rb_err="expected $rb_want/$rb_want_ex/$rb_want_ca, got $P_PASSED/$P_EXECUTED/$P_CACHED"; break
            fi
            printf '%s\n' "$LAST_MS" >>"$rb_wf"
            rb_done=$((rb_done + 1)); rb_i=$((rb_i + 1))
        done
        if [ "$rb_st" = "ok" ]; then
            STEP_ID=$((STEP_ID + 1)); rb_plog=$WORK/logs/rv-prof-$rb_rname.log
            if [ "$rb_kind" = "warm" ]; then
                run_profile_probe "$rb_w" "$rb_d" "$rb_plog" "$rb_h" --self-profile test
            else
                EDIT_SEQ=$((EDIT_SEQ + 1)); write_rival_probe_blood "$rb_w/lib_tests.blood" "$EDIT_SEQ"
                run_profile_probe "$rb_w" "$rb_d" "$rb_plog" "$rb_h" --self-profile test -k blood_bench_probe
            fi
            if ! verify_and_parse_profile "$rb_plog" "$LAST_RC" "$rb_pa" "$rb_ex" "$rb_ca"; then
                rb_st=$PR_STATUS; rb_err=$PR_ERR
            fi
        fi
        PR_HOME_MODE=warm
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"
        emit_row "$rb_rname" "blood" "synthetic-51" "rival-$rb_kind" "$rb_st" "$rb_done" "$rb_wf" \
            "$rb_pa" "$rb_ex" "$rb_ca" "$rb_fa" "$rb_rf" \
            "$PR_RSS" "$PR_CHECK" "$PR_EMIT" "$PR_LINK" "$PR_TEST_RUN" "$PR_SELECT" "$PR_DISPATCH" "$rb_err"
    done
}

run_rivals() {
    gen_rival_blood "$WORK/rsrc/blood"

    # Blood cold (fresh DB, no prior load)
    rb_wf=$WORK/stats/rival-50-cold-blood.wall; : >"$rb_wf"
    rb_st=ok; rb_err=; rb_done=0
    rb_pa=null; rb_ex=null; rb_ca=null; rb_fa=null; rb_rf=null
    reset_profile_metrics
    rb_i=1
    while [ "$rb_i" -le "$RUNS" ]; do
        STEP_ID=$((STEP_ID + 1)); rb_log=$WORK/logs/rv-blood-c-$rb_i.log
        rb_w=$WORK/rws/blood-c-$rb_i; rb_d=$WORK/rdb/blood-c-$rb_i; rb_h=$WORK/rh/blood-c-$rb_i
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"; cp -R -- "$WORK/rsrc/blood" "$rb_w"
        run_blood "$rb_w" "$rb_d" "$rb_log" "$rb_h" test
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"
        if [ "$LAST_RC" -ne 0 ]; then rb_st=error; rb_err="rc=$LAST_RC: $(log_tail "$rb_log")"; break; fi
        [ -n "$LAST_MS" ] || { rb_st=error; rb_err="invalid clock sample"; break; }
        if ! parse_blood_summary "$rb_log"; then rb_st=parity_failed; rb_err="missing summary"; break; fi
        rb_pa=$P_PASSED; rb_ex=$P_EXECUTED; rb_ca=$P_CACHED; rb_fa=$P_FAILED; rb_rf=$P_REFUSED
        if [ "$P_PASSED" -ne 51 ] || [ "$P_EXECUTED" -ne 51 ] || [ "$P_CACHED" -ne 0 ] || [ "$P_FAILED" -ne 0 ] || [ "$P_REFUSED" -ne 0 ]; then
            rb_st=parity_failed; rb_err="expected 51/51/0, got $P_PASSED/$P_EXECUTED/$P_CACHED"; break
        fi
        printf '%s\n' "$LAST_MS" >>"$rb_wf"
        rb_done=$((rb_done + 1)); rb_i=$((rb_i + 1))
    done
    if [ "$rb_st" = "ok" ]; then
        STEP_ID=$((STEP_ID + 1)); rb_plog=$WORK/logs/rv-prof-blood-c.log
        rb_w=$WORK/rws/blood-cp; rb_d=$WORK/rdb/blood-cp; rb_h=$WORK/rh/blood-cp
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"; cp -R -- "$WORK/rsrc/blood" "$rb_w"
        run_profile_probe "$rb_w" "$rb_d" "$rb_plog" "$rb_h" --self-profile test
        safe_rm "$rb_w"; safe_rm "$rb_d"; safe_rm "$rb_h"
        if ! verify_and_parse_profile "$rb_plog" "$LAST_RC" "$rb_pa" "$rb_ex" "$rb_ca"; then
            rb_st=$PR_STATUS; rb_err=$PR_ERR
        fi
    fi
    PR_HOME_MODE=fresh
    emit_row "rival-50-cold-blood" "blood" "synthetic-51" "rival-cold" "$rb_st" "$rb_done" "$rb_wf" \
        "$rb_pa" "$rb_ex" "$rb_ca" "$rb_fa" "$rb_rf" \
        "$PR_RSS" "$PR_CHECK" "$PR_EMIT" "$PR_LINK" "$PR_TEST_RUN" "$PR_SELECT" "$PR_DISPATCH" "$rb_err"

    # Both default (primed with 1 ordinary `blood test`) and post-load (`blood load .` + `blood test`)
    run_blood_rival_pair "" 0
    run_blood_rival_pair "postload-" 1

    run_one_rival cargo gen_rival_rust write_rival_probe_rust
    run_one_rival go    gen_rival_go   write_rival_probe_go
    run_one_rival zig   gen_rival_zig  write_rival_probe_zig
    run_one_rival bun   gen_rival_bun  write_rival_probe_bun
}

run_one_rival() {
    rv_name=$1; rv_gen=$2; rv_edit=$3
    reset_profile_metrics
    if ! probe_rival_version "$rv_name"; then
        jq -cn --arg name "$rv_name" --arg st "$PRV_STATE" '{ name: $name, available: false, reason: $st }' >>"$RIVALS_FILE"
        for rv_k in cold warm edit; do
            rv_wf=$WORK/stats/rival-50-$rv_k-$rv_name.wall; : >"$rv_wf"
            emit_row "rival-50-$rv_k-$rv_name" "$rv_name" "synthetic-51" "rival-$rv_k" "skipped" 0 "$rv_wf" \
                null null null null null null null null null null null null "$PRV_STATE"
        done
        return 0
    fi
    jq -cn --arg name "$rv_name" --arg ver "$PRV_VER" '{ name: $name, available: true, version: $ver }' >>"$RIVALS_FILE"
    "$rv_gen" "$WORK/rsrc/$rv_name"

    # Pre-warm Go stdlib archive once so Go cold compares project build (matching prebuilt std in Blood/Rust/Zig).
    rv_go_std=
    if [ "$rv_name" = "go" ]; then
        if [ -z "$ORIG_GOROOT" ]; then
            rv_gr_out=$WORK/tmp/go-goroot.out
            rm -f -- "$rv_gr_out"
            rv_gr_rc=0
            (run_bounded "$(probe_timeout_sec)" env GOTOOLCHAIN=local go env GOROOT) >"$rv_gr_out" 2>/dev/null || rv_gr_rc=$?
            if [ "$rv_gr_rc" -eq 0 ] && [ -s "$rv_gr_out" ]; then
                IFS= read -r ORIG_GOROOT <"$rv_gr_out" || true
            fi
            rm -f -- "$rv_gr_out"
        fi
        rv_go_std=$WORK/rcache/go-std-base; mkdir -p -- "$rv_go_std" "$WORK/rh/go-std"
        STEP_ID=$((STEP_ID + 1))
        run_rival_cmd "$WORK/rsrc/go" "$WORK/logs/rv-go-std.log" "$WORK/rh/go-std" \
            env "GOCACHE=$rv_go_std" "GOMODCACHE=$WORK/rcache/go-mod-base" go build std
        if [ "$LAST_RC" -ne 0 ]; then
            rv_gerr="go build std failed (rc=$LAST_RC): $(log_tail "$WORK/logs/rv-go-std.log")"
            safe_rm "$rv_go_std"; safe_rm "$WORK/rh/go-std"
            for rv_k in cold warm edit; do
                rv_wf=$WORK/stats/rival-50-$rv_k-go.wall; : >"$rv_wf"
                emit_row "rival-50-$rv_k-go" "go" "synthetic-51" "rival-$rv_k" "error" 0 "$rv_wf" \
                    null null null null null null null null null null null null "$rv_gerr"
            done
            return 0
        fi
    fi

    # cold
    rv_wf=$WORK/stats/rival-50-cold-$rv_name.wall; : >"$rv_wf"
    rv_st=ok; rv_err=; rv_done=0
    rv_pa=null; rv_ex=null; rv_ca=null; rv_fa=null
    rv_i=1
    while [ "$rv_i" -le "$RUNS" ]; do
        STEP_ID=$((STEP_ID + 1)); rv_log=$WORK/logs/rv-$rv_name-c-$rv_i.log
        rv_w=$WORK/rws/$rv_name-c-$rv_i; rv_c=$WORK/rcache/$rv_name-c-$rv_i; rv_h=$WORK/rh/$rv_name-c-$rv_i
        safe_rm "$rv_w"; safe_rm "$rv_c"; safe_rm "$rv_h"
        cp -R -- "$WORK/rsrc/$rv_name" "$rv_w"; mkdir -p -- "$rv_c"
        if [ "$rv_name" = "go" ] && [ -d "$rv_go_std" ]; then cp -R -- "$rv_go_std" "$rv_c/go"; else mkdir -p -- "$rv_c/go"; fi
        case $rv_name in
            cargo) run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "CARGO_TARGET_DIR=$rv_c/t" cargo test --lib --offline ;;
            go)    run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "GOCACHE=$rv_c/go" "GOMODCACHE=$rv_c/mod" go test -json . ;;
            zig)   run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "ZIG_GLOBAL_CACHE_DIR=$rv_c/zg" "ZIG_LOCAL_CACHE_DIR=$rv_c/zl" zig test lib.zig ;;
            bun)   run_rival_cmd "$rv_w" "$rv_log" "$rv_h" bun test ;;
        esac
        safe_rm "$rv_w"; safe_rm "$rv_c"; safe_rm "$rv_h"
        if [ "$LAST_RC" -ne 0 ]; then rv_st=error; rv_err="rc=$LAST_RC: $(log_tail "$rv_log")"; break; fi
        [ -n "$LAST_MS" ] || { rv_st=error; rv_err="invalid clock sample"; break; }
        if ! parse_rival_log "$rv_name" "$rv_log" 51 "" 0; then
            rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
            rv_st=parity_failed; rv_err="$CHECK_ERR: $(log_tail "$rv_log")"; break
        fi
        if [ "$RV_PASSED" -ne 51 ] || [ "$RV_EXEC" -ne 51 ] || [ "$RV_CACHED" -ne 0 ] || [ "$RV_FAILED" -ne 0 ]; then
            rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
            rv_st=parity_failed; rv_err="cold expected 51/51/0, got $RV_PASSED/$RV_EXEC/$RV_CACHED (failed=$RV_FAILED)"; break
        fi
        rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
        printf '%s\n' "$LAST_MS" >>"$rv_wf"
        rv_done=$((rv_done + 1)); rv_i=$((rv_i + 1))
    done
    emit_row "rival-50-cold-$rv_name" "$rv_name" "synthetic-51" "rival-cold" "$rv_st" "$rv_done" "$rv_wf" \
        "$rv_pa" "$rv_ex" "$rv_ca" "$rv_fa" 0 null null null null null null null "$rv_err"

    # warm & edit (dedicated cache per mode, each primed with 1 ordinary invocation)
    for rv_k in warm edit; do
        rv_wf=$WORK/stats/rival-50-$rv_k-$rv_name.wall; : >"$rv_wf"
        rv_st=ok; rv_err=; rv_done=0
        rv_pa=null; rv_ex=null; rv_ca=null; rv_fa=null
        rv_exp_exec=; rv_exp_cached=
        rv_want=51; rv_probe=
        if [ "$rv_k" = "edit" ]; then
            rv_want=1
            if [ "$rv_name" = "go" ]; then rv_probe=TestBloodBenchProbe; else rv_probe=blood_bench_probe; fi
        fi
        rv_w=$WORK/rws/$rv_name-$rv_k; rv_c=$WORK/rcache/$rv_name-$rv_k; rv_h=$WORK/rh/$rv_name-$rv_k
        safe_rm "$rv_w"; safe_rm "$rv_c"; safe_rm "$rv_h"
        cp -R -- "$WORK/rsrc/$rv_name" "$rv_w"; mkdir -p -- "$rv_c"
        if [ "$rv_name" = "go" ] && [ -d "$rv_go_std" ]; then cp -R -- "$rv_go_std" "$rv_c/go"; else mkdir -p -- "$rv_c/go"; fi
        STEP_ID=$((STEP_ID + 1)); rv_plog=$WORK/logs/rv-$rv_name-$rv_k-p.log
        case $rv_name in
            cargo) run_rival_cmd "$rv_w" "$rv_plog" "$rv_h" env "CARGO_TARGET_DIR=$rv_c/t" cargo test --lib --offline ;;
            go)    run_rival_cmd "$rv_w" "$rv_plog" "$rv_h" env "GOCACHE=$rv_c/go" "GOMODCACHE=$rv_c/mod" go test -json . ;;
            zig)   run_rival_cmd "$rv_w" "$rv_plog" "$rv_h" env "ZIG_GLOBAL_CACHE_DIR=$rv_c/zg" "ZIG_LOCAL_CACHE_DIR=$rv_c/zl" zig test lib.zig ;;
            bun)   run_rival_cmd "$rv_w" "$rv_plog" "$rv_h" bun test ;;
        esac
        if [ "$LAST_RC" -ne 0 ]; then
            rv_st=error; rv_err="prime rc=$LAST_RC: $(log_tail "$rv_plog")"
        elif ! parse_rival_log "$rv_name" "$rv_plog" 51 "" 0; then
            rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
            rv_st=parity_failed; rv_err="prime: $CHECK_ERR"
        elif [ "$RV_PASSED" -ne 51 ] || [ "$RV_EXEC" -ne 51 ] || [ "$RV_CACHED" -ne 0 ] || [ "$RV_FAILED" -ne 0 ]; then
            rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
            rv_st=parity_failed; rv_err="prime expected 51/51/0, got $RV_PASSED/$RV_EXEC/$RV_CACHED (failed=$RV_FAILED)"
        fi
        rv_i=1
        while [ "$rv_st" = "ok" ] && [ "$rv_i" -le "$RUNS" ]; do
            STEP_ID=$((STEP_ID + 1)); rv_log=$WORK/logs/rv-$rv_name-$rv_k-$rv_i.log
            if [ "$rv_k" = "edit" ]; then
                EDIT_SEQ=$((EDIT_SEQ + 1))
                case $rv_name in
                    cargo) "$rv_edit" "$rv_w/src/cases.rs" "$EDIT_SEQ" ;;
                    go)    "$rv_edit" "$rv_w/probe_test.go" "$EDIT_SEQ" ;;
                    zig)   "$rv_edit" "$rv_w/lib.zig" "$EDIT_SEQ" ;;
                    bun)   "$rv_edit" "$rv_w/lib.test.js" "$EDIT_SEQ" ;;
                esac
            fi
            case $rv_name in
                cargo)
                    if [ "$rv_k" = "warm" ]; then
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "CARGO_TARGET_DIR=$rv_c/t" cargo test --lib --offline
                    else
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "CARGO_TARGET_DIR=$rv_c/t" cargo test --lib --offline blood_bench_probe
                    fi
                    ;;
                go)
                    if [ "$rv_k" = "warm" ]; then
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "GOCACHE=$rv_c/go" "GOMODCACHE=$rv_c/mod" go test -json .
                    else
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "GOCACHE=$rv_c/go" "GOMODCACHE=$rv_c/mod" go test -json -run '^TestBloodBenchProbe$' .
                    fi
                    ;;
                zig)
                    if [ "$rv_k" = "warm" ]; then
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "ZIG_GLOBAL_CACHE_DIR=$rv_c/zg" "ZIG_LOCAL_CACHE_DIR=$rv_c/zl" zig test lib.zig
                    else
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" env "ZIG_GLOBAL_CACHE_DIR=$rv_c/zg" "ZIG_LOCAL_CACHE_DIR=$rv_c/zl" zig test --test-filter blood_bench_probe lib.zig
                    fi
                    ;;
                bun)
                    if [ "$rv_k" = "warm" ]; then
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" bun test
                    else
                        run_rival_cmd "$rv_w" "$rv_log" "$rv_h" bun test -t blood_bench_probe
                    fi
                    ;;
            esac
            if [ "$LAST_RC" -ne 0 ]; then rv_st=error; rv_err="rc=$LAST_RC: $(log_tail "$rv_log")"; break; fi
            [ -n "$LAST_MS" ] || { rv_st=error; rv_err="invalid clock sample"; break; }
            rv_ac=0
            if [ "$rv_k" = "warm" ]; then rv_ac=1; fi
            if ! parse_rival_log "$rv_name" "$rv_log" "$rv_want" "$rv_probe" "$rv_ac"; then
                rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
                rv_st=parity_failed; rv_err="$CHECK_ERR: $(log_tail "$rv_log")"; break
            fi
            rv_pa=$RV_PASSED; rv_ex=$RV_EXEC; rv_ca=$RV_CACHED; rv_fa=$RV_FAILED
            if [ -z "$rv_exp_exec" ]; then
                rv_exp_exec=$RV_EXEC; rv_exp_cached=$RV_CACHED
            elif [ "$RV_EXEC" -ne "$rv_exp_exec" ] || [ "$RV_CACHED" -ne "$rv_exp_cached" ]; then
                rv_st=parity_failed; rv_err="run $rv_i executed/cached split drifted ($rv_exp_exec/$rv_exp_cached -> $RV_EXEC/$RV_CACHED)"; break
            fi
            printf '%s\n' "$LAST_MS" >>"$rv_wf"
            rv_done=$((rv_done + 1)); rv_i=$((rv_i + 1))
        done
        safe_rm "$rv_w"; safe_rm "$rv_c"; safe_rm "$rv_h"
        emit_row "rival-50-$rv_k-$rv_name" "$rv_name" "synthetic-51" "rival-$rv_k" "$rv_st" "$rv_done" "$rv_wf" \
            "$rv_pa" "$rv_ex" "$rv_ca" "$rv_fa" 0 null null null null null null null "$rv_err"
    done
    if [ -n "$rv_go_std" ]; then safe_rm "$rv_go_std"; safe_rm "$WORK/rh/go-std"; fi
}

# Opt-in compiler self-edit build case: stages an isolated clean copy of the repo (never
# mutating $REPO), primes load+build, then times repeated semantic 1-line delta rebuilds and
# records an untimed --self-profile probe for RSS + all phases_ms. Matches
# tools/perf-track/src/runner/trial.blood (COMPILER_EDIT_REL / render_compiler_edit).
run_self_edit_build_case() {
    se_wf=$WORK/stats/self-edit-build.wall
    : >"$se_wf"
    reset_profile_metrics
    se_cli_present=
    if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then
        se_cli_present=$(git -C "$REPO" ls-tree --name-only "$CORPUS_OID" -- compiler/drive/cli.blood 2>/dev/null) || se_cli_present=
    elif [ -f "$REPO/compiler/drive/cli.blood" ]; then
        se_cli_present=compiler/drive/cli.blood
    fi
    if [ -z "$se_cli_present" ]; then
        PR_HOME_MODE=null
        emit_row "self-edit-build" "blood" "blood-compiler" "self-edit-build" "skipped" 0 "$se_wf" \
            null null null null null null null null null null null null \
            "missing compiler/drive/cli.blood in repository"
        return 0
    fi
    se_ws=$WORK/ws/self-edit-build
    se_db=$WORK/db/self-edit
    se_hm=$WORK/h/self-edit-build
    se_bin=$WORK/tmp/self-edit-blood
    se_cli_base=$WORK/bases/self-edit-cli.base
    se_status=ok; se_err=; se_done=0
    safe_rm "$se_ws"; safe_rm "$se_db"; safe_rm "$se_hm"; rm -f -- "$se_bin"
    mkdir -p -- "$se_ws"
    se_tar=$WORK/tmp/self-edit-src.tar
    if [ "$USE_GIT_ARCHIVE" -eq 1 ]; then
        if ! (git -C "$REPO" archive --format=tar "$CORPUS_OID" >"$se_tar" && tar -xf "$se_tar" -C "$se_ws"); then
            se_status=error; se_err="git archive $CORPUS_COMMIT failed staging self-edit workspace"
        fi
    else
        if ! ( (cd -- "$REPO" && tar -cf "$se_tar" --exclude='.blood' --exclude='.git' --exclude='target' --exclude='*.base' .) && tar -xf "$se_tar" -C "$se_ws" ); then
            se_status=error; se_err="tar staging failed for self-edit workspace"
        fi
    fi
    rm -f -- "$se_tar"
    # Restore compiler/drive/cli.blood from the saved base and insert the semantic one-line body
    # edit right after the `pub fn main() -> u8 {` anchor; fail closed if the anchor is missing.
    se_apply_edit() {
        cp -- "$se_cli_base" "$se_ws/compiler/drive/cli.blood" || return 1
        if ! awk -v ins="    let _ = ${EDIT_SEQ}u64" '
            { print }
            !done && $0 == "pub fn main() -> u8 {" { print ins; done = 1 }
            END { exit done ? 0 : 1 }
        ' "$se_cli_base" >"$se_ws/compiler/drive/cli.blood.tmp"; then
            rm -f -- "$se_ws/compiler/drive/cli.blood.tmp"
            return 1
        fi
        mv -f -- "$se_ws/compiler/drive/cli.blood.tmp" "$se_ws/compiler/drive/cli.blood" || {
            rm -f -- "$se_ws/compiler/drive/cli.blood.tmp"
            return 1
        }
        grep -Fqx -- "    let _ = ${EDIT_SEQ}u64" "$se_ws/compiler/drive/cli.blood" || return 1
        return 0
    }
    if [ "$se_status" = "ok" ]; then
        cp -- "$se_ws/compiler/drive/cli.blood" "$se_cli_base"
        STEP_ID=$((STEP_ID + 1)); se_llog=$WORK/logs/self-edit-load-$STEP_ID.log
        run_blood "$se_ws" "$se_db" "$se_llog" "$se_hm" load --stage-only .
        if [ "$LAST_RC" -ne 0 ]; then
            se_status=error; se_err="prime load exited $LAST_RC: $(log_tail "$se_llog")"
        fi
    fi
    if [ "$se_status" = "ok" ]; then
        STEP_ID=$((STEP_ID + 1)); se_plog=$WORK/logs/self-edit-prime-$STEP_ID.log
        run_blood "$se_ws" "$se_db" "$se_plog" "$se_hm" build --dev blood.drive.main -o "$se_bin"
        if [ "$LAST_RC" -ne 0 ]; then
            se_status=error; se_err="prime build exited $LAST_RC: $(log_tail "$se_plog")"
        fi
    fi
    se_i=1
    while [ "$se_status" = "ok" ] && [ "$se_i" -le "$RUNS" ]; do
        STEP_ID=$((STEP_ID + 1)); se_log=$WORK/logs/self-edit-build-$se_i.log
        EDIT_SEQ=$((EDIT_SEQ + 1))
        if ! se_apply_edit; then
            se_status=error; se_err="compiler edit anchor not found or not replaced in compiler/drive/cli.blood"
            break
        fi
        run_blood "$se_ws" "$se_db" "$se_log" "$se_hm" build --dev blood.drive.main -o "$se_bin"
        if [ "$LAST_RC" -ne 0 ]; then
            se_status=error; se_err="run $se_i exited $LAST_RC: $(log_tail "$se_log")"
            break
        fi
        if [ -z "$LAST_MS" ]; then
            se_status=error; se_err="run $se_i invalid/negative clock sample"
            break
        fi
        printf '%s\n' "$LAST_MS" >>"$se_wf"
        se_done=$((se_done + 1))
        se_i=$((se_i + 1))
    done
    if [ "$se_status" = "ok" ]; then
        STEP_ID=$((STEP_ID + 1)); se_prof=$WORK/logs/prof-self-edit-build.log
        EDIT_SEQ=$((EDIT_SEQ + 1))
        if ! se_apply_edit; then
            PR_STATUS=error
            PR_ERR="compiler edit anchor not found or not replaced in compiler/drive/cli.blood"
            se_status=$PR_STATUS; se_err=$PR_ERR
        else
            # BLOOD_DEV_STATS bypasses the build-product cache, so never set it for build probes.
            RB_DEV_STATS=
            LAST_PROFILE_STATS=
            run_blood "$se_ws" "$se_db" "$se_prof" "$se_hm" --self-profile build --dev blood.drive.main -o "$se_bin"
            if [ "$LAST_RC" -ne 0 ]; then
                PR_STATUS=error
                PR_ERR="profile probe exited $LAST_RC: $(log_tail "$se_prof")"
                se_status=$PR_STATUS; se_err=$PR_ERR
            else
                parse_blood_profile "$se_prof" || true
                PR_STATUS=ok
            fi
        fi
    fi
    PR_HOME_MODE=warm
    safe_rm "$se_ws"; safe_rm "$se_db"; safe_rm "$se_hm"; rm -f -- "$se_bin"
    emit_row "self-edit-build" "blood" "blood-compiler" "self-edit-build" "$se_status" "$se_done" "$se_wf" \
        null null null null null \
        "$PR_RSS" "$PR_CHECK" "$PR_EMIT" "$PR_LINK" "$PR_TEST_RUN" "$PR_SELECT" "$PR_DISPATCH" "$se_err"
}

# ------------------------------------------------------------------ Execute selected cases
ensure_std_store
# With --warm-home, prime the shared HOME once (untimed, outside all case rows) so run 1 of
# the first cold case genuinely observes a warm HOME matching home_mode: "warm". Failures are
# non-fatal: warn, mark WARM_HOME_OK=0 so cold cases use fresh HOMEs and report home_mode
# "fresh", and let the timed case report its own outcome.
set -f
if [ "$WARM_HOME" -eq 1 ] && [ -n "${SHARED_WARM_HOME:-}" ]; then
    wh_need_prime=0
    for bt_case in $SELECTED_CASES; do
        case $bt_case in
            *-cold*) wh_need_prime=1 ;;
        esac
    done
    if [ "$wh_need_prime" -eq 1 ]; then
        wh_pkg=$WORK/tmp/wh-prime-pkg
        wh_db=$WORK/tmp/wh-prime-db
        wh_log=$WORK/logs/wh-prime.log
        safe_rm "$wh_pkg"; safe_rm "$wh_db"
        mkdir -p -- "$wh_pkg"
        printf 'Package {\n    name: "whprime"\n    src: "."\n}\n' >"$wh_pkg/package.blood"
        printf 'namespace whprime;\n\ntest "wh_prime" { assert 1u64 == 1u64 }\n' >"$wh_pkg/wh_prime.blood"
        RB_DEV_STATS=
        LAST_PROFILE_STATS=
        run_blood "$wh_pkg" "$wh_db" "$wh_log" "$SHARED_WARM_HOME" test
        if [ "${LAST_RC:-1}" -ne 0 ]; then
            WARM_HOME_OK=0
            printf 'bench/blood-test: note: --warm-home prime exited %s; falling back to fresh HOMEs for cold cases\n' "$LAST_RC" >&2
        fi
        safe_rm "$wh_db"; safe_rm "$wh_pkg"
    fi
fi
for bt_case in $SELECTED_CASES; do
    case $bt_case in
        toml-cold-noload) run_blood_case "$bt_case" toml cold-noload ;;
        toml-cold-load)   run_blood_case "$bt_case" toml cold-load ;;
        toml-warm)        run_blood_case "$bt_case" toml warm-load ;;
        toml-edit-1)      run_blood_case "$bt_case" toml edit-1 ;;
        toml-edit-ws)     run_blood_case "$bt_case" toml edit-ws ;;
        bwc-cold-noload)  run_blood_case "$bt_case" bwc  cold-noload ;;
        bwc-warm-noload)  run_blood_case "$bt_case" bwc  warm-noload ;;
        bwc-cold-load)    run_blood_case "$bt_case" bwc  cold-load ;;
        bwc-warm-load)    run_blood_case "$bt_case" bwc  warm-load ;;
        bwc-edit-1)       run_blood_case "$bt_case" bwc  edit-1 ;;
        bsed-cold)        run_blood_case "$bt_case" bsed cold-load ;;
        bsed-warm)        run_blood_case "$bt_case" bsed warm-load ;;
        bsed-edit-1)      run_blood_case "$bt_case" bsed edit-1 ;;
        bjq-cold)         run_blood_case "$bt_case" bjq  cold-load ;;
        bjq-warm)         run_blood_case "$bt_case" bjq  warm-load ;;
        bjq-edit-1)       run_blood_case "$bt_case" bjq  edit-1 ;;
        batch-12-cold)    run_blood_case "$bt_case" batch12 cold-noload ;;
        batch-12-warm)    run_blood_case "$bt_case" batch12 warm-load ;;
        batch-12-edit-1)  run_blood_case "$bt_case" batch12 edit-1 ;;
        self-edit-build)  run_self_edit_build_case ;;
        rivals)           WITH_RIVALS=1 ;;
    esac
done
set +f

if [ "$WITH_RIVALS" -eq 1 ]; then
    run_rivals
fi

BT_BLOOD_VER=
bt_ver_out=$WORK/tmp/blood-ver.out
rm -f -- "$bt_ver_out"
bt_ver_rc=0
(
    if [ "$KEEP_ENV" -eq 0 ]; then
        while IFS= read -r bt_v; do [ -n "$bt_v" ] && unset "$bt_v"; done <"$SCRUB_BLOOD_FILE"
    fi
    run_bounded "$(probe_timeout_sec)" "$BT_BLOOD_BIN" -V
) >"$bt_ver_out" 2>/dev/null || bt_ver_rc=$?
if [ "$bt_ver_rc" -eq 0 ] && [ -s "$bt_ver_out" ]; then
    IFS= read -r BT_BLOOD_VER <"$bt_ver_out" || true
fi
rm -f -- "$bt_ver_out"
if [ "$bt_ver_rc" -ne 0 ]; then
    jq -cn --arg err "blood -V failed (rc=$bt_ver_rc)" '{ case: "blood-version", error: $err }' >>"$ERRORS_FILE"
    BT_BLOOD_VER="unknown"
fi
HOST_OS=$(uname -s)
HOST_ARCH=$(uname -m)
HOST_CPUS=$(host_cpus)
NOW_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ENV_MODE=clean-default
if [ "$KEEP_ENV" -eq 1 ]; then ENV_MODE=inherited; fi
STD_JSON=null
if [ -n "$STD_STORE" ]; then STD_JSON=$(jq -Rn --arg s "$STD_STORE" '$s'); fi
CJOBS_JSON=null
if [ -n "$CARGO_JOBS" ]; then CJOBS_JSON=$CARGO_JOBS; fi
COMMIT_JSON=null
if [ -n "$CORPUS_COMMIT" ]; then COMMIT_JSON=$(jq -Rn --arg s "$CORPUS_COMMIT" '$s'); fi
WARM_HOME_JSON=false
if [ "$WARM_HOME" -eq 1 ] && [ "$WARM_HOME_OK" -eq 1 ]; then WARM_HOME_JSON=true; fi
WITH_FSYNC_JSON=false
FSYNC_JSON=null
if [ "$WITH_FSYNC_PROBE" -eq 1 ]; then
    WITH_FSYNC_JSON=true
    FSYNC_JSON=$(fsync_probe_json 2>/dev/null) || FSYNC_JSON=null
    if [ -z "$FSYNC_JSON" ] || ! printf '%s' "$FSYNC_JSON" | jq -e 'type == "object"' >/dev/null 2>&1; then
        FSYNC_JSON=null
    fi
fi

REPORT=$WORK/report.json
jq -n \
    --arg ts "$NOW_UTC" \
    --arg os "$HOST_OS" \
    --arg arch "$HOST_ARCH" \
    --argjson cpus "$HOST_CPUS" \
    --arg locale "$BT_UTF8_LOCALE" \
    --arg bpath "$BT_BLOOD_BIN" \
    --arg bver "$BT_BLOOD_VER" \
    --argjson sstore "$STD_JSON" \
    --arg emode "$ENV_MODE" \
    --arg profile "$PROFILE" \
    --arg clock "$CLOCK_MODE" \
    --argjson runs "$RUNS" \
    --argjson cjobs "$CJOBS_JSON" \
    --arg std_store_source "$STD_STORE_SOURCE" \
    --argjson timeout_enforced "$( [ "$TIMEOUT_ENFORCED" -eq 1 ] && printf true || printf false )" \
    --argjson staging_git_archive "$( [ "$USE_GIT_ARCHIVE" -eq 1 ] && printf true || printf false )" \
    --argjson corpus_commit "$COMMIT_JSON" \
    --argjson warm_home "$WARM_HOME_JSON" \
    --argjson with_fsync "$WITH_FSYNC_JSON" \
    --argjson fsync_probe "$FSYNC_JSON" \
    --slurpfile rows "$ROWS_FILE" \
    --slurpfile errs "$ERRORS_FILE" \
    --slurpfile pfails "$PARITY_FAILS_FILE" \
    --slurpfile rivals "$RIVALS_FILE" \
    '($errs | length) as $ne
     | ($pfails | length) as $np
     | ([ $rows[] | select(.tool == "blood" and .status == "ok") ] | length) as $nb
     | {
         schema: 1,
         suite: "blood-test",
         status: (if $ne > 0 then "error" elif $np > 0 then "parity_failed" elif $nb == 0 then "error" else "ok" end),
         timestamp: $ts,
         host: ({ os: $os, arch: $arch, cpus: $cpus, clock: $clock, locale: $locale }
                + (if $with_fsync then { fsync_probe: $fsync_probe } else {} end)),
         blood: { path: $bpath, version: $bver, std_store: $sstore, env_mode: $emode },
         policy: {
           timed_self_profile: false,
           go_cold_prewarms_stdlib: true,
           cargo_build_jobs: $cjobs,
           timeout_enforced: $timeout_enforced,
           std_store_source: $std_store_source,
           staging_git_archive: $staging_git_archive,
           corpus_commit: $corpus_commit,
           warm_home: $warm_home
         },
         profile: $profile,
         runs: $runs,
         parity: { ok: ($np == 0), mismatches: $np, failures: $pfails },
         errors: $errs,
         rivals: $rivals,
         rows: $rows
       }' >"$REPORT"

if [ "$SHOW_TABLE" -eq 1 ]; then
    printf '\nblood-test benchmark (%s %s, %s CPUs, runs=%s, env=%s, locale=%s)\n' \
        "$HOST_OS" "$HOST_ARCH" "$HOST_CPUS" "$RUNS" "$ENV_MODE" "$BT_UTF8_LOCALE" >&2
    printf 'blood: %s (%s)\n\n' "$BT_BLOOD_VER" "$BT_BLOOD_BIN" >&2
    jq -r '
        def fmt_ms: if . == null then "-" elif . >= 1000 then "\((. / 1000 * 100 | round) / 100) s" else "\((. * 10 | round) / 10) ms" end;
        def fmt_cnt: if . == null then "-" else tostring end;
        ["CASE", "STATUS", "MEDIAN", "MIN", "MAX", "RSS MiB", "CHECK", "EMIT", "RUN", "PASS/EXEC/CACH"],
        (.rows[] | [
            .name,
            .status,
            (.median_ms | fmt_ms),
            (.min_ms | fmt_ms),
            (.max_ms | fmt_ms),
            (if .peak_rss_mib == null then "-" else "\(.peak_rss_mib)" end),
            (.phases_ms.check | fmt_ms),
            (.phases_ms.emit | fmt_ms),
            (.phases_ms.test_run | fmt_ms),
            (if .status == "skipped" then (.error // "skipped")
             else "\(.counts.passed | fmt_cnt)/\(.counts.executed | fmt_cnt)/\(.counts.cached | fmt_cnt)" end)
        ]) | @tsv
    ' "$REPORT" | LC_ALL=C awk -F'\t' '{ printf "%-29s %-13s %10s %10s %10s %8s %9s %9s %9s  %s\n", $1,$2,$3,$4,$5,$6,$7,$8,$9,$10 }' >&2

    if [ -s "$ERRORS_FILE" ] || [ -s "$PARITY_FAILS_FILE" ]; then
        printf '\nIssues:\n' >&2
        jq -r '(.errors[] | "  [error]  \(.case): \(.error)"), (.parity.failures[] | "  [parity] \(.case): \(.error)")' "$REPORT" >&2
    fi

    if [ -s "$RIVALS_FILE" ]; then
        printf '\nHead-to-head (51 pure tests, ratio > 1.0x means Blood is faster):\n' >&2
        jq -r '
            (.rows | map({key: .name, value: .}) | from_entries) as $m
            | def cell($r; $br):
                if ($r == null) or ($r.status != "ok") or ($r.median_ms == null) or ($r.median_ms <= 0) then ($r.status // "skipped")
                elif ($br != null) and ($br.status == "ok") and ($br.median_ms != null) and ($br.median_ms > 0) then
                  ($r.median_ms / $br.median_ms) as $rat
                  | (if $rat < 0.1 then (($rat * 100 | round) / 100) else (($rat * 10 | round) / 10) end) as $rf
                  | "\((($r.median_ms * 10 | round) / 10))ms (\($rf)x)"
                else "\((($r.median_ms * 10 | round) / 10))ms" end;
              ["MODE", "BLOOD", "CARGO", "GO", "ZIG", "BUN"],
              (["cold", "warm", "warm-postload", "edit", "edit-postload"][] as $k
               | (if ($k | endswith("-postload")) then ($k | sub("-postload$"; "")) else $k end) as $rk
               | $m["rival-50-\($k)-blood"] as $br
               | [ $k,
                   (if ($br != null) and ($br.status == "ok") and ($br.median_ms != null) then "\((($br.median_ms * 10 | round) / 10))ms" else ($br.status // "-") end),
                   cell($m["rival-50-\($rk)-cargo"]; $br),
                   cell($m["rival-50-\($rk)-go"]; $br),
                   cell($m["rival-50-\($rk)-zig"]; $br),
                   cell($m["rival-50-\($rk)-bun"]; $br) ]) | @tsv
        ' "$REPORT" | LC_ALL=C awk -F'\t' '{ printf "%-14s %-12s %-20s %-20s %-20s %-20s\n", $1,$2,$3,$4,$5,$6 }' >&2
    fi
    printf '\n' >&2
fi

if [ "$OUT_FILE" = "-" ]; then
    cat -- "$REPORT"
elif [ -n "$OUT_FILE" ]; then
    mkdir -p -- "$(dirname -- "$OUT_FILE")"
    cp -- "$REPORT" "$OUT_FILE"
    note "wrote $OUT_FILE"
fi

FINAL_ST=$(jq -r '.status' "$REPORT")
[ "$FINAL_ST" = "ok" ] || exit 1
