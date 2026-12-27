#!/bin/sh
# bench/tui-stack/run.sh — standalone release-tracking benchmark runner for the Blood TUI stack
# (`bfzf`). POSIX sh + awk + jq + perl (zero Python, zero eval).
#
# Appends one compact `blood.app-bench/1` JSONL row per app to `--out`
# (default: `bench/tui-stack/releases.jsonl`, gitignored; or `-` for stdout). Never edits the
# live checkout, never touches pinned compiler seeds or running servers, and never emits
# hostnames, usernames, or filesystem paths in JSONL output, --dry-run JSON, or diagnostics.
set -eu
unset CDPATH
LC_ALL=C
export LC_ALL

CALL_DIR=$(pwd 2>/dev/null) || { printf 'tui-stack/run: cannot determine working directory\n' >&2; exit 2; }
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" 2>/dev/null && pwd 2>/dev/null) || { printf 'tui-stack/run: cannot resolve script directory\n' >&2; exit 2; }
REPO=$(cd -- "$SCRIPT_DIR/../.." 2>/dev/null && pwd 2>/dev/null) || { printf 'tui-stack/run: cannot resolve repository directory\n' >&2; exit 2; }

BLOOD_BIN=${BLOOD:-blood}
APPS=bfzf
DEFAULT_OUT_REL=bench/tui-stack/releases.jsonl
OUT=$SCRIPT_DIR/releases.jsonl
OUT_DISPLAY=$DEFAULT_OUT_REL
OUT_SET=0
PROFILE=release
OPT=2
LTO=thin
LTO_SET=0
TARGET=
RUNS=5
WARMUP=1
PIN_CORE=
THREADS=1
CORPUS_REV=d58525c128
CORPUS_REV_SET=0
BLOOD_REV_ARG=
BLOOD_IMAGE_ARG=
MEASURE_WARM_1LINE=1
DRY_RUN=0
SELFTEST=0
KEEP_WORK=0
WORK=
BLOOD_DIR=
TOUCH_ACTIVE_SRC=
TOUCH_ACTIVE_DST=

usage() {
    cat <<'EOF'
usage: bench/tui-stack/run.sh [options]

options:
  --blood PATH             blood compiler binary (default: $BLOOD or `blood`)
  --apps LIST              comma-separated subset of: bfzf (default: bfzf)
  --out PATH|-             append JSONL rows to PATH, or `-` for stdout
                           (default: bench/tui-stack/releases.jsonl, gitignored)
  --profile release|dev    blood build profile (default: release)
  --opt 0|1|2|3            optimization level passed to `blood build` (default: 2)
  --lto off|thin|full      LTO mode (default: thin for release, off for dev)
  --target TRIPLE          optional `--target` triple (build/size only when cross-compiling)
  --runs N                 timed runtime runs per workload, median reported (default: 5)
  --warmup N               untimed warmup runs per workload (default: 1)
  --pin-core SPEC          optional Linux `taskset -c SPEC` pinning
  --threads N              worker count for `bfzf -j N`, 1..8 (default: 1)
  --corpus-rev REV         git rev for `bfzf` 100k-line path corpus
                           (default: d58525c128, falling back to HEAD only if absent)
  --blood-rev ID           optional compiler source revision for `blood_rev`
  --blood-image ID         override `blood_image` parsed from `blood --version`
  --no-warm-1line          skip isolated 1-line incremental `blood check` measurement
  --dry-run                print planned configuration and exit 0
  --selftest               validate runner helpers and `blood.app-bench/1` schema, then exit
  --keep-work              keep temporary build/corpus scratch directory
  -h, --help               show this help
EOF
}

die() { printf 'tui-stack/run: %s\n' "$*" >&2; exit 2; }
note() { printf 'tui-stack/run: %s\n' "$*" >&2; }

need_val() { [ "$1" -ge 2 ] || die "$2 needs a value"; }
is_uint() { case $1 in '' | *[!0-9]*) return 1 ;; *) return 0 ;; esac; }
is_safe_id() {
    case $1 in
        '' | -* | *[!A-Za-z0-9._:+=-]* | *..*) return 1 ;;
    esac
    [ "${#1}" -le 128 ]
}
is_safe_rev() {
    case $1 in
        '' | -* | /* | *[!A-Za-z0-9._^~/-]* | *..*) return 1 ;;
    esac
    [ "${#1}" -le 128 ]
}

while [ $# -gt 0 ]; do
    case $1 in
        --blood) need_val $# "$1"; BLOOD_BIN=$2; shift 2 ;;
        --blood=*) BLOOD_BIN=${1#*=}; shift ;;
        --apps) need_val $# "$1"; APPS=$2; shift 2 ;;
        --apps=*) APPS=${1#*=}; shift ;;
        --out) need_val $# "$1"; OUT=$2; OUT_DISPLAY=$2; OUT_SET=1; shift 2 ;;
        --out=*) OUT=${1#*=}; OUT_DISPLAY=${1#*=}; OUT_SET=1; shift ;;
        --profile) need_val $# "$1"; PROFILE=$2; shift 2 ;;
        --profile=*) PROFILE=${1#*=}; shift ;;
        --opt) need_val $# "$1"; OPT=$2; shift 2 ;;
        --opt=*) OPT=${1#*=}; shift ;;
        --lto) need_val $# "$1"; LTO=$2; LTO_SET=1; shift 2 ;;
        --lto=*) LTO=${1#*=}; LTO_SET=1; shift ;;
        --target) need_val $# "$1"; TARGET=$2; shift 2 ;;
        --target=*) TARGET=${1#*=}; shift ;;
        --runs) need_val $# "$1"; RUNS=$2; shift 2 ;;
        --runs=*) RUNS=${1#*=}; shift ;;
        --warmup) need_val $# "$1"; WARMUP=$2; shift 2 ;;
        --warmup=*) WARMUP=${1#*=}; shift ;;
        --pin-core) need_val $# "$1"; PIN_CORE=$2; shift 2 ;;
        --pin-core=*) PIN_CORE=${1#*=}; shift ;;
        --threads) need_val $# "$1"; THREADS=$2; shift 2 ;;
        --threads=*) THREADS=${1#*=}; shift ;;
        --corpus-rev) need_val $# "$1"; CORPUS_REV=$2; CORPUS_REV_SET=1; shift 2 ;;
        --corpus-rev=*) CORPUS_REV=${1#*=}; CORPUS_REV_SET=1; shift ;;
        --blood-rev) need_val $# "$1"; BLOOD_REV_ARG=$2; shift 2 ;;
        --blood-rev=*) BLOOD_REV_ARG=${1#*=}; shift ;;
        --blood-image) need_val $# "$1"; BLOOD_IMAGE_ARG=$2; shift 2 ;;
        --blood-image=*) BLOOD_IMAGE_ARG=${1#*=}; shift ;;
        --no-warm-1line) MEASURE_WARM_1LINE=0; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --selftest) SELFTEST=1; shift ;;
        --keep-work) KEEP_WORK=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown argument (run with --help)" ;;
    esac
done

case $PROFILE in release | dev) ;; *) die "invalid --profile (expected release or dev)" ;; esac
if [ "$PROFILE" = dev ] && [ "$LTO_SET" -eq 0 ]; then
    LTO=off
fi
case $OPT in 0 | 1 | 2 | 3) ;; *) die "invalid --opt (expected 0, 1, 2, or 3)" ;; esac
case $LTO in off | thin | full) ;; *) die "invalid --lto (expected off, thin, or full)" ;; esac
if [ "$PROFILE" = dev ] && [ "$LTO" != off ]; then
    die "--profile dev cannot be combined with --lto $LTO (use --lto off)"
fi
is_uint "$RUNS" && [ "$RUNS" -ge 1 ] || die "invalid --runs (expected integer >= 1)"
is_uint "$WARMUP" || die "invalid --warmup (expected integer >= 0)"
is_uint "$THREADS" && [ "$THREADS" -ge 1 ] && [ "$THREADS" -le 8 ] || die "invalid --threads (expected integer 1..8)"
if [ -n "$PIN_CORE" ]; then
    case $PIN_CORE in *[!0-9,-]* | -* | *- | ,* | *,) die "invalid --pin-core (expected digits, commas, hyphens)" ;; esac
fi
if [ -n "$TARGET" ]; then
    case $TARGET in *[!A-Za-z0-9._-]* | -*) die "invalid --target" ;; esac
fi
if [ -n "$BLOOD_REV_ARG" ]; then
    is_safe_id "$BLOOD_REV_ARG" || die "invalid --blood-rev (allowed: [A-Za-z0-9._:+=-], max 128, no '..' or leading '-')"
fi
if [ -n "$BLOOD_IMAGE_ARG" ]; then
    is_safe_id "$BLOOD_IMAGE_ARG" || die "invalid --blood-image (allowed: [A-Za-z0-9._:+=-], max 128, no '..' or leading '-')"
fi
is_safe_rev "$CORPUS_REV" || die "invalid --corpus-rev (allowed: [A-Za-z0-9._^~/-], max 128, no '..' or leading '-' or '/')"
[ -n "$OUT" ] || die "--out must not be empty"
if [ "$OUT" != "-" ]; then
    case $OUT in
        */ | . | ..) die "--out must name a file, not a directory" ;;
    esac
    if [ -d "$OUT" ]; then
        die "--out is a directory"
    fi
fi
if [ "$OUT_SET" -eq 1 ] && [ "$OUT" != "-" ]; then
    OUT_DISPLAY=$(basename -- "$OUT")
    case $OUT_DISPLAY in
        '' | . | .. | /) die "--out must name a file" ;;
    esac
fi

for cmd in awk jq git date wc perl; do
    command -v "$cmd" >/dev/null 2>&1 || die "required command not found: $cmd"
done
perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e 'exit 0' >/dev/null 2>&1 \
    || die "perl Time::HiRes (CLOCK_MONOTONIC) is required for sub-millisecond timing"

OS_NAME=$(uname -s)
ARCH_NAME=$(uname -m)

# Resolve physical directory path if it exists (handles symlinks such as /tmp -> /private/tmp).
phys_dir() {
    [ -n "$1" ] && [ -d "$1" ] || return 0
    (cd -- "$1" 2>/dev/null && pwd -P 2>/dev/null) || true
}

# Print the last $2 lines of $1 to stderr with local workspace, scratch, compiler, temp, home,
# and host strings redacted using fixed-string replacement (never regex interpolation).
print_sanitized_log() {
    _lf=$1
    _nl=$2
    [ -r "$_lf" ] || return 0
    _hname=$(uname -n 2>/dev/null || true)
    case $_hname in localhost | localhost.*) _hname= ;; esac
    _hshort=${_hname%%.*}
    case $_hshort in localhost) _hshort= ;; esac
    _tmpv=${TMPDIR:-/tmp}
    _tmpv=${_tmpv%/}
    tail -n "$_nl" -- "$_lf" 2>/dev/null | \
        _R_WORK="$WORK" \
        _R_WORKP="$(phys_dir "$WORK")" \
        _R_REPO="$REPO" \
        _R_REPOP="$(phys_dir "$REPO")" \
        _R_CWD="$CALL_DIR" \
        _R_CWDP="$(phys_dir "$CALL_DIR")" \
        _R_BDIR="$BLOOD_DIR" \
        _R_BDIRP="$(phys_dir "$BLOOD_DIR")" \
        _R_TMP="$_tmpv" \
        _R_TMPP="$(phys_dir "$_tmpv")" \
        _R_HOME="${HOME:-}" \
        _R_HOMEP="$(phys_dir "${HOME:-}")" \
        _R_HOST="$_hname" \
        _R_HOSTS="$_hshort" \
        awk '
        function add_rule(pat, rep,    i, tp, tr) {
            sub(/\/+$/, "", pat)
            if (length(pat) < 2) return
            for (i = 1; i <= n; i++) if (P[i] == pat) return
            n++
            P[n] = pat
            R[n] = rep
            for (i = n; i > 1 && length(P[i]) > length(P[i - 1]); i--) {
                tp = P[i]; P[i] = P[i - 1]; P[i - 1] = tp
                tr = R[i]; R[i] = R[i - 1]; R[i - 1] = tr
            }
        }
        function repl_all(s, pat, rep,    out, pos, plen) {
            plen = length(pat)
            out = ""
            while ((pos = index(s, pat)) > 0) {
                out = out substr(s, 1, pos - 1) rep
                s = substr(s, pos + plen)
            }
            return out s
        }
        BEGIN {
            n = 0
            add_rule(ENVIRON["_R_WORK"], "<work>")
            add_rule(ENVIRON["_R_WORKP"], "<work>")
            add_rule(ENVIRON["_R_REPO"], "<repo>")
            add_rule(ENVIRON["_R_REPOP"], "<repo>")
            add_rule(ENVIRON["_R_BDIR"], "<blood-dir>")
            add_rule(ENVIRON["_R_BDIRP"], "<blood-dir>")
            add_rule(ENVIRON["_R_HOME"], "<home>")
            add_rule(ENVIRON["_R_HOMEP"], "<home>")
            add_rule(ENVIRON["_R_CWD"], "<cwd>")
            add_rule(ENVIRON["_R_CWDP"], "<cwd>")
            if (ENVIRON["_R_TMP"] != "/tmp") add_rule(ENVIRON["_R_TMP"], "<tmp>")
            if (ENVIRON["_R_TMPP"] != "/tmp") add_rule(ENVIRON["_R_TMPP"], "<tmp>")
            if (length(ENVIRON["_R_HOST"]) >= 3) add_rule(ENVIRON["_R_HOST"], "<host>")
            if (length(ENVIRON["_R_HOSTS"]) >= 4) add_rule(ENVIRON["_R_HOSTS"], "<host>")
        }
        {
            line = $0
            for (i = 1; i <= n; i++) {
                line = repl_all(line, P[i], R[i])
            }
            print line
        }
        ' >&2 || true
}

# Time a single child command inside one already-started Perl process so interpreter startup and
# optional directory changes are completely excluded from the timed interval.
# Args: <cwd|empty> <in_file> <out_file> <err_file|"="> <cmd...>
# Prints `<elapsed_ms> <exit_code>` to stdout on normal exec, or exits non-zero if setup fails.
time_exec_ms_rc() {
    _cwd=$1
    _in_file=$2
    _out_file=$3
    _err_file=$4
    shift 4
    perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e '
        my ($cwd, $inf, $outf, $errf, @cmd) = @ARGV;
        if (length($cwd) > 0) {
            chdir($cwd) or die "chdir failed\n";
        }
        my $t0 = clock_gettime(CLOCK_MONOTONIC);
        my $pid = fork();
        die "fork failed\n" unless defined $pid;
        if ($pid == 0) {
            open(STDIN, "<", $inf) or _exit_err(126);
            open(STDOUT, ">", $outf) or _exit_err(126);
            if ($errf eq "=") {
                open(STDERR, ">&STDOUT") or _exit_err(126);
            } else {
                open(STDERR, ">", $errf) or _exit_err(126);
            }
            exec { $cmd[0] } @cmd;
            _exit_err(127);
        }
        waitpid($pid, 0);
        my $t1 = clock_gettime(CLOCK_MONOTONIC);
        my $rc = ($? & 127) ? (128 + ($? & 127)) : ($? >> 8);
        my $ms = ($t1 - $t0) * 1000.0;
        $ms = 0.0 if $ms < 0.0;
        printf "%.3f %d\n", $ms, $rc;
        sub _exit_err { require POSIX; POSIX::_exit($_[0]); }
    ' -- "$_cwd" "$_in_file" "$_out_file" "$_err_file" "$@"
}

median_num() {
    sort -n | awk '{ a[NR] = $1 } END {
        if (NR == 0) { print "0"; exit }
        if (NR % 2 == 1) printf "%s\n", a[(NR + 1) / 2]
        else printf "%.6f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2.0
    }'
}

file_bytes() {
    _fb=$( (wc -c < "$1") 2>/dev/null | tr -d ' \t\n') || _fb=
    if is_uint "$_fb"; then
        printf '%s\n' "$_fb"
        return 0
    fi
    printf 'null\n'
    return 1
}

sha256_file() {
    _sh=
    if command -v sha256sum >/dev/null 2>&1; then
        _sh=$(sha256sum -- "$1" 2>/dev/null | awk '{ print $1 }') || _sh=
    elif command -v shasum >/dev/null 2>&1; then
        _sh=$(shasum -a 256 -- "$1" 2>/dev/null | awk '{ print $1 }') || _sh=
    fi
    if [ -n "$_sh" ]; then
        printf '%s\n' "$_sh"
    else
        printf 'null\n'
    fi
}

host_cpu() {
    if [ "$OS_NAME" = Linux ] && [ -r /proc/cpuinfo ]; then
        awk -F: '/^model name/{sub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo
    elif [ "$OS_NAME" = Darwin ] && command -v sysctl >/dev/null 2>&1; then
        sysctl -n machdep.cpu.brand_string 2>/dev/null || printf 'unknown\n'
    else
        printf 'unknown\n'
    fi
}

host_cores() {
    if [ "$OS_NAME" = Darwin ] && command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.ncpu 2>/dev/null || printf '0\n'
    else
        getconf _NPROCESSORS_ONLN 2>/dev/null || printf '0\n'
    fi
}

host_mem_bytes() {
    if [ "$OS_NAME" = Linux ] && [ -r /proc/meminfo ]; then
        awk '/^MemTotal:/{ printf "%.0f\n", $2 * 1024; exit }' /proc/meminfo
    elif [ "$OS_NAME" = Darwin ] && command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.memsize 2>/dev/null || printf '0\n'
    else
        printf '0\n'
    fi
}

host_load_1m() {
    if [ -r /proc/loadavg ]; then
        awk '{ print $1 }' /proc/loadavg
    elif [ "$OS_NAME" = Darwin ] && command -v sysctl >/dev/null 2>&1; then
        sysctl -n vm.loadavg 2>/dev/null | awk '{ gsub(/[{}]/, ""); print $1 }'
    else
        printf 'null\n'
    fi
}

read_steal_jiffies() {
    if [ "$OS_NAME" = Linux ] && [ -r /proc/stat ]; then
        awk '/^cpu /{ if (NF >= 9) print $9; else print "null"; exit }' /proc/stat
    else
        printf 'null\n'
    fi
}

# Measure elapsed ms, peak RSS in bytes, and exact exit status of a command inside one Perl
# timing wrapper. Args: <cwd|empty> <in_file> <log_file> <time_file> <cmd...>
# Prints `<elapsed_ms> <bytes|null> <exit_code>` to stdout (or `0 null 127` if exec setup fails).
measure_timed_rss_ms_rc() {
    _mcwd=$1
    _in_f=$2
    _log_f=$3
    _tf=$4
    shift 4
    _rss=null
    if [ -x /usr/bin/time ] && [ "$OS_NAME" = Linux ]; then
        _pair=$(time_exec_ms_rc "$_mcwd" "$_in_f" "$_log_f" "=" /usr/bin/time -v -o "$_tf" "$@") || { printf '0 null 127\n'; return 0; }
        set -- $_pair
        _ms=$1
        _rc=$2
        _kb=$(awk -F: '/Maximum resident set size/{ gsub(/[^0-9]/, "", $2); print $2; exit }' "$_tf" 2>/dev/null || true)
        if is_uint "$_kb"; then
            _rss=$(awk -v kb="$_kb" 'BEGIN { printf "%.0f\n", kb * 1024 }')
        fi
        printf '%s %s %s\n' "$_ms" "$_rss" "$_rc"
        return 0
    elif [ -x /usr/bin/time ] && [ "$OS_NAME" = Darwin ]; then
        _pair=$(time_exec_ms_rc "$_mcwd" "$_in_f" "$_log_f" "$_tf" /usr/bin/time -l "$@") || { printf '0 null 127\n'; return 0; }
        set -- $_pair
        _ms=$1
        _rc=$2
        _b=$(awk '/maximum resident set size/{ print $1; exit }' "$_tf" 2>/dev/null || true)
        (cat -- "$_tf" >> "$_log_f") 2>/dev/null || true
        if is_uint "$_b"; then
            _rss=$_b
        fi
        printf '%s %s %s\n' "$_ms" "$_rss" "$_rc"
        return 0
    fi
    _pair=$(time_exec_ms_rc "$_mcwd" "$_in_f" "$_log_f" "=" "$@") || { printf '0 null 127\n'; return 0; }
    set -- $_pair
    printf '%s null %s\n' "$1" "$2"
}

# Measure peak RSS in bytes of a command, printing `<bytes|null>` and returning its exit status.
measure_rss_bytes() {
    _in_f=$1
    _log_f=$2
    _tf=$3
    shift 3
    _triple=$(measure_timed_rss_ms_rc "" "$_in_f" "$_log_f" "$_tf" "$@")
    set -- $_triple
    printf '%s\n' "$2"
    return "$3"
}

sign_darwin() {
    if [ "$OS_NAME" = Darwin ] && command -v codesign >/dev/null 2>&1; then
        codesign -f -s - "$1" >/dev/null 2>&1 || true
    fi
}

strip_copy_bytes() {
    _src=$1
    _dst=$2
    if ! command -v strip >/dev/null 2>&1; then
        printf 'null\n'
        return 0
    fi
    cp -- "$_src" "$_dst" 2>/dev/null || { printf 'null\n'; return 0; }
    if [ "$OS_NAME" = Darwin ]; then
        # Plain `strip` removes local/debug symbols on Mach-O executables without expanding them.
        strip "$_dst" >/dev/null 2>&1 || { rm -f -- "$_dst" 2>/dev/null || true; printf 'null\n'; return 0; }
    else
        strip --strip-all -- "$_dst" >/dev/null 2>&1 || strip -- "$_dst" >/dev/null 2>&1 || { rm -f -- "$_dst" 2>/dev/null || true; printf 'null\n'; return 0; }
    fi
    file_bytes "$_dst" || true
    rm -f -- "$_dst" 2>/dev/null || true
}

run_pinned() {
    if [ -n "$PIN_CORE" ] && [ "$OS_NAME" = Linux ]; then
        taskset -c "$PIN_CORE" "$@"
    else
        "$@"
    fi
}

# Parse `blood --version` stdout (never stderr) into strict sanitized fields:
#   VER_CLEAN  (e.g. `blood 0.0.12`, else empty)
#   IMG_CLEAN  (first `#<hex>` = compiler `value.image` per compiler/drive/cli.blood:339)
#   VINT_CLEAN (`store vintage #<hex>` per compiler/drive/cli.blood:335-336)
parse_blood_version() {
    _line=$1
    VER_CLEAN=$(printf '%s\n' "$_line" | sed -n 's/^blood \([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\([A-Za-z0-9.+-]*\)\{0,1\}\).*/blood \1/p')
    IMG_CLEAN=$(printf '%s\n' "$_line" | sed -n 's/^blood [0-9][^ ]* (#\([0-9a-fA-F][0-9a-fA-F]*\)[,)].*/\1/p')
    VINT_CLEAN=$(printf '%s\n' "$_line" | sed -n 's/^blood [0-9][^ ]* (.*store vintage #\([0-9a-fA-F][0-9a-fA-F]*\)).*/\1/p')
}

validate_row() {
    jq -e '
        type == "object"
        and .schema_version == 1
        and .v == "blood.app-bench/1"
        and (.app | type == "string" and length > 0)
        and (.opt | IN(0, 1, 2, 3))
        and (.lto | IN("off", "thin", "full"))
        and (.wasm_bytes == null or (.wasm_bytes | type == "number"))
        and (.blood_version == null or (.blood_version | test("^blood [0-9]+\\.[0-9]+\\.[0-9]+([A-Za-z0-9.+-]+)?$")))
        and (.host_profile | type == "object" and has("os") and has("arch") and has("cpu") and has("cores") and has("mem_bytes") and (has("hostname") | not))
        and (.metrics | type == "object" and (keys | all(test("(_ms|_ns|_bytes|_mib_s|_count)$"))))
    ' >/dev/null
}

if [ "$SELFTEST" -eq 1 ]; then
    _med=$(printf '12.5\n3.5\n6.4\n13.3\n7.0\n' | median_num)
    [ "$_med" = "7.0" ] || die "selftest median odd failed: $_med"
    _mede=$(printf '10\n20\n30\n40\n' | median_num)
    [ "$(awk -v v="$_mede" 'BEGIN { print (v == 25) ? "ok" : "bad" }')" = "ok" ] || die "selftest median even failed: $_mede"
    parse_blood_version "blood 0.0.12 (#c289a641, store vintage #6d46aeab)"
    [ "$VER_CLEAN" = "blood 0.0.12" ] || die "selftest version parse failed: $VER_CLEAN"
    [ "$IMG_CLEAN" = "c289a641" ] || die "selftest image parse failed: $IMG_CLEAN"
    [ "$VINT_CLEAN" = "6d46aeab" ] || die "selftest vintage parse failed: $VINT_CLEAN"
    parse_blood_version "warning: /opt/private/bin/blood wrapper"
    [ -z "$VER_CLEAN" ] && [ -z "$IMG_CLEAN" ] && [ -z "$VINT_CLEAN" ] || die "selftest accepted raw warning line"
    _st_pair=$(time_exec_ms_rc "/tmp" /dev/null /dev/null "=" sh -c 'exit 1')
    set -- $_st_pair
    [ "$2" = "1" ] || die "selftest time_exec_ms_rc rc failed: $_st_pair"
    _st_log=$(mktemp "${TMPDIR:-/tmp}/tui-stack-st.XXXXXX" 2>/dev/null) || die "selftest mktemp failed (check TMPDIR)"
    _st_saved_work=$WORK
    _st_saved_repo=$REPO
    WORK=/opt/example/scratch-secret
    REPO=/opt/example/repo-secret
    (printf 'err in %s and %s/bin\n' "$WORK" "$REPO" > "$_st_log") 2>/dev/null || { rm -f -- "$_st_log" 2>/dev/null || true; die "selftest write failed"; }
    _st_red=$(print_sanitized_log "$_st_log" 5 2>&1)
    WORK=$_st_saved_work
    REPO=$_st_saved_repo
    rm -f -- "$_st_log" 2>/dev/null || true
    [ "$_st_red" = "err in <work> and <repo>/bin" ] || die "selftest log redaction failed"
    _st_fb_err=$(file_bytes /opt/nonexistent-secret-file 2>&1 >/dev/null || true)
    [ -z "$_st_fb_err" ] || die "selftest file_bytes leaked stderr"
    _st_fb_val=$(file_bytes /opt/nonexistent-secret-file 2>/dev/null || true)
    [ "$_st_fb_val" = "null" ] || die "selftest file_bytes missing value failed"
    jq -n '{
        schema_version: 1,
        v: "blood.app-bench/1",
        recorded_at: "2026-01-01T00:00:00Z",
        app: "bfzf",
        package: "apps/bfzf",
        entry: "bfzf.main",
        repo_rev: "0000000000",
        repo_dirty: false,
        blood_version: "blood 0.0.12",
        blood_rev: null,
        blood_image: "c289a641",
        store_vintage: "6d46aeab",
        profile: "release",
        opt: 2,
        lto: "thin",
        target: null,
        check_warm_1line_ms: 12.345,
        wasm_bytes: null,
        host_profile: { os: "Linux", arch: "x86_64", cpu: "test", cores: 1, mem_bytes: 1024 },
        host_load_1m: 0.1,
        steal_jiffies: 0,
        peak_rss_floor_bytes: 1048576,
        metrics: { build_cold_ms: 100.0, binary_bytes: 1024, cli_verdict_ms: 3.5, cli_verdict_mib_s: 900.0, cli_verdict_matches_count: 60 }
    }' | validate_row || die "selftest valid row rejected"
    if jq -n '{schema_version:1,v:"blood.app-bench/1",app:"x",opt:2,lto:"thin",wasm_bytes:null,blood_version:"blood 0.0.12",host_profile:{os:"L",arch:"x",cpu:"c",cores:1,mem_bytes:1},metrics:{bad_key:1}}' | validate_row; then
        die "selftest accepted unsuffixed metric key"
    fi
    if jq -n '{schema_version:1,v:"blood.app-bench/1",app:"x",opt:2,lto:"thin",wasm_bytes:null,blood_version:"/opt/x/blood",host_profile:{os:"L",arch:"x",cpu:"c",cores:1,mem_bytes:1},metrics:{a_ms:1}}' | validate_row; then
        die "selftest accepted path in blood_version"
    fi
    printf 'tui-stack/run: selftest ok\n'
    exit 0
fi

# Validate app list (noglob + reject empty/trailing commas)
case $APPS in '' | ,* | *, | *,,*) die "invalid --apps list" ;; esac
APP_LIST=
_old_ifs=$IFS
IFS=,
set -f
for _a in $APPS; do
    case $_a in
        bfzf) APP_LIST="${APP_LIST} ${_a}" ;;
        *) set +f; IFS=$_old_ifs; die "unknown app in --apps (expected bfzf)" ;;
    esac
done
set +f
IFS=$_old_ifs
[ -n "$APP_LIST" ] || die "empty --apps list"

if [ -n "$PIN_CORE" ]; then
    [ "$OS_NAME" = Linux ] || die "--pin-core is only supported on Linux"
    command -v taskset >/dev/null 2>&1 || die "--pin-core requires taskset on Linux"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    jq -n \
        --arg apps "$APPS" \
        --arg out "$OUT_DISPLAY" \
        --arg profile "$PROFILE" \
        --argjson opt "$OPT" \
        --arg lto "$LTO" \
        --arg target "$TARGET" \
        --argjson runs "$RUNS" \
        --argjson warmup "$WARMUP" \
        --arg pin_core "$PIN_CORE" \
        --argjson threads "$THREADS" \
        --arg corpus_rev "$CORPUS_REV" \
        --argjson warm_1line "$MEASURE_WARM_1LINE" \
        '{dry_run:true, v:"blood.app-bench/1", apps:($apps|split(",")), out:$out, profile:$profile, opt:$opt, lto:$lto, target:(if $target=="" then null else $target end), runs:$runs, warmup:$warmup, pin_core:(if $pin_core=="" then null else $pin_core end), threads:$threads, corpus_rev:$corpus_rev, measure_warm_1line:($warm_1line==1)}'
    exit 0
fi

# Verify requested Linux CPU affinity up front so `taskset` exit 1 can never be confused with `bfzf`.
if [ -n "$PIN_CORE" ] && [ "$OS_NAME" = Linux ]; then
    taskset -c "$PIN_CORE" true >/dev/null 2>&1 || die "cannot apply requested --pin-core affinity"
fi

# Resolve relative slash-containing `--blood` against CALL_DIR before running inside SRC_DIR.
case $BLOOD_BIN in
    /*)
        [ -x "$BLOOD_BIN" ] || die "--blood binary is not executable"
        BLOOD_DIR=$(dirname -- "$BLOOD_BIN")
        ;;
    */*)
        [ -x "$BLOOD_BIN" ] || die "--blood binary is not executable"
        BLOOD_DIR=$(cd -- "$CALL_DIR" 2>/dev/null && cd -- "$(dirname -- "$BLOOD_BIN")" 2>/dev/null && pwd 2>/dev/null) || die "cannot resolve --blood directory"
        BLOOD_BIN="$BLOOD_DIR/$(basename -- "$BLOOD_BIN")"
        ;;
    *)
        _bpath=$(command -v "$BLOOD_BIN" 2>/dev/null) || die "--blood binary not found in PATH"
        case $_bpath in /*) BLOOD_DIR=$(dirname -- "$_bpath") ;; esac
        ;;
esac

# Resolve relative `--out` against CALL_DIR too (never emitted into JSONL).
if [ "$OUT" != "-" ]; then
    case $OUT in
        /*) ;;
        *) OUT="$CALL_DIR/$OUT" ;;
    esac
fi

_raw_ver=$("$BLOOD_BIN" --version 2>/dev/null | awk 'NR==1{print; exit}') || _raw_ver=
VER_CLEAN=; IMG_CLEAN=; VINT_CLEAN=
parse_blood_version "$_raw_ver"
BLOOD_VERSION=$VER_CLEAN
BLOOD_IMAGE=$IMG_CLEAN
STORE_VINTAGE=$VINT_CLEAN
if [ -n "$BLOOD_IMAGE_ARG" ]; then
    BLOOD_IMAGE=$BLOOD_IMAGE_ARG
fi
BLOOD_REV=$BLOOD_REV_ARG

REPO_REV=$(git -C "$REPO" rev-parse --short=10 HEAD 2>/dev/null || printf 'unknown')
if [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null || true)" ]; then
    REPO_DIRTY=true
else
    REPO_DIRTY=false
fi

HOST_CPU=$(host_cpu)
[ -n "$HOST_CPU" ] || HOST_CPU=unknown
HOST_CORES=$(host_cores)
is_uint "$HOST_CORES" || HOST_CORES=0
HOST_MEM=$(host_mem_bytes)
is_uint "$HOST_MEM" || HOST_MEM=0

WORK=$(mktemp -d "${TMPDIR:-/tmp}/tui-stack-bench.XXXXXX" 2>/dev/null) || die "cannot create temp dir (check TMPDIR)"
WORK=$(cd -- "$WORK" 2>/dev/null && pwd 2>/dev/null) || die "cannot resolve temp dir"
restore_touched() {
    if [ -n "$TOUCH_ACTIVE_DST" ] && [ -f "$TOUCH_ACTIVE_SRC" ]; then
        rm -f -- "$TOUCH_ACTIVE_DST" 2>/dev/null || true
        if [ ! -e "$TOUCH_ACTIVE_DST" ] && [ ! -L "$TOUCH_ACTIVE_DST" ]; then
            cp -- "$TOUCH_ACTIVE_SRC" "$TOUCH_ACTIVE_DST" 2>/dev/null || true
        fi
    fi
    TOUCH_ACTIVE_DST=
    TOUCH_ACTIVE_SRC=
}
cleanup() {
    restore_touched
    if [ "$KEEP_WORK" -eq 0 ]; then
        rm -rf -- "$WORK" 2>/dev/null || true
    else
        note "kept scratch dir under TMPDIR: $(basename -- "$WORK")"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

_rc=0
RSS_FLOOR=$(measure_rss_bytes /dev/null "$WORK/rss-floor.log" "$WORK/rss-floor.txt" true) || _rc=$?
[ "$_rc" -eq 0 ] || RSS_FLOOR=null
is_uint "$RSS_FLOOR" || RSS_FLOOR=null

# Build a hardlinked/cloned scratch tree when measuring 1-line incremental check so the live
# checkout is never written to. Remove partial destination dirs before retrying on cross-FS failure.
SRC_DIR=$REPO
if [ "$MEASURE_WARM_1LINE" -eq 1 ]; then
    SRC_DIR=$WORK/src
    mkdir -p -- "$SRC_DIR" 2>/dev/null || die "cannot create scratch source dir"
    for _path in "$REPO"/*; do
        [ -e "$_path" ] || continue
        _base=$(basename -- "$_path")
        case $_base in
            target | .git | .blood* | *.db | *.db-*) continue ;;
        esac
        _dest="$SRC_DIR/$_base"
        if [ "$OS_NAME" = Darwin ]; then
            cp -cR -- "$_path" "$_dest" 2>/dev/null || {
                rm -rf -- "$_dest" 2>/dev/null || true
                cp -R -- "$_path" "$_dest" 2>/dev/null || die "cannot populate scratch source dir"
            }
        else
            cp -al -- "$_path" "$_dest" 2>/dev/null || {
                rm -rf -- "$_dest" 2>/dev/null || true
                cp -a -- "$_path" "$_dest" 2>/dev/null || die "cannot populate scratch source dir"
            }
        fi
    done
fi

emit_row() {
    _row=$1
    printf '%s\n' "$_row" | validate_row || die "generated row failed schema check"
    if [ "$OUT" = "-" ]; then
        printf '%s\n' "$_row"
    else
        mkdir -p -- "$(dirname -- "$OUT")" 2>/dev/null || die "cannot create parent directory for --out"
        (printf '%s\n' "$_row" >> "$OUT") 2>/dev/null || die "cannot write to --out"
    fi
}

measure_compile() {
    _app=$1
    _pkg=$2
    _entry=$3
    _touch_rel=$4
    _db=$WORK/db-$_app
    _bin=$WORK/bin-$_app
    rm -rf -- "$_db" "$_bin" 2>/dev/null || true

    _pair=$(time_exec_ms_rc "$SRC_DIR" /dev/null "$WORK/ck-$_app.log" "=" "$BLOOD_BIN" --db "$_db" check "$_pkg/") || die "failed to time blood check for $_pkg"
    set -- $_pair
    _ck_cold_ms=$1
    _crc=$2
    if [ "$_crc" -ne 0 ]; then
        print_sanitized_log "$WORK/ck-$_app.log" 30
        die "blood check failed for $_pkg (rc=$_crc)"
    fi

    _prof_flag=--release
    [ "$PROFILE" = dev ] && _prof_flag=--dev
    set -- "$BLOOD_BIN" --db "$_db" build "$_prof_flag" --opt "$OPT" --lto "$LTO"
    [ -n "$TARGET" ] && set -- "$@" --target "$TARGET"
    set -- "$@" "$_entry" -o "$_bin"
    _btriple=$(measure_timed_rss_ms_rc "$SRC_DIR" /dev/null "$WORK/build-$_app.log" "$WORK/brss-$_app.txt" "$@")
    set -- $_btriple
    _build_cold_ms=$1
    _build_rss=$2
    _brc=$3
    if [ "$_brc" -ne 0 ]; then
        print_sanitized_log "$WORK/build-$_app.log" 30
        die "blood build failed for $_entry (rc=$_brc)"
    fi
    is_uint "$_build_rss" || _build_rss=null
    [ -f "$_bin" ] || die "expected built binary missing for $_app"

    _pair=$(time_exec_ms_rc "$SRC_DIR" /dev/null "$WORK/ckw-$_app.log" "=" "$BLOOD_BIN" --db "$_db" check "$_pkg/") || die "failed to time warm noop check for $_pkg"
    set -- $_pair
    _ck_noop_ms=$1
    _crc=$2
    if [ "$_crc" -ne 0 ]; then
        print_sanitized_log "$WORK/ckw-$_app.log" 20
        die "warm noop check failed for $_pkg (rc=$_crc)"
    fi

    _ck_1line_ms=null
    if [ "$MEASURE_WARM_1LINE" -eq 1 ]; then
        _tf="$SRC_DIR/$_touch_rel"
        [ -f "$_tf" ] && [ ! -L "$_tf" ] || die "cannot touch $_touch_rel: not a regular file in scratch dir"
        _src_phys=$(phys_dir "$SRC_DIR")
        _tf_dir_phys=$(phys_dir "$(dirname -- "$_tf")")
        [ -n "$_src_phys" ] && [ -n "$_tf_dir_phys" ] || die "cannot resolve physical scratch dir for $_touch_rel"
        case $_tf_dir_phys in
            "$_src_phys" | "$_src_phys"/*) ;;
            *) die "cannot touch $_touch_rel: parent directory escapes scratch dir (symlinked tree?)" ;;
        esac
        _orig="$WORK/orig-$_app.blood"
        cp -- "$_tf" "$_orig" 2>/dev/null || die "cannot snapshot $_touch_rel in scratch dir"
        rm -f -- "$_tf" 2>/dev/null || die "cannot unlink $_touch_rel in scratch dir"
        [ ! -e "$_tf" ] && [ ! -L "$_tf" ] || die "cannot unlink $_touch_rel in scratch dir"
        TOUCH_ACTIVE_SRC=$_orig
        TOUCH_ACTIVE_DST=$_tf
        (cat -- "$_orig" > "$_tf" && printf '\n// bench-warm-1line-touch\n' >> "$_tf") 2>/dev/null || die "cannot write touched $_touch_rel in scratch dir"
        _t_ok=1
        _pair=$(time_exec_ms_rc "$SRC_DIR" /dev/null "$WORK/ck1-$_app.log" "=" "$BLOOD_BIN" --db "$_db" check "$_pkg/") || _t_ok=0
        restore_touched
        [ "$_t_ok" -eq 1 ] || die "failed to time warm 1-line check for $_pkg"
        set -- $_pair
        _ck_1line_ms=$1
        _crc=$2
        if [ "$_crc" -ne 0 ]; then
            print_sanitized_log "$WORK/ck1-$_app.log" 20
            die "warm 1-line check failed for $_pkg (rc=$_crc)"
        fi
    fi

    _bin_bytes=$(file_bytes "$_bin") || die "cannot read size of built binary for $_app"
    _strip_bytes=$(strip_copy_bytes "$_bin" "$WORK/bin-$_app.stripped")
    is_uint "$_strip_bytes" || _strip_bytes=null
    sign_darwin "$_bin"

    (jq -n \
        --arg bin "$_bin" \
        --argjson check_cold_ms "$_ck_cold_ms" \
        --argjson build_cold_ms "$_build_cold_ms" \
        --argjson check_warm_noop_ms "$_ck_noop_ms" \
        --argjson check_warm_1line_ms "$_ck_1line_ms" \
        --argjson build_peak_rss_bytes "$_build_rss" \
        --argjson binary_bytes "$_bin_bytes" \
        --argjson binary_stripped_bytes "$_strip_bytes" \
        '{bin:$bin, check_cold_ms:$check_cold_ms, build_cold_ms:$build_cold_ms, check_warm_noop_ms:$check_warm_noop_ms, check_warm_1line_ms:$check_warm_1line_ms, build_peak_rss_bytes:$build_peak_rss_bytes, binary_bytes:$binary_bytes, binary_stripped_bytes:$binary_stripped_bytes}' \
        > "$WORK/compile-$_app.json") 2>/dev/null || die "cannot write compile metadata for $_app"
}


run_bfzf_query() {
    _bin=$1
    _corpus=$2
    _query=$3
    _cbytes=$4
    _slug=$5
    # Run the entire warmup + timed loop inside a single (optionally `taskset`-pinned) Perl process
    # so Perl startup is excluded from every timing and `taskset` cannot forge `bfzf` exit status 1.
    _qlog=$WORK/bfzf-q-$_slug.txt
    _rc=0
    (run_pinned perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e '
        my ($bin, $threads, $query, $corpus, $outf, $errf, $warmup, $runs) = @ARGV;
        my $matches = 0;
        for (my $i = 0; $i < $warmup + $runs; $i++) {
            my $t0 = clock_gettime(CLOCK_MONOTONIC);
            my $pid = fork();
            die "fork failed\n" unless defined $pid;
            if ($pid == 0) {
                open(STDIN, "<", $corpus) or _die_child(126);
                open(STDOUT, ">", $outf) or _die_child(126);
                open(STDERR, ">", $errf) or _die_child(126);
                exec { $bin } $bin, "-j", $threads, "-f", $query;
                _die_child(127);
            }
            waitpid($pid, 0);
            my $t1 = clock_gettime(CLOCK_MONOTONIC);
            my $rc = ($? & 127) ? (128 + ($? & 127)) : ($? >> 8);
            if ($rc != 0 && $rc != 1) {
                exit($rc);
            }
            if ($i >= $warmup) {
                my $ms = ($t1 - $t0) * 1000.0;
                $ms = 0.0 if $ms < 0.0;
                open(my $fh, "<", $outf) or die "open out failed\n";
                my $cnt = 0;
                $cnt++ while <$fh>;
                close($fh);
                $matches = $cnt;
                printf "SAMPLE %.6f\n", $ms;
            }
        }
        printf "MATCHES %d\n", $matches;
        printf "DONE 1\n";
        sub _die_child { require POSIX; POSIX::_exit($_[0]); }
    ' -- "$_bin" "$THREADS" "$_query" "$_corpus" "$WORK/bfzf-out.txt" "$WORK/bfzf-err-$_slug.log" "$WARMUP" "$RUNS" > "$_qlog" 2>"$WORK/bfzf-wrap-$_slug.log") 2>/dev/null || _rc=$?
    if [ "$_rc" -ne 0 ] || ! grep -q '^DONE 1$' -- "$_qlog" 2>/dev/null; then
        print_sanitized_log "$WORK/bfzf-err-$_slug.log" 20
        die "bfzf query failed (rc=$_rc): $_query"
    fi
    _med_ms=$(awk '/^SAMPLE /{ print $2 }' "$_qlog" 2>/dev/null | median_num)
    _matches=$(awk '/^MATCHES /{ print $2; exit }' "$_qlog" 2>/dev/null)
    _mib_s=$(awk -v b="$_cbytes" -v ms="$_med_ms" 'BEGIN { if (ms <= 0) print 0; else printf "%.2f\n", (b / 1048576.0) / (ms / 1000.0) }')
    printf '{"%s_ms":%s,"%s_mib_s":%s,"%s_matches_count":%s}\n' "$_slug" "$_med_ms" "$_slug" "$_mib_s" "$_slug" "$_matches"
}

run_bfzf() {
    note "building bfzf ($PROFILE, opt=$OPT, lto=$LTO)..."
    measure_compile bfzf apps/bfzf bfzf.main apps/bfzf/main.blood
    _bin=$(jq -r .bin "$WORK/compile-bfzf.json" 2>/dev/null) || die "cannot read compile metadata for bfzf"
    _load=$(host_load_1m)
    case $_load in '' | null | *[!0-9.]*) _load=null ;; esac
    _steal=$(read_steal_jiffies)
    is_uint "$_steal" || _steal=null
    _now=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    _resolved_full=
    if _resolved_full=$(git -C "$REPO" rev-parse --verify --end-of-options "${CORPUS_REV}^{commit}" 2>/dev/null); then
        :
    elif [ "$CORPUS_REV_SET" -eq 0 ]; then
        _resolved_full=$(git -C "$REPO" rev-parse --verify HEAD^{commit} 2>/dev/null) \
            || die "cannot resolve default corpus rev $CORPUS_REV or HEAD"
    else
        die "invalid --corpus-rev (not a commit in repository)"
    fi
    _eff_corpus_sha=$(printf '%s\n' "$_resolved_full" | cut -c1-10)
    _rt_metrics='{}'
    _corpus_meta='null'
    if [ -z "$TARGET" ]; then
        (git -C "$REPO" ls-tree -r --name-only "$_resolved_full" > "$WORK/paths-raw.txt") 2>/dev/null || die "failed to read corpus tree"
        _uniq=$( (wc -l < "$WORK/paths-raw.txt") 2>/dev/null | tr -d ' \t\n') || _uniq=0
        is_uint "$_uniq" && [ "$_uniq" -ge 1 ] || die "empty corpus at $_eff_corpus_sha"
        (awk 'BEGIN { target = 100000 } { a[NR] = $0 } END { for (i = 0; i < target; i++) print a[(i % NR) + 1] }' \
            "$WORK/paths-raw.txt" > "$WORK/corpus-100k.txt") 2>/dev/null || die "failed to build corpus file"
        _cbytes=$(file_bytes "$WORK/corpus-100k.txt") || die "cannot read corpus size"
        _csha=$(sha256_file "$WORK/corpus-100k.txt")
        note "running bfzf -j $THREADS on 100k-line corpus ($_uniq unique @ $_eff_corpus_sha, $_cbytes B)..."
        _q1=$(run_bfzf_query "$_bin" "$WORK/corpus-100k.txt" "instclose" "$_cbytes" q_instclose)
        _q2=$(run_bfzf_query "$_bin" "$WORK/corpus-100k.txt" "cli_verdict" "$_cbytes" q_cli_verdict)
        _q3=$(run_bfzf_query "$_bin" "$WORK/corpus-100k.txt" "test" "$_cbytes" q_test)
        _q4=$(run_bfzf_query "$_bin" "$WORK/corpus-100k.txt" "compiler blood !test" "$_cbytes" q_multi)
        _rc=0
        if [ -n "$PIN_CORE" ] && [ "$OS_NAME" = Linux ]; then
            _rt_rss=$(measure_rss_bytes "$WORK/corpus-100k.txt" "$WORK/rrss-bfzf.log" "$WORK/rrss-bfzf.txt" \
                taskset -c "$PIN_CORE" sh -c 'rc=0; "$1" -j "$2" -f "test" >/dev/null || rc=$?; [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ] && exit 0; exit "$rc"' _ "$_bin" "$THREADS") || _rc=$?
        else
            _rt_rss=$(measure_rss_bytes "$WORK/corpus-100k.txt" "$WORK/rrss-bfzf.log" "$WORK/rrss-bfzf.txt" \
                sh -c 'rc=0; "$1" -j "$2" -f "test" >/dev/null || rc=$?; [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ] && exit 0; exit "$rc"' _ "$_bin" "$THREADS") || _rc=$?
        fi
        if [ "$_rc" -ne 0 ]; then
            print_sanitized_log "$WORK/rrss-bfzf.log" 20
            die "bfzf RSS pass failed (rc=$_rc)"
        fi
        is_uint "$_rt_rss" || _rt_rss=null
        _rt_metrics=$(jq -n --argjson q1 "$_q1" --argjson q2 "$_q2" --argjson q3 "$_q3" --argjson q4 "$_q4" --argjson rss "$_rt_rss" \
            '($q1 + $q2 + $q3 + $q4 + {runtime_peak_rss_bytes: $rss}) | with_entries(select(.value != null))')
        _corpus_meta=$(jq -n --arg rev "$_eff_corpus_sha" --argjson uniq "$_uniq" --argjson bytes "$_cbytes" --arg sha "$_csha" \
            '{rev:$rev, unique_lines:$uniq, lines:100000, bytes:$bytes, sha256:(if $sha=="null" then null else $sha end)}')
    fi

    _row=$(jq -cn \
        --slurpfile c "$WORK/compile-bfzf.json" \
        --argjson rt "$_rt_metrics" \
        --argjson corpus "$_corpus_meta" \
        --arg recorded_at "$_now" \
        --arg repo_rev "$REPO_REV" \
        --argjson repo_dirty "$REPO_DIRTY" \
        --arg blood_version "$BLOOD_VERSION" \
        --arg blood_rev "$BLOOD_REV" \
        --arg blood_image "$BLOOD_IMAGE" \
        --arg store_vintage "$STORE_VINTAGE" \
        --arg profile "$PROFILE" \
        --argjson opt "$OPT" \
        --arg lto "$LTO" \
        --arg target "$TARGET" \
        --argjson runs "$RUNS" --argjson warmup "$WARMUP" --argjson threads "$THREADS" --arg pin_core "$PIN_CORE" \
        --arg os "$OS_NAME" --arg arch "$ARCH_NAME" --arg cpu "$HOST_CPU" \
        --argjson cores "$HOST_CORES" --argjson mem_bytes "$HOST_MEM" \
        --argjson load "$_load" --argjson steal "$_steal" --argjson rss_floor "$RSS_FLOOR" '
        ($c[0] | del(.bin) | with_entries(select(.value != null))) as $cm |
        {
            schema_version: 1,
            v: "blood.app-bench/1",
            recorded_at: $recorded_at,
            app: "bfzf",
            package: "apps/bfzf",
            entry: "bfzf.main",
            repo_rev: $repo_rev,
            repo_dirty: $repo_dirty,
            blood_version: (if $blood_version == "" then null else $blood_version end),
            blood_rev: (if $blood_rev == "" then null else $blood_rev end),
            blood_image: (if $blood_image == "" then null else $blood_image end),
            store_vintage: (if $store_vintage == "" then null else $store_vintage end),
            profile: $profile,
            opt: $opt,
            lto: $lto,
            target: (if $target == "" then null else $target end),
            runs: $runs,
            warmup: $warmup,
            threads: $threads,
            pin_core: (if $pin_core == "" then null else $pin_core end),
            corpus: $corpus,
            check_warm_1line_ms: $c[0].check_warm_1line_ms,
            wasm_bytes: null,
            host_profile: { os: $os, arch: $arch, cpu: $cpu, cores: $cores, mem_bytes: $mem_bytes },
            host_load_1m: $load,
            steal_jiffies: $steal,
            peak_rss_floor_bytes: $rss_floor,
            metrics: ($cm + $rt)
        }
    ' 2>/dev/null) || die "cannot format bfzf result"
    emit_row "$_row"
}

for _app in $APP_LIST; do
    case $_app in
        bfzf) run_bfzf ;;
    esac
done