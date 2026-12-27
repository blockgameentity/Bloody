#!/bin/sh
# Reproducible bsqlite ACID/read benchmark driver.
#
#   sh pkg/bsqlite/oracle/bench_acid_gen.sh          # once: fixtures + helper
#   sh pkg/bsqlite/oracle/bench_acid.sh --quick      # smoke
#   sh pkg/bsqlite/oracle/bench_acid.sh --extras     # add Turso + DuckDB reads
#
# Every engine gets the same SQL, the same WAL/synchronous setting and the same
# stdout sink.  Reads are measured cold (database page cache evicted), warm
# (median of --warm-runs after --warmups) and with peak RSS.  Writes start from
# a fresh copy of its workload base under target/oracle/fixtures for every run, end with
# PRAGMA wal_checkpoint(TRUNCATE), then are verified with SQLite's own
# integrity_check / foreign_key_check plus a logical-content SHA-256.
#
# Optional engines are only added when their path exists and --extras is given
# (or when an explicit --turso/--duckdb path is passed).  DuckDB is read-only.
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
oracle=${ORACLE_DIR:-"$root/target/oracle"}
default_sqlite="$oracle/sqlite3"
default_lib="$oracle/bench_acid_lib"
default_fixtures="$oracle/fixtures"
default_workloads="$oracle/workloads"
default_expected="$oracle/expected"
queries="$root/pkg/bsqlite/oracle/bench_acid_queries.tsv"

READ_METRICS=7
WRITE_WORKLOADS="bulk100k autocommit1k indexed_update indexed_delete mixed"
MODES="normal full"
TAB=$(printf '\t')
locked_fixtures_file=""

die() {
  printf 'bench_acid: %s\n' "$*" >&2
  exit 2
}

note() {
  printf 'bench_acid: %s\n' "$*" >&2
}

usage() {
  cat <<'USAGE'
usage: bench_acid [-h] [--sqlite SQLITE] [--lib LIB] [--bsqlite BSQLITE]
                  [--turso TURSO] [--duckdb DUCKDB] [--fixtures FIXTURES]
                  [--workloads WORKLOADS] [--expected EXPECTED] [--out OUT]
                  [--json JSON] [--markdown MARKDOWN] [--warm-runs WARM_RUNS]
                  [--cold-runs COLD_RUNS] [--warmups WARMUPS]
                  [--write-runs WRITE_RUNS]
                  [--write-cold-runs WRITE_COLD_RUNS]
                  [--cold-cache {fadvise,none}] [--extras] [--turso-writes]
                  [--reads-only] [--writes-only] [--quick] [--timeout TIMEOUT]

bsqlite ACID/read benchmark

options:
  -h, --help            show this help message and exit
  --sqlite SQLITE
  --lib LIB
  --bsqlite BSQLITE
  --turso TURSO
  --duckdb DUCKDB
  --fixtures FIXTURES
  --workloads WORKLOADS
  --expected EXPECTED
  --out OUT
  --json JSON
  --markdown MARKDOWN
  --warm-runs WARM_RUNS
  --cold-runs COLD_RUNS
  --warmups WARMUPS
  --write-runs WRITE_RUNS
  --write-cold-runs WRITE_COLD_RUNS
  --cold-cache {fadvise,none}
  --extras              also run Turso and DuckDB when present
  --turso-writes        also time Turso writes (very slow)
  --reads-only
  --writes-only
  --quick               one cold + three warm reads, one warm write run
  --timeout TIMEOUT     seconds before one engine run is killed
USAGE
}

parse_int() {
  _pi_flag=$1
  _pi_val=$2
  case "$_pi_val" in
    -*) _pi_rest=${_pi_val#-} ;;
    +*) _pi_rest=${_pi_val#+} ;;
    *) _pi_rest=$_pi_val ;;
  esac
  case "$_pi_rest" in
    ''|*[!0-9]*) die "argument $_pi_flag: invalid int value: $_pi_val" ;;
  esac
  printf '%s\n' "$_pi_val" | awk '{ printf "%.0f\n", $1 + 0 }'
}

parse_timeout_us() {
  _pt_val=$1
  awk -v v="$_pt_val" '
    BEGIN {
      if (v !~ /^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$/) exit 1
      x = v + 0
      if (x <= 0) { printf "0\n"; exit 0 }
      us = int(x * 1000000 + 0.5)
      if (us < 1) us = 1
      printf "%.0f\n", us
    }
  ' || die "argument --timeout: invalid float value: $_pt_val"
}

opt_sqlite=$default_sqlite
opt_lib=$default_lib
opt_bsqlite=""
opt_turso=""
opt_duckdb=""
opt_fixtures=$default_fixtures
opt_workloads=$default_workloads
opt_expected=$default_expected
opt_out=""
opt_json=""
opt_markdown=""
opt_warm_runs=5
opt_cold_runs=1
opt_warmups=1
opt_write_runs=2
opt_write_cold_runs=1
opt_cold_cache=fadvise
opt_extras=false
opt_turso_writes=false
opt_reads_only=false
opt_writes_only=false
opt_quick=false
opt_timeout="600.0"

while [ "$#" -gt 0 ]; do
  _arg=$1
  shift
  case "$_arg" in
    -h|--help)
      usage
      exit 0
      ;;
    --*=*)
      _opt=${_arg%%=*}
      _val=${_arg#*=}
      _has_eq=1
      ;;
    *)
      _opt=$_arg
      _val=""
      _has_eq=0
      ;;
  esac

  case "$_opt" in
    --sqlite|--lib|--bsqlite|--turso|--duckdb|--fixtures|--workloads|--expected|--out|--json|--markdown|--warm-runs|--cold-runs|--warmups|--write-runs|--write-cold-runs|--cold-cache|--timeout)
      if [ "$_has_eq" -eq 0 ]; then
        [ "$#" -gt 0 ] || die "argument $_opt: expected one argument"
        _val=$1
        shift
      fi
      ;;
    --extras|--turso-writes|--reads-only|--writes-only|--quick)
      [ "$_has_eq" -eq 0 ] || die "argument $_opt: ignored explicit argument"
      ;;
    --)
      if [ "$#" -gt 0 ]; then
        die "unrecognized arguments: $*"
      fi
      break
      ;;
    *)
      die "unrecognized arguments: $_arg"
      ;;
  esac

  case "$_opt" in
    --sqlite) opt_sqlite=$_val ;;
    --lib) opt_lib=$_val ;;
    --bsqlite) opt_bsqlite=$_val ;;
    --turso) opt_turso=$_val ;;
    --duckdb) opt_duckdb=$_val ;;
    --fixtures) opt_fixtures=$_val ;;
    --workloads) opt_workloads=$_val ;;
    --expected) opt_expected=$_val ;;
    --out) opt_out=$_val ;;
    --json) opt_json=$_val ;;
    --markdown) opt_markdown=$_val ;;
    --warm-runs) opt_warm_runs=$(parse_int --warm-runs "$_val") ;;
    --cold-runs) opt_cold_runs=$(parse_int --cold-runs "$_val") ;;
    --warmups) opt_warmups=$(parse_int --warmups "$_val") ;;
    --write-runs) opt_write_runs=$(parse_int --write-runs "$_val") ;;
    --write-cold-runs) opt_write_cold_runs=$(parse_int --write-cold-runs "$_val") ;;
    --cold-cache)
      case "$_val" in
        fadvise|none) opt_cold_cache=$_val ;;
        *) die "argument --cold-cache: invalid choice: $_val (choose from 'fadvise', 'none')" ;;
      esac
      ;;
    --extras) opt_extras=true ;;
    --turso-writes) opt_turso_writes=true ;;
    --reads-only) opt_reads_only=true ;;
    --writes-only) opt_writes_only=true ;;
    --quick) opt_quick=true ;;
    --timeout) opt_timeout=$_val ;;
  esac
done

timeout_us=$(parse_timeout_us "$opt_timeout")

if [ "$opt_quick" = true ]; then
  opt_cold_runs=1
  opt_warm_runs=3
  opt_warmups=0
  opt_write_cold_runs=0
  opt_write_runs=1
fi

command -v jq >/dev/null 2>&1 || die "missing jq"
command -v awk >/dev/null 2>&1 || die "missing awk"

if command -v sha256sum >/dev/null 2>&1; then
  sha_mode=sha256sum
elif command -v shasum >/dev/null 2>&1; then
  sha_mode=shasum
else
  die "missing sha256sum or shasum"
fi

if stat -c '%s' /dev/null >/dev/null 2>&1; then
  stat_mode=gnu
elif stat -f '%z' /dev/null >/dev/null 2>&1; then
  stat_mode=bsd
else
  stat_mode='wc'
fi

sha256_file() {
  case "$sha_mode" in
    sha256sum) sha256sum -- "$1" | awk '{ sub(/^\\/, "", $1); print $1 }' ;;
    shasum) shasum -a 256 -- "$1" | awk '{ sub(/^\\/, "", $1); print $1 }' ;;
  esac
}

sha256_stdin() {
  case "$sha_mode" in
    sha256sum) sha256sum | awk '{ print $1 }' ;;
    shasum) shasum -a 256 | awk '{ print $1 }' ;;
  esac
}

file_size() {
  case "$1" in
    -*) _fs_p=./$1 ;;
    *) _fs_p=$1 ;;
  esac
  case "$stat_mode" in
    gnu) stat -c '%s' -- "$1" ;;
    bsd) stat -f '%z' "$_fs_p" ;;
    *) wc -c < "$1" | tr -d ' \t\r\n' ;;
  esac
}

abs_path() {
  _ap_in=$1
  case "$_ap_in" in
    /*) _ap_abs=$_ap_in ;;
    *) _ap_abs=$(pwd)/$_ap_in ;;
  esac
  _ap_dir=$(dirname -- "$_ap_abs")
  _ap_base=$(basename -- "$_ap_abs")
  if [ "$_ap_base" = "/" ]; then
    printf '/\n'
  elif [ -d "$_ap_dir" ]; then
    _ap_dir=$(CDPATH='' cd -- "$_ap_dir" && pwd)
    if [ "$_ap_dir" = "/" ]; then
      printf '/%s\n' "$_ap_base"
    else
      printf '%s/%s\n' "$_ap_dir" "$_ap_base"
    fi
  else
    printf '%s\n' "$_ap_abs"
  fi
}

find_in_path() {
  _fip_name=$1
  _fip_oldifs=$IFS
  IFS=:
  set -f
  for _fip_dir in $PATH; do
    [ -n "$_fip_dir" ] || _fip_dir=.
    if [ -x "$_fip_dir/$_fip_name" ] && [ ! -d "$_fip_dir/$_fip_name" ]; then
      set +f
      IFS=$_fip_oldifs
      printf '%s\n' "$_fip_dir/$_fip_name"
      return 0
    fi
  done
  set +f
  IFS=$_fip_oldifs
  return 1
}

find_cc() {
  if [ -n "${CC:-}" ]; then
    command -v "$CC" >/dev/null 2>&1 || die "CC is not executable: $CC"
    printf '%s\n' "$CC"
    return 0
  fi
  for _cc in cc gcc clang; do
    if command -v "$_cc" >/dev/null 2>&1; then
      printf '%s\n' "$_cc"
      return 0
    fi
  done
  die "missing C compiler (need cc, gcc, or clang for timing/fadvise helper)"
}

cpu_name() {
  _cpu=""
  if [ -r /proc/cpuinfo ]; then
    _cpu=$(awk -F: '
      tolower($1) ~ /^[ \t]*model name[ \t]*$/ {
        sub(/^[^:]*:[ \t]*/, "")
        sub(/[ \t]+$/, "")
        print
        exit
      }
    ' /proc/cpuinfo)
  fi
  if [ -z "$_cpu" ]; then
    _cpu=$(uname -p 2>/dev/null || true)
  fi
  [ -n "$_cpu" ] || _cpu=unknown
  printf '%s\n' "$_cpu"
}

cpu_count() {
  _nc=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || true)
  case "$_nc" in
    ''|*[!0-9]*) printf 'null\n' ;;
    *) printf '%s\n' "$_nc" ;;
  esac
}

sqlite_escape() {
  printf '%s\n' "$1" | sed "s/'/''/g"
}

collapse_text() {
  _ct_file=$1
  _ct_max=$2
  _ct_ell=$3
  [ -f "$_ct_file" ] || return 0
  tr '\000' ' ' < "$_ct_file" \
    | (iconv -f UTF-8 -t UTF-8 -c 2>/dev/null || LC_ALL=C cat) \
    | awk -v max="$_ct_max" -v ell="$_ct_ell" '
        {
          gsub(/[[:space:]]+/, " ")
          sub(/^ /, "")
          sub(/ $/, "")
          if (length($0) > 0) {
            out = (length(out) > 0 ? out " " $0 : $0)
          }
        }
        END {
          if (length(out) > max) {
            if (ell == 1 && max > 3) out = substr(out, 1, max - 3) "..."
            else out = substr(out, 1, max)
          }
          printf "%s", out
        }
      '
}

read_trimmed_text() {
  _rtt_file=$1
  [ -f "$_rtt_file" ] || return 0
  tr '\000' ' ' < "$_rtt_file" \
    | (iconv -f UTF-8 -t UTF-8 -c 2>/dev/null || LC_ALL=C cat) \
    | awk '
        { lines[NR] = $0 }
        END {
          s = ""
          for (i = 1; i <= NR; i++) s = (i == 1 ? lines[i] : s "\n" lines[i])
          sub(/^[[:space:]]+/, "", s)
          sub(/[[:space:]]+$/, "", s)
          printf "%s", s
        }
      '
}

parse_optional_int_file() {
  _poi_file=$1
  [ -f "$_poi_file" ] || { printf 'null\n'; return 0; }
  _poi_val=$(tr -d ' \t\r\n' < "$_poi_file")
  case "$_poi_val" in
    -*) _poi_rest=${_poi_val#-} ;;
    *) _poi_rest=$_poi_val ;;
  esac
  case "$_poi_rest" in
    ''|*[!0-9]*) printf 'null\n' ;;
    *) printf '%s\n' "$_poi_val" | awk '{ printf "%.0f\n", $1 + 0 }' ;;
  esac
}

workload_base() {
  case "$1" in
    bulk100k) printf '%s\n' bulk_base.db ;;
    autocommit1k) printf '%s\n' auto_base.db ;;
    indexed_update|indexed_delete|mixed) printf '%s\n' index_base.db ;;
    *) die "unknown workload: $1" ;;
  esac
}

# shellcheck disable=SC2329 # invoked via trap below
restore_fixtures() {
  if [ -n "${locked_fixtures_file:-}" ] && [ -f "$locked_fixtures_file" ]; then
    while IFS= read -r _rf_path || [ -n "$_rf_path" ]; do
      if [ -n "$_rf_path" ] && [ -e "$_rf_path" ]; then
        chmod 0644 "$_rf_path" 2>/dev/null || true
      fi
    done < "$locked_fixtures_file"
  fi
}

trap restore_fixtures EXIT
trap 'restore_fixtures; exit 129' HUP
trap 'restore_fixtures; exit 130' INT
trap 'restore_fixtures; exit 143' TERM

mkdir -p "$opt_fixtures"
stamp=$(date -u '+%Y%m%dT%H%M%SZ')
if [ -n "$opt_out" ]; then
  outdir=$opt_out
else
  outdir="$oracle/results/$stamp"
fi
mkdir -p "$outdir/read" "$outdir/write" "$outdir/work" "$outdir/tmp"
outdir=$(CDPATH='' cd -- "$outdir" && pwd)
tmpdir="$outdir/tmp"
if [ -n "$opt_json" ]; then
  results_json=$(abs_path "$opt_json")
else
  results_json="$outdir/results.json"
fi
if [ -n "$opt_markdown" ]; then
  results_md=$(abs_path "$opt_markdown")
else
  results_md="$outdir/results.md"
fi

[ -x "$opt_sqlite" ] && [ ! -d "$opt_sqlite" ] \
  || die "missing executable sqlite3: $opt_sqlite (run bench_acid_fetch.sh)"
[ -x "$opt_lib" ] && [ ! -d "$opt_lib" ] \
  || die "missing executable $opt_lib (run bench_acid_gen.sh)"

version_line=$("$opt_sqlite" -version 2>/dev/null | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true)
case "$version_line" in
  "3.54.0 "*) ;;
  *) die "need SQLite 3.54.0, got: $version_line" ;;
esac

# Build a tiny helper for CLOCK_MONOTONIC + non-polling SIGALRM timeouts,
# fsync + posix_fadvise(POSIX_FADV_DONTNEED) cache eviction, and O(1) trailing
# newline trimming/appending on large (96 MiB) benchmark outputs.
cc_bin=$(find_cc)
run_helper_src="$tmpdir/bench_acid_run.c"
run_helper="$tmpdir/bench_acid_run"
cat > "$run_helper_src" <<'HELPER_C'
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_child = -1;
static volatile sig_atomic_t g_timed_out = 0;

static void on_alarm(int sig) {
    (void)sig;
    if (g_child > 0) {
        g_timed_out = 1;
        (void)kill((pid_t)g_child, SIGKILL);
    }
}

static long long now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) _exit(125);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
}

static int redir(const char *path, int flags, int target_fd) {
    int fd = open(path, flags, 0666);
    if (fd < 0) return -1;
    if (fd != target_fd) {
        if (dup2(fd, target_fd) < 0) {
            close(fd);
            return -1;
        }
        close(fd);
    }
    return 0;
}

static int cmd_run(int argc, char **argv) {
    if (argc < 5) return 2;
    char *end = NULL;
    unsigned long long timeout_us = strtoull(argv[0], &end, 10);
    if (!end || *end != '\0') return 2;
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    const char *err_path = argv[3];

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_alarm;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGALRM, &sa, NULL) != 0) return 2;

    long long t0 = now_ns();
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        if (redir(in_path, O_RDONLY, STDIN_FILENO) != 0) _exit(126);
        if (redir(out_path, O_WRONLY | O_CREAT | O_TRUNC, STDOUT_FILENO) != 0) _exit(126);
        if (redir(err_path, O_WRONLY | O_CREAT | O_TRUNC, STDERR_FILENO) != 0) _exit(126);
        execvp(argv[4], argv + 4);
        _exit(127);
    }

    g_child = (sig_atomic_t)pid;
    g_timed_out = 0;
    struct itimerval zero;
    memset(&zero, 0, sizeof(zero));
    if (timeout_us > 0) {
        struct itimerval it;
        memset(&it, 0, sizeof(it));
        it.it_value.tv_sec = (time_t)(timeout_us / 1000000ULL);
        it.it_value.tv_usec = (suseconds_t)(timeout_us % 1000000ULL);
        (void)setitimer(ITIMER_REAL, &it, NULL);
    }

    /* Block without polling until exit so sub-ms runs are not rounded up. */
    siginfo_t si;
    memset(&si, 0, sizeof(si));
    while (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}
    long long wall_ns = now_ns() - t0;
    if (timeout_us > 0) (void)setitimer(ITIMER_REAL, &zero, NULL);
    g_child = -1;

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    int code = 1;
    if (WIFEXITED(status)) code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) code = -WTERMSIG(status);
    if (wall_ns < 0) wall_ns = 0;
    printf("%d %lld %d\n", code, wall_ns, (int)g_timed_out);
    return 0;
}

static int cmd_evict(int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        int fd = open(argv[i], O_RDONLY);
        if (fd < 0) continue;
        if (fsync(fd) != 0) {
            int err = errno;
            close(fd);
            fprintf(stderr, "bench_acid: fsync(%s): %s\n", argv[i], strerror(err));
            return 2;
        }
#ifdef POSIX_FADV_DONTNEED
        int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        if (rc != 0) {
            close(fd);
            fprintf(stderr, "bench_acid: posix_fadvise(%s): %s\n", argv[i], strerror(rc));
            return 2;
        }
#else
        close(fd);
        fprintf(stderr, "bench_acid: posix_fadvise unavailable on this platform (pass --cold-cache none)\n");
        return 2;
#endif
        close(fd);
    }
    return 0;
}

static int cmd_trim_nl(const char *path) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return 2; }
    if (st.st_size > 0) {
        char ch = 0;
        if (lseek(fd, st.st_size - 1, SEEK_SET) < 0 || read(fd, &ch, 1) != 1) {
            close(fd);
            return 2;
        }
        if (ch == '\n' && ftruncate(fd, st.st_size - 1) != 0) {
            close(fd);
            return 2;
        }
    }
    close(fd);
    return 0;
}

static int cmd_ensure_nl(const char *path) {
    int fd = open(path, O_RDWR);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return 2; }
    if (st.st_size > 0) {
        char ch = 0;
        if (lseek(fd, st.st_size - 1, SEEK_SET) < 0 || read(fd, &ch, 1) != 1) {
            close(fd);
            return 2;
        }
        if (ch != '\n') {
            char nl = '\n';
            if (write(fd, &nl, 1) != 1) {
                close(fd);
                return 2;
            }
        }
    }
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (strcmp(argv[1], "run") == 0) return cmd_run(argc - 2, argv + 2);
    if (strcmp(argv[1], "evict") == 0) return cmd_evict(argc - 2, argv + 2);
    if (strcmp(argv[1], "trim-nl") == 0 && argc == 3) return cmd_trim_nl(argv[2]);
    if (strcmp(argv[1], "ensure-nl") == 0 && argc == 3) return cmd_ensure_nl(argv[2]);
    return 2;
}
HELPER_C
"$cc_bin" -O2 -Wall -Wextra -o "$run_helper" "$run_helper_src" \
  || die "failed to compile timing/fadvise helper with $cc_bin"

# ---------------------------------------------------------------- queries & fixtures

[ -f "$queries" ] || die "missing $queries"
queries_json="$tmpdir/queries.json"
queries_tsv="$tmpdir/queries-norm.tsv"
awk '
  {
    sub(/\r$/, "")
    if ($0 ~ /^[ \t\v\f]*$/) next
    n = index($0, "\t")
    if (n == 0) exit 1
    name = substr($0, 1, n - 1)
    rest = substr($0, n + 1)
    m = index(rest, "\t")
    if (m == 0) exit 1
    fixture = substr(rest, 1, m - 1)
    sql = substr(rest, m + 1)
    gsub(/^[ \t\v\f]+|[ \t\v\f]+$/, "", name)
    gsub(/^[ \t\v\f]+|[ \t\v\f]+$/, "", fixture)
    gsub(/^[ \t\v\f]+|[ \t\v\f]+$/, "", sql)
    printf "%s\t%s\t%s\n", name, fixture, sql
  }
' "$queries" > "$queries_tsv" || die "malformed row in $queries"

jq -R -s '
  split("\n")
  | map(select(length > 0))
  | map(split("\t") | {name: .[0], fixture: .[1], sql: (.[2:] | join("\t"))})
' "$queries_tsv" > "$queries_json"

metric_count=$(jq 'length' "$queries_json")
if [ "$metric_count" -ne "$READ_METRICS" ]; then
  die "expected exactly $READ_METRICS read metrics in $queries, found $metric_count"
fi

fixture_state="$tmpdir/fixture-state.tsv"
locked_fixtures_file="$tmpdir/locked-fixtures.txt"
: > "$fixture_state"
: > "$locked_fixtures_file"
read_fixtures_file="$tmpdir/read-fixtures.txt"
jq -r '[.[].fixture] | unique | .[]' "$queries_json" > "$read_fixtures_file"

while IFS= read -r _fx || [ -n "$_fx" ]; do
  [ -n "$_fx" ] || continue
  _fx_path="$opt_fixtures/$_fx"
  [ -e "$_fx_path" ] || die "missing $_fx_path (run bench_acid_gen.sh)"
  for _suf in -wal -shm -journal; do
    _sc="$_fx_path$_suf"
    if [ -e "$_sc" ]; then
      if [ "$(file_size "$_sc")" -eq 0 ] && [ "$_suf" != "-journal" ]; then
        rm -f "$_sc"
      else
        die "stale non-empty sidecar $_sc; regenerate fixtures"
      fi
    fi
  done
  printf '%s\t%s\t%s\n' "$(file_size "$_fx_path")" "$(sha256_file "$_fx_path")" "$_fx" >> "$fixture_state"
  chmod 0444 "$_fx_path"
  printf '%s\n' "$_fx_path" >> "$locked_fixtures_file"
done < "$read_fixtures_file"

assert_fixtures() {
  af_who=$1
  while IFS=$TAB read -r af_size af_sha af_fx || [ -n "$af_fx" ]; do
    [ -n "$af_fx" ] || continue
    af_path="$opt_fixtures/$af_fx"
    if [ ! -e "$af_path" ] || [ "$(file_size "$af_path")" -ne "$af_size" ] || [ "$(sha256_file "$af_path")" != "$af_sha" ]; then
      die "read fixture $af_fx changed during benchmark (after $af_who); an engine wrote it"
    fi
    for af_suf in -wal -shm -journal; do
      af_sc="$af_path$af_suf"
      if [ -e "$af_sc" ] && [ "$(file_size "$af_sc")" -ne 0 ]; then
        die "read fixture $af_fx grew sidecar $af_sc during benchmark (after $af_who)"
      fi
    done
  done < "$fixture_state"
}

manifest_path="$opt_expected/manifest.tsv"
[ -e "$manifest_path" ] || die "missing $manifest_path (run bench_acid_gen.sh)"
expected_json="$tmpdir/expected.json"
jq -R -s '
  split("\n")
  | map(select(length > 0))
  | map(split("\t") | if length != 5 then error("bad manifest row") else {
      key: .[0],
      value: {
        fixture: .[1],
        bytes: (.[2] | tonumber),
        sha256: .[3],
        sorted_sha256: .[4]
      }
    } end)
  | from_entries
' "$manifest_path" > "$expected_json"

_missing_exp=$(jq -r --slurpfile exp "$expected_json" '
  [.[].name | select(. as $n | ($exp[0] | has($n)) | not)] | .[0] // ""
' "$queries_json")
if [ -n "$_missing_exp" ]; then
  die "no expected TSV entry for $_missing_exp"
fi

# ---------------------------------------------------------------- engines

resolve_engine_path() {
  _rep_exp=$1
  _rep_name=$2
  if [ -n "$_rep_exp" ]; then
    if [ -x "$_rep_exp" ] && [ ! -d "$_rep_exp" ]; then
      printf '%s\n' "$_rep_exp"
    fi
    return 0
  fi
  _rep_cand="$oracle/$_rep_name"
  if [ -x "$_rep_cand" ] && [ ! -d "$_rep_cand" ]; then
    printf '%s\n' "$_rep_cand"
  fi
}

bsqlite_path=$(resolve_engine_path "$opt_bsqlite" bsqlite)
turso_path=$(resolve_engine_path "$opt_turso" turso)
duckdb_path=$(resolve_engine_path "$opt_duckdb" duckdb)

if [ "$opt_extras" = true ] && [ -z "$turso_path" ]; then
  turso_path=$(find_in_path turso || true)
fi
if [ "$opt_extras" = true ] && [ -z "$duckdb_path" ]; then
  duckdb_path=$(find_in_path duckdb || true)
fi
if [ -n "$opt_turso" ] && [ -z "$turso_path" ]; then
  die "--turso path is not executable: $opt_turso"
fi
if [ -n "$opt_duckdb" ] && [ -z "$duckdb_path" ]; then
  die "--duckdb path is not executable: $opt_duckdb"
fi
if [ -n "$opt_bsqlite" ] && [ -z "$bsqlite_path" ]; then
  die "--bsqlite path is not executable: $opt_bsqlite"
fi

engines="sqlite lib"
[ -n "$bsqlite_path" ] && engines="$engines bsqlite"
if { [ "$opt_extras" = true ] || [ -n "$opt_turso" ]; } && [ -n "$turso_path" ]; then
  engines="$engines turso"
fi
if { [ "$opt_extras" = true ] || [ -n "$opt_duckdb" ]; } && [ -n "$duckdb_path" ]; then
  engines="$engines duckdb"
fi

engine_bin() {
  case "$1" in
    sqlite) printf '%s\n' "$opt_sqlite" ;;
    lib) printf '%s\n' "$opt_lib" ;;
    bsqlite) printf '%s\n' "$bsqlite_path" ;;
    turso) printf '%s\n' "$turso_path" ;;
    duckdb) printf '%s\n' "$duckdb_path" ;;
    *) die "unknown engine: $1" ;;
  esac
}

time_bin=$(find_in_path time || true)
if [ -z "$time_bin" ] && [ -e /usr/bin/time ]; then
  time_bin=/usr/bin/time
fi

# ---------------------------------------------------------------- invocation

prep_duckdb_read() {
  _pdr_db=$1
  _pdr_sql=$2
  _pdr_file="$tmpdir/duckdb-read.sql"
  _pdr_base=$(basename -- "$_pdr_db")
  _pdr_esc=$(sqlite_escape "$_pdr_db")
  if [ "$_pdr_base" = "items.db" ]; then
    {
      printf 'LOAD sqlite;\n'
      printf "CREATE VIEW items AS SELECT * FROM sqlite_scan('%s', 'items');\n" "$_pdr_esc"
      printf "CREATE VIEW kinds AS SELECT * FROM sqlite_scan('%s', 'kinds');\n" "$_pdr_esc"
      printf '%s;\n' "$_pdr_sql"
    } > "$_pdr_file"
  else
    {
      printf 'LOAD sqlite;\n'
      printf "CREATE VIEW payload AS SELECT * FROM sqlite_scan('%s', 'payload');\n" "$_pdr_esc"
      printf '%s;\n' "$_pdr_sql"
    } > "$_pdr_file"
  fi
  printf '%s\n' "$_pdr_file"
}

# shellcheck disable=SC2329 # invoked via dispatch_read/dispatch_write
run_process() {
  rp_stdin=$1
  rp_out=$2
  shift 2
  rp_err_file="$rp_out.err"
  rp_prog=$1
  _rp_res=$("$run_helper" run "$timeout_us" "$rp_stdin" "$rp_out" "$rp_err_file" "$@") \
    || die "timing helper failed executing: $rp_prog"
  # shellcheck disable=SC2034 # third field unused here (checked in peak_rss)
  IFS=' ' read -r rp_code rp_wall_ns rp_timed_out <<EOF
$_rp_res
EOF
  rp_core_ns=""
  if [ "$rp_prog" = "$opt_lib" ] && [ "$rp_code" -eq 0 ]; then
    _rp_raw=$(tr -d ' \t\r\n' < "$rp_err_file")
    _rp_raw=${_rp_raw#sqlite_core_ns=}
    case "$_rp_raw" in
      -*) _rp_dig=${_rp_raw#-} ;;
      *) _rp_dig=$_rp_raw ;;
    esac
    case "$_rp_dig" in
      ''|*[!0-9]*) die "invalid sqlite_core_ns from $opt_lib" ;;
    esac
    rp_core_ns=$_rp_raw
  fi
}

# Peak RSS of one fresh process, measured by GNU time.
# wait4() after fork inherits the parent process's resident pages, whereas
# /usr/bin/time is tiny and reports the exec'd child's own peak, matching the
# single-engine RSS numbers in pkg/bsqlite/README.md.
# shellcheck disable=SC2329 # invoked via dispatch_read/dispatch_write
peak_rss() {
  _pr_stdin=$1
  _pr_tag=$2
  shift 2
  if [ -z "$time_bin" ] || [ ! -e "$time_bin" ]; then
    printf 'null\n'
    return 0
  fi
  _pr_rss="$tmpdir/rss-$_pr_tag.txt"
  rm -f "$_pr_rss"
  _pr_res=$("$run_helper" run "$timeout_us" "$_pr_stdin" /dev/null /dev/null "$time_bin" -f '%M' -o "$_pr_rss" "$@" 2>/dev/null || true)
  if [ -z "$_pr_res" ]; then
    printf 'null\n'
    return 0
  fi
  # shellcheck disable=SC2034
  IFS=' ' read -r _pr_code _pr_ns _pr_to <<EOF
$_pr_res
EOF
  if [ "$_pr_to" = "1" ]; then
    printf 'null\n'
    return 0
  fi
  parse_optional_int_file "$_pr_rss"
}

dispatch_read() {
  _dr_fn=$1
  _dr_eng=$2
  _dr_db=$3
  _dr_sql=$4
  _dr_slot=$5
  case "$_dr_eng" in
    sqlite)
      "$_dr_fn" /dev/null "$_dr_slot" "$opt_sqlite" -init /dev/null -readonly -batch -noheader -list -separator "$TAB" "$_dr_db" "$_dr_sql"
      ;;
    lib)
      "$_dr_fn" /dev/null "$_dr_slot" "$opt_lib" "$_dr_db" "$_dr_sql"
      ;;
    bsqlite)
      "$_dr_fn" /dev/null "$_dr_slot" "$bsqlite_path" "$_dr_db" "$_dr_sql"
      ;;
    turso)
      "$_dr_fn" /dev/null "$_dr_slot" "$turso_path" --readonly -q -m list "$_dr_db" "$_dr_sql"
      ;;
    duckdb)
      _dr_in=$(prep_duckdb_read "$_dr_db" "$_dr_sql")
      "$_dr_fn" "$_dr_in" "$_dr_slot" "$duckdb_path" -batch -list -noheader -separator "$TAB" -nullvalue "" :memory:
      ;;
    *) die "unknown engine: $_dr_eng" ;;
  esac
}

dispatch_write() {
  _dw_fn=$1
  _dw_eng=$2
  _dw_db=$3
  _dw_script=$4
  _dw_slot=$5
  case "$_dw_eng" in
    sqlite)
      "$_dw_fn" "$_dw_script" "$_dw_slot" "$opt_sqlite" -init /dev/null -batch -bail -noheader -list -separator "$TAB" "$_dw_db"
      ;;
    lib)
      "$_dw_fn" /dev/null "$_dw_slot" "$opt_lib" --exec "$_dw_db" "$_dw_script"
      ;;
    bsqlite)
      "$_dw_fn" "$_dw_script" "$_dw_slot" "$bsqlite_path" "$_dw_db"
      ;;
    turso)
      "$_dw_fn" "$_dw_script" "$_dw_slot" "$turso_path" -q -m list "$_dw_db"
      ;;
    *) die "unknown engine: $_dw_eng" ;;
  esac
}

run_read_cmd() { dispatch_read run_process "$1" "$2" "$3" "$4"; }
run_write_cmd() { dispatch_write run_process "$1" "$2" "$3" "$4"; }
peak_rss_read() { dispatch_read peak_rss "$2" "$3" "$4" "$1"; }
peak_rss_write() { dispatch_write peak_rss "$2" "$3" "$4" "$1"; }

evict_db() {
  [ "$opt_cold_cache" = "none" ] && return 0
  _ev_db=$1
  "$run_helper" evict "$_ev_db" "$_ev_db-wal" "$_ev_db-shm" "$_ev_db-journal" \
    || exit 2
}

# Sets canon_path to either $1 (unchanged) or a normalized temp file (for turso).
canonical_output_file() {
  _co_path=$1
  _co_eng=$2
  if [ "$_co_eng" != "turso" ]; then
    canon_path=$_co_path
    canon_is_tmp=0
    return 0
  fi
  # Turso's list mode uses '|'.  The benchmark rows contain no '|', so this
  # is a lossless normalisation for parity hashing.
  canon_path="$tmpdir/canon.out"
  canon_is_tmp=1
  tr '|' '\t' < "$_co_path" > "$canon_path"
  "$run_helper" ensure-nl "$canon_path"
}

sorted_hash_file() {
  _shf_in=$1
  if [ "$(file_size "$_shf_in")" -eq 0 ]; then
    sha256_file /dev/null
    return 0
  fi
  _shf_tmp="$tmpdir/sorted.out"
  LC_ALL=C sort -- "$_shf_in" > "$_shf_tmp"
  "$run_helper" trim-nl "$_shf_tmp"
  sha256_file "$_shf_tmp"
  rm -f "$_shf_tmp"
}

short_err_or_exit() {
  _se_file=$1
  _se_code=$2
  _se_msg=$(collapse_text "$_se_file" 300 1)
  if [ -n "$_se_msg" ]; then
    printf '%s\n' "$_se_msg"
  else
    printf 'exit %s\n' "$_se_code"
  fi
}

cleanup_db() {
  rm -f "$1" "$1-wal" "$1-shm" "$1-journal"
}

# ---------------------------------------------------------------- probes

probe_read() {
  _prd_eng=$1
  _prd_db="$opt_fixtures/items.db"
  _prd_out="$tmpdir/probe-read-$_prd_eng.out"
  run_read_cmd "$_prd_eng" "$_prd_db" "SELECT 1" "$_prd_out"
  if [ "$rp_code" -ne 0 ]; then
    probe_ok=false
    probe_reason=$(short_err_or_exit "$_prd_out.err" "$rp_code")
  else
    probe_ok=true
    probe_reason=""
  fi
}

probe_write() {
  _pwr_eng=$1
  if [ "$_pwr_eng" = "duckdb" ]; then
    probe_ok=false
    probe_reason="no matching WAL pragmas in sqlite_scanner"
    return 0
  fi
  if [ "$_pwr_eng" = "turso" ] && [ "$opt_turso_writes" != true ]; then
    probe_ok=false
    probe_reason="read benchmark only (pass --turso-writes to time it)"
    return 0
  fi
  _pwr_base="$opt_fixtures/auto_base.db"
  _pwr_db="$tmpdir/probe-write-$_pwr_eng.db"
  cp -- "$_pwr_base" "$_pwr_db"
  rm -f "$_pwr_db-wal" "$_pwr_db-shm" "$_pwr_db-journal"
  _pwr_script="$tmpdir/probe-write-$_pwr_eng.sql"
  cat > "$_pwr_script" <<'SQL'
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
INSERT INTO items(id,v,s) VALUES (999999,1,'probe');
PRAGMA wal_checkpoint(TRUNCATE);
SQL
  _pwr_out="$tmpdir/probe-write-$_pwr_eng.out"
  run_write_cmd "$_pwr_eng" "$_pwr_db" "$_pwr_script" "$_pwr_out"
  if [ "$rp_code" -eq 0 ]; then
    probe_ok=true
    probe_reason=""
  else
    probe_ok=false
    probe_reason=$(short_err_or_exit "$_pwr_out.err" "$rp_code")
  fi
  cleanup_db "$_pwr_db"
}

# ---------------------------------------------------------------- verification

sqlite_query_to_files() {
  _sq_db=$1
  _sq_sql=$2
  _sq_out=$3
  _sq_err=$4
  sq_rc=0
  "$opt_sqlite" -init /dev/null -batch -noheader -separator "$TAB" "$_sq_db" "$_sq_sql" > "$_sq_out" 2> "$_sq_err" || sq_rc=$?
}

inspect_db() {
  idb_db=$1
  idb_out_json=$2
  idb_qout="$tmpdir/inspect.out"
  idb_qerr="$tmpdir/inspect.err"

  sqlite_query_to_files "$idb_db" "PRAGMA integrity_check;" "$idb_qout" "$idb_qerr"
  if [ "$sq_rc" -ne 0 ]; then
    idb_err=$(collapse_text "$idb_qerr" 300 0)
    jq -n --arg err "$idb_err" '{
      integrity: null,
      fk: null,
      rows: null,
      digest: null,
      orphans: null,
      sqlite_format: false,
      error: $err
    }' > "$idb_out_json"
    return 0
  fi
  idb_integrity=$(read_trimmed_text "$idb_qout")

  sqlite_query_to_files "$idb_db" "PRAGMA foreign_key_check;" "$idb_qout" "$idb_qerr"
  if [ "$sq_rc" -ne 0 ]; then
    idb_err=$(collapse_text "$idb_qerr" 300 0)
    jq -n --arg integ "$idb_integrity" --arg err "$idb_err" '{
      integrity: $integ,
      fk: null,
      rows: null,
      digest: null,
      orphans: null,
      sqlite_format: false,
      error: $err
    }' > "$idb_out_json"
    return 0
  fi
  idb_fk=$(read_trimmed_text "$idb_qout")

  idb_rows=null
  sqlite_query_to_files "$idb_db" "SELECT COUNT(*) FROM items;" "$idb_qout" "$idb_qerr"
  if [ "$sq_rc" -eq 0 ]; then
    idb_rows=$(parse_optional_int_file "$idb_qout")
  fi

  idb_items="$tmpdir/inspect-items.out"
  idb_parent="$tmpdir/inspect-parent.out"
  idb_digest_arg=null
  sqlite_query_to_files "$idb_db" "SELECT * FROM items ORDER BY id;" "$idb_items" "$idb_qerr"
  idb_items_rc=$sq_rc
  sqlite_query_to_files "$idb_db" "SELECT * FROM parent ORDER BY id;" "$idb_parent" "$idb_qerr"
  idb_parent_rc=$sq_rc
  if [ "$idb_items_rc" -eq 0 ]; then
    if [ "$idb_parent_rc" -eq 0 ]; then
      idb_digest=$(cat "$idb_items" "$idb_parent" | sha256_stdin)
    else
      idb_digest=$(sha256_file "$idb_items")
    fi
    idb_digest_arg=$(jq -n --arg d "$idb_digest" '$d')
  fi
  rm -f "$idb_items" "$idb_parent"

  idb_orphans=null
  sqlite_query_to_files "$idb_db" "SELECT COUNT(*) FROM items WHERE parent_id NOT IN (SELECT id FROM parent);" "$idb_qout" "$idb_qerr"
  if [ "$sq_rc" -eq 0 ]; then
    idb_orphans=$(parse_optional_int_file "$idb_qout")
  fi

  idb_db_sha=$(sha256_file "$idb_db")
  idb_db_bytes=$(file_size "$idb_db")
  if [ -e "$idb_db-wal" ]; then
    idb_wal_bytes=$(file_size "$idb_db-wal")
  else
    idb_wal_bytes=0
  fi

  jq -n \
    --arg integ "$idb_integrity" \
    --arg fk "$idb_fk" \
    --argjson rows "$idb_rows" \
    --argjson digest "$idb_digest_arg" \
    --argjson orphans "$idb_orphans" \
    --arg db_sha "$idb_db_sha" \
    --argjson db_bytes "$idb_db_bytes" \
    --argjson wal_bytes "$idb_wal_bytes" \
    '{
      integrity: $integ,
      fk: $fk,
      rows: $rows,
      digest: $digest,
      orphans: $orphans,
      sqlite_format: true,
      error: null,
      db_sha256: $db_sha,
      db_bytes: $db_bytes,
      wal_bytes: $wal_bytes
    }' > "$idb_out_json"
}

# ---------------------------------------------------------------- read run

mr_once() {
  _mro_kind=$1
  if [ "$_mro_kind" = "cold" ]; then
    evict_db "$mr_db"
  fi
  run_read_cmd "$mr_eng" "$mr_db" "$mr_sql" "$mr_out"
  if [ "$rp_code" -ne 0 ]; then
    mr_err=$(short_err_or_exit "$mr_out.err" "$rp_code")
    return 1
  fi
  canonical_output_file "$mr_out" "$mr_eng"
  mr_out_bytes=$(file_size "$canon_path")
  sha256_file "$canon_path" >> "$mr_hashes"
  sorted_hash_file "$canon_path" >> "$mr_shashes"
  [ "$canon_is_tmp" -eq 1 ] && rm -f "$canon_path"
  return 0
}

measure_read() {
  mr_eng=$1
  mr_metric=$2
  mr_fixture=$3
  mr_sql=$4
  mr_exp_json=$5
  mr_res_json=$6

  mr_db="$opt_fixtures/$mr_fixture"
  mr_out="$outdir/read/$mr_eng-$mr_metric.out"
  mr_cold_wall="$tmpdir/mr-cw.txt"
  mr_warm_wall="$tmpdir/mr-ww.txt"
  mr_cold_core="$tmpdir/mr-cc.txt"
  mr_warm_core="$tmpdir/mr-wc.txt"
  mr_hashes="$tmpdir/mr-h.txt"
  mr_shashes="$tmpdir/mr-sh.txt"
  : > "$mr_cold_wall"
  : > "$mr_warm_wall"
  : > "$mr_cold_core"
  : > "$mr_warm_core"
  : > "$mr_hashes"
  : > "$mr_shashes"
  mr_out_bytes=0
  mr_err=""

  mr_i=0
  while [ "$mr_i" -lt "$opt_cold_runs" ]; do
    if ! mr_once cold; then
      jq -n --arg e "$mr_eng" --arg err "$mr_err" '{error: $err, engine: $e}' > "$mr_res_json"
      return 0
    fi
    printf '%s\n' "$rp_wall_ns" >> "$mr_cold_wall"
    [ -n "$rp_core_ns" ] && printf '%s\n' "$rp_core_ns" >> "$mr_cold_core"
    mr_i=$((mr_i + 1))
  done

  mr_i=0
  while [ "$mr_i" -lt "$opt_warmups" ]; do
    if ! mr_once warm; then
      jq -n --arg e "$mr_eng" --arg err "$mr_err" '{error: $err, engine: $e}' > "$mr_res_json"
      return 0
    fi
    mr_i=$((mr_i + 1))
  done

  mr_i=0
  while [ "$mr_i" -lt "$opt_warm_runs" ]; do
    if ! mr_once warm; then
      jq -n --arg e "$mr_eng" --arg err "$mr_err" '{error: $err, engine: $e}' > "$mr_res_json"
      return 0
    fi
    printf '%s\n' "$rp_wall_ns" >> "$mr_warm_wall"
    [ -n "$rp_core_ns" ] && printf '%s\n' "$rp_core_ns" >> "$mr_warm_core"
    mr_i=$((mr_i + 1))
  done

  mr_rss=$(peak_rss_read "read-$mr_eng-$mr_metric" "$mr_eng" "$mr_db" "$mr_sql")

  jq -n \
    --arg engine "$mr_eng" \
    --arg fixture "$mr_fixture" \
    --argjson rss "$mr_rss" \
    --argjson out_bytes "$mr_out_bytes" \
    --slurpfile exp "$mr_exp_json" \
    --slurpfile cw "$mr_cold_wall" \
    --slurpfile ww "$mr_warm_wall" \
    --slurpfile cc "$mr_cold_core" \
    --slurpfile wc "$mr_warm_core" \
    --rawfile hashes_raw "$mr_hashes" \
    --rawfile shashes_raw "$mr_shashes" '
    def round3: (. * 1000 | round) / 1000;
    def median_ms:
      if length == 0 then null
      else sort | if (length % 2) == 1 then .[(length - 1) / 2] else (.[length / 2 - 1] + .[length / 2]) / 2 end | round3
      end;
    ($cw | map(. / 1000000)) as $cold |
    ($ww | map(. / 1000000)) as $warm |
    ($cc | map(. / 1000000)) as $ccore |
    ($wc | map(. / 1000000)) as $wcore |
    ($hashes_raw | split("\n") | map(select(length > 0)) | unique) as $hset |
    ($shashes_raw | split("\n") | map(select(length > 0)) | unique) as $shset |
    (if ($hset | length) == 1 then $hset[0] else null end) as $raw_hash |
    (if ($shset | length) == 1 then $shset[0] else null end) as $sorted_digest |
    ($raw_hash == $exp[0].sha256 and $out_bytes == $exp[0].bytes) as $expected_match |
    ($sorted_digest == $exp[0].sorted_sha256) as $rows_match |
    (if $expected_match then [true, "bytes"]
     elif (($engine == "turso" or $engine == "duckdb") and $rows_match) then [true, "rows"]
     else [false, "diff"] end) as $p |
    {
      engine: $engine,
      fixture: $fixture,
      core_cold_ms: ($ccore | median_ms),
      core_warm_ms: ($wcore | median_ms),
      cold_samples_ms: $cold,
      warm_samples_ms: $warm,
      cold_ms: ($cold | median_ms),
      warm_ms: ($warm | median_ms),
      warm_min_ms: (if ($warm | length) > 0 then ($warm | min | round3) else null end),
      warm_max_ms: (if ($warm | length) > 0 then ($warm | max | round3) else null end),
      rss_kb: $rss,
      out_bytes: $out_bytes,
      expected_bytes: $exp[0].bytes,
      raw_sha256: $raw_hash,
      expected_sha256: $exp[0].sha256,
      sorted_sha256: $sorted_digest,
      expected_sorted_sha256: $exp[0].sorted_sha256,
      stable_output: (($hset | length) == 1),
      expected_match: $expected_match,
      rows_match: $rows_match,
      parity: $p[0],
      parity_kind: $p[1],
      cold_runs: ($cold | length),
      warm_runs: ($warm | length),
      error: null
    }
  ' > "$mr_res_json"
}

# ---------------------------------------------------------------- write run

mw_once() {
  _mwo_kind=$1
  cp -- "$mw_base" "$mw_work"
  rm -f "$mw_work-wal" "$mw_work-shm" "$mw_work-journal"
  if [ "$_mwo_kind" = "cold" ]; then
    evict_db "$mw_work"
  fi
  run_write_cmd "$mw_eng" "$mw_work" "$mw_script" "$mw_out"
  if [ "$rp_code" -ne 0 ]; then
    mw_err=$(short_err_or_exit "$mw_out.err" "$rp_code")
    cleanup_db "$mw_work"
    return 1
  fi
  inspect_db "$mw_work" "$mw_post_raw"
  canonical_output_file "$mw_out" "$mw_eng"
  _mwo_out_sha=$(sha256_file "$canon_path")
  [ "$canon_is_tmp" -eq 1 ] && rm -f "$canon_path"
  jq -c --arg out_sha "$_mwo_out_sha" '. + {output: $out_sha}' "$mw_post_raw" > "$mw_post_json"
  cleanup_db "$mw_work"
  return 0
}

measure_write() {
  mw_eng=$1
  mw_workload=$2
  mw_mode=$3
  mw_res_json=$4

  mw_base="$opt_fixtures/$(workload_base "$mw_workload")"
  mw_script="$opt_workloads/${mw_workload}_${mw_mode}.sql"
  if [ ! -e "$mw_script" ]; then
    jq -n --arg e "$mw_eng" --arg err "missing script $mw_script" '{engine: $e, error: $err}' > "$mw_res_json"
    return 0
  fi
  mw_work="$outdir/work/$mw_eng-$mw_workload-$mw_mode.db"
  mw_out="$outdir/write/$mw_eng-$mw_workload-$mw_mode.out"
  mw_cold_wall="$tmpdir/mw-cw.txt"
  mw_warm_wall="$tmpdir/mw-ww.txt"
  mw_cold_core="$tmpdir/mw-cc.txt"
  mw_warm_core="$tmpdir/mw-wc.txt"
  mw_posts="$tmpdir/mw-posts.ndjson"
  mw_post_raw="$tmpdir/mw-post-raw.json"
  mw_post_json="$tmpdir/mw-post.json"
  : > "$mw_cold_wall"
  : > "$mw_warm_wall"
  : > "$mw_cold_core"
  : > "$mw_warm_core"
  : > "$mw_posts"
  mw_err=""
  mw_post_count=0

  mw_i=0
  while [ "$mw_i" -lt "$opt_write_cold_runs" ]; do
    if ! mw_once cold; then
      break
    fi
    printf '%s\n' "$rp_wall_ns" >> "$mw_cold_wall"
    [ -n "$rp_core_ns" ] && printf '%s\n' "$rp_core_ns" >> "$mw_cold_core"
    cat "$mw_post_json" >> "$mw_posts"
    mw_post_count=$((mw_post_count + 1))
    mw_i=$((mw_i + 1))
  done

  if [ -z "$mw_err" ]; then
    mw_i=0
    while [ "$mw_i" -lt "$opt_write_runs" ]; do
      if ! mw_once warm; then
        break
      fi
      printf '%s\n' "$rp_wall_ns" >> "$mw_warm_wall"
      [ -n "$rp_core_ns" ] && printf '%s\n' "$rp_core_ns" >> "$mw_warm_core"
      cat "$mw_post_json" >> "$mw_posts"
      mw_post_count=$((mw_post_count + 1))
      mw_i=$((mw_i + 1))
    done
  fi

  if [ -n "$mw_err" ]; then
    jq -n --arg e "$mw_eng" --arg err "$mw_err" '{engine: $e, error: $err, cold_ms: null, warm_ms: null}' > "$mw_res_json"
    return 0
  fi
  if [ "$mw_post_count" -eq 0 ]; then
    jq -n --arg e "$mw_eng" '{engine: $e, error: "no completed runs"}' > "$mw_res_json"
    return 0
  fi

  # One extra fresh-copy run under GNU time for an honest peak RSS.
  cp -- "$mw_base" "$mw_work"
  rm -f "$mw_work-wal" "$mw_work-shm" "$mw_work-journal"
  mw_rss=$(peak_rss_write "write-$mw_eng-$mw_workload-$mw_mode" "$mw_eng" "$mw_work" "$mw_script")
  cleanup_db "$mw_work"

  jq -n \
    --arg engine "$mw_eng" \
    --argjson rss "$mw_rss" \
    --slurpfile cw "$mw_cold_wall" \
    --slurpfile ww "$mw_warm_wall" \
    --slurpfile cc "$mw_cold_core" \
    --slurpfile wc "$mw_warm_core" \
    --slurpfile posts "$mw_posts" '
    def round3: (. * 1000 | round) / 1000;
    def median_ms:
      if length == 0 then null
      else sort | if (length % 2) == 1 then .[(length - 1) / 2] else (.[length / 2 - 1] + .[length / 2]) / 2 end | round3
      end;
    ($cw | map(. / 1000000)) as $cold |
    ($ww | map(. / 1000000)) as $warm |
    ($cc | map(. / 1000000)) as $ccore |
    ($wc | map(. / 1000000)) as $wcore |
    $posts[0] as $first |
    {
      engine: $engine,
      core_cold_ms: ($ccore | median_ms),
      core_warm_ms: ($wcore | median_ms),
      cold_samples_ms: $cold,
      warm_samples_ms: $warm,
      cold_ms: ($cold | median_ms),
      warm_ms: ($warm | median_ms),
      warm_min_ms: (if ($warm | length) > 0 then ($warm | min | round3) else null end),
      warm_max_ms: (if ($warm | length) > 0 then ($warm | max | round3) else null end),
      rss_kb: $rss,
      integrity: $first.integrity,
      foreign_key_check: $first.fk,
      rows: $first.rows,
      digest: $first.digest,
      orphans: ($first.orphans // null),
      db_sha256: ($first.db_sha256 // null),
      db_bytes: ($first.db_bytes // null),
      wal_bytes: ($first.wal_bytes // null),
      db_stable: (([$posts[] | (.db_sha256 // null)] | unique | length) == 1),
      output_sha256: $first.output,
      state_stable: (([$posts[] | [(.output // null), (.orphans // null), (.digest // null), (.rows // null), (.integrity // null), (.fk // null)]] | unique | length) == 1),
      cold_runs: ($cold | length),
      warm_runs: ($warm | length),
      error: null
    }
  ' > "$mw_res_json"
}

# ---------------------------------------------------------------- main

engines_json="$tmpdir/engines.json"
printf '%s\n' "$engines" | jq -R 'split(" ") | map(select(length > 0))' > "$engines_json"

engines_meta="$tmpdir/engines-meta.json"
printf '{}\n' > "$engines_meta"
for _e in $engines; do
  _ep=$(engine_bin "$_e")
  if [ -n "$_ep" ]; then
    _esha=$(sha256_file "$_ep")
    jq --arg e "$_e" --arg p "$_ep" --arg s "$_esha" '. + {($e): {path: $p, sha256: $s}}' "$engines_meta" > "$engines_meta.tmp"
  else
    jq --arg e "$_e" '. + {($e): {path: null, sha256: null}}' "$engines_meta" > "$engines_meta.tmp"
  fi
  mv "$engines_meta.tmp" "$engines_meta"
done

fixtures_meta="$tmpdir/fixtures-meta.json"
printf '{}\n' > "$fixtures_meta"
if [ -d "$opt_fixtures" ]; then
  for _p in "$opt_fixtures"/*.db; do
    [ -e "$_p" ] || continue
    _fn=$(basename -- "$_p")
    jq --arg fn "$_fn" --argjson b "$(file_size "$_p")" --arg s "$(sha256_file "$_p")" \
      '. + {($fn): {bytes: $b, sha256: $s}}' "$fixtures_meta" > "$fixtures_meta.tmp"
    mv "$fixtures_meta.tmp" "$fixtures_meta"
  done
fi

workloads_meta="$tmpdir/workloads-meta.json"
has_workloads=false
printf '{}\n' > "$workloads_meta"
if [ -d "$opt_workloads" ]; then
  for _p in "$opt_workloads"/*.sql; do
    [ -e "$_p" ] || continue
    has_workloads=true
    _fn=$(basename -- "$_p")
    jq --arg fn "$_fn" --argjson b "$(file_size "$_p")" --arg s "$(sha256_file "$_p")" \
      '. + {($fn): {bytes: $b, sha256: $s}}' "$workloads_meta" > "$workloads_meta.tmp"
    mv "$workloads_meta.tmp" "$workloads_meta"
  done
fi

probes_json="$tmpdir/probes.json"
printf '{"read":{},"write":{}}\n' > "$probes_json"
for _e in $engines; do
  probe_read "$_e"
  _r_ok=$probe_ok
  _r_why=$probe_reason
  if [ "$_r_ok" = true ]; then
    jq --arg e "$_e" '.read[$e] = {ok: true, reason: null}' "$probes_json" > "$probes_json.tmp"
  else
    jq --arg e "$_e" --arg why "$_r_why" '.read[$e] = {ok: false, reason: $why}' "$probes_json" > "$probes_json.tmp"
  fi
  mv "$probes_json.tmp" "$probes_json"

  if [ "$_r_ok" = true ] && [ "$_e" != "duckdb" ]; then
    probe_write "$_e"
    if [ "$probe_ok" = true ]; then
      jq --arg e "$_e" '.write[$e] = {ok: true, reason: null}' "$probes_json" > "$probes_json.tmp"
    else
      jq --arg e "$_e" --arg why "$probe_reason" '.write[$e] = {ok: false, reason: $why}' "$probes_json" > "$probes_json.tmp"
    fi
  else
    if [ "$_r_ok" != true ]; then
      _w_why="read probe failed"
    else
      _w_why="no matching WAL pragmas"
    fi
    jq --arg e "$_e" --arg why "$_w_why" '.write[$e] = {ok: false, reason: $why}' "$probes_json" > "$probes_json.tmp"
  fi
  mv "$probes_json.tmp" "$probes_json"
done

generated_at=$(date -u '+%Y-%m-%dT%H:%M:%S+00:00')
host_name=$(uname -n)
platform_str="$(uname -s)-$(uname -r)-$(uname -m)"
kernel_rel=$(uname -r)
host_cpu=$(cpu_name)
host_cpus=$(cpu_count)
sqlite_sha=$(sha256_file "$opt_sqlite")
lib_sha=$(sha256_file "$opt_lib")

meta_json="$tmpdir/meta.json"
jq -n \
  --arg generated_at "$generated_at" \
  --arg host "$host_name" \
  --arg platform "$platform_str" \
  --arg kernel "$kernel_rel" \
  --arg cpu "$host_cpu" \
  --argjson cpu_count "$host_cpus" \
  --arg sqlite_path "$opt_sqlite" \
  --arg sqlite_ver "$version_line" \
  --arg sqlite_sha "$sqlite_sha" \
  --arg lib_path "$opt_lib" \
  --arg lib_sha "$lib_sha" \
  --arg queries_path "$queries" \
  --argjson cold_runs "$opt_cold_runs" \
  --argjson warm_runs "$opt_warm_runs" \
  --argjson warmups "$opt_warmups" \
  --argjson write_cold_runs "$opt_write_cold_runs" \
  --argjson write_runs "$opt_write_runs" \
  --arg cold_cache "$opt_cold_cache" \
  --argjson extras "$opt_extras" \
  --argjson has_workloads "$has_workloads" \
  --slurpfile q "$queries_json" \
  --slurpfile fixtures "$fixtures_meta" \
  --slurpfile workloads "$workloads_meta" \
  --slurpfile eng "$engines_meta" \
  --slurpfile probes "$probes_json" '
  {
    generated_at: $generated_at,
    host: $host,
    platform: $platform,
    kernel: $kernel,
    cpu: $cpu,
    cpu_count: $cpu_count,
    sqlite: {path: $sqlite_path, version: $sqlite_ver, sha256: $sqlite_sha},
    helper: {path: $lib_path, sha256: $lib_sha},
    fixtures: $fixtures[0],
    settings: {
      queries: $queries_path,
      read_metrics: [$q[0][].name],
      cold_runs: $cold_runs,
      warm_runs: $warm_runs,
      warmups: $warmups,
      write_cold_runs: $write_cold_runs,
      write_runs: $write_runs,
      cold_cache: $cold_cache,
      extras: $extras
    },
    engines: $eng[0],
    probes: $probes[0]
  }
  + (if $has_workloads then {workloads: $workloads[0]} else {} end)
' > "$meta_json"

read_results_json="$tmpdir/read-results.json"
read_keys_json="$tmpdir/read-keys.json"
printf '{}\n' > "$read_results_json"
printf '[]\n' > "$read_keys_json"

if [ "$opt_writes_only" != true ]; then
  _mi=0
  while [ "$_mi" -lt "$READ_METRICS" ]; do
    _metric=$(jq -r ".[$_mi].name" "$queries_json")
    _fixture=$(jq -r ".[$_mi].fixture" "$queries_json")
    _sql=$(jq -r ".[$_mi].sql" "$queries_json")
    note "read $_metric"
    _exp_one="$tmpdir/exp-one.json"
    jq --arg m "$_metric" '.[$m]' "$expected_json" > "$_exp_one"
    _per_eng="$tmpdir/read-per-eng.json"
    printf '{}\n' > "$_per_eng"
    for _e in $engines; do
      _e_res="$tmpdir/read-one-res.json"
      if [ "$(jq -r --arg e "$_e" '.read[$e].ok' "$probes_json")" != "true" ]; then
        _why=$(jq -r --arg e "$_e" '.read[$e].reason | if . == null then "None" else tostring end' "$probes_json")
        jq -n --arg e "$_e" --arg err "unsupported: $_why" '{engine: $e, error: $err}' > "$_e_res"
      else
        measure_read "$_e" "$_metric" "$_fixture" "$_sql" "$_exp_one" "$_e_res"
        assert_fixtures "$_e/$_metric"
      fi
      jq --arg e "$_e" --slurpfile r "$_e_res" '. + {($e): $r[0]}' "$_per_eng" > "$_per_eng.tmp"
      mv "$_per_eng.tmp" "$_per_eng"
    done
    jq --arg m "$_metric" --arg fx "$_fixture" --arg sql "$_sql" \
      --slurpfile exp "$_exp_one" --slurpfile pe "$_per_eng" \
      '. + {($m): {fixture: $fx, sql: $sql, expected: $exp[0], engines: $pe[0]}}' \
      "$read_results_json" > "$read_results_json.tmp"
    mv "$read_results_json.tmp" "$read_results_json"
    jq --arg m "$_metric" '. + [$m]' "$read_keys_json" > "$read_keys_json.tmp"
    mv "$read_keys_json.tmp" "$read_keys_json"
    _mi=$((_mi + 1))
  done
  assert_fixtures "all reads"
fi

write_results_json="$tmpdir/write-results.json"
write_keys_json="$tmpdir/write-keys.json"
printf '{}\n' > "$write_results_json"
printf '[]\n' > "$write_keys_json"

if [ "$opt_reads_only" != true ]; then
  for _wl in $WRITE_WORKLOADS; do
    for _mode in $MODES; do
      _key="$_wl@$_mode"
      note "write $_key"
      _per_eng="$tmpdir/write-per-eng.json"
      _ref_json="$tmpdir/write-ref.json"
      printf '{}\n' > "$_per_eng"
      has_ref=false
      for _e in $engines; do
        _e_res="$tmpdir/write-one-res.json"
        if [ "$(jq -r --arg e "$_e" '.write[$e].ok // false' "$probes_json")" != "true" ]; then
          _why=$(jq -r --arg e "$_e" '.write[$e].reason | if . == null then "None" else tostring end' "$probes_json")
          jq -n --arg e "$_e" --arg err "unsupported: $_why" '{engine: $e, error: $err}' > "$_e_res"
        else
          measure_write "$_e" "$_wl" "$_mode" "$_e_res"
          if [ "$has_ref" = true ] && [ "$(jq -r '(.error // "") == ""' "$_e_res")" = "true" ]; then
            jq --slurpfile ref "$_ref_json" '
              ($ref[0]) as $rf |
              ((.integrity == "ok") and ($rf.integrity == "ok")) as $iok |
              (((.foreign_key_check // "") == "") and (($rf.foreign_key_check // "") == "")) as $fok |
              (.rows == $rf.rows) as $rp |
              (.digest == $rf.digest) as $cp |
              (.db_sha256 == $rf.db_sha256) as $fp |
              (.orphans == $rf.orphans) as $op |
              (.orphans == 0 or .orphans == null) as $ook |
              . + {
                integrity_ok: $iok,
                foreign_key_ok: $fok,
                rows_parity: $rp,
                content_parity: $cp,
                file_parity: $fp,
                orphan_parity: $op,
                orphan_ok: $ook,
                parity: ($iok and $fok and $rp and $cp and $op and $ook)
              }
            ' "$_e_res" > "$_e_res.tmp"
            mv "$_e_res.tmp" "$_e_res"
          fi
        fi
        jq --arg e "$_e" --slurpfile r "$_e_res" '. + {($e): $r[0]}' "$_per_eng" > "$_per_eng.tmp"
        mv "$_per_eng.tmp" "$_per_eng"
        if [ "$_e" = "sqlite" ] && [ "$(jq -r '(.error // "") == ""' "$_e_res")" = "true" ]; then
          cp "$_e_res" "$_ref_json"
          has_ref=true
        fi
      done
      jq --arg k "$_key" --slurpfile pe "$_per_eng" \
        '. + {($k): {engines: $pe[0]}}' "$write_results_json" > "$write_results_json.tmp"
      mv "$write_results_json.tmp" "$write_results_json"
      jq --arg k "$_key" '. + [$k]' "$write_keys_json" > "$write_keys_json.tmp"
      mv "$write_keys_json.tmp" "$write_keys_json"
    done
  done
fi

# ---------------------------------------------------------------- summary & JSON

jq -n -S \
  --slurpfile meta "$meta_json" \
  --slurpfile read "$read_results_json" \
  --slurpfile write "$write_results_json" \
  --slurpfile rkeys "$read_keys_json" \
  --slurpfile wkeys "$write_keys_json" \
  --slurpfile eng "$engines_json" '
  ($eng[0] | map(select(. == "sqlite" or . == "lib" or . == "bsqlite"))) as $req |
  [
    $rkeys[0][] as $m |
    $req[] as $e |
    ($read[0][$m].engines[$e] // {}) as $r |
    select((($r.error // "") != "") or (($r.expected_match // false) | not)) |
    "read/\($m): \($e) failed or disagrees with expected TSV"
  ] + [
    $wkeys[0][] as $k |
    ($write[0][$k].engines.sqlite // {}) as $ref |
    $req[] as $e |
    ($write[0][$k].engines[$e] // {}) as $r |
    select(
      (($r.error // "") != "")
      or ($r.integrity != "ok")
      or ($r.foreign_key_check != "")
      or (($r.state_stable // false) | not)
      or (($r.digest // "") == "")
      or ($r.digest != $ref.digest)
      or ($r.rows != $ref.rows)
      or (($r.output_sha256 // "") == "")
      or ($r.output_sha256 != $ref.output_sha256)
      or ($r.orphans != (if ($k | startswith("autocommit1k@")) then null else 0 end))
    ) |
    "write/\($k): \($e) failed state, output, integrity or orphan checks"
  ] as $failures |
  {
    ok: (($failures | length) == 0),
    failures: $failures,
    meta: $meta[0],
    read: $read[0],
    write: $write[0]
  }
' > "$results_json"

# ---------------------------------------------------------------- markdown

jq -r \
  --arg results_json "$results_json" \
  --slurpfile rkeys "$read_keys_json" \
  --slurpfile wkeys "$write_keys_json" \
  --slurpfile eng "$engines_json" '
  def fm3:
    if . == null then "-"
    else
      ((. * 1000) | round) as $m |
      (if $m < 0 then "-" else "" end) as $sign |
      (if $m < 0 then -$m else $m end) as $a |
      (($a / 1000) | floor) as $q |
      (($a - ($q * 1000)) | tostring) as $frac |
      $sign + ($q | tostring) + "." + ("000"[0:(3 - ($frac | length))]) + $frac
    end;
  def flag:
    if . == null then "-"
    elif . then "yes"
    else "NO"
    end;
  def py_str:
    if . == null then "None" else tostring end;
  def pipe_trunc($n):
    gsub("\\|"; "/") | .[0:$n];

  . as $rep |
  [
    "# bsqlite ACID benchmark",
    "",
    "- host: `\($rep.meta.host)` (\($rep.meta.cpu), \($rep.meta.cpu_count | py_str) cores)",
    "- sqlite: `\($rep.meta.sqlite.version)`",
    "- cold cache: `\($rep.meta.settings.cold_cache)`; reads: \($rep.meta.settings.cold_runs) cold + \($rep.meta.settings.warm_runs) warm after \($rep.meta.settings.warmups) warmup(s)",
    "- writes: \($rep.meta.settings.write_cold_runs) cold + \($rep.meta.settings.write_runs) warm run(s) per workload/mode",
    "- result JSON: `\($results_json)`",
    "",
    "## Read (7 metrics)",
    "",
    "| metric | fixture | engine | cold ms | warm ms | min/max ms | RSS KiB | bytes | expected TSV |",
    "|---|---|---|---:|---:|---:|---:|---:|---|"
  ]
  + [
    $rkeys[0][] as $m |
    $rep.read[$m] as $data |
    $eng[0][] as $e |
    select($data.engines | has($e)) |
    $data.engines[$e] as $r |
    if ($r.error // "") != "" then
      "| \($m) | \($data.fixture) | \($e) | - | - | - | - | - | \($r.error | pipe_trunc(80)) |"
    else
      "| \($m) | \($data.fixture) | \($e) | \($r.cold_ms | fm3) | \($r.warm_ms | fm3) | \($r.warm_min_ms | fm3)/\($r.warm_max_ms | fm3) | \(if ($r.rss_kb == null or $r.rss_kb == 0) then "-" else ($r.rss_kb | tostring) end) | \($r.out_bytes | py_str) | \($r.expected_match | flag) |"
    end
  ]
  + [
    "",
    "## Writes (WAL, checkpoint TRUNCATE)",
    "",
    "| workload | engine | cold ms | warm ms | RSS KiB | rows | integrity | fk | orphans | content parity | file parity |",
    "|---|---|---:|---:|---:|---:|---|---|---:|---|---|"
  ]
  + [
    $wkeys[0][] as $k |
    $rep.write[$k] as $data |
    $eng[0][] as $e |
    select($data.engines | has($e)) |
    $data.engines[$e] as $r |
    if ($r.error // "") != "" then
      "| \($k) | \($e) | - | - | - | - | - | - | - | \($r.error | pipe_trunc(80)) | - |"
    else
      (if $r.orphans == null then "-" else ($r.orphans | tostring) end) as $orph |
      (if ($r.integrity // "") == "" then "-" else ($r.integrity | pipe_trunc(30)) end) as $integ |
      (if ($r.foreign_key_check // "") == "" then "empty" else "NOT EMPTY" end) as $fk |
      (if $e == "sqlite" then "ref" else ($r.content_parity | flag) end) as $cp |
      (if $e == "sqlite" then "ref" else ($r.file_parity | flag) end) as $fp |
      "| \($k) | \($e) | \($r.cold_ms | fm3) | \($r.warm_ms | fm3) | \(if ($r.rss_kb == null or $r.rss_kb == 0) then "-" else ($r.rss_kb | tostring) end) | \($r.rows | py_str) | \($integ) | \($fk) | \($orph) | \($cp) | \($fp) |"
    end
  ]
  + [""]
  + (
    if ($rep.failures | length) > 0 then
      ["## Driver failures", ""] + ($rep.failures | map("- " + .))
    else
      ["Required engines matched the TSVs and write results, including stdout, integrity, foreign-key and orphan checks."]
    end
  )
  | .[]
' "$results_json" > "$results_md"

printf 'results: %s\n' "$results_json"
printf 'markdown: %s\n' "$results_md"
if [ "$(jq -r '.ok' "$results_json")" = "true" ]; then
  printf 'driver ok: yes\n'
  exit 0
else
  _fail_summary=$(jq -r '.failures | join("; ")' "$results_json")
  printf 'driver ok: NO (%s)\n' "$_fail_summary"
  exit 1
fi