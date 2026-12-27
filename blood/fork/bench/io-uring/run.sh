#!/bin/sh
# Runs the Linux io_uring vs std.sys.Poll loopback benchmark with separate
# server and client processes, ABBA-interleaved rounds, /proc/<pid>/fd backend
# verification, exact response-digest parity, and a schema 1 JSON report.
#
# Usage:
#   sh bench/io-uring/run.sh [options]
#
# Options:
#   --tier smoke|standard     Preset matrix (default: standard)
#   --workloads LIST          Comma-separated subset of http_app,http_exchange,http_worker,grpc_unary
#   --rounds N                Paired ABBA rounds per workload (default: 2 smoke, 6 standard)
#   --shards N                Server reactor shards (default: 1)
#   --workers N               WorkerPool tasks per shard for http_worker (default: 2)
#   --conns N                 Override client connections for all workloads
#   --client-threads N        Client Poll worker threads (default: 2)
#   --streams N               Concurrent HTTP/2 streams/conn for grpc_unary (default: 16)
#   --warmup N                Override warmup requests per trial
#   --requests N              Override timed requests per trial
#   --timeout-ms N            Per-trial client timeout in ms (default: 30000)
#   --server-cpus SPEC        Pin server process via taskset -c SPEC
#   --client-cpus SPEC        Pin client process via taskset -c SPEC
#   --check-quiet             Exit 3 when 1-minute load exceeds --max-load
#   --max-load FLOAT          Load threshold for --check-quiet (default: 0.5)
#   --require-uring LIST      Comma-separated workloads (or "all") where every shard must use io_uring (0 epoll fds)
#   --bin PATH                Prebuilt io-uring-bench binary (default: bench/io-uring/io-uring-bench)
#   --out FILE                Write schema 1 JSON report to FILE (default: bench/io-uring/out/run.json)
#   --no-table                Suppress the human-readable summary table on stdout
#   --list                    Print workload IDs and exit 0
#   -h, --help                Show this help and exit 0
set -eu
unset CDPATH
export LC_ALL=C

here=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
all_workloads="http_app,http_exchange,http_worker,grpc_unary"

tier="standard"
workloads="$all_workloads"
rounds=""
shards=1
workers=2
conns_override=""
client_threads=2
streams=16
warmup_override=""
requests_override=""
timeout_ms=30000
server_cpus=""
client_cpus=""
check_quiet=0
max_load="0.5"
require_uring=""
bin="${BENCH_BIN:-$here/io-uring-bench}"
out_file="$here/out/run.json"
show_table=1

die_usage() {
    printf 'error: %s\n' "$1" >&2
    exit 2
}

need_val() {
    if [ "$1" -lt 2 ]; then
        die_usage "missing value for $2"
    fi
}

check_nonempty() {
    if [ -z "$2" ]; then
        die_usage "$1 must not be empty"
    fi
}

is_uint() {
    case "$1" in
        0) return 0 ;;
        ''|0*|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

check_pos_int() {
    is_uint "$2" || die_usage "$1 must be a positive decimal integer without leading zeros (got '$2')"
    [ "$2" -ge 1 ] || die_usage "$1 must be >= 1 (got '$2')"
}

check_nonneg_int() {
    is_uint "$2" || die_usage "$1 must be a non-negative decimal integer without leading zeros (got '$2')"
}

check_cpu_spec() {
    case "$2" in
        ''|*[!0-9,-]*) die_usage "$1 must be a taskset CPU list such as 0 or 0-3 (got '$2')" ;;
    esac
}

valid_workload() {
    case "$1" in
        ''|*,*) return 1 ;;
    esac
    case ",$all_workloads," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --tier) need_val "$#" "$1"; tier=$2; shift 2 ;;
        --tier=*) tier=${1#--tier=}; shift ;;
        --workloads) need_val "$#" "$1"; workloads=$2; shift 2 ;;
        --workloads=*) workloads=${1#--workloads=}; shift ;;
        --rounds) need_val "$#" "$1"; check_nonempty "$1" "$2"; rounds=$2; shift 2 ;;
        --rounds=*) rounds=${1#--rounds=}; check_nonempty "--rounds" "$rounds"; shift ;;
        --shards) need_val "$#" "$1"; shards=$2; shift 2 ;;
        --shards=*) shards=${1#--shards=}; shift ;;
        --workers) need_val "$#" "$1"; workers=$2; shift 2 ;;
        --workers=*) workers=${1#--workers=}; shift ;;
        --conns) need_val "$#" "$1"; check_nonempty "$1" "$2"; conns_override=$2; shift 2 ;;
        --conns=*) conns_override=${1#--conns=}; check_nonempty "--conns" "$conns_override"; shift ;;
        --client-threads) need_val "$#" "$1"; client_threads=$2; shift 2 ;;
        --client-threads=*) client_threads=${1#--client-threads=}; shift ;;
        --streams) need_val "$#" "$1"; streams=$2; shift 2 ;;
        --streams=*) streams=${1#--streams=}; shift ;;
        --warmup) need_val "$#" "$1"; check_nonempty "$1" "$2"; warmup_override=$2; shift 2 ;;
        --warmup=*) warmup_override=${1#--warmup=}; check_nonempty "--warmup" "$warmup_override"; shift ;;
        --requests) need_val "$#" "$1"; check_nonempty "$1" "$2"; requests_override=$2; shift 2 ;;
        --requests=*) requests_override=${1#--requests=}; check_nonempty "--requests" "$requests_override"; shift ;;
        --timeout-ms) need_val "$#" "$1"; timeout_ms=$2; shift 2 ;;
        --timeout-ms=*) timeout_ms=${1#--timeout-ms=}; shift ;;
        --server-cpus) need_val "$#" "$1"; check_nonempty "$1" "$2"; server_cpus=$2; shift 2 ;;
        --server-cpus=*) server_cpus=${1#--server-cpus=}; check_nonempty "--server-cpus" "$server_cpus"; shift ;;
        --client-cpus) need_val "$#" "$1"; check_nonempty "$1" "$2"; client_cpus=$2; shift 2 ;;
        --client-cpus=*) client_cpus=${1#--client-cpus=}; check_nonempty "--client-cpus" "$client_cpus"; shift ;;
        --check-quiet) check_quiet=1; shift ;;
        --max-load) need_val "$#" "$1"; max_load=$2; shift 2 ;;
        --max-load=*) max_load=${1#--max-load=}; shift ;;
        --require-uring) need_val "$#" "$1"; check_nonempty "$1" "$2"; require_uring=$2; shift 2 ;;
        --require-uring=*) require_uring=${1#--require-uring=}; check_nonempty "--require-uring" "$require_uring"; shift ;;
        --bin) need_val "$#" "$1"; check_nonempty "$1" "$2"; bin=$2; shift 2 ;;
        --bin=*) bin=${1#--bin=}; check_nonempty "--bin" "$bin"; shift ;;
        --out) need_val "$#" "$1"; check_nonempty "$1" "$2"; out_file=$2; shift 2 ;;
        --out=*) out_file=${1#--out=}; check_nonempty "--out" "$out_file"; shift ;;
        --no-table) show_table=0; shift ;;
        --list)
            printf '%s\n' "$all_workloads" | tr ',' '\n'
            exit 0
            ;;
        -h|--help)
            awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
            exit 0
            ;;
        *)
            die_usage "unknown argument: $1"
            ;;
    esac
done

case "$tier" in
    smoke) [ -n "$rounds" ] || rounds=2 ;;
    standard) [ -n "$rounds" ] || rounds=6 ;;
    *) die_usage "unknown --tier '$tier' (expected smoke or standard)" ;;
esac

check_pos_int "--rounds" "$rounds"
check_pos_int "--shards" "$shards"
check_pos_int "--workers" "$workers"
check_pos_int "--client-threads" "$client_threads"
check_pos_int "--streams" "$streams"
check_pos_int "--timeout-ms" "$timeout_ms"
if [ -n "$conns_override" ]; then
    check_pos_int "--conns" "$conns_override"
    [ "$conns_override" -le 65536 ] || die_usage "--conns must be <= 65536 (got '$conns_override')"
fi
[ -z "$warmup_override" ] || check_nonneg_int "--warmup" "$warmup_override"
[ -z "$requests_override" ] || check_pos_int "--requests" "$requests_override"
[ -z "$server_cpus" ] || check_cpu_spec "--server-cpus" "$server_cpus"
[ -z "$client_cpus" ] || check_cpu_spec "--client-cpus" "$client_cpus"

case "$max_load" in
    ''|'.'|*[!0-9.]*|*.*.*) die_usage "--max-load must be a non-negative number (got '$max_load')" ;;
esac

check_workload_csv() {
    flag=$1
    csv=$2
    case "$csv" in
        ''|,*|*,|*,,*) die_usage "$flag must be a comma-separated list with no empty entries (got '$csv')" ;;
    esac
    seen=","
    old_ifs=$IFS
    IFS=,
    set -f
    # shellcheck disable=SC2086
    set -- $csv
    set +f
    IFS=$old_ifs
    for item in "$@"; do
        valid_workload "$item" || die_usage "unknown workload in $flag: '$item'"
        case "$seen" in
            *",$item,"*) die_usage "duplicate workload in $flag: '$item'" ;;
        esac
        seen="$seen$item,"
    done
}

check_workload_csv "--workloads" "$workloads"
wl_list=$(printf '%s' "$workloads" | tr ',' ' ')

if [ "$require_uring" = "all" ]; then
    require_uring="$workloads"
elif [ -n "$require_uring" ]; then
    check_workload_csv "--require-uring" "$require_uring"
    old_ifs=$IFS
    IFS=,
    set -f
    # shellcheck disable=SC2086
    set -- $require_uring
    set +f
    IFS=$old_ifs
    for item in "$@"; do
        case ",$workloads," in
            *",$item,"*) ;;
            *) die_usage "--require-uring workload '$item' is not in --workloads ($workloads)" ;;
        esac
    done
fi

os_name=$(uname -s)
if [ "$os_name" != "Linux" ]; then
    printf 'error: bench/io-uring requires Linux (got %s)\n' "$os_name" >&2
    exit 3
fi

command -v jq >/dev/null 2>&1 || { printf 'error: jq is required\n' >&2; exit 3; }
if [ -n "$server_cpus" ] || [ -n "$client_cpus" ]; then
    command -v taskset >/dev/null 2>&1 || { printf 'error: taskset is required for --server-cpus/--client-cpus\n' >&2; exit 3; }
fi

case "$bin" in
    */*) ;;
    *) bin="./$bin" ;;
esac
if [ ! -f "$bin" ] || [ ! -x "$bin" ]; then
    printf 'error: binary not executable: %s (run sh %s/build.sh first)\n' "$bin" "$here" >&2
    exit 1
fi

load_1m=$(awk '{print $1}' /proc/loadavg 2>/dev/null || printf '0')
if [ "$check_quiet" -eq 1 ]; then
    if awk -v cur="$load_1m" -v lim="$max_load" 'BEGIN { exit !(cur > lim) }'; then
        printf 'error: host 1-minute load %s exceeds --max-load %s\n' "$load_1m" "$max_load" >&2
        exit 3
    fi
fi

ulimit -n 65536 2>/dev/null || true

tmp=$(mktemp -d "${TMPDIR:-/tmp}/io-uring-run.XXXXXX")
srv_pid=""
stop_server() {
    if [ -n "$srv_pid" ]; then
        kill -TERM "$srv_pid" 2>/dev/null || true
        waited=0
        while kill -0 "$srv_pid" 2>/dev/null && [ "$waited" -lt 40 ]; do
            sleep 0.05
            waited=$((waited + 1))
        done
        if kill -0 "$srv_pid" 2>/dev/null; then
            kill -KILL "$srv_pid" 2>/dev/null || true
        fi
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
    fi
}
cleanup() {
    stop_server
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

probe_json=$("$bin" probe)
if ! printf '%s' "$probe_json" | jq -se 'length == 1 and (.[0] | type == "object" and (.uring_available | type == "boolean"))' >/dev/null 2>&1; then
    printf 'error: invalid probe JSON from %s: %s\n' "$bin" "$probe_json" >&2
    exit 1
fi
uring_avail=$(printf '%s' "$probe_json" | jq -r '.uring_available')
if [ "$uring_avail" != "true" ] && [ -n "$require_uring" ]; then
    printf 'error: io_uring is unavailable on this host (probe: %s)\n' "$probe_json" >&2
    exit 3
fi

workload_conns() {
    if [ -n "$conns_override" ]; then printf '%s' "$conns_override"; return; fi
    case "$tier:$1" in
        smoke:grpc_unary) printf '8' ;;
        smoke:*) printf '16' ;;
        standard:grpc_unary) printf '32' ;;
        standard:http_worker) printf '64' ;;
        standard:*) printf '128' ;;
    esac
}

workload_warmup() {
    if [ -n "$warmup_override" ]; then printf '%s' "$warmup_override"; return; fi
    case "$tier:$1" in
        smoke:*) printf '200' ;;
        standard:http_worker) printf '2000' ;;
        standard:*) printf '5000' ;;
    esac
}

workload_requests() {
    if [ -n "$requests_override" ]; then printf '%s' "$requests_override"; return; fi
    case "$tier:$1" in
        smoke:http_worker) printf '1000' ;;
        smoke:*) printf '2000' ;;
        standard:http_worker) printf '40000' ;;
        standard:*) printf '100000' ;;
    esac
}

# Prints "<fd_inspected:0|1> <server_alive:0|1> <uring_fds> <epoll_fds> <vmhwm_kib>".
# Rejects exited/zombie servers, unreadable /proc/<pid>/fd, and mid-scan exits.
inspect_server() {
    pid=$1
    if ! kill -0 "$pid" 2>/dev/null || [ ! -r "/proc/$pid/status" ]; then
        printf '0 0 0 0 0\n'
        return
    fi
    state=$(awk '/^State:/ { print $2; exit }' "/proc/$pid/status" 2>/dev/null || printf '')
    case "$state" in
        ''|Z*|X*|x*)
            printf '0 0 0 0 0\n'
            return
            ;;
    esac
    rss=$(awk '/^VmHWM:/ { print $2; found=1; exit } END { if (!found) print 0 }' "/proc/$pid/status" 2>/dev/null || printf '0')
    if [ ! -d "/proc/$pid/fd" ] || [ ! -r "/proc/$pid/fd" ] || [ ! -x "/proc/$pid/fd" ]; then
        printf '0 1 0 0 %s\n' "$rss"
        return
    fi
    u_cnt=0
    e_cnt=0
    seen_any=0
    for link in "/proc/$pid/fd"/*; do
        [ -L "$link" ] || continue
        target=$(readlink "$link" 2>/dev/null) || continue
        seen_any=1
        case "$target" in
            'anon_inode:[io_uring]') u_cnt=$((u_cnt + 1)) ;;
            'anon_inode:[eventpoll]') e_cnt=$((e_cnt + 1)) ;;
        esac
    done
    state_after=$(awk '/^State:/ { print $2; exit }' "/proc/$pid/status" 2>/dev/null || printf '')
    case "$state_after" in
        ''|Z*|X*|x*)
            printf '0 0 0 0 %s\n' "$rss"
            return
            ;;
    esac
    if [ "$seen_any" -eq 0 ]; then
        printf '0 1 0 0 %s\n' "$rss"
        return
    fi
    printf '1 1 %s %s %s\n' "$u_cnt" "$e_cnt" "$rss"
}

requires_uring_for() {
    case ",$require_uring," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

trials_file="$tmp/trials.jsonl"
: >"$trials_file"
hard_fail=0

run_trial() {
    wl=$1
    round=$2
    backend=$3
    conns=$(workload_conns "$wl")
    warmup=$(workload_warmup "$wl")
    requests=$(workload_requests "$wl")
    max_conns=$((conns * 4 + 256))
    if [ "$max_conns" -gt 65536 ]; then max_conns=65536; fi
    rf="$tmp/ready"
    slog="$tmp/srv.log"
    rm -f "$rf" "$slog"

    set -- "$bin" serve --workload "$wl" --backend "$backend" --port 0 --shards "$shards"
    if [ "$wl" = "http_worker" ]; then
        set -- "$@" --workers "$workers"
    fi
    if [ "$wl" != "grpc_unary" ]; then
        set -- "$@" --max-conns "$max_conns"
    fi
    set -- "$@" --ready-file "$rf"
    if [ -n "$server_cpus" ]; then
        taskset -c "$server_cpus" "$@" >"$slog" 2>&1 &
    else
        "$@" >"$slog" 2>&1 &
    fi
    srv_pid=$!

    tries=0
    while [ ! -s "$rf" ] && [ "$tries" -lt 200 ]; do
        kill -0 "$srv_pid" 2>/dev/null || break
        sleep 0.025
        tries=$((tries + 1))
    done
    if [ ! -s "$rf" ]; then
        printf 'error: %s (%s, round %s) server did not become ready:\n' "$wl" "$backend" "$round" >&2
        cat "$slog" >&2 || true
        stop_server
        return 1
    fi
    port=$(sed -n 's/^READY port=\([0-9][0-9]*\)$/\1/p' "$rf")
    if [ -z "$port" ]; then
        printf 'error: malformed ready file for %s (%s, round %s)\n' "$wl" "$backend" "$round" >&2
        stop_server
        return 1
    fi

    cli_rc=0
    set -- "$bin" load --workload "$wl" --port "$port" --conns "$conns" --threads "$client_threads"
    if [ "$wl" = "grpc_unary" ]; then
        set -- "$@" --streams "$streams"
    fi
    set -- "$@" --warmup "$warmup" --requests "$requests" --timeout-ms "$timeout_ms"
    if [ -n "$client_cpus" ]; then
        cli_out=$(taskset -c "$client_cpus" "$@") || cli_rc=$?
    else
        cli_out=$("$@") || cli_rc=$?
    fi

    proc_info=$(inspect_server "$srv_pid")
    # shellcheck disable=SC2086
    set -- $proc_info
    fd_inspected=$1
    server_alive=$2
    uring_fds=$3
    epoll_fds=$4
    rss_kib=$5
    stop_server

    total_reactor_fds=$((uring_fds + epoll_fds))
    if [ "$fd_inspected" -eq 1 ] && [ "$total_reactor_fds" -ge "$shards" ]; then
        backend_verified=true
        if [ "$uring_fds" -ge "$shards" ] && [ "$epoll_fds" -eq 0 ]; then
            actual="io_uring"
        elif [ "$uring_fds" -eq 0 ]; then
            actual="poll"
        else
            actual="mixed"
        fi
    elif [ "$fd_inspected" -eq 1 ] && [ "$total_reactor_fds" -gt 0 ]; then
        backend_verified=false
        actual="partial"
    else
        backend_verified=false
        actual="unknown"
    fi

    if [ "$fd_inspected" -eq 1 ]; then fd_inspected_json=true; else fd_inspected_json=false; fi
    if [ "$server_alive" -eq 1 ]; then server_alive_json=true; else server_alive_json=false; fi

    if [ "$client_threads" -lt "$conns" ]; then eff_threads=$client_threads; else eff_threads=$conns; fi
    if [ "$wl" = "grpc_unary" ]; then eff_streams=$streams; else eff_streams=1; fi

    if [ -z "$cli_out" ] || ! printf '%s' "$cli_out" | jq -se \
        --arg wl "$wl" \
        --argjson conns "$conns" \
        --argjson threads "$eff_threads" \
        --argjson streams "$eff_streams" \
        --argjson warmup "$warmup" \
        --argjson reqs "$requests" '
        length == 1 and (.[0] | (
            type == "object"
            and .workload == $wl
            and .conns == $conns
            and .threads == $threads
            and .streams == $streams
            and .warmup == $warmup
            and .requests == $reqs
            and (.outcome == "ok" or .outcome == "error" or .outcome == "parity_failed")
            and (.errors | type == "number" and isfinite and . >= 0 and floor == .)
            and (.completed | type == "number" and isfinite and . >= 0 and floor == . and . <= $reqs)
            and (.parity_ok | type == "boolean")
            and (.digest | type == "string" and length == 16 and test("^[0-9a-f]{16}$"))
            and (.expected_digest | type == "string" and length == 16 and test("^[0-9a-f]{16}$"))
            and (.elapsed_ns | type == "number" and isfinite and . >= 0)
            and (.rps | type == "number" and isfinite and . >= 0)
            and (.p50_us | type == "number" and isfinite and . >= 0)
            and (.p95_us | type == "number" and isfinite and . >= 0)
            and (.p99_us | type == "number" and isfinite and . >= 0)
            and (.min_us | type == "number" and isfinite and . >= 0)
            and (.max_us | type == "number" and isfinite and . >= 0)
        ))
    ' >/dev/null 2>&1; then
        printf 'error: %s (%s, round %s) client failed without valid report JSON (rc=%s)\n' "$wl" "$backend" "$round" "$cli_rc" >&2
        [ ! -s "$slog" ] || cat "$slog" >&2
        return 1
    fi

    if [ "$backend_verified" != "true" ]; then
        printf 'error: %s (%s, round %s) missing backend evidence for %s shard(s): actual_backend=%s alive=%s inspected=%s uring_fds=%s epoll_fds=%s\n' \
            "$wl" "$backend" "$round" "$shards" "$actual" "$server_alive_json" "$fd_inspected_json" "$uring_fds" "$epoll_fds" >&2
        hard_fail=1
    elif [ "$backend" = "poll" ] && { [ "$uring_fds" -gt 0 ] || [ "$epoll_fds" -lt "$shards" ]; }; then
        printf 'error: %s requested poll for %s shard(s) but observed actual_backend=%s (uring_fds=%s, epoll_fds=%s)\n' "$wl" "$shards" "$actual" "$uring_fds" "$epoll_fds" >&2
        hard_fail=1
    elif [ "$backend" = "uring" ] && [ "$actual" != "io_uring" ] && requires_uring_for "$wl"; then
        printf 'error: %s requested uring (--require-uring) for %s shard(s) but actual_backend=%s (uring_fds=%s, epoll_fds=%s)\n' "$wl" "$shards" "$actual" "$uring_fds" "$epoll_fds" >&2
        hard_fail=1
    fi
    if [ "$cli_rc" -ne 0 ]; then
        printf 'error: %s (%s, round %s) client exited %s: %s\n' "$wl" "$backend" "$round" "$cli_rc" "$cli_out" >&2
        hard_fail=1
    fi

    printf '%s' "$cli_out" | jq -c \
        --arg backend "$backend" \
        --arg actual "$actual" \
        --argjson round "$round" \
        --argjson client_rc "$cli_rc" \
        --argjson server_alive "$server_alive_json" \
        --argjson fd_inspected "$fd_inspected_json" \
        --argjson backend_verified "$backend_verified" \
        --argjson uring_fds "$uring_fds" \
        --argjson epoll_fds "$epoll_fds" \
        --argjson rss_kib "$rss_kib" \
        '. + {
            round: $round,
            client_rc: $client_rc,
            requested_backend: $backend,
            actual_backend: $actual,
            server_alive: $server_alive,
            fd_inspected: $fd_inspected,
            backend_verified: $backend_verified,
            uring_fds: $uring_fds,
            epoll_fds: $epoll_fds,
            peak_rss_mib: (($rss_kib / 1024) * 100 | round / 100)
        }' >>"$trials_file"
}

for wl in $wl_list; do
    r=1
    while [ "$r" -le "$rounds" ]; do
        # ABBA interleaving across consecutive paired rounds.
        if [ $((r % 2)) -eq 1 ]; then
            run_trial "$wl" "$r" poll || hard_fail=1
            run_trial "$wl" "$r" uring || hard_fail=1
        else
            run_trial "$wl" "$r" uring || hard_fail=1
            run_trial "$wl" "$r" poll || hard_fail=1
        fi
        r=$((r + 1))
    done
done

arch_name=$(uname -m)
kernel_rel=$(uname -r)
cpu_model=$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null || printf 'unknown')
cores=$(nproc 2>/dev/null || printf '1')
uring_disabled=$(cat /proc/sys/kernel/io_uring_disabled 2>/dev/null || printf 'unknown')
load_end=$(awk '{print $1}' /proc/loadavg 2>/dev/null || printf '0')

mkdir -p "$(dirname -- "$out_file")"
jq -s \
    --arg tier "$tier" \
    --arg os "$os_name" \
    --arg arch "$arch_name" \
    --arg kernel "$kernel_rel" \
    --arg cpu "$cpu_model" \
    --argjson cores "$cores" \
    --argjson load_start "$load_1m" \
    --argjson load_end "$load_end" \
    --arg uring_disabled "$uring_disabled" \
    --argjson uring_avail "$uring_avail" \
    --argjson rounds "$rounds" \
    --argjson shards "$shards" \
    --argjson workers "$workers" \
    --argjson client_threads "$client_threads" \
    --argjson streams "$streams" \
    --arg server_cpus "$server_cpus" \
    --arg client_cpus "$client_cpus" \
    --arg wl_csv "$workloads" \
    --arg req_csv "$require_uring" \
    --argjson hard_fail "$hard_fail" '
    def med:
        sort | length as $n |
        if $n == 0 then null
        elif ($n % 2) == 1 then .[($n / 2 | floor)]
        else ((.[($n / 2) - 1] + .[$n / 2]) / 2)
        end;
    def r2: if . == null then null else ((. * 100 | round) / 100) end;
    def r3: if . == null then null else ((. * 1000 | round) / 1000) end;
    def is_completed_ok:
        .outcome == "ok"
        and .client_rc == 0
        and .errors == 0
        and .completed == .requests
        and .parity_ok == true
        and .digest == .expected_digest;
    def is_parity_mismatch:
        .outcome == "parity_failed"
        or (.outcome != "error" and .errors == 0 and .completed == .requests and (.parity_ok == false or .digest != .expected_digest));
    def is_valid_perf($must_uring):
        is_completed_ok
        and .backend_verified == true
        and (if .requested_backend == "poll"
             then (.actual_backend == "poll" and .uring_fds == 0 and .epoll_fds >= $shards)
             elif $must_uring then (.actual_backend == "io_uring")
             else true
             end);
    def side($rows; $must_uring):
        ($rows | map(select(is_valid_perf($must_uring)))) as $ok |
        ($rows | map(select(.fd_inspected == true))) as $insp |
        {
            runs: ($rows | length),
            ok_runs: ($ok | length),
            actual_backends: ($rows | map(.actual_backend) | unique),
            uring_fds: ($insp | map(.uring_fds) | med),
            epoll_fds: ($insp | map(.epoll_fds) | med),
            median_rps: ($ok | map(.rps) | med | r2),
            min_rps: (if ($ok | length) == 0 then null else ($ok | map(.rps) | min | r2) end),
            max_rps: (if ($ok | length) == 0 then null else ($ok | map(.rps) | max | r2) end),
            p50_us: ($ok | map(.p50_us) | med | r2),
            p95_us: ($ok | map(.p95_us) | med | r2),
            p99_us: ($ok | map(.p99_us) | med | r2),
            peak_rss_mib: ($ok | map(.peak_rss_mib) | med | r2),
            digests: ($ok | map(.digest) | unique),
            all_parity_ok: (($rows | length) > 0 and ($rows | all(is_completed_ok)))
        };
    . as $trials |
    ($wl_csv | split(",")) as $wls |
    (if $req_csv == "" then [] else ($req_csv | split(",")) end) as $reqs |
    ($wls | map(
        . as $wl |
        ($trials | map(select(.workload == $wl and .requested_backend == "poll"))) as $p |
        ($trials | map(select(.workload == $wl and .requested_backend == "uring"))) as $u |
        ($p + $u) as $both |
        (($reqs | index($wl)) != null) as $must_uring |
        side($p; $must_uring) as $ps |
        side($u; $must_uring) as $us |
        ($both | map(select(is_completed_ok)) | map(.digest) | unique) as $ok_d |
        (($both | any(is_parity_mismatch)) or (($ok_d | length) > 1)) as $any_mismatch |
        (($p | length) == $rounds and ($u | length) == $rounds) as $all_present |
        ($all_present and ($both | all(is_completed_ok))) as $all_completed |
        ($all_present and ($both | all(.backend_verified == true))) as $all_verified |
        ($all_present and ($p | all(.backend_verified == true and .actual_backend == "poll" and .uring_fds == 0 and .epoll_fds >= $shards))) as $poll_clean |
        (if $all_verified then ($u | any(.actual_backend != "io_uring")) else null end) as $fallback |
        (if $any_mismatch then false elif ($all_completed and $all_verified and $poll_clean) then true else null end) as $pok |
        {
            workload: $wl,
            poll: $ps,
            uring: $us,
            backend_verified: $all_verified,
            fallback_to_poll: $fallback,
            poll_isolated: $poll_clean,
            require_uring: $must_uring,
            ratio_uring_over_poll: (if $ps.median_rps != null and $ps.median_rps > 0 and $us.median_rps != null then ($us.median_rps / $ps.median_rps | r3) else null end),
            parity_ok: $pok,
            digest: (if $pok == true and ($ok_d | length) == 1 then $ok_d[0] else null end),
            status: (
                if $any_mismatch then "parity_failed"
                elif ($all_completed | not) or ($all_verified | not) or ($poll_clean | not) then "error"
                elif ($must_uring and $fallback == true) then "fallback_error"
                elif $fallback == true then "fallback"
                else "ok"
                end
            )
        }
    )) as $summary |
    ($summary | map(select(.parity_ok != null)) | length) as $comparisons |
    ($summary | map(select(.parity_ok == false)) | length) as $mismatches |
    ($summary | map(select(.parity_ok == null)) | length) as $incomplete |
    ($summary | all(.status == "ok" or .status == "fallback") and $hard_fail == 0) as $all_ok |
    {
        schema: 1,
        suite: "io-uring",
        status: (if $all_ok then "ok" elif ($summary | any(.status == "parity_failed")) then "parity_failed" else "error" end),
        machine: {
            os: $os,
            arch: $arch,
            kernel: $kernel,
            cpu: $cpu,
            cores: $cores,
            load_1m_start: $load_start,
            load_1m_end: $load_end,
            io_uring_disabled: $uring_disabled,
            uring_available: $uring_avail
        },
        runner: {
            tier: $tier,
            order: "abba",
            rounds: $rounds,
            shards: $shards,
            workers: $workers,
            client_threads: $client_threads,
            streams: $streams,
            server_cpus: (if $server_cpus == "" then null else $server_cpus end),
            client_cpus: (if $client_cpus == "" then null else $client_cpus end),
            require_uring: $reqs
        },
        parity: {
            comparisons: $comparisons,
            mismatches: $mismatches,
            incomplete: $incomplete,
            ok: ($mismatches == 0 and $incomplete == 0 and ($summary | length) > 0)
        },
        workloads: $summary,
        trials: $trials
    }
' "$trials_file" >"$out_file"

if [ "$show_table" -eq 1 ]; then
    printf 'workload       status         poll_rps    uring_rps   ratio  uring_fds  poll_p99_us  uring_p99_us  parity\n'
    jq -r '.workloads[] | [
        .workload,
        .status,
        (.poll.median_rps // "n/a" | tostring),
        (.uring.median_rps // "n/a" | tostring),
        (if .ratio_uring_over_poll == null then "n/a" else ((.ratio_uring_over_poll | tostring) + "x") end),
        (.uring.uring_fds // "n/a" | tostring),
        (.poll.p99_us // "n/a" | tostring),
        (.uring.p99_us // "n/a" | tostring),
        (if .parity_ok == true then "ok" elif .parity_ok == false then "FAIL" else "n/a" end)
    ] | @tsv' "$out_file" | awk -F'\t' '{ printf "%-14s %-14s %-11s %-11s %-6s %-10s %-12s %-13s %s\n", $1, $2, $3, $4, $5, $6, $7, $8, $9 }'
    printf 'report: %s\n' "$out_file"
fi

if jq -e '.status == "ok"' "$out_file" >/dev/null 2>&1; then
    exit 0
fi
exit 1
