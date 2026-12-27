#!/bin/sh
# Runs the concurrency-arena benchmark matrix and prints JSONL receipts.
# Usage: ./run.sh [--tier smoke|standard|full] [--bin PATH] [--out FILE]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tier="standard"
bin="${BENCH_BIN:-$here/concurrency-arena}"
out_file=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --tier) tier=$2; shift 2 ;;
        --tier=*) tier=${1#--tier=}; shift ;;
        --bin) bin=$2; shift 2 ;;
        --bin=*) bin=${1#--bin=}; shift ;;
        --out) out_file=$2; shift 2 ;;
        --out=*) out_file=${1#--out=}; shift ;;
        -h|--help)
            printf 'usage: %s [--tier smoke|standard|full] [--bin PATH] [--out FILE]\n' "$0" >&2
            exit 0
            ;;
        *)
            printf 'error: unknown argument: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

case "$tier" in
    smoke|standard|full) ;;
    *)
        printf 'error: unknown --tier %s (expected smoke, standard, full)\n' "$tier" >&2
        exit 2
        ;;
esac

if [ ! -x "$bin" ]; then
    printf 'error: binary not executable: %s (run %s/build.sh first)\n' "$bin" "$here" >&2
    exit 1
fi

ulimit -n 262144 2>/dev/null || ulimit -n 65536 2>/dev/null || true
cur_nofile=$(ulimit -n 2>/dev/null || echo 0)
case "$cur_nofile" in
    ''|*[!0-9]*) ;;
    *)
        need_nofile=2048
        if [ "$tier" = "standard" ]; then need_nofile=24000; fi
        if [ "$tier" = "full" ]; then need_nofile=204800; fi
        if [ "$cur_nofile" -lt "$need_nofile" ]; then
            printf 'warning: ulimit -n is %s (tier %s needs ~%s open files across client/server)\n' "$cur_nofile" "$tier" "$need_nofile" >&2
        fi
        ;;
esac

tmp=$(mktemp -d)
srv_pid=""
cleanup() {
    if [ -n "$srv_pid" ]; then
        kill "$srv_pid" 2>/dev/null || true
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'cleanup; trap - EXIT; exit 130' INT
trap 'cleanup; trap - EXIT; exit 143' TERM

if [ -n "$out_file" ]; then
    mkdir -p "$(dirname "$out_file")"
    : > "$out_file"
fi

emit_line() {
    printf '%s\n' "$1"
    if [ -n "$out_file" ]; then
        printf '%s\n' "$1" >> "$out_file"
    fi
}

run_one() {
    one_rc=0
    line=$("$bin" "$@") || one_rc=$?
    if [ -n "$line" ]; then
        printf '%s\n' "$line" | while IFS= read -r l; do
            if [ -n "$l" ]; then emit_line "$l"; fi
        done
    fi
    return "$one_rc"
}

run_pair() {
    kind=$1
    shards=$2
    srv_flags=$3
    cli_flags=$4
    rf="$tmp/ready"
    slog="$tmp/srv.log"
    rm -f "$rf" "$slog"
    # shellcheck disable=SC2086
    "$bin" "${kind}-server" --port 0 --shards "$shards" $srv_flags --ready-file "$rf" > "$slog" 2>&1 &
    srv_pid=$!
    tries=0
    while [ ! -s "$rf" ] && [ "$tries" -lt 200 ]; do
        if ! kill -0 "$srv_pid" 2>/dev/null; then
            break
        fi
        sleep 0.05
        tries=$((tries + 1))
    done
    if [ ! -s "$rf" ]; then
        kill "$srv_pid" 2>/dev/null || true
        cat "$slog" >&2
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
        return 1
    fi
    port=$(sed -n 's/^READY port=\([0-9]*\).*/\1/p' "$rf")
    if [ -z "$port" ]; then
        printf 'error: malformed READY line in %s\n' "$rf" >&2
        kill "$srv_pid" 2>/dev/null || true
        cat "$slog" >&2
        wait "$srv_pid" 2>/dev/null || true
        srv_pid=""
        return 1
    fi
    cli_rc=0
    # shellcheck disable=SC2086
    cli_out=$("$bin" "${kind}-client" --port "$port" --shards "$shards" $cli_flags) || cli_rc=$?
    sleep 0.2
    "$bin" stop --port "$port" >/dev/null 2>&1 || true
    srv_rc=0
    wait "$srv_pid" || srv_rc=$?
    srv_pid=""
    if [ -n "$cli_out" ]; then
        emit_line "$cli_out"
    fi
    srv_line=$(tail -n 1 "$slog")
    if [ -n "$srv_line" ]; then
        case "$srv_line" in
            '{'*) emit_line "$srv_line" ;;
            *) printf '%s\n' "$srv_line" >&2 ;;
        esac
    fi
    if [ "$cli_rc" -ne 0 ]; then return "$cli_rc"; fi
    return "$srv_rc"
}

if [ "$tier" = "smoke" ]; then
    run_one normal --ops 100 --concurrency 10 --delay-ms 2
    run_pair http 1 "--mode barrier --target 1000 --timeout-ms 15000" "--mode barrier --target 1000 --driver poll --timeout-ms 15000"
    run_pair http 1 "--mode barrier --target 1000 --timeout-ms 15000" "--mode barrier --target 1000 --driver core --timeout-ms 15000"
    run_pair http 1 "--mode active --target 500 --timeout-ms 15000" "--mode active --target 500 --rounds 2 --timeout-ms 15000"
    run_pair http 1 "--mode reconnect --target 500 --timeout-ms 15000" "--mode reconnect --target 500 --total 1000 --timeout-ms 15000"
    run_pair ws 1 "--target 1000 --timeout-ms 15000" "--target 1000 --rounds 2 --timeout-ms 15000"
    run_one workflows --impl both --count 200 --concurrency 32 --shards 1 --sleep-ms 5 --http-delay-ms 5 --retry-ms 5
    run_one workflows --impl both --count 200 --concurrency 32 --shards 1 --sleep-ms 300 --http-delay-ms 50 --retry-ms 10 --cancel-at-ms 30
    exit 0
fi

# standard (and prefix of full)
run_one normal --ops 200 --concurrency 10 --delay-ms 2
run_one normal --ops 200 --concurrency 64 --delay-ms 2
run_pair http 2 "--mode barrier --target 10000 --timeout-ms 30000" "--mode barrier --target 10000 --driver poll --timeout-ms 30000"
run_pair http 2 "--mode barrier --target 10000 --timeout-ms 30000" "--mode barrier --target 10000 --driver core --timeout-ms 30000"
run_pair http 2 "--mode active --target 10000 --timeout-ms 30000" "--mode active --target 10000 --rounds 3 --timeout-ms 30000"
run_pair http 2 "--mode reconnect --target 10000 --timeout-ms 30000" "--mode reconnect --target 10000 --total 20000 --timeout-ms 30000"
run_pair ws 2 "--target 10000 --timeout-ms 30000" "--target 10000 --rounds 2 --timeout-ms 30000"
run_one workflows --impl both --count 1000 --concurrency 64 --shards 2 --sleep-ms 5 --http-delay-ms 5 --retry-ms 5
run_one workflows --impl both --count 1000 --concurrency 64 --shards 2 --sleep-ms 500 --http-delay-ms 100 --retry-ms 10 --cancel-at-ms 50

check_conntrack() {
    need=$1
    if [ -r /proc/sys/net/netfilter/nf_conntrack_count ] && [ -r /proc/sys/net/netfilter/nf_conntrack_max ]; then
        cur=$(cat /proc/sys/net/netfilter/nf_conntrack_count)
        max=$(cat /proc/sys/net/netfilter/nf_conntrack_max)
        avail=$((max - cur))
        if [ "$avail" -lt "$need" ]; then
            printf 'error: nf_conntrack headroom too low (%s/%s used, need ~%s free); wait for TIME_WAIT drain, raise nf_conntrack_max, or add NOTRACK on lo
' "$cur" "$max" "$need" >&2
            return 1
        fi
    fi
    return 0
}

if [ "$tier" = "full" ]; then
    check_conntrack 52000
    run_pair http 4 "--mode barrier --target 50000 --timeout-ms 45000" "--mode barrier --target 50000 --driver poll --timeout-ms 45000"
    check_conntrack 102000
    run_pair http 8 "--mode barrier --target 100000 --timeout-ms 60000" "--mode barrier --target 100000 --driver poll --timeout-ms 60000"
    check_conntrack 52000
    run_pair ws 4 "--target 50000 --timeout-ms 45000" "--target 50000 --rounds 1 --timeout-ms 45000"
    check_conntrack 102000
    run_pair ws 8 "--target 100000 --timeout-ms 60000" "--target 100000 --rounds 1 --timeout-ms 60000"
    run_one workflows --impl both --count 10000 --concurrency 64 --shards 4 --sleep-ms 10 --http-delay-ms 5 --retry-ms 5
    run_one workflows --impl sm --count 10000 --shards 4 --sleep-ms 500 --http-delay-ms 50 --retry-ms 10 --cancel-at-ms 150
fi
