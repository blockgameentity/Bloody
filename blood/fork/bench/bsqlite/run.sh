#!/bin/sh
# bench/bsqlite/run.sh — run the 23-family bsqlite vs SQLite benchmark suite (POSIX sh + awk + jq).
set -eu
unset CDPATH
LC_ALL=C
export LC_ALL

RUNNER_VERSION=1
CALL_DIR=$(pwd) || exit 2
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd) || exit 2
BUILD_SH=$SCRIPT_DIR/build.sh

ROUNDS=3
MUTEX=fullmutex
OUT=
BLOOD_ARG=${BLOOD:-}
BSQLITE_SO=
HEADER_ARG=
OUT_DIR=$SCRIPT_DIR/out
CPU_ARG=${BENCH_V2_CPU:-}
SELFTEST=0
REBUILD=${BENCH_REBUILD:-0}

usage() {
    cat <<'EOF'
usage: bench/bsqlite/run.sh [options]

options:
  --rounds N                       rounds per engine, 1..15 (default: 3)
  --mutex fullmutex|nomutex|both   SQLite open mutex mode (default: fullmutex)
  --out JSON|-                     output JSON path (default: bench/bsqlite/out/bsqlite.json; - for stdout)
  --blood PATH                     blood compiler binary path
  --bsqlite-so PATH                reuse a prebuilt libbsqlite.so
  --header PATH                    path to blood_sqlite.h when using --bsqlite-so
  --out-dir DIR                    directory for built binaries (default: bench/bsqlite/out)
  --cpu SPEC                       CPU pinning spec for taskset, or "none"
  --rebuild                        force rebuild of harness binaries
  --selftest                       run negative-control perturbation check and exit
  -h, --help                       show this help
EOF
}

die() { printf 'bsqlite/run: %s\n' "$*" >&2; exit 2; }
note() { printf 'bsqlite/run: %s\n' "$*" >&2; }

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

to_abs_path() {
    case $1 in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$CALL_DIR" "$1" ;;
    esac
}

canon_file() {
    cf_dir=$(cd "$(dirname "$1")" && pwd) || return 1
    printf '%s/%s\n' "$cf_dir" "$(basename "$1")"
}

while [ $# -gt 0 ]; do
    case $1 in
        --rounds) [ $# -ge 2 ] || die "--rounds needs a value"; ROUNDS=$2; shift 2 ;;
        --rounds=*) ROUNDS=${1#*=}; shift ;;
        --mutex) [ $# -ge 2 ] || die "--mutex needs a value"; MUTEX=$2; shift 2 ;;
        --mutex=*) MUTEX=${1#*=}; shift ;;
        --out) [ $# -ge 2 ] || die "--out needs a value"; OUT=$2; shift 2 ;;
        --out=*) OUT=${1#*=}; shift ;;
        --blood) [ $# -ge 2 ] || die "--blood needs a value"; BLOOD_ARG=$2; shift 2 ;;
        --blood=*) BLOOD_ARG=${1#*=}; shift ;;
        --bsqlite-so) [ $# -ge 2 ] || die "--bsqlite-so needs a value"; BSQLITE_SO=$2; shift 2 ;;
        --bsqlite-so=*) BSQLITE_SO=${1#*=}; shift ;;
        --header) [ $# -ge 2 ] || die "--header needs a value"; HEADER_ARG=$2; shift 2 ;;
        --header=*) HEADER_ARG=${1#*=}; shift ;;
        --out-dir) [ $# -ge 2 ] || die "--out-dir needs a value"; OUT_DIR=$2; shift 2 ;;
        --out-dir=*) OUT_DIR=${1#*=}; shift ;;
        --cpu) [ $# -ge 2 ] || die "--cpu needs a value"; CPU_ARG=$2; shift 2 ;;
        --cpu=*) CPU_ARG=${1#*=}; shift ;;
        --rebuild) REBUILD=1; shift ;;
        --selftest) SELFTEST=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

case $ROUNDS in
    '' | 0* | *[!0-9]*) die "--rounds must be an integer in 1..15 (no leading zeros)" ;;
esac
if [ "$ROUNDS" -lt 1 ] || [ "$ROUNDS" -gt 15 ]; then
    die "--rounds must be an integer in 1..15"
fi

case $MUTEX in
    fullmutex | nomutex | both) ;;
    *) die "--mutex must be fullmutex, nomutex, or both (got $MUTEX)" ;;
esac

need_cmd awk
need_cmd jq
need_cmd date
need_cmd uname

[ -n "$OUT_DIR" ] || die "--out-dir must not be empty"
OUT_DIR=$(to_abs_path "$OUT_DIR")
if [ -n "$BSQLITE_SO" ]; then
    BSQLITE_SO=$(to_abs_path "$BSQLITE_SO")
fi
if [ -n "$HEADER_ARG" ]; then
    HEADER_ARG=$(to_abs_path "$HEADER_ARG")
fi
if [ -n "$BLOOD_ARG" ]; then
    case $BLOOD_ARG in
        */*) BLOOD_ARG=$(to_abs_path "$BLOOD_ARG") ;;
    esac
fi

if [ "$OUT" = "-" ]; then
    OUT_FILE=
elif [ -n "$OUT" ]; then
    OUT_FILE=$(to_abs_path "$OUT")
else
    OUT_FILE=$SCRIPT_DIR/out/bsqlite.json
fi

need_build=0
if [ "$REBUILD" = "1" ] \
    || [ ! -x "$OUT_DIR/bench_v2_driver" ] \
    || [ ! -x "$OUT_DIR/bench_v2_bsqlite" ] \
    || [ ! -x "$OUT_DIR/bench_v2_sqlite" ] \
    || [ ! -f "$OUT_DIR/libbsqlite.so" ]; then
    need_build=1
fi
if [ "$need_build" -eq 0 ] && [ -n "$BSQLITE_SO" ]; then
    if [ ! -f "$BSQLITE_SO" ]; then
        die "libbsqlite.so not found: $BSQLITE_SO"
    fi
    cur_so=$(canon_file "$OUT_DIR/libbsqlite.so") || cur_so=
    req_so=$(canon_file "$BSQLITE_SO") || req_so=
    if [ "$cur_so" != "$req_so" ]; then
        need_build=1
    fi
fi
if [ "$need_build" -eq 0 ] && [ -n "$HEADER_ARG" ]; then
    if [ ! -f "$HEADER_ARG" ]; then
        die "header not found: $HEADER_ARG"
    fi
    cur_hdr=$(canon_file "$OUT_DIR/blood_sqlite.h" 2>/dev/null) || cur_hdr=
    req_hdr=$(canon_file "$HEADER_ARG") || req_hdr=
    if [ "$cur_hdr" != "$req_hdr" ]; then
        need_build=1
    fi
fi

if [ "$need_build" -eq 1 ]; then
    set -- sh "$BUILD_SH" --out-dir "$OUT_DIR"
    if [ -n "$BLOOD_ARG" ]; then set -- "$@" --blood "$BLOOD_ARG"; fi
    if [ -n "$BSQLITE_SO" ]; then set -- "$@" --bsqlite-so "$BSQLITE_SO"; fi
    if [ -n "$HEADER_ARG" ]; then set -- "$@" --header "$HEADER_ARG"; fi
    "$@" >&2
fi

OUT_DIR=$(cd "$OUT_DIR" && pwd) || die "cannot resolve $OUT_DIR"

WORK=$(mktemp -d "${TMPDIR:-/tmp}/bench-bsqlite-run.XXXXXX") || die "cannot create temp dir"
# shellcheck disable=SC2329
cleanup() {
    if [ -n "$WORK" ] && [ -d "$WORK" ]; then
        chmod -R u+w "$WORK" 2>/dev/null || true
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "$SELFTEST" -eq 1 ]; then
    st_dir=$WORK/selftest
    st_tsv=$WORK/selftest.tsv
    st_out=$WORK/selftest.out
    st_err=$WORK/selftest.err
    mkdir -p "$st_dir"
    note "running negative-control self-test (BENCH_V2_PERTURB=wrong:del_ro_count)"
    st_rc=0
    (
        BENCH_BSQLITE_DIR=$st_dir
        BENCH_BSQLITE_BIN_DIR=$OUT_DIR
        BENCH_BSQLITE_TSV=$st_tsv
        BENCH_V2_SQ_MUTEX=fullmutex
        BENCH_V2_PERTURB=wrong:del_ro_count
        BENCH_V2_PERTURB_TAG=bsqlite
        export BENCH_BSQLITE_DIR BENCH_BSQLITE_BIN_DIR BENCH_BSQLITE_TSV \
            BENCH_V2_SQ_MUTEX BENCH_V2_PERTURB BENCH_V2_PERTURB_TAG
        if [ -n "$CPU_ARG" ]; then
            BENCH_V2_CPU=$CPU_ARG
            export BENCH_V2_CPU
        fi
        exec "$OUT_DIR/bench_v2_driver" 1
    ) >"$st_out" 2>"$st_err" || st_rc=$?
    if [ "$st_rc" -eq 0 ]; then
        printf 'selftest: FAIL driver exited 0 under BENCH_V2_PERTURB=wrong:del_ro_count\n' >&2
        exit 1
    fi
    if [ -e "$st_tsv" ]; then
        printf 'selftest: FAIL driver wrote TSV despite perturbation (exit %s)\n' "$st_rc" >&2
        exit 1
    fi
    if ! grep -qE '^(ORACLE|CHECKSUM|FAIL: CHECKSUM) MISMATCH del_ro_count ' "$st_err" 2>/dev/null; then
        cat "$st_err" >&2
        printf 'selftest: FAIL driver exited %s without reporting mismatch on del_ro_count\n' "$st_rc" >&2
        exit 1
    fi
    printf 'selftest: ok (driver rejected wrong:del_ro_count with exit %s, no TSV emitted)\n' "$st_rc"
    exit 0
fi

write_mode_fail() {
    wm_json=$1
    wm_mode=$2
    wm_st=$3
    wm_rc=$4
    wm_mis=$5
    wm_err=$6
    rm -f "$wm_json"
    jq -n --arg mode "$wm_mode" --arg st "$wm_st" --arg err "$wm_err" \
        --argjson rc "$wm_rc" --argjson mis "$wm_mis" --argjson rounds "$ROUNDS" \
        '{
            status: $st,
            mutex: $mode,
            exit_code: $rc,
            error: $err,
            engines: {},
            parity: { ok: false, mismatches: $mis, verified_digests: 0, cells: 0, engines: 4, rounds: $rounds },
            summary: null,
            rows: [],
            families: []
        }' >"$wm_json" || {
        rm -f "$wm_json"
        note "failed to write failure JSON for mutex=$wm_mode ($wm_err)"
    }
    return 1
}

# Parse a driver run into $rm_json.
# Note: callers invoke run_mode under "||", which disables POSIX errexit inside
# this function body; every command below is checked explicitly.
run_mode() {
    rm_mode=$1
    rm_json=$2
    rm_wdir=$WORK/work-$rm_mode
    rm_tsv=$WORK/results-$rm_mode.tsv
    rm_out=$WORK/driver-$rm_mode.out
    rm_err=$WORK/driver-$rm_mode.err
    if ! mkdir -p "$rm_wdir"; then
        write_mode_fail "$rm_json" "$rm_mode" error 2 0 "cannot create work directory: $rm_wdir"
        return 1
    fi

    note "running $ROUNDS round(s), mutex=$rm_mode"
    rm_rc=0
    (
        BENCH_BSQLITE_DIR=$rm_wdir
        BENCH_BSQLITE_BIN_DIR=$OUT_DIR
        BENCH_BSQLITE_TSV=$rm_tsv
        BENCH_V2_SQ_MUTEX=$rm_mode
        export BENCH_BSQLITE_DIR BENCH_BSQLITE_BIN_DIR BENCH_BSQLITE_TSV BENCH_V2_SQ_MUTEX
        if [ -n "$CPU_ARG" ]; then
            BENCH_V2_CPU=$CPU_ARG
            export BENCH_V2_CPU
        fi
        exec "$OUT_DIR/bench_v2_driver" "$ROUNDS"
    ) >"$rm_out" 2>"$rm_err" || rm_rc=$?

    if [ -s "$rm_err" ]; then
        cat "$rm_err" >&2
    fi

    if [ "$rm_rc" -ne 0 ] || [ ! -s "$rm_tsv" ]; then
        rm_last=$(awk 'NF { line = $0 } END { print line }' "$rm_err" 2>/dev/null | cut -c1-300) || rm_last=
        [ -n "$rm_last" ] || rm_last="bench_v2_driver exited $rm_rc"
        if grep -qE 'ORACLE MISMATCH|CHECKSUM MISMATCH|integrity_check|SQLite re-digest|sqlite3 cannot open|EXPLAIN QUERY PLAN|index scan disagrees|vacuum_delete_40k engine=[^:]+: page_count |timing .* is not positive|reported twice|reference digest is zero|SKIP .* is not allowed' "$rm_err" 2>/dev/null; then
            write_mode_fail "$rm_json" "$rm_mode" parity_failed "$rm_rc" 1 "$rm_last"
        elif [ "$rm_rc" -eq 3 ] && grep -qE '^FAIL: ' "$rm_err" 2>/dev/null && ! grep -qE 'worker exited with code (1|2|126|127)|worker killed by signal' "$rm_err" 2>/dev/null; then
            write_mode_fail "$rm_json" "$rm_mode" parity_failed "$rm_rc" 1 "$rm_last"
        else
            write_mode_fail "$rm_json" "$rm_mode" error "$rm_rc" 0 "$rm_last"
        fi
        return 1
    fi

    # Extract VERIFIED metadata and engine config lines.
    rm_vmeta=$(awk '
        /^VERIFIED: / {
            if (match($0, /[0-9]+ cells x [0-9]+ engines x [0-9]+ rounds: [0-9]+ digests matched/)) {
                s = substr($0, RSTART, RLENGTH)
                split(s, a, " ")
                printf "%s\t%s\t%s\t%s\n", a[1], a[4], a[7], a[9]
                exit
            }
        }
    ' "$rm_out") || {
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "awk failed while parsing VERIFIED line"
        return 1
    }
    if [ -z "$rm_vmeta" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "driver output missing VERIFIED summary line"
        return 1
    fi
    rm_cells=$(printf '%s\n' "$rm_vmeta" | awk -F'\t' '{print $1}') || rm_cells=
    rm_neng=$(printf '%s\n' "$rm_vmeta" | awk -F'\t' '{print $2}') || rm_neng=
    rm_vrounds=$(printf '%s\n' "$rm_vmeta" | awk -F'\t' '{print $3}') || rm_vrounds=
    rm_digests=$(printf '%s\n' "$rm_vmeta" | awk -F'\t' '{print $4}') || rm_digests=
    case "$rm_cells:$rm_neng:$rm_vrounds:$rm_digests" in
        *[!0-9:]* | *::* | :* | *: | 0[0-9]* | *:0[0-9]*)
            write_mode_fail "$rm_json" "$rm_mode" error 0 0 "malformed VERIFIED counts: $rm_vmeta"
            return 1
            ;;
    esac
    if [ "$rm_cells" -le 0 ] || [ "$rm_neng" -ne 4 ] || [ "$rm_vrounds" -ne "$ROUNDS" ] || [ "$rm_digests" -ne $((rm_cells * rm_neng * rm_vrounds)) ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "VERIFIED counts mismatch (cells=$rm_cells engines=$rm_neng rounds=$rm_vrounds digests=$rm_digests expected_rounds=$ROUNDS)"
        return 1
    fi

    if ! awk '
        /^Engines \(/ { in_eng = 1; next }
        in_eng && NF == 0 { in_eng = 0; next }
        in_eng {
            line = $0
            sub(/^[ \t]+/, "", line)
            idx = index(line, " ")
            if (idx > 1) {
                k = substr(line, 1, idx - 1)
                v = substr(line, idx + 1)
                sub(/^[ \t]+/, "", v)
                printf "%s\t%s\n", k, v
            }
        }
    ' "$rm_out" >"$WORK/engines-$rm_mode.tsv"; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "awk failed while parsing engine configs"
        return 1
    fi

    if ! jq -R -s '
        split("\n")
        | map(select(length > 0) | split("\t") | { key: .[0], value: (.[1:] | join("\t")) })
        | from_entries
    ' "$WORK/engines-$rm_mode.tsv" >"$WORK/engines-$rm_mode.json" || [ ! -s "$WORK/engines-$rm_mode.json" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "jq failed while encoding engine configs"
        return 1
    fi

    # Validate TSV rows and compute family and overall summaries via POSIX awk.
    rm_bad=$WORK/bad-$rm_mode.tsv
    rm_fams_tsv=$WORK/fams-$rm_mode.tsv
    rm_sum_tsv=$WORK/sum-$rm_mode.tsv
    if ! : >"$rm_bad"; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "cannot initialize validation file"
        return 1
    fi
    rm -f "$rm_fams_tsv" "$rm_sum_tsv"
    if ! awk -F'\t' -v bad="$rm_bad" -v fout="$rm_fams_tsv" -v sout="$rm_sum_tsv" -v exp_cells="$rm_cells" '
        function isnum(x) { return x ~ /^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/ && (x + 0) > 0 }
        NR == 1 {
            if ($0 != "workload\tfamily\trole\trw\tbsqlite_med\tbsqlite_min\tsq_stock_med\tsq_stock_min\tsq_tuned_med\tsq_tuned_min\tsq_mmap_med\tsq_mmap_min\tdigest") {
                print "bad header: " $0 > bad
            }
            next
        }
        NF == 0 { next }
        {
            if (NF != 13 || $1 == "" || !isnum($5) || !isnum($6) || !isnum($7) || !isnum($8) || !isnum($9) || !isnum($10) || !isnum($11) || !isnum($12) || (length($13) != 16 || $13 !~ /^[0-9a-f]+$/) || $13 == "0000000000000000") {
                print "bad row " NR ": " $0 > bad
                next
            }
            if ($1 in wseen) {
                print "duplicate workload: " $1 > bad
                next
            }
            wseen[$1] = 1
            ntotal++
            fam = $2; role = $3; rw = $4
            if (role != "row") next
            bsq = $5 + 0; stk = $7 + 0; tun = $9 + 0; mmp = $11 + 0
            rs = stk / bsq; rt = tun / bsq; rm = mmp / bsq
            nrow++
            if (rw == "write") nw++; else nr++
            ls_s += log(rs); ls_t += log(rt); ls_m += log(rm)
            if (rs > 1) { ws++; if (rw == "write") wsw++; else wsr++ }
            if (rt > 1) { wt++; if (rw == "write") wtw++; else wtr++ }
            if (rm > 1) { wm++; if (rw == "write") wmw++; else wmr++ }
            if (rs > 1 && rt > 1) both++
            if (rs > 1 && rt > 1 && rm > 1) all3++
            if (!(fam in fseen)) {
                fseen[fam] = 1
                forder[++nf] = fam
                frw[fam] = rw
            }
            fn[fam]++
            fbsq[fam] += log(bsq)
            fls_s[fam] += log(rs)
            fls_t[fam] += log(rt)
            fls_m[fam] += log(rm)
        }
        END {
            if (ntotal + 0 != exp_cells + 0) {
                print "row count mismatch: got " (ntotal + 0) " expected " (exp_cells + 0) > bad
                exit
            }
            if (nrow == 0 || nf == 0) {
                print "no role=row records found" > bad
                exit
            }
            for (i = 1; i <= nf; i++) {
                f = forder[i]
                gb = exp(fbsq[f] / fn[f])
                gs = exp(fls_s[f] / fn[f])
                gt = exp(fls_t[f] / fn[f])
                gm = exp(fls_m[f] / fn[f])
                b2 = (gs > 1 && gt > 1) ? 1 : 0
                b3 = (b2 && gm > 1) ? 1 : 0
                printf "%s\t%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%d\t%d\n", f, frw[f], fn[f], gb, gs, gt, gm, b2, b3 > fout
                if (frw[f] == "write") nfw++; else nfr++
                fls_ts += log(gs); fls_tt += log(gt); fls_tm += log(gm)
                if (gs > 1) { fws++; if (frw[f] == "write") fwsw++; else fwsr++ }
                if (gt > 1) { fwt++; if (frw[f] == "write") fwtw++; else fwtr++ }
                if (gm > 1) { fwm++; if (frw[f] == "write") fwmw++; else fwmr++ }
                fboth += b2; fall3 += b3
            }
            printf "meta\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", \
                nrow + 0, nr + 0, nw + 0, nf + 0, nfr + 0, nfw + 0, \
                both + 0, all3 + 0, fboth + 0, fall3 + 0 > sout
            printf "row\tsq_stock\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", ws + 0, nrow, exp(ls_s / nrow), wsr + 0, nr + 0, wsw + 0, nw + 0 > sout
            printf "row\tsq_tuned\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", wt + 0, nrow, exp(ls_t / nrow), wtr + 0, nr + 0, wtw + 0, nw + 0 > sout
            printf "row\tsq_mmap\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", wm + 0, nrow, exp(ls_m / nrow), wmr + 0, nr + 0, wmw + 0, nw + 0 > sout
            printf "fam\tsq_stock\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", fws + 0, nf, exp(fls_ts / nf), fwsr + 0, nfr + 0, fwsw + 0, nfw + 0 > sout
            printf "fam\tsq_tuned\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", fwt + 0, nf, exp(fls_tt / nf), fwtr + 0, nfr + 0, fwtw + 0, nfw + 0 > sout
            printf "fam\tsq_mmap\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\n", fwm + 0, nf, exp(fls_tm / nf), fwmr + 0, nfr + 0, fwmw + 0, nfw + 0 > sout
        }
    ' "$rm_tsv"; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "awk failed while summarizing TSV"
        return 1
    fi

    if [ -s "$rm_bad" ]; then
        rm_berr=$(head -n 1 "$rm_bad" | cut -c1-300) || rm_berr="invalid TSV"
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "malformed TSV: $rm_berr"
        return 1
    fi

    if [ ! -s "$rm_fams_tsv" ] || [ ! -s "$rm_sum_tsv" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "missing family or summary TSV output"
        return 1
    fi

    if ! jq -R -s '
        def r6: ((. * 1000000) | round) / 1000000;
        split("\n")[1:]
        | map(select(length > 0) | split("\t")
            | (.[4] | tonumber) as $bm
            | (.[6] | tonumber) as $sm
            | (.[8] | tonumber) as $tm
            | (.[10] | tonumber) as $mm
            | {
                workload: .[0],
                family: .[1],
                role: .[2],
                rw: .[3],
                bsqlite_med_ns: $bm,
                bsqlite_min_ns: (.[5] | tonumber),
                sq_stock_med_ns: $sm,
                sq_stock_min_ns: (.[7] | tonumber),
                sq_tuned_med_ns: $tm,
                sq_tuned_min_ns: (.[9] | tonumber),
                sq_mmap_med_ns: $mm,
                sq_mmap_min_ns: (.[11] | tonumber),
                ratio_stock: (if .[2] == "marker" then null else (($sm / $bm) | r6) end),
                ratio_tuned: (if .[2] == "marker" then null else (($tm / $bm) | r6) end),
                ratio_mmap: (if .[2] == "marker" then null else (($mm / $bm) | r6) end),
                digest: .[12]
            })
    ' "$rm_tsv" >"$WORK/rows-$rm_mode.json" || [ ! -s "$WORK/rows-$rm_mode.json" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "jq failed while encoding rows"
        return 1
    fi

    if ! jq -R -s '
        split("\n")
        | map(select(length > 0) | split("\t") | {
            family: .[0],
            rw: .[1],
            rows: (.[2] | tonumber),
            bsqlite_geomean_ns: (.[3] | tonumber),
            ratio_stock: (.[4] | tonumber),
            ratio_tuned: (.[5] | tonumber),
            ratio_mmap: (.[6] | tonumber),
            beats_stock_and_tuned: (.[7] == "1"),
            beats_all_three: (.[8] == "1")
        })
    ' "$rm_fams_tsv" >"$WORK/fams-$rm_mode.json" || [ ! -s "$WORK/fams-$rm_mode.json" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "jq failed while encoding families"
        return 1
    fi

    if ! jq -R -s '
        def rec: {
            wins: (.[2] | tonumber),
            total: (.[3] | tonumber),
            geomean: (.[4] | tonumber),
            read_wins: (.[5] | tonumber),
            read_total: (.[6] | tonumber),
            write_wins: (.[7] | tonumber),
            write_total: (.[8] | tonumber)
        };
        (split("\n") | map(select(length > 0) | split("\t"))) as $lines
        | ($lines[] | select(.[0] == "meta")) as $m
        | {
            row_count: ($m[1] | tonumber),
            read_rows: ($m[2] | tonumber),
            write_rows: ($m[3] | tonumber),
            family_count: ($m[4] | tonumber),
            read_families: ($m[5] | tonumber),
            write_families: ($m[6] | tonumber),
            per_row: (
                ([$lines[] | select(.[0] == "row") | { key: .[1], value: rec }] | from_entries)
                + {
                    beats_stock_and_tuned: ($m[7] | tonumber),
                    beats_all_three: ($m[8] | tonumber)
                }
            ),
            equal_family: (
                ([$lines[] | select(.[0] == "fam") | { key: .[1], value: rec }] | from_entries)
                + {
                    beats_stock_and_tuned: ($m[9] | tonumber),
                    beats_all_three: ($m[10] | tonumber)
                }
            )
        }
    ' "$rm_sum_tsv" >"$WORK/sum-$rm_mode.json" || [ ! -s "$WORK/sum-$rm_mode.json" ]; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "jq failed while encoding summary"
        return 1
    fi

    if ! jq -n --arg mode "$rm_mode" \
        --argjson cells "$rm_cells" --argjson neng "$rm_neng" \
        --argjson vrounds "$rm_vrounds" --argjson digests "$rm_digests" \
        --slurpfile engines "$WORK/engines-$rm_mode.json" \
        --slurpfile summary "$WORK/sum-$rm_mode.json" \
        --slurpfile rows "$WORK/rows-$rm_mode.json" \
        --slurpfile families "$WORK/fams-$rm_mode.json" \
        '{
            status: "ok",
            mutex: $mode,
            exit_code: 0,
            error: null,
            engines: $engines[0],
            parity: {
                ok: true,
                mismatches: 0,
                verified_digests: $digests,
                cells: $cells,
                engines: $neng,
                rounds: $vrounds
            },
            summary: $summary[0],
            rows: $rows[0],
            families: $families[0]
        }' >"$rm_json" || ! jq -e '.status == "ok" and .parity.ok == true and (.summary | type) == "object" and (.rows | length) > 0 and (.families | length) > 0' "$rm_json" >/dev/null 2>&1; then
        write_mode_fail "$rm_json" "$rm_mode" error 0 0 "jq failed while assembling mode JSON"
        return 1
    fi
    return 0
}

final_rc=0
if [ "$MUTEX" = "both" ]; then
    run_mode fullmutex "$WORK/mode-fullmutex.json" || final_rc=1
    run_mode nomutex "$WORK/mode-nomutex.json" || final_rc=1
    PRIMARY=$WORK/mode-fullmutex.json
else
    run_mode "$MUTEX" "$WORK/mode-$MUTEX.json" || final_rc=1
    PRIMARY=$WORK/mode-$MUTEX.json
fi

gen_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
m_os=$(uname -s)
m_arch=$(uname -m)
m_kernel=$(uname -r)
m_cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || getconf NPROCESSORS_ONLN 2>/dev/null) || m_cores=0
case $m_cores in '' | *[!0-9]*) m_cores=0 ;; esac

blood_path=
if [ -n "$BLOOD_ARG" ]; then
    case $BLOOD_ARG in
        */*) blood_path=$BLOOD_ARG ;;
        *) blood_path=$(command -v "$BLOOD_ARG" 2>/dev/null) || blood_path= ;;
    esac
elif [ -z "$BSQLITE_SO" ]; then
    if command -v blood >/dev/null 2>&1; then
        blood_path=$(command -v blood)
    elif [ -n "${HOME:-}" ] && [ -x "$HOME/blood-head" ]; then
        blood_path=$HOME/blood-head
    fi
fi
blood_ver=
if [ -n "$blood_path" ] && [ -x "$blood_path" ] && [ ! -d "$blood_path" ]; then
    blood_ver=$("$blood_path" --version 2>&1 | sed -n '1p' | cut -c1-160) || blood_ver=
fi

sq_ver=
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists sqlite3 2>/dev/null; then
    sq_ver=$(pkg-config --modversion sqlite3 2>/dev/null | sed -n '1p' | cut -c1-160) || sq_ver=
fi
if [ -z "$sq_ver" ] && command -v sqlite3 >/dev/null 2>&1; then
    sq_ver=$(sqlite3 --version 2>&1 | sed -n '1p' | cut -c1-160) || sq_ver=
fi
if [ -z "$sq_ver" ]; then
    sq_ver=$(jq -r '(.engines.sq_stock // "") | capture("sqlite (?<v>[^ ]+)")? | .v // ""' "$PRIMARY" 2>/dev/null) || sq_ver=
fi

if [ "$MUTEX" = "both" ]; then
    if [ ! -s "$WORK/mode-fullmutex.json" ] || [ ! -s "$WORK/mode-nomutex.json" ]; then
        die "missing mode JSON output"
    fi
    jq -n \
        --arg generated_at "$gen_at" \
        --arg os "$m_os" --arg arch "$m_arch" --arg kernel "$m_kernel" --argjson cores "$m_cores" \
        --arg blood_path "$blood_path" --arg blood_ver "$blood_ver" \
        --arg sq_ver "$sq_ver" --arg mutex "$MUTEX" \
        --argjson rver "$RUNNER_VERSION" --argjson rounds "$ROUNDS" \
        --slurpfile fm "$WORK/mode-fullmutex.json" \
        --slurpfile nm "$WORK/mode-nomutex.json" \
        '
        ($fm[0]) as $f | ($nm[0]) as $n
        | ($f.parity.ok and $n.parity.ok) as $pok
        | {
            schema: 1,
            generated_at: $generated_at,
            status: (if $f.status == "ok" and $n.status == "ok" then "ok"
                     elif $f.status == "parity_failed" or $n.status == "parity_failed" then "parity_failed"
                     else "error" end),
            machine: { os: $os, arch: $arch, kernel: $kernel, cores: $cores },
            compiler: {
                path: (if $blood_path == "" then null else $blood_path end),
                version: (if $blood_ver == "" then null else $blood_ver end)
            },
            sqlite: { version: (if $sq_ver == "" then null else $sq_ver end), mutex: $mutex },
            runner: { name: "bench/bsqlite/run.sh", version: $rver, rounds: $rounds, mutex: $mutex },
            engines: $f.engines,
            parity: {
                ok: $pok,
                mismatches: (($f.parity.mismatches // 0) + ($n.parity.mismatches // 0)),
                verified_digests: (($f.parity.verified_digests // 0) + ($n.parity.verified_digests // 0)),
                cells: $f.parity.cells,
                engines: $f.parity.engines,
                rounds: $rounds
            },
            error: ($f.error // $n.error // null),
            summary: $f.summary,
            rows: $f.rows,
            families: $f.families,
            modes: { fullmutex: $f, nomutex: $n }
        }
        ' >"$WORK/report.json" || die "failed to assemble JSON report"
else
    [ -s "$PRIMARY" ] || die "missing mode JSON output"
    jq -n \
        --arg generated_at "$gen_at" \
        --arg os "$m_os" --arg arch "$m_arch" --arg kernel "$m_kernel" --argjson cores "$m_cores" \
        --arg blood_path "$blood_path" --arg blood_ver "$blood_ver" \
        --arg sq_ver "$sq_ver" --arg mutex "$MUTEX" \
        --argjson rver "$RUNNER_VERSION" --argjson rounds "$ROUNDS" \
        --slurpfile p "$PRIMARY" \
        '
        ($p[0]) as $m
        | {
            schema: 1,
            generated_at: $generated_at,
            status: $m.status,
            machine: { os: $os, arch: $arch, kernel: $kernel, cores: $cores },
            compiler: {
                path: (if $blood_path == "" then null else $blood_path end),
                version: (if $blood_ver == "" then null else $blood_ver end)
            },
            sqlite: { version: (if $sq_ver == "" then null else $sq_ver end), mutex: $mutex },
            runner: { name: "bench/bsqlite/run.sh", version: $rver, rounds: $rounds, mutex: $mutex },
            engines: $m.engines,
            parity: $m.parity,
            error: $m.error,
            summary: $m.summary,
            rows: $m.rows,
            families: $m.families
        }
        ' >"$WORK/report.json" || die "failed to assemble JSON report"
fi

if [ -n "$OUT_FILE" ]; then
    mkdir -p "$(dirname "$OUT_FILE")" || die "cannot create output directory"
    cp "$WORK/report.json" "$OUT_FILE" || die "cannot write $OUT_FILE"
    note "wrote $OUT_FILE"
else
    cat "$WORK/report.json"
fi

exit "$final_rc"
