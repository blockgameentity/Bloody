#!/bin/sh
# Build libFuzzer + ASan targets for tools/bsqlite-trust/fuzz_pkg.
# Usage:
#   tools/bsqlite-trust/build_fuzz.sh [OUT]
#   tools/bsqlite-trust/build_fuzz.sh --target record|sql|image|wal_shm|all [--out-dir DIR]
set -eu
unset CDPATH

CALL_DIR=$(pwd)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

usage() {
    awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
}

resolve_path() {
    p=$1
    case "$p" in
        */*) ;;
        *) p="./$p" ;;
    esac
    case "$p" in
        /*) printf '%s\n' "$p" ;;
        *) printf '%s/%s\n' "${CALL_DIR%/}" "${p#./}" ;;
    esac
}

TARGET=""
OUT_DIR=""
POS_OUT=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --target)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "build_fuzz.sh: --target requires a non-empty argument" >&2
                exit 2
            fi
            TARGET=$2
            shift 2
            ;;
        --target=*)
            TARGET=${1#--target=}
            if [ -z "$TARGET" ]; then
                echo "build_fuzz.sh: --target requires a non-empty argument" >&2
                exit 2
            fi
            shift
            ;;
        --out-dir)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "build_fuzz.sh: --out-dir requires a non-empty argument" >&2
                exit 2
            fi
            OUT_DIR=$2
            shift 2
            ;;
        --out-dir=*)
            OUT_DIR=${1#--out-dir=}
            if [ -z "$OUT_DIR" ]; then
                echo "build_fuzz.sh: --out-dir requires a non-empty argument" >&2
                exit 2
            fi
            shift
            ;;
        --)
            shift
            if [ "$#" -gt 0 ]; then
                if [ -n "$POS_OUT" ]; then
                    echo "build_fuzz.sh: unexpected argument: $1" >&2
                    usage >&2
                    exit 2
                fi
                POS_OUT=$1
                shift
                if [ "$#" -gt 0 ]; then
                    echo "build_fuzz.sh: unexpected argument: $1" >&2
                    usage >&2
                    exit 2
                fi
            fi
            break
            ;;
        -*)
            echo "build_fuzz.sh: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [ -n "$POS_OUT" ]; then
                echo "build_fuzz.sh: unexpected argument: $1" >&2
                usage >&2
                exit 2
            fi
            POS_OUT=$1
            shift
            ;;
    esac
done

if [ -n "$POS_OUT" ] && [ -n "$OUT_DIR" ]; then
    echo "build_fuzz.sh: cannot combine positional [OUT] with --out-dir" >&2
    exit 2
fi

if [ -z "$TARGET" ]; then
    TARGET="record"
fi

case "$TARGET" in
    record)  TARGETS="record" ;;
    sql)     TARGETS="sql" ;;
    image)   TARGETS="image" ;;
    wal_shm) TARGETS="wal_shm" ;;
    all)     TARGETS="record sql image wal_shm" ;;
    *)
        echo "build_fuzz.sh: invalid --target '$TARGET' (expected record|sql|image|wal_shm|all)" >&2
        exit 2
        ;;
esac

if [ -n "$POS_OUT" ] && [ "$TARGET" = "all" ]; then
    echo "build_fuzz.sh: use --out-dir DIR with --target all" >&2
    exit 2
fi

SINGLE_OUT=""
if [ -n "$POS_OUT" ]; then
    SINGLE_OUT=$(resolve_path "$POS_OUT")
elif [ -z "$OUT_DIR" ] && [ "$TARGET" = "record" ] && [ -n "${OUT:-}" ]; then
    SINGLE_OUT=$(resolve_path "$OUT")
fi

if [ -n "$OUT_DIR" ]; then
    OUT_DIR=$(resolve_path "$OUT_DIR")
else
    OUT_DIR="$SCRIPT_DIR"
fi

if [ -z "${BLOOD:-}" ]; then
    if command -v blood >/dev/null 2>&1; then
        BLOOD=blood
    else
        echo "build_fuzz.sh: set BLOOD or put blood on PATH (needs cdylib trap recovery)" >&2
        exit 1
    fi
fi
case "$BLOOD" in
    /*) ;;
    */*) BLOOD="${CALL_DIR%/}/${BLOOD#./}" ;;
esac
if ! command -v "$BLOOD" >/dev/null 2>&1; then
    echo "build_fuzz.sh: BLOOD compiler not found or not executable: $BLOOD" >&2
    exit 1
fi

if [ -z "${CLANG:-}" ]; then
    if command -v clang-23 >/dev/null 2>&1; then
        CLANG=clang-23
    elif command -v clang >/dev/null 2>&1; then
        CLANG=clang
    else
        echo "build_fuzz.sh: clang-23 or clang is required" >&2
        exit 1
    fi
fi
case "$CLANG" in
    /*) ;;
    */*) CLANG="${CALL_DIR%/}/${CLANG#./}" ;;
esac
if ! command -v "$CLANG" >/dev/null 2>&1; then
    echo "build_fuzz.sh: CLANG compiler not found or not executable: $CLANG" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-fuzz.XXXXXX")
TMP=$(resolve_path "$TMP")
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
IR="$TMP/ir"
DB="$TMP/db"
OBJ="$TMP/obj"
TOBJ="$TMP/tobj"
WS="$TMP/ws"
mkdir -p "$IR" "$DB" "$OBJ" "$TOBJ" "$WS/pkg" "$WS/tools/bsqlite-trust"
cp -R "$ROOT/std" "$WS/std"
cp -R "$ROOT/pkg/bsqlite" "$WS/pkg/bsqlite"
cp -R "$SCRIPT_DIR/fuzz_pkg" "$WS/tools/bsqlite-trust/fuzz_pkg"
printf 'Workspace { members: ["std", "pkg/bsqlite", "tools/bsqlite-trust/fuzz_pkg"] }\n' >"$WS/workspace.blood"
cd -- "$WS"

echo "build_fuzz.sh: emitting IR ($BLOOD)"
"$BLOOD" --db "$DB" build bsqlite_fuzz --cdylib --emit-ir -o "$IR" >"$TMP/ir.log" 2>&1 || {
    cat "$TMP/ir.log" >&2
    exit 1
}

MANIFEST="$IR/MANIFEST.txt"
if [ ! -f "$MANIFEST" ]; then
    echo "build_fuzz.sh: blood did not emit MANIFEST.txt" >&2
    exit 1
fi
BASE_CFLAGS=$(sed -n 's/^cflags: //p' "$MANIFEST")
if [ -z "$BASE_CFLAGS" ]; then
    echo "build_fuzz.sh: MANIFEST.txt has no cflags" >&2
    exit 1
fi

# Blood's IR shards carry attributes #0/#1 without ASan. Add sanitize_address
# to every non-runtime shard so clang instruments loads, stores and calls;
# keep the *-rt.ll runtime shard uninstrumented because its arena/trap glue
# longjmps out of recovered exports and must not carry ASan stack/coverage state.
ll_count=0
rt_count=0
for src in "$IR"/*.ll; do
    [ -f "$src" ] || continue
    ll_count=$((ll_count + 1))
    case "$(basename "$src")" in
        *-rt.ll)
            rt_count=$((rt_count + 1))
            continue
            ;;
    esac
    awk '
        /^attributes #/ && index($0, " = { ") > 0 && index($0, "sanitize_address") == 0 {
            sub(/ = \{ /, " = { sanitize_address ")
        }
        { print }
    ' "$src" >"$src.tmp"
    mv "$src.tmp" "$src"
done
if [ "$ll_count" -eq 0 ]; then
    echo "build_fuzz.sh: blood emitted no .ll shards in $IR" >&2
    exit 1
fi
if [ "$rt_count" -ne 1 ]; then
    echo "build_fuzz.sh: expected exactly 1 *-rt.ll runtime shard, found $rt_count" >&2
    exit 1
fi

JOBS=${JOBS:-8}
compile_ir() {
    src=$1
    name=$(basename "$src" .ll)
    case "$name" in
        *-rt)
            "$CLANG" -c $BASE_CFLAGS -fno-omit-frame-pointer "$src" -o "$OBJ/$name.o"
            ;;
        *)
            "$CLANG" -c $BASE_CFLAGS -fno-omit-frame-pointer \
                -fsanitize=fuzzer-no-link,address "$src" -o "$OBJ/$name.o"
            ;;
    esac
}

wait_pids() {
    rc=0
    for pid in $pids; do
        if ! wait "$pid"; then
            rc=1
        fi
    done
    pids=""
    return "$rc"
}

echo "build_fuzz.sh: compiling IR shards with $CLANG"
pids=""
count=0
for src in "$IR"/*.ll; do
    [ -f "$src" ] || continue
    compile_ir "$src" &
    pids="$pids $!"
    count=$((count + 1))
    if [ "$count" -ge "$JOBS" ]; then
        wait_pids
        count=0
    fi
done
wait_pids

cov=$(nm -u "$OBJ"/*.o | grep -c '__sanitizer_cov' || true)
asan=$(nm -u "$OBJ"/*.o | grep -c '__asan_report' || true)
echo "build_fuzz.sh: undefined sanitizer refs: cov=$cov asan=$asan"
if [ "$cov" -eq 0 ] || [ "$asan" -eq 0 ]; then
    echo "build_fuzz.sh: sanitizer instrumentation missing from IR objects" >&2
    exit 1
fi

for t in $TARGETS; do
    case "$t" in
        record)  env_var="FUZZ_RECORD_TRAP_SELFTEST" ;;
        sql)     env_var="FUZZ_SQL_TRAP_SELFTEST" ;;
        image)   env_var="FUZZ_IMAGE_TRAP_SELFTEST" ;;
        wal_shm) env_var="FUZZ_WAL_SHM_TRAP_SELFTEST" ;;
    esac

    if [ -n "$SINGLE_OUT" ]; then
        out_path="$SINGLE_OUT"
    else
        out_path="${OUT_DIR%/}/fuzz_${t}"
    fi

    "$CLANG" -c $BASE_CFLAGS -fno-omit-frame-pointer \
        -fsanitize=fuzzer-no-link,address \
        -I"$SCRIPT_DIR" \
        "$SCRIPT_DIR/fuzz_${t}.c" -o "$TOBJ/fuzz_${t}.o"

    mkdir -p "$(dirname -- "$out_path")"
    "$CLANG" -fsanitize=fuzzer,address -o "$out_path" "$OBJ"/*.o "$TOBJ/fuzz_${t}.o" -lm

    if ! nm "$out_path" | grep -q '__sanitizer_cov_trace_pc_guard_init'; then
        echo "build_fuzz.sh: linked binary lacks sanitizer coverage runtime: $out_path" >&2
        exit 1
    fi

    # Prove a Blood trap returns BSQLITE_TRAP (0) through the export boundary and
    # trips the harness's abort path under libFuzzer.
    if env "${env_var}=1" "$out_path" -runs=1 -artifact_prefix="$TMP/" >"$TMP/trap-${t}.out" 2>"$TMP/trap-${t}.err"; then
        echo "build_fuzz.sh: trap self-test returned normally for $t" >&2
        exit 1
    fi
    if ! grep -q 'BLOOD TRAP' "$TMP/trap-${t}.err"; then
        cat "$TMP/trap-${t}.err" >&2
        echo "build_fuzz.sh: trap self-test did not report a Blood trap for $t" >&2
        exit 1
    fi

    echo "build_fuzz.sh: built $out_path"
done
