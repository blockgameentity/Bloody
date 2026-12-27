#!/bin/sh
# bench/bsqlite/build.sh — build libbsqlite.so and the bench_v2 C11 harness binaries.
set -eu
unset CDPATH

CALL_DIR=$(pwd) || exit 2
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd) || exit 2
REPO=$(cd "$SCRIPT_DIR/../.." && pwd) || exit 2

OUT_DIR=$SCRIPT_DIR/out
BLOOD_ARG=${BLOOD:-}
BSQLITE_SO=
HEADER_ARG=
CC_ARG=${CC:-}

usage() {
    cat <<'EOF'
usage: bench/bsqlite/build.sh [options]

Builds libbsqlite.so (unless --bsqlite-so is given), bench_v2_bsqlite,
bench_v2_sqlite, and bench_v2_driver into --out-dir.

options:
  --out-dir DIR       output directory (default: bench/bsqlite/out)
  --blood PATH        blood compiler binary path (default: $BLOOD, blood, ~/blood-head)
  --bsqlite-so PATH   reuse a prebuilt libbsqlite.so instead of building pkg/bsqlite
  --header PATH       path to blood_sqlite.h when using --bsqlite-so
  --cc PATH           C11 compiler (default: $CC, clang-23, clang, gcc)
  -h, --help          show this help
EOF
}

die() { printf 'bsqlite/build: %s\n' "$*" >&2; exit 2; }
note() { printf 'bsqlite/build: %s\n' "$*" >&2; }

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
        --out-dir) [ $# -ge 2 ] || die "--out-dir needs a value"; OUT_DIR=$2; shift 2 ;;
        --out-dir=*) OUT_DIR=${1#*=}; shift ;;
        --blood) [ $# -ge 2 ] || die "--blood needs a value"; BLOOD_ARG=$2; shift 2 ;;
        --blood=*) BLOOD_ARG=${1#*=}; shift ;;
        --bsqlite-so) [ $# -ge 2 ] || die "--bsqlite-so needs a value"; BSQLITE_SO=$2; shift 2 ;;
        --bsqlite-so=*) BSQLITE_SO=${1#*=}; shift ;;
        --header) [ $# -ge 2 ] || die "--header needs a value"; HEADER_ARG=$2; shift 2 ;;
        --header=*) HEADER_ARG=${1#*=}; shift ;;
        --cc) [ $# -ge 2 ] || die "--cc needs a value"; CC_ARG=$2; shift 2 ;;
        --cc=*) CC_ARG=${1#*=}; shift ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

[ -n "$OUT_DIR" ] || die "--out-dir must not be empty"
OUT_DIR=$(to_abs_path "$OUT_DIR")
mkdir -p "$OUT_DIR" || die "cannot create output directory: $OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd) || die "cannot resolve output directory: $OUT_DIR"

resolve_cc() {
    if [ -n "$CC_ARG" ]; then
        case $CC_ARG in
            */*)
                rc_p=$(to_abs_path "$CC_ARG")
                [ -x "$rc_p" ] && [ ! -d "$rc_p" ] || die "C compiler not executable: $rc_p"
                printf '%s\n' "$rc_p"
                return 0
                ;;
            *)
                rc_p=$(command -v "$CC_ARG" 2>/dev/null) || die "C compiler not found: $CC_ARG"
                [ -x "$rc_p" ] && [ ! -d "$rc_p" ] || die "C compiler not executable: $rc_p"
                printf '%s\n' "$rc_p"
                return 0
                ;;
        esac
    fi
    for rc_c in clang-23 /usr/lib/llvm-23/bin/clang clang gcc; do
        rc_p=$(command -v "$rc_c" 2>/dev/null) || continue
        if [ -n "$rc_p" ] && [ -x "$rc_p" ] && [ ! -d "$rc_p" ]; then
            printf '%s\n' "$rc_p"
            return 0
        fi
    done
    die "no C11 compiler found (tried clang-23, clang, gcc)"
}

resolve_blood() {
    if [ -n "$BLOOD_ARG" ]; then
        case $BLOOD_ARG in
            */*)
                rb_p=$(to_abs_path "$BLOOD_ARG")
                [ -x "$rb_p" ] && [ ! -d "$rb_p" ] || die "blood compiler not executable: $rb_p"
                printf '%s\n' "$rb_p"
                return 0
                ;;
            *)
                rb_p=$(command -v "$BLOOD_ARG" 2>/dev/null) || die "blood compiler not found: $BLOOD_ARG"
                [ -x "$rb_p" ] && [ ! -d "$rb_p" ] || die "blood compiler not executable: $rb_p"
                printf '%s\n' "$rb_p"
                return 0
                ;;
        esac
    fi
    if command -v blood >/dev/null 2>&1; then
        command -v blood
        return 0
    fi
    if [ -n "${HOME:-}" ] && [ -x "$HOME/blood-head" ] && [ ! -d "$HOME/blood-head" ]; then
        printf '%s\n' "$HOME/blood-head"
        return 0
    fi
    die "no blood compiler found (pass --blood or set BLOOD)"
}

CC_BIN=$(resolve_cc)
SRC=$SCRIPT_DIR/bench_v2.c
[ -f "$SRC" ] || die "harness source missing: $SRC"

STAGE=
cleanup() {
    if [ -n "$STAGE" ] && [ -d "$STAGE" ]; then
        chmod -R u+w "$STAGE" 2>/dev/null || true
        rm -rf "$STAGE"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

HDR_DIR=$OUT_DIR
if [ -n "$BSQLITE_SO" ]; then
    BSQLITE_SO=$(to_abs_path "$BSQLITE_SO")
    [ -f "$BSQLITE_SO" ] && [ -r "$BSQLITE_SO" ] || die "libbsqlite.so not found: $BSQLITE_SO"
    so_src=$(canon_file "$BSQLITE_SO") || die "cannot resolve $BSQLITE_SO"
    so_dst=$OUT_DIR/libbsqlite.so
    if [ "$so_src" != "$so_dst" ]; then
        cp "$so_src" "$so_dst" || die "cannot copy $so_src to $so_dst"
        chmod u+w "$so_dst" || die "cannot make $so_dst writable"
        if [ "$(uname -s)" = "Darwin" ] && command -v install_name_tool >/dev/null 2>&1; then
            install_name_tool -id @rpath/libbsqlite.so "$so_dst" || die "install_name_tool failed on $so_dst"
            if command -v codesign >/dev/null 2>&1; then
                codesign --force --sign - --timestamp=none "$so_dst" 2>/dev/null || die "codesign failed on $so_dst"
            fi
        fi
    fi
    chmod 0755 "$so_dst" 2>/dev/null || true
    if [ -n "$HEADER_ARG" ]; then
        HEADER_ARG=$(to_abs_path "$HEADER_ARG")
        [ -f "$HEADER_ARG" ] || die "header not found: $HEADER_ARG"
        hdr_src=$(canon_file "$HEADER_ARG") || die "cannot resolve $HEADER_ARG"
        if [ "$hdr_src" != "$OUT_DIR/blood_sqlite.h" ]; then
            cp "$hdr_src" "$OUT_DIR/blood_sqlite.h" || die "cannot copy $hdr_src"
        fi
    elif [ -f "$(dirname "$so_src")/blood_sqlite.h" ]; then
        hdr_src=$(dirname "$so_src")/blood_sqlite.h
        if [ "$hdr_src" != "$OUT_DIR/blood_sqlite.h" ]; then
            cp "$hdr_src" "$OUT_DIR/blood_sqlite.h" || die "cannot copy $hdr_src"
        fi
    elif [ ! -f "$OUT_DIR/blood_sqlite.h" ]; then
        die "blood_sqlite.h not found next to $so_src or in $OUT_DIR (pass --header PATH)"
    fi
    note "reusing $so_src"
else
    BLOOD_BIN=$(resolve_blood)
    [ -d "$REPO/std" ] || die "std directory missing: $REPO/std"
    [ -d "$REPO/pkg/bsqlite" ] || die "pkg/bsqlite directory missing: $REPO/pkg/bsqlite"
    STAGE=$(mktemp -d "${TMPDIR:-/tmp}/bench-bsqlite-stage.XXXXXX") || die "cannot create staging dir"
    mkdir -p "$STAGE/ws/pkg" "$STAGE/db" || die "cannot create workspace dirs"
    cp -R "$REPO/std" "$STAGE/ws/std"
    cp -R "$REPO/pkg/bsqlite" "$STAGE/ws/pkg/bsqlite"
    printf 'Workspace { members: ["std", "pkg/bsqlite", "pkg/bsqlite/cabi"] }\n' >"$STAGE/ws/workspace.blood"

    if [ -z "${BLOOD_CC:-}" ]; then
        for bc_cand in clang-23 /usr/lib/llvm-23/bin/clang /opt/homebrew/opt/llvm@23/bin/clang; do
            bc_p=$(command -v "$bc_cand" 2>/dev/null) || continue
            if [ -n "$bc_p" ] && [ -x "$bc_p" ] && [ ! -d "$bc_p" ]; then
                BLOOD_CC=$bc_p
                export BLOOD_CC
                break
            fi
        done
    fi

    note "building libbsqlite.so with $BLOOD_BIN"
    if ! (
        cd "$STAGE/ws" || exit 2
        "$BLOOD_BIN" --db "$STAGE/db" build --release --cdylib bsqlite.cabi \
            --emit-header "$OUT_DIR/blood_sqlite.h" \
            -o "$OUT_DIR/libbsqlite.so"
    ) >"$STAGE/build.log" 2>&1; then
        cat "$STAGE/build.log" >&2
        die "failed to build libbsqlite.so"
    fi
    [ -f "$OUT_DIR/libbsqlite.so" ] || die "libbsqlite.so was not produced"
    [ -f "$OUT_DIR/blood_sqlite.h" ] || die "blood_sqlite.h was not produced"
fi

SQLITE_CFLAGS=
SQLITE_LIBS=-lsqlite3
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists sqlite3 2>/dev/null; then
    SQLITE_CFLAGS=$(pkg-config --cflags sqlite3 2>/dev/null) || SQLITE_CFLAGS=
    SQLITE_LIBS=$(pkg-config --libs sqlite3 2>/dev/null) || SQLITE_LIBS=-lsqlite3
fi

note "compiling C11 harness binaries with $CC_BIN"
if [ "$(uname -s)" = "Darwin" ]; then
    # Apple ld skips .so files for -l<name>; pass libbsqlite.so directly so its
    # @rpath/libbsqlite.so install name resolves via @loader_path.
    set -- "$OUT_DIR/libbsqlite.so" -Wl,-rpath,@loader_path
else
    # ELF output has no DT_SONAME, so -L/-l records libbsqlite.so cleanly instead
    # of baking an absolute path into DT_NEEDED.
    # shellcheck disable=SC2016
    set -- -L"$OUT_DIR" -lbsqlite '-Wl,-rpath,$ORIGIN'
fi
"$CC_BIN" -std=c11 -O2 -Wall -Wextra -Werror \
    -DMODE_BSQLITE -DHAS_B6 \
    -I"$HDR_DIR" \
    "$SRC" "$@" \
    -o "$OUT_DIR/bench_v2_bsqlite"

# shellcheck disable=SC2086
"$CC_BIN" -std=c11 -O2 -Wall -Wextra -Werror \
    -DMODE_SQLITE -DHAS_B6 \
    $SQLITE_CFLAGS "$SRC" $SQLITE_LIBS \
    -o "$OUT_DIR/bench_v2_sqlite"

# shellcheck disable=SC2086
"$CC_BIN" -std=c11 -O2 -Wall -Wextra -Werror \
    -DMODE_DRIVER \
    $SQLITE_CFLAGS "$SRC" $SQLITE_LIBS -lm \
    -o "$OUT_DIR/bench_v2_driver"

note "built artifacts in $OUT_DIR"
