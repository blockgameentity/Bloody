#!/bin/sh
# Build the drop-in libsqlite3 shared library backed by pkg/bsqlite via ThinLTO.
# Usage: pkg/bsqlite/compat/build.sh [options] [OUT]
#   -o, --out PATH        Output shared library path
#   --prefix DIR          Install lib/, include/, and lib/pkgconfig/sqlite3.pc into DIR (PREFIX)
#   --install             Install into --prefix / PREFIX (implied when --prefix or PREFIX is set)
#   --dual                Also export bsqlite_* and blood_* runtime symbols (DUAL_EXPORT=1)
#   --symlink             Create libsqlite3.so / libsqlite3.dylib symlink next to OUT (SYMLINK=1)
#   --ir-dir DIR          Reuse an existing --emit-ir directory (IR_DIR)
#   --header PATH         Generated blood_sqlite.h path (BLOOD_HEADER)
#   --obj-dir DIR         Persist/reuse compiled LLVM IR bitcode objects (OBJ_DIR)
#   --db DIR              Reuse a Blood store directory instead of a temporary one (DB)
set -eu

CALL_DIR=$(pwd)
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd)
OS=$(uname -s)

OUT=${OUT:-}
PREFIX=${PREFIX:-}
INSTALL=${INSTALL:-0}
DUAL_EXPORT=${DUAL_EXPORT:-0}
NL='
'
SYMLINK=${SYMLINK:-0}
IR_DIR=${IR_DIR:-}
BLOOD_HEADER=${BLOOD_HEADER:-}
OBJ_DIR=${OBJ_DIR:-}
DB=${DB:-}

abs_path() {
    case "$1" in
        "") printf '' ;;
        /*) printf '%s' "$1" ;;
        *)  printf '%s/%s' "${CALL_DIR%/}" "${1#./}" ;;
    esac
}

need_arg() {
    if [ "$1" -lt 2 ]; then
        echo "build.sh: option $2 requires an argument" >&2
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -o|--out)     need_arg "$#" "$1"; OUT=$2; shift 2 ;;
        --prefix)     need_arg "$#" "$1"; PREFIX=$2; INSTALL=1; shift 2 ;;
        --prefix=*)   PREFIX=${1#--prefix=}; INSTALL=1; shift ;;
        --install)    INSTALL=1; shift ;;
        --dual)       DUAL_EXPORT=1; shift ;;
        --symlink)    SYMLINK=1; shift ;;
        --ir-dir)     need_arg "$#" "$1"; IR_DIR=$2; shift 2 ;;
        --header)     need_arg "$#" "$1"; BLOOD_HEADER=$2; shift 2 ;;
        --obj-dir)    need_arg "$#" "$1"; OBJ_DIR=$2; shift 2 ;;
        --db)         need_arg "$#" "$1"; DB=$2; shift 2 ;;
        -h|--help)
            awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
            exit 0
            ;;
        -*)
            echo "build.sh: unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [ -n "$OUT" ]; then
                echo "build.sh: unexpected argument: $1" >&2
                exit 2
            fi
            OUT=$1
            shift
            ;;
    esac
done

if [ -n "$PREFIX" ]; then
    INSTALL=1
fi
if [ "$INSTALL" = "1" ] && [ -z "$PREFIX" ]; then
    echo "build.sh: --install/--prefix requires a non-empty directory" >&2
    exit 2
fi
case "$PREFIX" in
    *"$NL"*)
        echo "build.sh: --prefix path must not contain a newline" >&2
        exit 2
        ;;
esac
if [ -n "$PREFIX" ]; then
    PREFIX=$(abs_path "$PREFIX")
    while [ "$PREFIX" != "/" ]; do
        case "$PREFIX" in
            */) PREFIX=${PREFIX%/} ;;
            *)  break ;;
        esac
    done
fi

if [ "$OS" = "Darwin" ]; then
    LIB_NAME="libsqlite3.0.dylib"
    LIB_LINK="libsqlite3.dylib"
    LIBS_PRIVATE="-lpthread -lm"
else
    LIB_NAME="libsqlite3.so.0"
    LIB_LINK="libsqlite3.so"
    LIBS_PRIVATE="-lpthread -ldl -lm"
fi

if [ -z "$OUT" ]; then
    if [ "$INSTALL" = "1" ]; then
        OUT="${PREFIX%/}/lib/$LIB_NAME"
    else
        OUT="$ROOT/target/compat-bsqlite/$LIB_NAME"
    fi
fi
OUT=$(abs_path "$OUT")
[ -n "$IR_DIR" ] && IR_DIR=$(abs_path "$IR_DIR")
[ -n "$BLOOD_HEADER" ] && BLOOD_HEADER=$(abs_path "$BLOOD_HEADER")
[ -n "$OBJ_DIR" ] && OBJ_DIR=$(abs_path "$OBJ_DIR")
[ -n "$DB" ] && DB=$(abs_path "$DB")

CLANG=${CLANG:-clang-23}
if ! command -v "$CLANG" >/dev/null 2>&1; then
    CLANG=clang
fi
case "$CLANG" in
    /*) ;;
    */*) CLANG=$(abs_path "$CLANG") ;;
esac
if ! command -v "$CLANG" >/dev/null 2>&1; then
    echo "build.sh: clang-23 or clang is required" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-compat.XXXXXX")
cleanup() {
    chmod -R u+w "$TMP" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT HUP INT TERM

# Ensure sqlite3.map and sqlite3.exp stay in sync.
awk '/^[[:space:]]*sqlite3_[A-Za-z0-9_]+;/{ sub(/^[[:space:]]*/, ""); sub(/;.*$/, ""); print }' \
    "$SCRIPT_DIR/sqlite3.map" >"$TMP/map.syms"
sed 's/^_//' "$SCRIPT_DIR/sqlite3.exp" >"$TMP/exp.syms"
if ! diff -u "$TMP/map.syms" "$TMP/exp.syms" >&2; then
    echo "build.sh: sqlite3.map and sqlite3.exp symbol lists diverge" >&2
    exit 1
fi

INC="$TMP/inc"
mkdir -p "$INC"

if [ -n "$IR_DIR" ]; then
    IR="$IR_DIR"
    if [ -z "$BLOOD_HEADER" ]; then
        if [ -f "$IR/blood_sqlite.h" ]; then
            BLOOD_HEADER="$IR/blood_sqlite.h"
        else
            echo "build.sh: --ir-dir set without blood_sqlite.h; pass --header PATH" >&2
            exit 1
        fi
    fi
else
    if [ -z "${BLOOD:-}" ]; then
        if command -v blood >/dev/null 2>&1; then
            BLOOD=blood
        else
            echo "build.sh: set BLOOD or put blood on PATH" >&2
            exit 1
        fi
    fi
    case "$BLOOD" in
        /*) ;;
        */*) BLOOD=$(abs_path "$BLOOD") ;;
    esac
    if ! command -v "$BLOOD" >/dev/null 2>&1; then
        echo "build.sh: BLOOD compiler not found: $BLOOD" >&2
        exit 1
    fi

    IR="$TMP/ir"
    WS="$TMP/ws"
    USE_DB=${DB:-"$TMP/db"}
    mkdir -p "$IR" "$USE_DB" "$WS/pkg"
    cp -R "$ROOT/std" "$WS/std"
    cp -R "$ROOT/pkg/bsqlite" "$WS/pkg/bsqlite"
    printf 'Workspace { members: ["std", "pkg/bsqlite", "pkg/bsqlite/cabi"] }\n' >"$WS/workspace.blood"
    USER_HEADER="$BLOOD_HEADER"
    if [ -z "$BLOOD_HEADER" ]; then
        BLOOD_HEADER="$INC/blood_sqlite.h"
    fi

    echo "build.sh: emitting IR ($BLOOD)"
    (
        cd "$WS"
        "$BLOOD" --db "$USE_DB" build bsqlite.cabi --cdylib --release --emit-ir \
            -o "$IR" --emit-header "$BLOOD_HEADER"
    ) >"$TMP/ir.log" 2>&1 || {
        cat "$TMP/ir.log" >&2
        exit 1
    }
    if [ -z "$USER_HEADER" ] && [ ! -f "$BLOOD_HEADER" ]; then
        echo "build.sh: emitting C header ($BLOOD)"
        (
            cd "$WS"
            "$BLOOD" --db "$USE_DB" build bsqlite.cabi --cdylib --dev \
                -o "$TMP/libbsqlite_hdr.so" --emit-header "$BLOOD_HEADER"
        ) >"$TMP/hdr.log" 2>&1 || {
            cat "$TMP/hdr.log" >&2
            exit 1
        }
    fi
fi

if [ ! -f "$BLOOD_HEADER" ]; then
    echo "build.sh: generated header not found: $BLOOD_HEADER" >&2
    exit 1
fi
if [ "$BLOOD_HEADER" != "$INC/blood_sqlite.h" ]; then
    cp "$BLOOD_HEADER" "$INC/blood_sqlite.h"
fi

MANIFEST="$IR/MANIFEST.txt"
if [ ! -f "$MANIFEST" ]; then
    echo "build.sh: MANIFEST.txt missing in $IR" >&2
    exit 1
fi
BASE_CFLAGS=$(sed -n 's/^cflags: //p' "$MANIFEST")
if [ -z "$BASE_CFLAGS" ]; then
    echo "build.sh: MANIFEST.txt has no cflags" >&2
    exit 1
fi
NATIVE_CFLAGS=$(sed -n 's/^native-cflags: //p' "$MANIFEST")

# Extract target/CPU/TLS flags for sqlite3_shim.c and final link so ThinLTO matches shards.
SHARED_FLAGS=""
for tok in $BASE_CFLAGS; do
    case "$tok" in
        --target=*|-march=*|-mcpu=*|-mtune=*|-mtls-dialect=*)
            SHARED_FLAGS="$SHARED_FLAGS $tok"
            ;;
    esac
done
FUSE_LD=""
if [ "$OS" != "Darwin" ]; then
    if command -v ld.lld-23 >/dev/null 2>&1; then
        FUSE_LD="-fuse-ld=lld-23"
    elif command -v ld.lld >/dev/null 2>&1; then
        FUSE_LD="-fuse-ld=lld"
    elif command -v lld >/dev/null 2>&1; then
        FUSE_LD="-fuse-ld=lld"
    fi
fi

TARGET_TRIPLE=$(sed -n 's/^target: //p' "$MANIFEST")
case "$OS:$TARGET_TRIPLE:$SHARED_FLAGS" in
    Linux:*:*-mtls-dialect=*) ;;
    Linux:x86_64-*linux*:*)
        # shellcheck disable=SC2086
        if printf '__thread int x; int *f(void) { return &x; }\n' | "$CLANG" -x c -shared $FUSE_LD -flto=thin -fPIC $SHARED_FLAGS -mtls-dialect=gnu2 - -o "$TMP/tls_probe.so" 2>/dev/null; then
            BASE_CFLAGS="$BASE_CFLAGS -mtls-dialect=gnu2"
            NATIVE_CFLAGS="$NATIVE_CFLAGS -mtls-dialect=gnu2"
            SHARED_FLAGS="$SHARED_FLAGS -mtls-dialect=gnu2"
        fi
        rm -f "$TMP/tls_probe.so"
        ;;
esac

OBJ=${OBJ_DIR:-"$TMP/obj"}
mkdir -p "$OBJ"

# Compile IR shards in parallel to ThinLTO bitcode (or native for *-rt.ll if RT_NO_LTO=1).
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
RT_NO_LTO=${RT_NO_LTO:-0}
SHIM_OPT=${SHIM_OPT:--O2}

sed -n 's/^\([0-9][0-9][0-9][0-9]-[^ ]*\.ll\) [0-9].*/\1/p' "$MANIFEST" >"$TMP/shards.list"
if [ ! -s "$TMP/shards.list" ]; then
    echo "build.sh: no .ll shards listed in $MANIFEST" >&2
    exit 1
fi

echo "build.sh: compiling $(wc -l <"$TMP/shards.list" | tr -d ' ') IR shards with $CLANG (-flto=thin, -j$JOBS)"
export CLANG BASE_CFLAGS IR OBJ RT_NO_LTO
xargs -P "$JOBS" -I {} sh -c '
    set -eu
    rel=$1
    src="$IR/$rel"
    dst="$OBJ/$rel.o"
    if [ -f "$dst" ] && [ "$dst" -nt "$src" ]; then
        exit 0
    fi
    case "$rel" in
        *-rt.ll)
            if [ "$RT_NO_LTO" = "1" ]; then
                exec "$CLANG" -c $BASE_CFLAGS -fPIC "$src" -o "$dst"
            fi
            ;;
    esac
    exec "$CLANG" -c $BASE_CFLAGS -flto=thin -fPIC "$src" -o "$dst"
' _ {} <"$TMP/shards.list"

# Compile any optional native-src entries listed in MANIFEST.txt.
sed -n 's/^native-src: \([^ ]*\) [0-9].*/\1/p' "$MANIFEST" | while IFS= read -r c; do
    [ -n "$c" ] || continue
    out_o="$OBJ/$(printf '%s' "$c" | tr '/\\' '__').o"
    "$CLANG" -c $NATIVE_CFLAGS -flto=thin -fPIC "$IR/$c" -o "$out_o"
done

# Always recompile sqlite3_shim.c into ThinLTO bitcode.
SHIM_OBJ="$TMP/sqlite3_shim.o"
"$CLANG" -std=c11 $SHIM_OPT -flto=thin -fPIC -fvisibility=hidden \
    -Wall -Wextra -Werror $SHARED_FLAGS \
    -I"$INC" -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/sqlite3_shim.c" -o "$SHIM_OBJ"

# Build object list strictly from MANIFEST.txt + shim (avoiding stale files in OBJ_DIR).
OBJ="$OBJ" awk '{ print ENVIRON["OBJ"] "/" $0 ".o" }' "$TMP/shards.list" >"$TMP/objs.list"
sed -n 's/^native-src: \([^ ]*\) [0-9].*/\1/p' "$MANIFEST" | while IFS= read -r c; do
    [ -n "$c" ] || continue
    printf '%s/%s.o\n' "$OBJ" "$(printf '%s' "$c" | tr '/\\' '__')" >>"$TMP/objs.list"
done
printf '%s\n' "$SHIM_OBJ" >>"$TMP/objs.list"
set --
while IFS= read -r obj; do
    [ -n "$obj" ] && set -- "$@" "$obj"
done <"$TMP/objs.list"

mkdir -p -- "$(dirname -- "$OUT")"

if [ "$OS" = "Darwin" ]; then
    EXP="$SCRIPT_DIR/sqlite3.exp"
    INSTALL_NAME="@rpath/libsqlite3.0.dylib"
    if [ "$DUAL_EXPORT" = "1" ]; then
        EXP="$TMP/sqlite3_dual.exp"
        INSTALL_NAME="@rpath/$(basename "$OUT")"
        cp "$SCRIPT_DIR/sqlite3.exp" "$EXP"
        sed -nE 's/^extern [^;]*[ *]((bsqlite|blood)_[A-Za-z0-9_]*)\(.*/_\1/p' \
            "$INC/blood_sqlite.h" >>"$EXP"
    fi
    "$CLANG" -dynamiclib -flto=thin $SHARED_FLAGS \
        -Wl,-dead_strip \
        -Wl,-install_name,"$INSTALL_NAME" \
        -Wl,-compatibility_version,9.0.0 \
        -Wl,-current_version,9.6.0 \
        -Wl,-exported_symbols_list,"$EXP" \
        "$@" -o "$OUT"
    if [ "$SYMLINK" = "1" ]; then
        base=$(basename "$OUT")
        dir=$(dirname "$OUT")
        [ "$base" = "libsqlite3.dylib" ] || ln -sf "$base" "$dir/libsqlite3.dylib"
    fi
else
    MAP="$SCRIPT_DIR/sqlite3.map"
    SONAME="libsqlite3.so.0"
    EXTRA_LD=""
    if [ "$DUAL_EXPORT" = "1" ]; then
        MAP="$TMP/sqlite3_dual.map"
        SONAME=$(basename "$OUT")
        awk '
            /^[[:space:]]*local:/ {
                print "    bsqlite_*;"
                print "    blood_thread_enter;"
                print "    blood_thread_leave;"
                print "    blood_last_trap_code;"
                print "    blood_last_trap_msg;"
                print "    blood_cdylib_last_trap;"
            }
            { print }
        ' "$SCRIPT_DIR/sqlite3.map" >"$MAP"
        EXTRA_LD="-Wl,-Bsymbolic-functions"
    fi

    if [ -n "$FUSE_LD" ]; then
        case " $BASE_CFLAGS " in
            *" -O3 "*) EXTRA_LD="$EXTRA_LD -Wl,--lto-O3" ;;
        esac
    fi

    echo "build.sh: linking $OUT (dual=$DUAL_EXPORT)"
    "$CLANG" -shared $FUSE_LD -flto=thin $SHARED_FLAGS \
        -Wl,-O2 -Wl,--gc-sections \
        -Wl,-soname,"$SONAME" \
        -Wl,-z,nodelete \
        -Wl,--no-undefined \
        -Wl,--exclude-libs,ALL \
        -Wl,--version-script="$MAP" \
        $EXTRA_LD \
        "$@" -lpthread -lm -ldl -o "$OUT"

    if [ "$SYMLINK" = "1" ]; then
        base=$(basename "$OUT")
        dir=$(dirname "$OUT")
        [ "$base" = "libsqlite3.so" ] || ln -sf "$base" "$dir/libsqlite3.so"
    fi
fi

echo "build.sh: built $OUT"

if [ "$INSTALL" = "1" ]; then
    if [ ! -f "$SCRIPT_DIR/sqlite3.h" ] || [ ! -f "$SCRIPT_DIR/sqlite3.pc.in" ] || [ ! -f "$SCRIPT_DIR/bsqlite_ext.h" ]; then
        echo "build.sh: sqlite3.h, bsqlite_ext.h, and sqlite3.pc.in are required for --prefix install" >&2
        exit 1
    fi
    VERSION=$(awk '
        /^#define[[:space:]]+SQLITE_VERSION[[:space:]]+"/ {
            sub(/^[^"]*"/, "")
            sub(/".*$/, "")
            print
            exit
        }
    ' "$SCRIPT_DIR/sqlite3.h")
    if [ -z "$VERSION" ]; then
        echo "build.sh: failed to read SQLITE_VERSION from sqlite3.h" >&2
        exit 1
    fi

    LIBDIR="${PREFIX%/}/lib"
    INCDIR="${PREFIX%/}/include"
    PCDIR="$LIBDIR/pkgconfig"
    mkdir -p -- "$LIBDIR" "$INCDIR" "$PCDIR"

    DEST_LIB="$LIBDIR/$LIB_NAME"
    if [ "$OUT" != "$DEST_LIB" ]; then
        cp -f -- "$OUT" "$TMP/$LIB_NAME"
        cp -f -- "$TMP/$LIB_NAME" "$DEST_LIB"
    fi
    ln -sf -- "$LIB_NAME" "$LIBDIR/$LIB_LINK"

    cp -f -- "$SCRIPT_DIR/sqlite3.h" "$INCDIR/sqlite3.h"
    cp -f -- "$SCRIPT_DIR/bsqlite_ext.h" "$INCDIR/bsqlite_ext.h"

    # Escape \, $, spaces, tabs, #, and quotes for pkg-config/pkgconf .pc syntax,
    # then substitute placeholders in a single pass so substituted values (e.g. a
    # --prefix containing literal @VERSION@ or /, &, \) are never re-expanded.
    PREFIX_RAW="$PREFIX" VERSION="$VERSION" LIBS_PRIVATE="$LIBS_PRIVATE" awk '
        function pc_escape(s,   i, n, ch, out) {
            out = ""
            n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "\\" || ch == " " || ch == "\t" || ch == "#" || ch == "\047" || ch == "\"") {
                    out = out "\\" ch
                } else if (ch == "$") {
                    out = out "$$"
                } else {
                    out = out ch
                }
            }
            return out
        }
        function subst_once(s,   out, best, best_len, best_rep, k, idx) {
            out = ""
            while (length(s) > 0) {
                best = 0
                for (k = 1; k <= 3; k++) {
                    idx = index(s, pats[k])
                    if (idx > 0 && (best == 0 || idx < best)) {
                        best = idx
                        best_len = length(pats[k])
                        best_rep = reps[k]
                    }
                }
                if (best == 0) {
                    return out s
                }
                out = out substr(s, 1, best - 1) best_rep
                s = substr(s, best + best_len)
            }
            return out
        }
        BEGIN {
            pats[1] = "@PREFIX@";       reps[1] = pc_escape(ENVIRON["PREFIX_RAW"])
            pats[2] = "@VERSION@";      reps[2] = ENVIRON["VERSION"]
            pats[3] = "@LIBS_PRIVATE@"; reps[3] = ENVIRON["LIBS_PRIVATE"]
        }
        { print subst_once($0) }
    ' "$SCRIPT_DIR/sqlite3.pc.in" >"$TMP/sqlite3.pc"
    cp -f -- "$TMP/sqlite3.pc" "$PCDIR/sqlite3.pc"

    echo "build.sh: installed prefix $PREFIX (version $VERSION)"
fi
