#!/usr/bin/env bash
# Builds Bloody's in-tree Blood compiler fork (`blood/fork`) and installs it
# into `~/.blood/toolchains/v0.0.25-bloody/` with a sealed `std-store`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FORK="$ROOT/blood/fork"
DEST="${BLOOD_DEST:-$HOME/.blood/toolchains/v0.0.25-bloody}"

# Bootstrap compiler: prefer an existing patched binary, else ~/.blood/bin/blood.
BOOT="${BLOOD_BOOT:-$DEST/blood}"
if [ ! -x "$BOOT" ]; then
    BOOT="$HOME/.blood/bin/blood"
fi
if [ ! -x "$BOOT" ]; then
    echo "error: no bootstrap blood compiler found (install blood 0.0.25 or set BLOOD_BOOT)" >&2
    exit 1
fi

# Prefer Clang 23.1.7 + lld 23.1.7 when available on NixOS so LLVM versions match rustc.
CLANG23="/nix/store/795crp5dkq1p6bjrafw289mmrjqww363-clang-wrapper-23.1.7/bin/clang"
LLD23_BIN="/nix/store/1g02802lpaj3xi1ndr8krmn309cwrzin-lld-23.1.7/bin"
if [ -z "${BLOOD_CC:-}" ] && [ -x "$CLANG23" ] && [ -d "$LLD23_BIN" ]; then
    export BLOOD_CC="$CLANG23"
    export PATH="$LLD23_BIN:$PATH"
fi

TMP_BIN="$(mktemp /tmp/blood-v0.0.25-bloody.XXXXXX)"
STAGE_DIR=""
cleanup() {
    rm -f "$TMP_BIN"
    if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
        rm -rf "$STAGE_DIR"
    fi
}
trap cleanup EXIT

FORK_VER=""
if [ -f "$FORK/compiler/ir/version.blood" ]; then
    maj="$(awk '$1=="pub" && $2=="const" && $3=="BLOOD_VERSION_MAJOR:" {v=$6; sub(/\r$/,"",v); sub(/u16$/,"",v); print v}' "$FORK/compiler/ir/version.blood")"
    min="$(awk '$1=="pub" && $2=="const" && $3=="BLOOD_VERSION_MINOR:" {v=$6; sub(/\r$/,"",v); sub(/u16$/,"",v); print v}' "$FORK/compiler/ir/version.blood")"
    pat="$(awk '$1=="pub" && $2=="const" && $3=="BLOOD_VERSION_PATCH:" {v=$6; sub(/\r$/,"",v); sub(/u16$/,"",v); print v}' "$FORK/compiler/ir/version.blood")"
    if [ -n "$maj" ] && [ -n "$min" ] && [ -n "$pat" ]; then
        FORK_VER="$maj.$min.$pat"
    fi
fi
BOOT_VER="$("$BOOT" --version 2>/dev/null | head -n 1 || true)"
USE_BOOTSTRAP="${BLOOD_BOOTSTRAP:-0}"
if [ "$USE_BOOTSTRAP" != "1" ] && [ -n "$FORK_VER" ]; then
    case "$BOOT_VER" in
        "blood $FORK_VER "* | "blood $FORK_VER") ;;
        *) USE_BOOTSTRAP=1 ;;
    esac
fi

echo "Building Blood fork from $FORK using $BOOT (BLOOD_CC=${BLOOD_CC:-clang}, bootstrap=$USE_BOOTSTRAP)..."
STD_WS="$FORK"
if [ "$USE_BOOTSTRAP" = "1" ]; then
    # Cold bootstrap from an older seed (e.g. v0.0.23 in CI): stage only the compiler
    # closure and disable the seed's incompatible std-store/object cache.
    STAGE_DIR="$(mktemp -d /tmp/blood-bootstrap.XXXXXX)"
    sh "$FORK/tools/stage-bootstrap-ws.sh" "$STAGE_DIR/ws" "$FORK"
    (
        cd "$STAGE_DIR/ws"
        env -u BLOOD_DB -u BLOOD_QUERY_V2 \
            BLOOD_TOOLCHAIN=local \
            BLOOD_STD_STORE=0 \
            BLOOD_OBJ_CACHE=0 \
            "$BOOT" --db "$STAGE_DIR/db" build blood.drive.main -o "$TMP_BIN"
    )
    STD_WS="$STAGE_DIR/ws"
else
    (
        cd "$FORK"
        BLOOD_TOOLCHAIN=local "$BOOT" build --release -o "$TMP_BIN"
    )
fi

mkdir -p "$DEST"
if [ -x "$DEST/blood" ]; then
    cp "$DEST/blood" "$DEST/blood.prev"
fi
install -m 0755 "$TMP_BIN" "$DEST/blood"

if [ ! -e "$DEST/share" ] && [ -d "$HOME/.blood/toolchains/v0.0.25/share" ]; then
    cp -a "$HOME/.blood/toolchains/v0.0.25/share" "$DEST/share"
fi
if [ ! -e "$DEST/blood-dev" ] && [ -e "$HOME/.blood/toolchains/v0.0.25/blood-dev" ]; then
    ln -s ../v0.0.25/blood-dev "$DEST/blood-dev"
fi

rm -rf "$DEST/std-store"
(
    cd "$STD_WS"
    env -u BLOOD_DB -u BLOOD_QUERY_V2 -u BLOOD_STD_STORE \
        BLOOD_TOOLCHAIN=local \
        "$DEST/blood" build --std-store "$DEST/std-store"
)

echo "Installed Blood fork to $DEST"
