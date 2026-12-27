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
trap 'rm -f "$TMP_BIN"' EXIT

echo "Building Blood fork from $FORK using $BOOT (BLOOD_CC=${BLOOD_CC:-clang})..."
(
    cd "$FORK"
    BLOOD_TOOLCHAIN=local "$BOOT" build --release -o "$TMP_BIN"
)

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
    cd "$FORK"
    BLOOD_TOOLCHAIN=local "$DEST/blood" build --std-store "$DEST/std-store"
)

echo "Installed Blood fork to $DEST"
