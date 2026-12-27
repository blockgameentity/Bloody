#!/bin/sh
# Add the native diff library to a bdiff staging directory. Use the same loaded
# store, CPU and compiler driver as the executable (BLOOD_CPU and BLOOD_CC).
set -eu
if [ "$#" -ne 5 ]; then
    printf 'usage: %s <target> <version> <blood> <db> <stage>\n' "$0" >&2
    exit 2
fi
target=$1 version=$2 blood=$3 db=$4 stage=$5

case $target in
    macos-arm64) ext=dylib ;;
    linux-x64|linux-x64-baseline|linux-arm64) ext=so ;;
    *) printf 'unsupported bdiff library target: %s\n' "$target" >&2; exit 2 ;;
esac
set --
case $target in
    macos-arm64) set -- --target arm64-apple-darwin ;;
    linux-arm64) set -- --target aarch64-unknown-linux-gnu ;;
esac

lib=$stage/lib/libblood_diff.$ext
header=$stage/include/blood_diff.h
mkdir -p "$stage/lib/pkgconfig" "$stage/include"
"$blood" --db "$db" build "$@" pkg/diff --cdylib -o "$lib" --emit-header "$header"
case $target in
    macos-arm64)
        install_name_tool -id @rpath/libblood_diff.dylib "$lib"
        strip -x "$lib"
        codesign --force --sign - --timestamp=none "$lib"
        codesign --verify "$lib"
        ;;
    linux-arm64) "${BLOOD_AARCH64_STRIP:-aarch64-linux-gnu-strip}" -x "$lib" ;;
    *) strip -x "$lib" ;;
esac

# pcfiledir follows the installed module, even under a relocated Homebrew prefix.
cat > "$stage/lib/pkgconfig/blood_diff.pc" <<EOF
prefix=\${pcfiledir}/../..
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: blood_diff
Description: Line diffs, unified patches and reusable comparisons
Version: $version
Libs: -L\${libdir} -Wl,-rpath,\${libdir} -lblood_diff
Cflags: -I\${includedir}
EOF
chmod 0644 "$header" "$stage/lib/pkgconfig/blood_diff.pc"
chmod 0755 "$lib"
