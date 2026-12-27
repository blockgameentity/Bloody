#!/bin/sh
# tools/build-macos-tarball.sh — cut the macOS arm64 release tarball for one Blood app in one command.
#
#   tools/build-macos-tarball.sh [--channel <channel>] [--app <dir>] <tool> <version> <blood-bin> <out-dir>
#
#   tools/build-macos-tarball.sh btoml 0.1.0 ~/blood-head target/release
#   tools/build-macos-tarball.sh --channel dev btoml 0.1.0 ~/blood-head target/release
#
# --channel is the Anomaly Releases channel the tarball is cut for (dev or stable, default
# stable); its README's verify line names that channel's manifest.
#
# Reads the app's entry def from apps/<tool>/package.blood, builds arm64-apple-darwin with
# <blood-bin> at -O3, strips local symbols (`strip -x`), ad-hoc signs the result
# (`codesign --force --sign -`) and verifies the signature, packs a flat 0/0 tarball named
# <tool>-<version>-macos-arm64.tar.gz with COPYFILE_DISABLE=1 and no xattrs, gates it with
# tools/check-release-tarball.sh --strict (otool must see nothing but libSystem), and writes
# <out-dir>/SHA256SUMS-macos.txt. The tarball's README.md comes from tools/release-readme.sh (the
# public `about` column of tools/win-release-targets.tsv, and where the release's checksums are
# published).
#
# Runs on macOS with the Xcode command line tools. Zero Python, POSIX sh.
#
# Environment:
#   BLOOD_KEEP_WORK=1       keep the staging directory and print its path
set -eu
LC_ALL=C
export LC_ALL
COPYFILE_DISABLE=1
export COPYFILE_DISABLE

rt_prog=build-macos-tarball
. "$(dirname "$0")/release-tarball-lib.sh"
rt_args "$@"
[ "$(uname -s)" = Darwin ] || die "macOS tarballs are cut on macOS (this host runs $(uname -s))"

rt_need tar "install tar"
rt_need strip "install the Xcode command line tools"
rt_need codesign "install the Xcode command line tools"
rt_need otool "install the Xcode command line tools (--strict inspects Mach-O dependencies)"
rt_need file "install file"
rt_need shasum "install the Xcode command line tools"

rt_outdir
rt_workdir bin db logs stage

printf 'build-macos-tarball: %s %s\n' "$tool" "$version"
printf '  app        %s (entry %s)\n' "$pkg" "$entry"
printf '  compiler   %s (%s)\n' "$blood" "$("$blood" --version 2>/dev/null | head -n 1)"

bin=$work/bin/$tool
log=$work/logs/build.log
printf '  build      %-22s ' macos-arm64
rt_load "$work/db" "$log" macos-arm64
"$blood" --db "$db" build --target arm64-apple-darwin "$entry" -o "$bin" \
    >> "$log" 2>&1 || {
    printf 'FAILED\n'
    tail -n 20 "$log" >&2
    die "blood build failed (full log: $log)"
}
printf 'ok\n'

got=$("$bin" --version 2>/dev/null | head -n 1)
[ "$got" = "$tool $version" ] || die "the binary reports '$got', expected '$tool $version'"

stage=$work/stage
cp "$bin" "$stage/$tool"
chmod 0755 "$stage/$tool"
strip -x "$stage/$tool"
codesign --force --sign - --timestamp=none "$stage/$tool" ||
    die "codesign could not ad-hoc sign the binary"
if ! codesign --verify --verbose=2 "$stage/$tool" > "$work/logs/codesign.log" 2>&1; then
    cat "$work/logs/codesign.log" >&2
    die "codesign --verify rejected the signed binary"
fi
got=$("$stage/$tool" --version 2>/dev/null | head -n 1)
[ "$got" = "$tool $version" ] || die "the stripped and signed binary reports '$got', expected '$tool $version'"

rt_notices

tarname=$tool-$version-macos-arm64.tar.gz
tarfile=$out/$tarname
cp "$license" "$stage/LICENSE"
cp "$unicode_notice" "$stage/UNICODE-LICENSE.txt"
cp "$third_party_notices" "$stage/THIRD-PARTY-NOTICES.md"
sh tools/release-readme.sh --channel "$channel" macos "$tool" "$version" "$tarname" > "$stage/README.md"

rm -f "$tarfile"
tar --owner=0 --group=0 --numeric-owner --no-xattrs -czf "$tarfile" \
    -C "$stage" "$tool" LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt
printf '  package    %-34s %s bytes\n' "$tarname" "$(wc -c < "$tarfile" | tr -d ' ')"

rt_gate 1 "the macOS asset" "$tarfile"

sums=$out/SHA256SUMS-macos.txt
(
    cd "$out" || exit 1
    shasum -a 256 "$tarname"
) > "$sums" || die "cannot write $sums"

printf '\nbuild-macos-tarball: %s %s is ready\n' "$tool" "$version"
printf '  %-44s %10s bytes\n' "$tarname" "$(wc -c < "$tarfile" | tr -d ' ')"
printf '  checksums  %s\n' "$sums"
