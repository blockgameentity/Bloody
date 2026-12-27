#!/bin/sh
# tools/build-linux-tarballs.sh — cut every Linux release tarball for one Blood app in one command.
#
#   tools/build-linux-tarballs.sh [--channel <channel>] [--app <dir>] <tool> <version> <blood-bin> <out-dir>
#
#   tools/build-linux-tarballs.sh btoml 0.1.0 ~/blood-head target/release
#   tools/build-linux-tarballs.sh --channel dev btoml 0.1.0 ~/blood-head target/release
#
# --channel is the Anomaly Releases channel the tarball is cut for (dev or stable, default
# stable); its README's verify line names that channel's manifest.
#
# Reads the app's entry def from apps/<tool>/package.blood (the same single source the Windows
# release workflow reads), builds the three Linux release binaries with <blood-bin> at -O3, strips
# each, packs a flat 0/0 tarball named <tool>-<version>-<target>.tar.gz, gates all three with
# tools/check-release-tarball.sh --strict, and writes <out-dir>/SHA256SUMS-linux.txt. Each tarball's
# README.md comes from tools/release-readme.sh: the public `about` column of
# tools/win-release-targets.tsv, and where the release's checksums are published. Targets, named
# as Anomaly Releases names them:
#
#   linux-x64           x86-64-v3 note, no DT_RELR, GLIBC <= 2.34
#   linux-x64-baseline  SSE2 baseline, zero VEX/AVX/BMI, boots under qemu -cpu qemu64
#   linux-arm64         aarch64, runs under qemu-aarch64 against the sysroot
#
# The compiler's own link step packs relative relocations (DT_RELR), so each target links through
# a tiny BLOOD_CC shim that appends -Wl,-z,nopack-relative-relocs after the compiler's flags (last
# wins) and, for x86-64-v3, the -Wl,-z,x86-64-v3 property note the gate requires. The baseline shim
# also pins -mno-avx -mno-avx2 -mno-bmi -mno-bmi2, so no compiler-chosen VEX can reach that asset;
# a per-function target feature the emitter wrote into the IR still wins, and then the gate refuses
# the asset instead of shipping a baseline that needs AVX. Every target
# builds in its own compiler database with BLOOD_OBJ_CACHE=0, so no object crosses an ISA.
#
# Needs: <blood-bin> (a release Blood compiler), clang 16+, GNU binutils (readelf, objdump, strip,
# aarch64-linux-gnu-strip), qemu-user (qemu-x86_64, qemu-aarch64) and an aarch64 sysroot at
# $BLOOD_AARCH64_SYSROOT. --strict fails on a skipped check, so qemu and binutils are required
# up front rather than discovered after a build.
#
# Environment:
#   BLOOD_CLANG             clang to use (default: clang on PATH)
#   BLOOD_AARCH64_SYSROOT   aarch64 sysroot with glibc (default: /usr/aarch64-linux-gnu)
#   BLOOD_AARCH64_GCC       aarch64 gcc-cross dir holding crtbegin.o (default: newest match)
#   BLOOD_KEEP_WORK=1       keep the staging directory and print its path
#
# Zero Python, POSIX sh.
set -eu
LC_ALL=C
export LC_ALL

rt_prog=build-linux-tarballs
. "$(dirname "$0")/release-tarball-lib.sh"
rt_args "$@"

clang=${BLOOD_CLANG:-clang}
case $clang in
    *[!A-Za-z0-9_./+-]*) die "BLOOD_CLANG may not contain spaces or odd characters: $clang" ;;
esac
command -v "$clang" >/dev/null 2>&1 || die "clang not found: $clang (set BLOOD_CLANG)"

rt_need tar "install tar"
rt_need readelf "install binutils"
rt_need objdump "install binutils"
rt_need strip "install binutils"
rt_need file "install file"
rt_need gzip "install gzip"

sha256=
if command -v sha256sum >/dev/null 2>&1; then
    sha256=sha256sum
elif command -v shasum >/dev/null 2>&1; then
    sha256='shasum -a 256'
else
    die "missing sha256sum or shasum; install coreutils"
fi

qemu_x86=
if command -v qemu-x86_64 >/dev/null 2>&1; then
    qemu_x86=qemu-x86_64
elif command -v qemu-x86_64-static >/dev/null 2>&1; then
    qemu_x86=qemu-x86_64-static
else
    die "missing qemu-x86_64; install qemu-user (--strict re-runs the baseline CPU boots)"
fi
[ -n "$qemu_x86" ] || die "missing qemu-x86_64"

qemu_arm=
if command -v qemu-aarch64 >/dev/null 2>&1; then
    qemu_arm=qemu-aarch64
elif command -v qemu-aarch64-static >/dev/null 2>&1; then
    qemu_arm=qemu-aarch64-static
else
    die "missing qemu-aarch64; install qemu-user (--strict re-runs the arm64 cross run)"
fi

aarch64_strip=
for c in aarch64-linux-gnu-strip llvm-strip; do
    if command -v "$c" >/dev/null 2>&1; then
        aarch64_strip=$c
        break
    fi
done
[ -n "$aarch64_strip" ] || die "missing aarch64-linux-gnu-strip or llvm-strip; install binutils-aarch64-linux-gnu"

sysroot=${BLOOD_AARCH64_SYSROOT:-/usr/aarch64-linux-gnu}
[ -e "$sysroot/lib/ld-linux-aarch64.so.1" ] && [ -e "$sysroot/lib/libc.so.6" ] ||
    die "no aarch64 glibc sysroot at $sysroot; install gcc-aarch64-linux-gnu libc6-arm64-cross (or set BLOOD_AARCH64_SYSROOT)"

gcc_dir=${BLOOD_AARCH64_GCC:-}
if [ -z "$gcc_dir" ]; then
    for d in "$sysroot/usr/lib/gcc/aarch64-linux-gnu"/* /usr/lib/gcc-cross/aarch64-linux-gnu/*; do
        [ -d "$d" ] && [ -e "$d/crtbegin.o" ] && gcc_dir=$d
    done
fi
[ -n "$gcc_dir" ] || die "no aarch64 gcc-cross directory with crtbegin.o; install gcc-aarch64-linux-gnu (or set BLOOD_AARCH64_GCC)"

# Both paths are pasted into the BLOOD_CC shim below, so refuse anything that is not a plain path.
case $sysroot in
    '' | -* | *[!A-Za-z0-9._/+:-]*) die "the sysroot may not be empty, start with '-', or contain spaces or odd characters: $sysroot" ;;
esac
case $gcc_dir in
    *[!A-Za-z0-9._/+:-]*) die "the gcc-cross dir may not contain spaces or odd characters: $gcc_dir" ;;
esac

rt_outdir
rt_workdir bin cc db logs stage

printf 'build-linux-tarballs: %s %s\n' "$tool" "$version"
printf '  app        %s (entry %s)\n' "$pkg" "$entry"
printf '  compiler   %s (%s)\n' "$blood" "$("$blood" --version 2>/dev/null | head -n 1)"
printf '  sysroot    %s (gcc %s)\n' "$sysroot" "$gcc_dir"

# One BLOOD_CC shim per target: forward probes unchanged, and append the link flags last so they
# override the compiler's own -Wl,-z,pack-relative-relocs. The shim is deliberately not named
# clang*: when BLOOD_CC's basename starts with clang, the compiler links through lld-23 with
# --icf=safe and the GNU property note (the x86-64-v3 ISA declaration) disappears.
make_cc() { # path, leading flags, trailing link flags
    {
        printf '%s\n' '#!/bin/sh' '# generated by tools/build-linux-tarballs.sh'
        printf '%s\n' 'probe_v=0; probe_only=1; skip_next=0' \
            'for a in "$@"; do' \
            '    if [ "$skip_next" = 1 ]; then skip_next=0; continue; fi' \
            '    case $a in' \
            '        -E|--version|-dumpmachine) exec '"$clang"' "$@" ;;' \
            '        -c|-S) exec '"$clang"' '"$2"' "$@" ;;' \
            '        -v) probe_v=1 ;;' \
            '        --target=*) ;;' \
            '        --target|-target) skip_next=1 ;;' \
            '        *) probe_only=0 ;;' \
            '    esac' \
            'done' \
            'if [ "$probe_v" = 1 ] && [ "$probe_only" = 1 ]; then exec '"$clang"' "$@"; fi'
        printf 'exec %s %s "$@" %s\n' "$clang" "$2" "$3"
    } > "$1"
    chmod 0755 "$1"
}

cc_v3=$work/cc/b2cc-x86_64-v3
cc_base=$work/cc/b2cc-x86_64-baseline
cc_arm=$work/cc/b2cc-aarch64
make_cc "$cc_v3" "" "-Wl,-z,x86-64-v3 -Wl,-z,nopack-relative-relocs"
make_cc "$cc_base" "-mno-avx -mno-avx2 -mno-bmi -mno-bmi2" "-Wl,-z,nopack-relative-relocs"
make_cc "$cc_arm" "-B$gcc_dir -L$gcc_dir -L$sysroot/lib -fuse-ld=lld" \
    "-fuse-ld=lld -Wl,-z,nopack-relative-relocs"

: > "$work/logs/preflight.log"
for shim in "$cc_v3" "$cc_base" "$cc_arm"; do
    if ! "$shim" -v >> "$work/logs/preflight.log" 2>&1; then
        tail -n 20 "$work/logs/preflight.log" >&2
        die "wrapper -v default-config probe failed for $shim (log: $work/logs/preflight.log)"
    fi
done
if ! "$cc_v3" -v --target=x86_64-unknown-linux-gnu >> "$work/logs/preflight.log" 2>&1 || \
   ! "$cc_base" -v --target=x86_64-unknown-linux-gnu >> "$work/logs/preflight.log" 2>&1 || \
   ! "$cc_arm" -v --target=aarch64-unknown-linux-gnu >> "$work/logs/preflight.log" 2>&1; then
    tail -n 20 "$work/logs/preflight.log" >&2
    die "wrapper -v --target default-config probe failed (log: $work/logs/preflight.log)"
fi

# load once per target database, then build; the log names the target on any failure.
do_build() { # target, cpu, cc shim, triple ("" = host)
    log=$work/logs/$1.log
    printf '  build      %-22s ' "$1"
    rt_load "$work/db/$1" "$log" "$1"
    if [ -n "$4" ]; then
        BLOOD_OBJ_CACHE=0 BLOOD_CPU=$2 BLOOD_CC=$3 \
            "$blood" --db "$db" build --target "$4" "$entry" -o "$work/bin/$1/$tool" >> "$log" 2>&1 ||
            {
                printf 'FAILED\n'
                tail -n 20 "$log" >&2
                die "blood build failed for $1 (full log: $log)"
            }
    else
        BLOOD_OBJ_CACHE=0 BLOOD_CPU=$2 BLOOD_CC=$3 \
            "$blood" --db "$db" build "$entry" -o "$work/bin/$1/$tool" >> "$log" 2>&1 ||
            {
                printf 'FAILED\n'
                tail -n 20 "$log" >&2
                die "blood build failed for $1 (full log: $log)"
            }
    fi
    printf 'ok\n'
}

do_build linux-x64 x86-64-v3 "$cc_v3" ""
do_build linux-x64-baseline generic "$cc_base" ""
do_build linux-arm64 generic "$cc_arm" aarch64-unknown-linux-gnu

run_version() { # target, binary
    case $1 in
        linux-arm64) "$qemu_arm" -L "$sysroot" "$2" --version 2>/dev/null | head -n 1 ;;
        *) "$2" --version 2>/dev/null | head -n 1 ;;
    esac
}

strip_bin() { # target, binary
    case $1 in
        linux-arm64) "$aarch64_strip" -x "$2" ;;
        *) strip -x "$2" ;;
    esac
}

write_readme() { # stage dir, tarball name, platform note
    sh tools/release-readme.sh --channel "$channel" linux "$tool" "$version" "$2" "$3" > "$1/README.md"
}

rt_notices

t_v3=
t_base=
t_arm=
for target in linux-x64 linux-x64-baseline linux-arm64; do
    bin=$work/bin/$target/$tool
    stage=$work/stage/$target
    tarname=$tool-$version-$target.tar.gz
    tarfile=$out/$tarname
    mkdir -p "$stage"

    got=$(run_version "$target" "$bin")
    [ "$got" = "$tool $version" ] || die "$target reports '$got', expected '$tool $version'"

    cp "$bin" "$stage/$tool"
    chmod 0755 "$stage/$tool"
    strip_bin "$target" "$stage/$tool"
    got=$(run_version "$target" "$stage/$tool")
    [ "$got" = "$tool $version" ] || die "the stripped $target binary reports '$got', expected '$tool $version'"

    cp "$license" "$stage/LICENSE"
    cp "$unicode_notice" "$stage/UNICODE-LICENSE.txt"
    cp "$third_party_notices" "$stage/THIRD-PARTY-NOTICES.md"
    case $target in
        linux-arm64)
            write_readme "$stage" "$tarname" 'This is the aarch64 Linux build. The x86-64 builds are
linux-x64 (needs AVX2) and linux-x64-baseline (any x86-64 CPU).'
            t_arm=$tarfile
            ;;
        linux-x64)
            write_readme "$stage" "$tarname" 'This build needs an x86-64-v3 CPU (AVX2). On an older
x86-64 machine install linux-x64-baseline; on aarch64 Linux install linux-arm64.'
            t_v3=$tarfile
            ;;
        *)
            write_readme "$stage" "$tarname" 'This build runs on any x86-64 CPU (SSE2 baseline). On
a modern x86-64 machine linux-x64 is faster; on aarch64 Linux install linux-arm64.'
            t_base=$tarfile
            ;;
    esac
    rm -f "$tarfile"
    COPYFILE_DISABLE=1 tar --owner=0 --group=0 --numeric-owner -czf "$tarfile" \
        -C "$stage" "$tool" LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt
    printf '  package    %-34s %s bytes\n' "$tarname" "$(wc -c < "$tarfile" | tr -d ' ')"
done

rt_gate 3 "a Linux asset" --aarch64-sysroot "$sysroot" "$t_v3" "$t_base" "$t_arm"

sums=$out/SHA256SUMS-linux.txt
(
    cd "$out" || exit 1
    # shellcheck disable=SC2086 # sha256 is "sha256sum" or "shasum -a 256"
    $sha256 "$tool-$version-linux-x64.tar.gz" \
        "$tool-$version-linux-x64-baseline.tar.gz" \
        "$tool-$version-linux-arm64.tar.gz"
) > "$sums" || die "cannot write $sums"

printf '\nbuild-linux-tarballs: %s %s is ready\n' "$tool" "$version"
for target in linux-x64 linux-x64-baseline linux-arm64; do
    printf '  %-44s %10s bytes\n' "$tool-$version-$target.tar.gz" \
        "$(wc -c < "$out/$tool-$version-$target.tar.gz" | tr -d ' ')"
done
printf '  checksums  %s\n' "$sums"
