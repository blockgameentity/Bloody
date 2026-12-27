#!/bin/sh
# tools/prepare-almalinux8-sysroot.sh — make an isolated AlmaLinux 8 root filesystem for
# linking Linux Blood release ELFs against glibc 2.28.
#
#   tools/prepare-almalinux8-sysroot.sh [--arch x86_64|aarch64] <out-dir>
#
# Pulls the pinned public multi-arch almalinux:8 image digest, installs glibc-devel and gcc from AlmaLinux's
# authenticated dnf repositories inside a disposable container, and extracts the container root
# filesystem into <out-dir> with docker export. The container gets no host mounts and no
# credentials; <out-dir> must be missing or empty. Recorded on stdout: the rpm NEVRAs and the
# verified glibc 2.28 libc. Docker is required on this host.
set -eu
LC_ALL=C
export LC_ALL

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf 'prepare-almalinux8-sysroot: %s\n' "$*" >&2
    exit 2
}

arch=x86_64
while [ $# -gt 0 ]; do
    case $1 in
        -h | --help)
            usage
            exit 0
            ;;
        --arch)
            [ $# -ge 2 ] || die "--arch requires a value (x86_64 or aarch64)"
            arch=$2
            shift 2
            ;;
        --arch=*)
            arch=${1#--arch=}
            shift
            ;;
        --)
            shift
            break
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            break
            ;;
    esac
done
[ $# -eq 1 ] || {
    usage >&2
    exit 2
}
case $arch in
    x86_64)
        docker_platform=linux/amd64
        gcc_triple=x86_64-redhat-linux
        image=almalinux:8@sha256:768bedc30fe0a536adb0a65d2eddb7caad364e514fbddd0ae9e026975f590342
        ;;
    aarch64)
        docker_platform=linux/arm64
        gcc_triple=aarch64-redhat-linux
        # linux/arm64 manifest digest from the pinned almalinux:8 index (sha256:768bedc3...) above;
        # pinning the single-arch digest avoids Docker's "cannot overwrite digest" error on shared caches.
        image=almalinux:8@sha256:34a85f19e05e28243249d45dd3842621741a43b110865ca80575c9b4e083cc29
        ;;
    *)
        die "unsupported --arch '$arch' (expected x86_64 or aarch64)"
        ;;
esac

out=$1
case $out in
    '' | -) die "the output directory must be a path" ;;
esac
command -v docker >/dev/null 2>&1 || die "docker is required to pull and export the AlmaLinux 8 rootfs"
command -v tar >/dev/null 2>&1 || die "tar is required to unpack the container export"

if [ -e "$out" ]; then
    [ -d "$out" ] || die "output path exists and is not a directory: $out"
    entries=$(ls -A -- "$out") || die "cannot list output directory: $out"
    [ -z "$entries" ] || die "output directory must be empty: $out"
else
    mkdir -p "$out" || die "cannot create output directory: $out"
fi
out=$(CDPATH= cd "$out" && pwd) || die "cannot enter output directory: $out"

# glibc-2.28 is the runtime floor this sysroot must provide (image digest selected per --arch above).
container="blood-almalinux8-${arch}-sysroot-$$"
tmp_tar=

cleanup() {
    status=$?
    [ -z "$tmp_tar" ] || rm -f "$tmp_tar"
    docker rm -f "$container" >/dev/null 2>&1 || true
    exit "$status"
}
trap cleanup EXIT HUP INT TERM

printf 'prepare-almalinux8-sysroot: %s (%s)\n' "$image" "$docker_platform" >&2
docker run -d --platform "$docker_platform" --name "$container" --entrypoint sleep "$image" infinity >/dev/null ||
    die "cannot start the AlmaLinux 8 container ($docker_platform)"
docker exec "$container" dnf install -y --setopt=install_weak_deps=False --setopt=fastestmirror=True --setopt=timeout=15 --setopt=minrate=500000 --setopt=retries=6 --setopt=max_parallel_downloads=8 --setopt=ip_resolve=4 glibc-devel gcc >&2 ||
    die "dnf could not install glibc-devel and gcc in AlmaLinux 8"

printf 'prepare-almalinux8-sysroot: packages\n'
docker exec "$container" rpm -q glibc glibc-devel gcc libgcc || die "cannot read installed AlmaLinux 8 package versions"

tmp_tar=$(mktemp "${TMPDIR:-/tmp}/almalinux8-sysroot.XXXXXX") || die "cannot create a temporary tar file"
docker export "$container" -o "$tmp_tar" || die "docker export failed"
tar -xf "$tmp_tar" -C "$out" || die "cannot unpack the AlmaLinux 8 rootfs"
rm -f "$tmp_tar"
tmp_tar=

[ -f "$out/usr/lib64/libc.so" ] || die "sysroot has no /usr/lib64/libc.so linker script"
[ -f "$out/usr/lib64/libc.so.6" ] || die "sysroot has no /usr/lib64/libc.so.6"
libc_target=$(readlink "$out/usr/lib64/libc.so.6" 2>/dev/null || true)
case $libc_target in
    libc-2.28.so) ;;
    *) die "sysroot libc.so.6 points at '${libc_target:-a regular file}', not libc-2.28.so" ;;
esac
[ -f "$out/usr/lib64/libc-2.28.so" ] || die "sysroot is missing libc-2.28.so"
[ -f "$out/usr/lib64/crt1.o" ] || die "sysroot is missing /usr/lib64/crt1.o"
gcc_dir=
for d in "$out"/usr/lib/gcc/"$gcc_triple"/*; do
    if [ -d "$d" ] && [ -f "$d/crtbegin.o" ]; then gcc_dir=$d; fi
done
[ -n "$gcc_dir" ] || die "sysroot has no GCC toolchain directory with crtbegin.o (expected usr/lib/gcc/$gcc_triple/8)"

printf 'prepare-almalinux8-sysroot: glibc 2.28 %s sysroot ready at %s\n' "$arch" "$out"
printf '  libc       %s -> %s\n' "usr/lib64/libc.so.6" "$libc_target"
printf '  gcc        %s\n' "${gcc_dir#"$out"/}"
