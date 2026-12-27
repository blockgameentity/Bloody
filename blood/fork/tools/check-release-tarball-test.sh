#!/bin/sh
# tools/check-release-tarball-test.sh — prove tools/check-release-tarball.sh catches what it must.
#
#   tools/check-release-tarball-test.sh
#
# Builds throwaway archives from one tiny C program (needs an x86_64 Linux host with gcc, GNU tar,
# readelf and objdump; the Windows controls also need clang with lld-link, and unzip) and asserts
# the gate rejects a 1000/1000 tarball, a tarball with no LICENSE, one with DT_RELR, one with VEX
# code named as -baseline, one whose name lies about its arch, one with an AppleDouble sidecar, a
# README naming a private repository, a README naming a /home/<user> path other than Linuxbrew's
# own root (which must pass), a .zip with a 32-bit PE, a .zip whose PE imports libwinpthread, a .zip
# whose PE imports zlib1/mingwm/libc++ (the rest of the Windows workflow's deny list), a .zip
# with the executable in a subdirectory, a .zip with no LICENSE, a dynamic ELF with no GLIBC
# version needs, a GLIBC_ABI_DT_RELR version need without a DT_RELR tag, and a compiler tarball
# whose std-store/ ships a read-only file or a group-writable directory or sits below the root —
# then accepts a clean x86-64-v3 tarball, a clean -baseline one and a clean Windows .zip. Exits 0
# when every control behaved, 1 (naming the control that lied) otherwise.
#
# The .zip fixtures are written by the small stored-entry writer below, so the test needs no
# `zip` binary; zero Python anywhere.
set -u
LC_ALL=C
export LC_ALL

here=$(CDPATH='' cd "$(dirname "$0")" && pwd) || exit 2
case $(uname -s) in
    Linux) ;;
    *)
        printf 'check-release-tarball-test: needs an x86_64 Linux host; %s has no ELF toolchain to test with, nothing to do\n' "$(uname -s)" >&2
        exit 0
        ;;
esac
case $(uname -m) in
    x86_64 | amd64) ;;
    *)
        printf 'check-release-tarball-test: needs an x86_64 host, this is %s, nothing to do\n' "$(uname -m)" >&2
        exit 0
        ;;
esac
for tool in gcc tar readelf objdump od; do
    command -v "$tool" >/dev/null 2>&1 || {
        printf 'check-release-tarball-test: %s is required\n' "$tool" >&2
        exit 2
    }
done
tar --version 2>/dev/null | grep -q 'GNU tar' || {
    printf 'check-release-tarball-test: GNU tar is required (--owner/--group fixtures)\n' >&2
    exit 2
}

gate=$here/check-release-tarball.sh
[ -f "$gate" ] || {
    printf 'check-release-tarball-test: no %s\n' "$gate" >&2
    exit 2
}

if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in
        /*) resolved_tmp=$(CDPATH='' cd -P -- "$TMPDIR" && pwd -P) ;;
        *)  resolved_tmp=$(CDPATH='' cd -P -- "./$TMPDIR" && pwd -P) ;;
    esac || exit 2
    [ -n "$resolved_tmp" ] || exit 2
    TMPDIR=$resolved_tmp; export TMPDIR
fi
work=$(mktemp -d) || exit 2
[ -n "$work" ] && [ -d "$work" ] || exit 2
cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
case $work in
    /*) resolved_work=$(CDPATH='' cd -P -- "$work" && pwd -P) ;;
    *)  resolved_work=$(CDPATH='' cd -P -- "./$work" && pwd -P) ;;
esac || exit 2
[ -n "$resolved_work" ] || exit 2
work=$resolved_work
cd "$work" || exit 2

cat > prog.c <<'C'
#include <stdio.h>
int main(void) {
    double a[512], s = 0.0;
    int i;
    for (i = 0; i < 512; i++) a[i] = i * 1.5;
    for (i = 0; i < 512; i++) s += a[i];
    printf("%f\n", s);
    return 0;
}
C

cat > win.c <<'C'
int main(void) { return 0; }
C

printf 'MIT\n' > LICENSE
printf '# bgrep\n' > README.md
printf 'Unicode data: https://www.unicode.org/license.txt\n' > NOTICE
printf 'Third-party notices: https://example.com/notices\n' > THIRD-PARTY-NOTICES.md

printf 'fixture: gcc builds\n'
gcc -O2 -ftree-vectorize -march=x86-64-v3 -Wl,-z,x86-64-v3 -Wl,-z,nopack-relative-relocs prog.c -o bgrep-v3 || exit 2
gcc -O2 -ftree-vectorize -march=x86-64 -Wl,-z,nopack-relative-relocs prog.c -o bgrep-base || exit 2
cat > tzcnt.c <<'C'
#include <stdio.h>
int main(void) {
    unsigned int x = 8, y = 0;
    __asm__ volatile ("tzcnt %1, %0" : "=r"(y) : "r"(x));
    printf("%u\n", y);
    return 0;
}
C
gcc -O2 -march=x86-64 -Wl,-z,nopack-relative-relocs tzcnt.c -o bgrep-tzcnt || exit 2
gcc -O2 -march=x86-64 -Wl,-z,pack-relative-relocs prog.c -o bgrep-relr || exit 2
printf 'fixture: dynamic ELF without GLIBC version needs builds\n'
printf 'int dummy(void) { return 0; }\n' > dummy.c
gcc -shared -fPIC -Wl,--hash-style=gnu dummy.c -o libdummy.so || exit 2
printf 'extern int dummy(void); void _start(void) { dummy(); for (;;) {} }\n' > nover.c
gcc -nostdlib -no-pie -Wl,-e,_start -Wl,--dynamic-linker=/lib64/ld-linux-x86-64.so.2 \
    -L. -Wl,-rpath,'$ORIGIN' nover.c -ldummy -o bgrep-nover || exit 2

asset=bgrep-0.0.0-linux-x86_64.tar.gz
baseline_asset=bgrep-0.0.0-linux-x86_64-baseline.tar.gz
arm_asset=bgrep-0.0.0-linux-arm64.tar.gz
win_asset=bgrep-0.0.0-windows-x86_64.zip
win_arm64_asset=bgrep-0.0.0-windows-arm64.zip

stage() { # dir, binary
    mkdir -p "$1"
    cp "$2" "$1/bgrep"
    cp LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "$1/"
}
# --numeric-owner keeps the header free of the build user's name: plain --owner=0 --group=0
# still stores the local group name ("builder"), which the gate rejects, and it should.
pack() { # asset path under $work, dir, [owner/group flags...]
    _asset=$1
    _dir=$2
    shift 2
    ( cd "$_dir" && tar --numeric-owner "$@" -czf "$work/$_asset" bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
}
pack_extra() { # asset path under $work, dir, one extra root doc
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "$3" 2>/dev/null )
}

# The same binary under a tool's own name, for the fixtures whose archive is not bgrep's.
stage_named() { # dir, binary, name
    mkdir -p "$1"
    cp "$2" "$1/$3"
    cp LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "$1/"
}
pack_named() { # asset path under $work, dir, name
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" "$3" LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
}

stage good bgrep-v3
pack "good/$asset" good --owner=0 --group=0

stage base bgrep-base
pack "base/$baseline_asset" base --owner=0 --group=0

stage owner bgrep-v3
pack "owner/$asset" owner --owner=1000 --group=1000

stage nolic bgrep-v3
rm -f nolic/LICENSE
( cd nolic && tar --numeric-owner --owner=0 --group=0 -czf "$work/nolic/$asset" bgrep README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )

stage notp bgrep-v3
rm -f notp/THIRD-PARTY-NOTICES.md
( cd notp && tar --numeric-owner --owner=0 --group=0 -czf "$work/notp/$asset" bgrep LICENSE README.md NOTICE 2>/dev/null )

stage relr bgrep-relr
pack "relr/$asset" relr --owner=0 --group=0

stage nover bgrep-nover
pack "nover/$asset" nover --owner=0 --group=0

stage baseline bgrep-v3
pack "baseline/$baseline_asset" baseline --owner=0 --group=0

stage baselinetz bgrep-tzcnt
pack "baselinetz/$baseline_asset" baselinetz --owner=0 --group=0

stage arm bgrep-base
pack "arm/$arm_asset" arm --owner=0 --group=0

stage ad bgrep-v3
printf 'not a real sidecar, just a stray file\n' > ad/._bgrep
( cd ad && tar --numeric-owner --owner=0 --group=0 -czf "$work/ad/$asset" bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE ._bgrep 2>/dev/null )

# A README that names an org repository that is not public, with nothing else in the way: the
# fixture proves the private-repo rule on its own. Every org repository other than the public
# compiler and tap fails closed, so the fixtures use made-up names; one merely starts with the public
# compiler's name, to prove the allowlist matches whole names only.
org=$(printf '%s' 'anom''alyco')
tool_cmd=$(printf '%s' 'bl''ood')
repo_private="https://github.com/$org/blood-fork"
repo_other="https://github.com/$org/some-tool"
stage leaky bgrep-v3
{
    printf '# bgrep\n'
    printf 'Source: %s\n' "$repo_private"
} > leaky/README.md
cp NOTICE leaky/
pack "leaky/$asset" leaky --owner=0 --group=0

# Case must not bypass the private-repo rule.
case_org=$(printf '%s' 'Anoma''LyCo')
repo_private_case="https://github.com/$case_org/blood-fork"
stage leakcase bgrep-v3
{
    printf '# bgrep\n'
    printf 'Source: %s\n' "$repo_private_case"
} > leakcase/README.md
pack "leakcase/$asset" leakcase --owner=0 --group=0

# Any other org repository is caught by the same pattern.
repo_release="https://github.com/$org/internal-tool"
stage releaseleak bgrep-v3
{
    printf '# bgrep\n'
    printf 'Source: %s\n' "$repo_release"
} > releaseleak/README.md
pack "releaseleak/$asset" releaseleak --owner=0 --group=0

# A name that merely starts with the public tap's short name is not the tap.
repo_tapnear="https://github.com/$org/tap-private"
stage tapnear bgrep-v3
{
    printf '# bgrep\n'
    printf 'Source: %s\n' "$repo_tapnear"
} > tapnear/README.md
pack "tapnear/$asset" tapnear --owner=0 --group=0

# Tailnet hosts and capitalized home paths fail closed too.
tail_host=$(printf '%s' 'ci-runner.example.ts''.net')
stage tailleak bgrep-v3
{
    printf '# bgrep\n'
    printf 'Built on %s by bdev.\n' "$tail_host"
} > tailleak/README.md
pack "tailleak/$asset" tailleak --owner=0 --group=0

home_dir=$(printf '%s' /Users)/$(printf '%s' Alice)
stage homecase bgrep-v3
{
    printf '# bgrep\n'
    printf 'Built at %s/work by bdev.\n' "$home_dir"
} > homecase/README.md
pack "homecase/$asset" homecase --owner=0 --group=0

# Every extra text doc the archive carries is scanned, not only LICENSE, README and NOTICE.
stage extradoc bgrep-v3
printf '# bgrep\n' > extradoc/README.md
printf 'Built at %s/work by bdev.\n' "$home_dir" > extradoc/EXTRA-NOTES.md
pack_extra "extradoc/$asset" extradoc EXTRA-NOTES.md

# A private path in the required THIRD-PARTY-NOTICES.md must still fail the leak check.
stage tpnleak bgrep-v3
printf 'Built at %s/work by bdev.\n' "$home_dir" > tpnleak/THIRD-PARTY-NOTICES.md
pack "tpnleak/$asset" tpnleak --owner=0 --group=0

# The public repos and the now-public compiler verbs must pass.
stage publicdoc bgrep-v3
{
    printf '# bgrep\n'
    printf 'Source: https://github.com/%s/%s/issues/256\n' "$org" "$tool_cmd"
    printf 'Install: brew install %s/tap/bgrep (formula in https://github.com/%s/homebrew-tap).\n' "$org" "$org"
    printf 'Notices: https://github.com/%s/opencode and https://github.com/%s/opentui.git\n' "$org" "$org"
    printf 'Build it with %s bui''ld bgrep.main -o bgrep.\n' "$tool_cmd"
} > publicdoc/README.md
pack "publicdoc/$asset" publicdoc --owner=0 --group=0

# The leak allowlist: Linuxbrew's own root is the one allowed prefix (mirrored by
# RELEASE_BREW_ROOT in apps/bdev/release_check.blood), so a README naming a path under it
# must pass. Every other /home/<user> path must still fail closed, so a near miss
# (/home/linuxbrewx) and a generic build host (/home/builder) get their own fixtures.
# Assembled from pieces so this file carries no host path of its own.
home_root=$(printf '%s' /ho''me)
brew_root="$home_root/linuxbrew/.linuxbrew"
stage brewok bgrep-v3
{
    printf '# bgrep\n'
    printf 'Installed at %s/bin/bgrep by the Linuxbrew formula.\n' "$brew_root"
} > brewok/README.md
pack "brewok/$asset" brewok --owner=0 --group=0

stage homel bgrep-v3
{
    printf '# bgrep\n'
    printf 'Built at %sx/bin/bgrep.\n' "$home_root/linuxbrew"
} > homel/README.md
pack "homel/$asset" homel --owner=0 --group=0

stage homex bgrep-v3
{
    printf '# bgrep\n'
    printf 'Built at %s/builder/bin/bgrep.\n' "$home_root"
} > homex/README.md
pack "homex/$asset" homex --owner=0 --group=0

users_root=$(printf '%s' '/Us''ers')
users_root_lo=$(printf '%s' '/us''ers')

stage nestedok bgrep-v3
{
    printf '# bgrep\n'
    printf 'See compiler/llvm%s/dest.blood:172 and pkg/api%s/list.blood.\n' "$home_root" "$users_root_lo"
    printf 'Also ./compiler/llvm%s/dest.blood, pkg/API%s/x.blood, pkg/foo-1.0_bar%s/mod.blood, pkg/foo.d%s/mod.blood.\n' "$home_root" "$users_root" "$home_root" "$home_root"
    printf 'Also pkg/var%s/mod.blood, pkg/a%s/list.blood, a%s/list.blood, foo/mnt/c%s/alice.\n' "$home_root" "$users_root_lo" "$users_root_lo" "$users_root"
    printf 'Flags: -L%s/lib\n' "$brew_root"
    printf 'Also pkg/usr%s/mod.blood and pkg/export%s/mod.blood.\n' "$home_root" "$home_root"
    printf 'Repo URL: https://github.com/%s/blood%s/dest.blood -I%s/blood%s/dest.blood file://%s/blood%s/dest.blood\n' "$org" "$home_root" "$org" "$home_root" "$org" "$home_root"
} > nestedok/README.md
pack "nestedok/$asset" nestedok --owner=0 --group=0

stage nestedplus bgrep-v3
{
    printf '# bgrep\n'
    printf 'compiler/llvm%s/dest.blood:172 %s/builder/bin\n' "$home_root" "$home_root"
} > nestedplus/README.md
pack "nestedplus/$asset" nestedplus --owner=0 --group=0

stage homestart bgrep-v3
{
    printf '# bgrep\n'
    printf '%s/builder/bin\n' "$home_root"
} > homestart/README.md
pack "homestart/$asset" homestart --owner=0 --group=0

stage homedot bgrep-v3
{
    printf '# bgrep\n'
    printf '.%s/alice\n' "$home_root"
} > homedot/README.md
pack "homedot/$asset" homedot --owner=0 --group=0

stage homedotdot bgrep-v3
{
    printf '# bgrep\n'
    printf '../..%s/alice\n' "$users_root"
} > homedotdot/README.md
pack "homedotdot/$asset" homedotdot --owner=0 --group=0

stage homeenv bgrep-v3
{
    printf '# bgrep\n'
    printf 'HOME=%s/alice\n' "$home_root"
} > homeenv/README.md
pack "homeenv/$asset" homeenv --owner=0 --group=0

stage homeenvup bgrep-v3
{
    printf '# bgrep\n'
    printf 'HOME=/HO''ME/alice\n'
} > homeenvup/README.md
pack "homeenvup/$asset" homeenvup --owner=0 --group=0

stage usersuri bgrep-v3
{
    printf '# bgrep\n'
    printf 'file://%s/alice\n' "$users_root"
} > usersuri/README.md
pack "usersuri/$asset" usersuri --owner=0 --group=0

stage usersurihost bgrep-v3
{
    printf '# bgrep\n'
    printf 'file://localhost%s/alice\n' "$users_root"
} > usersurihost/README.md
pack "usersurihost/$asset" usersurihost --owner=0 --group=0

stage userswin bgrep-v3
{
    printf '# bgrep\n'
    printf 'C:%s/alice\n' "$users_root"
} > userswin/README.md
pack "userswin/$asset" userswin --owner=0 --group=0

stage homequot bgrep-v3
{
    printf '# bgrep\n'
    printf '"%s/alice"\n' "$home_root"
} > homequot/README.md
pack "homequot/$asset" homequot --owner=0 --group=0

stage homeflag bgrep-v3
{
    printf '# bgrep\n'
    printf 'CFLAGS=-I%s/alice/inc\n' "$home_root"
} > homeflag/README.md
pack "homeflag/$asset" homeflag --owner=0 --group=0

stage homerpath bgrep-v3
{
    printf '# bgrep\n'
    printf -- '-Wl,-R%s/alice\n' "$home_root"
} > homerpath/README.md
pack "homerpath/$asset" homerpath --owner=0 --group=0

stage homedefaultcolon bgrep-v3
{
    printf '# bgrep\n'
    printf 'HOME=${HOME:-%s/alice}\n' "$home_root"
} > homedefaultcolon/README.md
pack "homedefaultcolon/$asset" homedefaultcolon --owner=0 --group=0

stage homedefaultdash bgrep-v3
{
    printf '# bgrep\n'
    printf 'HOME=${HOME-%s/alice}\n' "$home_root"
} > homedefaultdash/README.md
pack "homedefaultdash/$asset" homedefaultdash --owner=0 --group=0

stage homedash bgrep-v3
{
    printf '# bgrep\n'
    printf 'x -%s/alice\n' "$home_root"
} > homedash/README.md
pack "homedash/$asset" homedash --owner=0 --group=0

stage usersleaddash bgrep-v3
{
    printf '# bgrep\n'
    printf -- '-%s/alice\n' "$users_root"
} > usersleaddash/README.md
pack "usersleaddash/$asset" usersleaddash --owner=0 --group=0

stage homevar bgrep-v3
{
    printf '# bgrep\n'
    printf '/var%s/alice\n' "$home_root"
} > homevar/README.md
pack "homevar/$asset" homevar --owner=0 --group=0

stage homeusr bgrep-v3
{
    printf '# bgrep\n'
    printf '/usr%s/alice\n' "$home_root"
} > homeusr/README.md
pack "homeusr/$asset" homeusr --owner=0 --group=0

stage homeexport bgrep-v3
{
    printf '# bgrep\n'
    printf '/export%s/alice\n' "$home_root"
} > homeexport/README.md
pack "homeexport/$asset" homeexport --owner=0 --group=0

stage usersapfs bgrep-v3
{
    printf '# bgrep\n'
    printf '/System/Volumes/Data%s/alice\n' "$users_root"
} > usersapfs/README.md
pack "usersapfs/$asset" usersapfs --owner=0 --group=0

stage usersmsys bgrep-v3
{
    printf '# bgrep\n'
    printf '/c%s/runneradmin\n' "$users_root"
} > usersmsys/README.md
pack "usersmsys/$asset" usersmsys --owner=0 --group=0

stage usersmnt bgrep-v3
{
    printf '# bgrep\n'
    printf '/mnt/c%s/alice\n' "$users_root"
} > usersmnt/README.md
pack "usersmnt/$asset" usersmnt --owner=0 --group=0

stage userscyg bgrep-v3
{
    printf '# bgrep\n'
    printf '/cygdrive/c%s/alice\n' "$users_root"
} > userscyg/README.md
pack "userscyg/$asset" userscyg --owner=0 --group=0

stage homeunder bgrep-v3
{
    printf '# bgrep\n'
    printf '%s/_builder/work\n' "$home_root"
} > homeunder/README.md
pack "homeunder/$asset" homeunder --owner=0 --group=0

stage homenum bgrep-v3
{
    printf '# bgrep\n'
    printf '%s/1000/work\n' "$home_root"
} > homenum/README.md
pack "homenum/$asset" homenum --owner=0 --group=0

stage homeutf8 bgrep-v3
{
    printf '# bgrep\n'
    printf 'caf\303\251%s/alice\n' "$home_root"
} > homeutf8/README.md
pack "homeutf8/$asset" homeutf8 --owner=0 --group=0

stage pubrepoleak bgrep-v3
{
    printf '# bgrep\n'
    printf 'https://github.com/%s/blood/%s/alice\n' "$org" "$home_root"
} > pubrepoleak/README.md
pack "pubrepoleak/$asset" pubrepoleak --owner=0 --group=0

stage brewglue bgrep-v3
{
    printf '# bgrep\n'
    printf 'foo%s/%s/alice\n' "$brew_root" "$home_root"
} > brewglue/README.md
pack "brewglue/$asset" brewglue --owner=0 --group=0

printf '#include <stdio.h>\nint main(void) { puts("compiler/llvm%s/dest.blood:172"); return 0; }\n' "$home_root" > nestedbin.c
gcc -O2 -march=x86-64-v3 -Wl,-z,x86-64-v3 -Wl,-z,nopack-relative-relocs nestedbin.c -o bgrep-nested || exit 2
stage nestedbin bgrep-nested
pack "nestedbin/$asset" nestedbin --owner=0 --group=0

printf '#include <stdio.h>\nint main(void) { puts("-I%s/alice/inc"); return 0; }\n' "$home_root" > flagbin.c
gcc -O2 -march=x86-64-v3 -Wl,-z,x86-64-v3 -Wl,-z,nopack-relative-relocs flagbin.c -o bgrep-flag || exit 2
stage flagbin bgrep-flag
pack "flagbin/$asset" flagbin --owner=0 --group=0

# The unreleased-tooling rule: a public doc may not name an unreleased tool. The fixture writes
# the fragment the rule sweeps, assembled from pieces so this file carries no literal match of its
# own; a bdev archive naming the now-public compiler verbs must pass with --name bdev.
bench_cmd=$(printf '%s' 'bbe''nch')
stage leakdoc bgrep-v3
{
    printf '# bgrep\n'
    printf 'Measure it with %s.\n' "$bench_cmd"
} > leakdoc/README.md
pack "leakdoc/$asset" leakdoc --owner=0 --group=0

stage_named bdevdoc bgrep-v3 bdev
{
    printf '# bdev\n'
    printf 'Verification runs %s che''ck apps/bdev/.\n' "$tool_cmd"
} > bdevdoc/README.md
pack_named "bdevdoc/bdev-0.0.0-linux-x86_64.tar.gz" bdevdoc bdev

stage_named btoolsgood bgrep-v3 blood-tools
{
    printf '# blood-tools\n'
    printf 'Build it with %s bui''ld blood_tools.main.\n' "$tool_cmd"
} > btoolsgood/README.md
pack_named "btoolsgood/blood-tools-0.2.0-linux-x86_64.tar.gz" btoolsgood blood-tools

stage_named btoolsleak bgrep-v3 blood-tools
{
    printf '# blood-tools\n'
    printf 'Source: %s\n' "$repo_other"
} > btoolsleak/README.md
pack_named "btoolsleak/blood-tools-0.2.0-linux-x86_64.tar.gz" btoolsleak blood-tools

# POSIX compiler tarballs must ship both blood and blood-dev at the archive root, and both must
# satisfy every manifest, ELF, GLIBC and leak check.
compiler_tar=blood-0.0.0-linux-x86_64.tar.gz
printf '#include <stdio.h>\nint main(void) { puts("%s"); return 0; }\n' "$repo_private" > leaky.c
gcc -O2 -march=x86-64-v3 -Wl,-z,x86-64-v3 -Wl,-z,nopack-relative-relocs leaky.c -o bgrep-leaky || exit 2
stage_compiler() { # dir, blood-bin, blood-dev-bin
    mkdir -p "$1"
    cp "$2" "$1/blood"
    cp "$3" "$1/blood-dev"
    cp LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "$1/"
}
pack_compiler() { # asset path under $work, dir
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" blood blood-dev LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
}
stage_compiler compgood bgrep-v3 bgrep-v3
chmod 0444 compgood/LICENSE compgood/README.md compgood/NOTICE
pack_compiler "compgood/$compiler_tar" compgood
stage_named compnobdev bgrep-v3 blood
pack_named "compnobdev/$compiler_tar" compnobdev blood
mkdir -p compnestbdev/bin
cp bgrep-v3 compnestbdev/blood
cp bgrep-v3 compnestbdev/bin/blood-dev
cp LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE compnestbdev/
( cd compnestbdev && tar --numeric-owner --owner=0 --group=0 -czf "$work/compnestbdev/$compiler_tar" blood bin/blood-dev LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
stage_compiler compnoexec bgrep-v3 bgrep-v3
chmod 0644 compnoexec/blood-dev
pack_compiler "compnoexec/$compiler_tar" compnoexec
stage_compiler comprelrbdev bgrep-v3 bgrep-relr
pack_compiler "comprelrbdev/$compiler_tar" comprelrbdev
stage_compiler compnoverbdev bgrep-v3 bgrep-nover
pack_compiler "compnoverbdev/$compiler_tar" compnoverbdev
stage_compiler compbasebdev bgrep-v3 bgrep-base
pack_compiler "compbasebdev/$compiler_tar" compbasebdev
stage_compiler compleakbdev bgrep-v3 bgrep-leaky
pack_compiler "compleakbdev/$compiler_tar" compleakbdev

# The compiler seals std-store/ files 0444; the release must ship them user-writable.
stage_compiler_store() { # dir
    stage_compiler "$1" bgrep-v3 bgrep-v3
    mkdir -p "$1/std-store/k2-std/0123/proofs"
    printf 'k2\n' > "$1/std-store/sysroot.k2"
    printf 'proof\n' > "$1/std-store/k2-std/0123/proofs/a.proof"
    find "$1/std-store" -type d -exec chmod 0755 {} +
    find "$1/std-store" -type f -exec chmod 0644 {} +
}
pack_compiler_store() { # asset path under $work, dir
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" blood blood-dev std-store LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
}
stage_compiler_store compstore
pack_compiler_store "compstore/$compiler_tar" compstore
stage_compiler_store compstorero
find compstorero/std-store -type f -exec chmod 0444 {} +
pack_compiler_store "compstorero/$compiler_tar" compstorero
stage_compiler_store compstoregw
chmod 0775 compstoregw/std-store/k2-std
pack_compiler_store "compstoregw/$compiler_tar" compstoregw
stage_compiler_store compstorenest
mkdir -p compstorenest/lib
mv compstorenest/std-store compstorenest/lib/std-store
( cd compstorenest && tar --numeric-owner --owner=0 --group=0 -czf "$work/compstorenest/$compiler_tar" blood blood-dev lib LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )

# Compiler version pins and share/ text assets.
version_asset=blood-0.0.2-linux-x86_64.tar.gz
stage_compiler_share() {
    stage_compiler "$1" bgrep-v3 bgrep-v3
    mkdir -p "$1/share/skill"
}
pack_compiler_share() {
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" blood blood-dev LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE share 2>/dev/null )
}
stage_compiler_share shsigleak
printf '# Blood\n' > shsigleak/README.md
printf 'Source: %s\n' "$repo_private" > shsigleak/share/skill/std.sig
pack_compiler_share "shsigleak/$version_asset" shsigleak
stage_compiler_share shbloodleak
printf '# Blood\n' > shbloodleak/README.md
printf 'Built at %s/work\n' "$home_dir" > shbloodleak/share/skill/ex.blood
pack_compiler_share "shbloodleak/$version_asset" shbloodleak
stage_compiler_share verreadme
printf 'ver=0.0.1\n' > verreadme/README.md
printf 'fn std.ok() -> u8\n' > verreadme/share/skill/std.sig
pack_compiler_share "verreadme/$version_asset" verreadme
stage_compiler_share verskill
printf '# Blood\n' > verskill/README.md
printf '  ver=0.0.1\n' > verskill/share/skill/SKILL.md
printf 'fn std.ok() -> u8\n' > verskill/share/skill/std.sig
pack_compiler_share "verskill/$version_asset" verskill
stage_compiler_share verfile
printf '# Blood\n' > verfile/README.md
printf '0.0.1\n' > verfile/share/skill/.version
printf 'fn std.ok() -> u8\n' > verfile/share/skill/std.sig
pack_compiler_share "verfile/$version_asset" verfile
stage_compiler_share vergood
printf 'ver=0.0.2\n' > vergood/README.md
printf '  ver=0.0.2\n' > vergood/share/skill/SKILL.md
printf '0.0.2\n' > vergood/share/skill/.version
printf 'fn std.ok() -> u8\n' > vergood/share/skill/std.sig
pack_compiler_share "vergood/$version_asset" vergood
stage_compiler_share verdir
printf '# Blood\nver=0.0.2\n' > verdir/README.md
mkdir -p verdir/share/skill/.version
printf 'fn std.ok() -> u8\n' > verdir/share/skill/std.sig
pack_compiler_share "verdir/$version_asset" verdir
stage_compiler_share verdup
printf 'ver=0.0.2\n' > verdup/README.md
printf 'fn std.ok() -> u8\n' > verdup/share/skill/std.sig
( cd verdup && tar --numeric-owner --owner=0 --group=0 -czf "$work/verdup/$version_asset" blood blood-dev LICENSE README.md ./README.md THIRD-PARTY-NOTICES.md NOTICE share 2>/dev/null )
stage_compiler_share vernorm
printf 'ver=0.0.2\n' > vernorm/README.md
printf '  ver=0.0.2\n' > vernorm/share/skill/SKILL.md
printf '0.0.2\n' > vernorm/share/skill/.version
printf 'fn std.ok() -> u8\n' > vernorm/share/skill/std.sig
( cd vernorm && tar --numeric-owner --owner=0 --group=0 -czf "$work/vernorm/$version_asset" blood blood-dev LICENSE ././README.md THIRD-PARTY-NOTICES.md NOTICE share/skill/SKILL.md share/./skill/.version ././share/skill/std.sig 2>/dev/null )
stage_compiler_share versymlink
printf 'ver=0.0.2\n' > versymlink/README.md
printf '0.0.2\nSYMLINK_TARGET_SECRET\n' > versymlink/share/skill/secret.txt
ln -s secret.txt versymlink/share/skill/.version
printf 'fn std.ok() -> u8\n' > versymlink/share/skill/std.sig
pack_compiler_share "versymlink/$version_asset" versymlink
printf 'secret /home/alice/HOST_SYMLINK_LEAK_TAR\n' > "$work/host-secret.txt"
printf 'fn std.ok() -> u8\n' > "$work/host-clean.txt"
stage_compiler_share versymleak
printf 'ver=0.0.2\n' > versymleak/README.md
printf 'fn std.ok() -> u8\n' > versymleak/share/skill/std.sig
ln -s "$work/host-secret.txt" versymleak/share/skill/.version
pack_compiler_share "versymleak/$version_asset" versymleak
stage_compiler_share shsigsym
printf 'ver=0.0.2\n' > shsigsym/README.md
ln -s "$work/host-clean.txt" shsigsym/share/skill/std.sig
pack_compiler_share "shsigsym/$version_asset" shsigsym
stage_compiler_share verhardlink
printf 'ver=0.0.2\n' > verhardlink/README.md
printf 'fn std.ok() -> u8\n' > verhardlink/share/skill/std.sig
ln verhardlink/LICENSE verhardlink/share/skill/hl
pack_compiler_share "verhardlink/$version_asset" verhardlink
stage_compiler_share vernul
printf 'ver=0.0.2\n' > vernul/README.md
printf '0.0.2\0\n' > vernul/share/skill/.version
printf 'fn std.ok() -> u8\n' > vernul/share/skill/std.sig
pack_compiler_share "vernul/$version_asset" vernul

# An earlier directory with spaces containing README.md does not shadow the regular pin.
stage_compiler_share vertok
printf 'ver=0.0.2\n' > vertok/README.md
printf 'fn std.ok() -> u8\n' > vertok/share/skill/std.sig
mkdir -p "vertok/share/old README.md copies"
( cd vertok && tar --numeric-owner --owner=0 --group=0 -czf "$work/vertok/$version_asset" share blood blood-dev LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
stage_compiler_share verlinksib
printf 'ver=0.0.2\n' > verlinksib/README.md
printf 'fn std.ok() -> u8\n' > verlinksib/share/skill/std.sig
mkdir -p "verlinksib/share/old README.md copies"
ln -s README.md verlinksib/share/skill/alias
pack_compiler_share "verlinksib/$version_asset" verlinksib

# Tarball option-injection and member-name fixtures.
printf 'SECRET_TAR_T_INJECTION\n' > "$work/tar-t-secret.txt"
stage tart bgrep-v3
mkdir -p "tart/-T$work" tartout
printf 'payload\n' > "tart/-T$work/tar-t-secret.txt"
( cd tart && tar --numeric-owner --owner=0 --group=0 -czf "$work/tartout/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "-T$work/tar-t-secret.txt" 2>/dev/null )

mkdir -p "$work/tar-c-escape.txt" tarcout
stage tarc bgrep-v3
printf 'Source: %s\n' "$repo_other" > tarc/escape.md
mkdir -p "tarc/-C$work"
printf 'payload\n' > "tarc/-C$work/tar-c-escape.txt"
( cd tarc && tar --numeric-owner --owner=0 --group=0 -czf "$work/tarcout/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE escape.md "-C$work/tar-c-escape.txt" 2>/dev/null )

stage tarexcl bgrep-v3
mkdir -p tarexclout
printf 'Source: %s\n' "$repo_other" > tarexcl/evil.md
printf 'payload\n' > 'tarexcl/--exclude=*.md'
( cd tarexcl && tar --numeric-owner --owner=0 --group=0 -czf "$work/tarexclout/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE evil.md '--exclude=*.md' 2>/dev/null )

stage taredot bgrep-v3
mkdir -p taredotout
printf 'payload\n' > 'taredot/--exclude=*.md'
( cd taredot && tar --numeric-owner --owner=0 --group=0 -czf "$work/taredotout/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE './--exclude=*.md' 2>/dev/null )

stage tarnest bgrep-v3
mkdir -p tarnestout tarnest/sub
printf 'payload\n' > tarnest/sub/-note.md
( cd tarnest && tar --numeric-owner --owner=0 --group=0 -czf "$work/tarnestout/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE sub/-note.md 2>/dev/null )

stage tarspl bgrep-v3
printf 'Source: %s\n' "$repo_other" > 'tarspl/my doc.md'
( cd tarspl && tar --numeric-owner --owner=0 --group=0 -czf "$work/tarspl/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 'my doc.md' 2>/dev/null )

stage targlob bgrep-v3
printf 'Source: %s\n' "$repo_other" > 'targlob/*.md'
( cd targlob && tar --numeric-owner --owner=0 --group=0 -czf "$work/targlob/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE '*.md' 2>/dev/null )

stage tarsplok bgrep-v3
printf 'Clean doc\n' > 'tarsplok/my doc.md'
( cd tarsplok && tar --numeric-owner --owner=0 --group=0 -czf "$work/tarsplok/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 'my doc.md' 2>/dev/null )

stage extradoclean bgrep-v3
printf 'Extra doc\n' > extradoclean/extra.md
pack_extra "extradoclean/$asset" extradoclean extra.md

# ---- .zip writer: stored entries, pure sh + awk (CRC-32 included), no zip(1), no Python ----
b16() { LC_ALL=C awk -v v="$1" 'BEGIN { printf "%c%c", v % 256, int(v / 256) % 256 }' </dev/null; }
b32() { LC_ALL=C awk -v v="$1" 'BEGIN { printf "%c%c%c%c", v % 256, int(v/256)%256, int(v/65536)%256, int(v/16777216)%256 }' </dev/null; }
crc32() {
    od -An -v -tu1 "$1" | LC_ALL=C awk '
        function xr(a, b,   r, p, x, y) {
            r = 0; p = 1
            while (a > 0 || b > 0) {
                x = a % 2; y = b % 2
                if (x != y) r += p
                a = int(a / 2); b = int(b / 2); p *= 2
            }
            return r
        }
        BEGIN {
            for (i = 0; i < 256; i++) {
                c = i
                for (j = 0; j < 8; j++) c = (c % 2) ? xr(int(c / 2), 3988292384) : int(c / 2)
                t[i] = c
            }
            crc = 4294967295
        }
        { for (i = 1; i <= NF; i++) crc = xr(int(crc / 256), t[xr(crc % 256, $i)]) }
        END { print xr(crc, 4294967295) }
    '
}
# mkzip_fat OUT NAME=FILE... — like mkzip, but every entry is written as a Windows-native
# MS-DOS/FAT entry (create_system 0, external_attr 0), matching ZipArchive.CreateEntry in
# tools/install/package-windows.ps1. `unzip -Zl` reports its mode as `?` from a non-unix host.
_mkzip_fat=0
mkzip_fat() {
    _mkzip_fat=1
    mkzip "$@"
    _mkzip_fat=0
}
# The minimal valid 0x7075 Unicode Path extra field: id 0x7075, size 5, version 1, name crc 0.
zip_extra_7075() {
    printf '\165\160\005\000\001\000\000\000\000'
}
# mkzip OUT NAME=FILE... -- one stored entry per NAME, unix mode taken from FILE. A NAME may use a
# hardening prefix:
#   lfhname:LFH:CD=FILE  write LFH in the local header name and CD in the central directory
#   lfhenc:NAME=FILE     set general-purpose bit 0 only in the local header flags
#   cdx7075:NAME=FILE    attach a 0x7075 Unicode Path extra field in the central directory
#   lfhx7075:NAME=FILE   attach a 0x7075 Unicode Path extra field in the local header
#   dirdata:NAME/=FILE   write a directory entry carrying non-zero stored payload
mkzip() {
    _out=$1
    shift
    case $_out in */*) mkdir -p "${_out%/*}" ;; esac
    : > "$_out"
    : > "$_out.cd"
    _off=0
    _size_cd=0
    _n=0
    for _spec in "$@"; do
        _name=${_spec%%=*}
        _file=${_spec#*=}
        _sym=0
        _lfh_name=
        _lfh_flags=0
        _cd_flags=0
        _cd_extra=0
        _lfh_extra=0
        _dirdata=0
        case $_name in
            sym:*)
                _name=${_name#sym:}
                _sym=1
                ;;
            sym30:*)
                _name=${_name#sym30:}
                _sym=2
                ;;
            lfhname:*)
                _rest=${_name#lfhname:}
                _lfh_name=${_rest%%:*}
                _name=${_rest#*:}
                ;;
            lfhenc:*)
                _name=${_name#lfhenc:}
                _lfh_flags=1
                ;;
            cdx7075:*)
                _name=${_name#cdx7075:}
                _cd_extra=1
                ;;
            lfhx7075:*)
                _name=${_name#lfhx7075:}
                _lfh_extra=1
                ;;
            dirdata:*)
                _name=${_name#dirdata:}
                _dirdata=1
                ;;
        esac
        [ -n "$_lfh_name" ] || _lfh_name=$_name
        _fsize=$(wc -c < "$_file" | tr -d ' ')
        _crc=$(crc32 "$_file")
        _nlen=$(printf '%s' "$_name" | wc -c | tr -d ' ')
        _lfh_nlen=$(printf '%s' "$_lfh_name" | wc -c | tr -d ' ')
        _cd_xlen=0
        if [ "$_cd_extra" = 1 ]; then _cd_xlen=9; fi
        _lfh_xlen=0
        if [ "$_lfh_extra" = 1 ]; then _lfh_xlen=9; fi
        _mode=$(stat -c %a "$_file")
        if [ "$_sym" = 1 ]; then
            _madeby=788
            _eattr=$((0120777 * 65536))
        elif [ "$_sym" = 2 ]; then
            _madeby=$((30 * 256 + 30))
            _eattr=$((0120777 * 65536))
        elif [ "$_mkzip_fat" = 1 ]; then
            _madeby=20
            _eattr=0
        else
            _madeby=788
            _eattr=$(((0100000 + 0$_mode) * 65536))
        fi
        if [ "$_dirdata" = 1 ]; then
            _eattr=$(((040000 + 0$_mode) * 65536))
        fi
        {
            printf 'PK\003\004'
            b16 20; b16 "$_lfh_flags"; b16 0; b16 0; b16 23946
            b32 "$_crc"; b32 "$_fsize"; b32 "$_fsize"
            b16 "$_lfh_nlen"; b16 "$_lfh_xlen"
            printf '%s' "$_lfh_name"
            if [ "$_lfh_extra" = 1 ]; then zip_extra_7075; fi
        } >> "$_out"
        cat "$_file" >> "$_out"
        {
            printf 'PK\001\002'
            b16 "$_madeby"; b16 20; b16 "$_cd_flags"; b16 0; b16 0; b16 23946
            b32 "$_crc"; b32 "$_fsize"; b32 "$_fsize"
            b16 "$_nlen"; b16 "$_cd_xlen"; b16 0; b16 0; b16 0
            b32 "$_eattr"
            b32 "$_off"; printf '%s' "$_name"
            if [ "$_cd_extra" = 1 ]; then zip_extra_7075; fi
        } >> "$_out.cd"
        _off=$((_off + 30 + _lfh_nlen + _lfh_xlen + _fsize))
        _size_cd=$((_size_cd + 46 + _nlen + _cd_xlen))
        _n=$((_n + 1))
    done
    cat "$_out.cd" >> "$_out"
    {
        printf 'PK\005\006'
        b16 0; b16 0; b16 "$_n"; b16 "$_n"
        b32 "$_size_cd"; b32 "$_off"; b16 0
    } >> "$_out"
    rm -f "$_out.cd"
}

okc=0
badc=0
skips=0
ok() { okc=$((okc + 1)); printf 'ok    %s\n' "$1"; }
no() { badc=$((badc + 1)); printf 'FAIL  %s\n' "$1"; }
skipped() { skips=$((skips + 1)); printf 'skip  %s\n' "$1"; }
show_out() { printf '%s\n' "$1" | sed 's/^/      /'; }

expect_ok() { # what, asset, [gate option...]
    _what=$1
    _asset=$2
    shift 2
    _out=$(sh "$gate" "$@" "$_asset" 2>&1)
    if [ $? -eq 0 ]; then
        ok "$_what"
    else
        no "$_what: the gate rejected a clean archive"
        show_out "$_out"
    fi
}
expect_fail() { # what, asset, check tag, [gate option...]
    _what=$1
    _asset=$2
    _tag=$3
    shift 3
    _out=$(sh "$gate" "$@" "$_asset" 2>&1)
    if [ $? -eq 0 ]; then
        no "$_what: the gate accepted an archive it must reject"
    else
        case $_out in
            *"[$_tag]"*) ok "$_what" ;;
            *)
                no "$_what: rejected, but not by [$_tag]"
                show_out "$_out"
                ;;
        esac
    fi
}

expect_fail_diag() { # what, asset, [gate option...]
    _what=$1
    _asset=$2
    shift 2
    _out=$(sh "$gate" "$@" "$_asset" 2>&1)
    if [ $? -eq 0 ]; then
        no "$_what: the gate accepted an archive it must reject"
    elif printf '%s\n' "$_out" | grep -qE '^FAIL .*\[manifest\].*is not a regular file'; then
        ok "$_what"
    else
        no "$_what: rejected, but no FAIL line names [manifest] and is not a regular file"
        show_out "$_out"
    fi
}

# expect_fail_manifest_msg WHAT ASSET ERE [gate options...] -- fail closed under [manifest] with a
# diagnostic matching ERE.
expect_fail_manifest_msg() {
    _what=$1
    _asset=$2
    _re=$3
    shift 3
    _out=$(sh "$gate" "$@" "$_asset" 2>&1)
    if [ $? -eq 0 ]; then
        no "$_what: the gate accepted an archive it must reject"
    elif printf '%s\n' "$_out" | grep -qE "^FAIL .*\\[manifest\\].*$_re"; then
        ok "$_what"
    else
        no "$_what: rejected, but no FAIL line names [manifest] and $_re"
        show_out "$_out"
    fi
}

expect_fail_leading_dash() { # what, asset, [gate option...]
    _what=$1
    _asset=$2
    shift 2
    _out=$(sh "$gate" "$@" "$_asset" 2>&1)
    if [ $? -eq 0 ]; then
        no "$_what: the gate accepted an archive it must reject"
    elif printf '%s\n' "$_out" | grep -qE '^FAIL .*\[manifest\].*leading-dash'; then
        ok "$_what"
    else
        no "$_what: rejected, but no FAIL line names [manifest] and leading-dash"
        show_out "$_out"
    fi
}

expect_spoofed_eocd() { # what
    _what=$1
    _spoof_rc=0
    _spoof_out=$(sh "$gate" "winsymeocd/$compiler_zip" 2>&1) || _spoof_rc=$?
    if [ "$_spoof_rc" -eq 0 ]; then
        no "the gate accepted a zip with a spoofed trailing EOCD"
    else
        case $_spoof_out in
            *HOST_SYMLINK_LEAK_TAR*|*"[leak]"*) no "a zip with a spoofed trailing EOCD leaked its target contents" ;;
            *)
                if printf '%s\n' "$_spoof_out" | grep -qE '^FAIL .*\[manifest\]'; then
                    ok "$_what"
                else
                    no "the gate did not fail a spoofed trailing EOCD under [manifest]"
                    show_out "$_spoof_out"
                fi
                ;;
        esac
    fi
}

# The controls are worthless if the fixtures themselves lack the defect.
_vex=$(objdump -d bgrep-v3 | awk '{ n = split($0, p, "\t"); if (n > 1 && p[n] ~ /^v[a-z]/) c++ } END { print c + 0 }')
if [ "$_vex" -gt 0 ]; then
    ok "fixture bgrep-v3 carries $_vex VEX instruction(s), so the baseline control has something to catch"
else
    no "fixture bgrep-v3 carries no VEX instructions; gcc did not vectorise, the baseline control proves nothing"
fi
if readelf -d bgrep-relr | grep -q '(RELR)'; then
    ok "fixture bgrep-relr carries DT_RELR"
else
    no "fixture bgrep-relr carries no DT_RELR; the linker ignored -z pack-relative-relocs"
fi
if readelf -n bgrep-v3 | grep -q 'x86-64-v3'; then
    ok "fixture bgrep-v3 declares x86-64-v3"
else
    no "fixture bgrep-v3 does not declare x86-64-v3; the linker ignored -z x86-64-v3"
fi
if grep -q "$bench_cmd" leakdoc/README.md; then
    ok "fixture leakdoc/README.md names the unreleased tool"
else
    no "fixture leakdoc/README.md names no unreleased tool; the doc-leak control proves nothing"
fi

# ---- Windows fixtures: real PE32+ files linked by clang + lld-link ----
pe_ok=0
msvc_ok=0
zlib_ok=0
arm64_pe_ok=0
arm64_mingw_ok=0
if command -v clang >/dev/null 2>&1 && command -v lld-link >/dev/null 2>&1 && command -v unzip >/dev/null 2>&1; then
    mkdir -p win
    if clang --target=x86_64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
        -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win.c -o win/bgrep.exe 2>win/err; then
        pe_ok=1
    fi
    if [ "$pe_ok" = 1 ]; then
        cp LICENSE win/LICENSE
        cp README.md win/README.md
        cp THIRD-PARTY-NOTICES.md win/THIRD-PARTY-NOTICES.md
        cp NOTICE win/NOTICE
        mkzip "$work/wingood/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE

        cat > win-v3.c <<'C'
int main(void) {
    __asm__ volatile ("vpxor %ymm0, %ymm0, %ymm0; vzeroupper");
    return 0;
}
C
        cat > win-movbe.c <<'C'
int main(void) {
    unsigned long long x = 0, y = 0;
    __asm__ volatile ("movbe %1, %0" : "=r"(y) : "m"(x));
    return (int)y;
}
C
        cat > win-popcnt.c <<'C'
int main(void) {
    unsigned long long x = 7, y = 0;
    __asm__ volatile ("popcnt %1, %0" : "=r"(y) : "r"(x));
    return (int)y;
}
C
        win_v3_ok=0
        if clang --target=x86_64-pc-windows-msvc -O2 -march=x86-64-v3 -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win-v3.c -o win/bgrep-v3.exe 2>win/v3.err && \
            clang --target=x86_64-pc-windows-msvc -O2 -march=x86-64 -mmovbe -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win-movbe.c -o win/bgrep-movbe.exe 2>>win/v3.err && \
            clang --target=x86_64-pc-windows-msvc -O2 -march=x86-64 -mpopcnt -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win-popcnt.c -o win/bgrep-popcnt.exe 2>>win/v3.err; then
            win_v3_ok=1
        fi
        compiler_zip=blood-0.0.3-windows-x86_64.zip
        mkzip "$work/wincompiler/$compiler_zip" bin/blood.exe=win/bgrep.exe bin/bdev.exe=win/bgrep.exe \
            LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
        if [ "$win_v3_ok" = 1 ]; then
            mkzip "$work/wingood-v3/$win_asset" bgrep.exe=win/bgrep-v3.exe LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            mkzip "$work/wincompiler-v3-blood/$compiler_zip" bin/blood.exe=win/bgrep-v3.exe bin/bdev.exe=win/bgrep.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            mkzip "$work/wincompiler-v3-bdev/$compiler_zip" bin/blood.exe=win/bgrep.exe bin/bdev.exe=win/bgrep-v3.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            mkzip "$work/wincompiler-movbe/$compiler_zip" bin/blood.exe=win/bgrep-movbe.exe bin/bdev.exe=win/bgrep.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            mkzip "$work/wincompiler-popcnt/$compiler_zip" bin/blood.exe=win/bgrep-popcnt.exe bin/bdev.exe=win/bgrep.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
        fi
        mkzip "$work/winnobdev/$compiler_zip" bin/blood.exe=win/bgrep.exe \
            LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE

        # Windows-native compiler zips (FAT origin, external_attr 0) with a matching and a
        # mismatched README ver= pin; unzip -Zl lists their mode as `?` from a non-unix host.
        mkdir -p winfatok
        cp win/bgrep.exe winfatok/blood.exe
        cp win/bgrep.exe winfatok/bdev.exe
        cp LICENSE winfatok/LICENSE
        cp NOTICE winfatok/UNICODE-LICENSE.txt
        cp THIRD-PARTY-NOTICES.md winfatok/THIRD-PARTY-NOTICES.md
        printf 'ver=0.0.3\n' > winfatok/README.md
        mkzip_fat "$work/winfatok/$compiler_zip" bin/blood.exe=winfatok/blood.exe \
            bin/bdev.exe=winfatok/bdev.exe LICENSE=winfatok/LICENSE README.md=winfatok/README.md \
            THIRD-PARTY-NOTICES.md=winfatok/THIRD-PARTY-NOTICES.md \
            UNICODE-LICENSE.txt=winfatok/UNICODE-LICENSE.txt
        cp -R winfatok winfatbad
        printf 'ver=0.0.2\n' > winfatbad/README.md
        mkzip_fat "$work/winfatbad/$compiler_zip" bin/blood.exe=winfatbad/blood.exe \
            bin/bdev.exe=winfatbad/bdev.exe LICENSE=winfatbad/LICENSE README.md=winfatbad/README.md \
            THIRD-PARTY-NOTICES.md=winfatbad/THIRD-PARTY-NOTICES.md \
            UNICODE-LICENSE.txt=winfatbad/UNICODE-LICENSE.txt

        # Windows compiler zips with a unix symlink entry pointing at an external file.
        printf '%s' "$work/host-secret.txt" > "$work/win-sym-target.txt"
        printf '%s' "$work/host-clean.txt" > "$work/win-clean-target.txt"
        mkzip "$work/winsym/$compiler_zip" bin/blood.exe=win/bgrep.exe \
            bin/bdev.exe=win/bgrep.exe LICENSE=win/LICENSE README.md=win/README.md \
            THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md \
            UNICODE-LICENSE.txt=win/NOTICE sym:share/blood/skill/.version="$work/win-sym-target.txt"
        mkzip "$work/winsigsym/$compiler_zip" bin/blood.exe=win/bgrep.exe \
            bin/bdev.exe=win/bgrep.exe LICENSE=win/LICENSE README.md=win/README.md \
            THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md \
            UNICODE-LICENSE.txt=win/NOTICE sym:share/blood/skill/std.sig="$work/win-clean-target.txt"
        # A host-OS-30 (AtheOS) symlink entry: bsdtar ignores its Unix mode nibble, unzip honors it.
        mkzip "$work/winsymos/$compiler_zip" bin/blood.exe=win/bgrep.exe \
            bin/bdev.exe=win/bgrep.exe LICENSE=win/LICENSE README.md=win/README.md \
            THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md \
            UNICODE-LICENSE.txt=win/NOTICE sym30:share/blood/skill/.version="$work/win-sym-target.txt"
        # A trailing fake EOCD (disk 1, zero entries) hidden inside the real EOCD's comment: a
        # naive backwards scan latches onto the spoofed header instead of the real central directory.
        mkdir -p winsymeocd
        _symos_size=$(wc -c < "$work/winsymos/$compiler_zip" | tr -d ' ')
        {
            head -c $((_symos_size - 2)) "$work/winsymos/$compiler_zip"
            b16 22
            printf 'PK\005\006'
            b16 1
            b16 0
            b16 0
            b16 0
            b32 0
            b32 0
            b16 0
        } > "$work/winsymeocd/$compiler_zip"

        if file -b win/bgrep.exe | grep -q 'PE32+ executable.*(console).*x86-64'; then
            ok "fixture win/bgrep.exe is a PE32+ x86-64 executable"
        else
            no "fixture win/bgrep.exe is not PE32+ x86-64: $(file -b win/bgrep.exe)"
        fi

        # a PE that imports libwinpthread-1.dll, the MinGW runtime a Windows asset must not need
        printf 'LIBRARY libwinpthread-1.dll\nEXPORTS\n  pthread_mutex_init\n' > win/winpthread.def
        lld-link /lib /def:win/winpthread.def /out:win/winpthread.lib /machine:x64 2>/dev/null
        printf 'void pthread_mutex_init(void);\nint main(void) { pthread_mutex_init(); return 0; }\n' > win/mingw.c
        if clang --target=x86_64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win/mingw.c win/winpthread.lib \
            -o win/mingw.exe 2>>win/err; then
            mkdir -p winmingw
            cp win/mingw.exe winmingw/bgrep.exe
            cp LICENSE winmingw/LICENSE
            cp README.md winmingw/README.md
            cp THIRD-PARTY-NOTICES.md winmingw/THIRD-PARTY-NOTICES.md
            cp NOTICE winmingw/NOTICE
            mkzip "$work/winmingw/$win_asset" bgrep.exe=winmingw/bgrep.exe LICENSE=winmingw/LICENSE \
                README.md=winmingw/README.md THIRD-PARTY-NOTICES.md=winmingw/THIRD-PARTY-NOTICES.md \
                NOTICE=winmingw/NOTICE
            if objdump -p win/mingw.exe 2>/dev/null | grep -qi 'DLL Name: libwinpthread-1.dll'; then
                ok "fixture win/mingw.exe imports libwinpthread-1.dll"
            else
                no "fixture win/mingw.exe imports no libwinpthread-1.dll; the DLL control proves nothing"
            fi
        else
            pe_ok=2
        fi

        # a PE importing the other three DLL families the Windows release workflow denies —
        # zlib1, mingwm, libc++ — so this gate's deny list is pinned 1-to-1 with that workflow
        printf 'LIBRARY zlib1.dll\nEXPORTS\n  inflate\n' > win/zlib1.def
        printf 'LIBRARY mingwm10.dll\nEXPORTS\n  mingwm_export\n' > win/mingwm.def
        printf 'LIBRARY libc++.dll\nEXPORTS\n  _ZdlPv\n' > win/libcxx.def
        lld-link /lib /def:win/zlib1.def /out:win/zlib1.lib /machine:x64 2>>win/err
        lld-link /lib /def:win/mingwm.def /out:win/mingwm.lib /machine:x64 2>>win/err
        lld-link /lib /def:win/libcxx.def /out:win/libcxx.lib /machine:x64 2>>win/err
        printf 'void inflate(void);\nvoid mingwm_export(void);\nvoid _ZdlPv(void);\n' > win/zlib.c
        printf 'int main(void) { inflate(); mingwm_export(); _ZdlPv(); return 0; }\n' >> win/zlib.c
        if clang --target=x86_64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win/zlib.c \
            win/zlib1.lib win/mingwm.lib win/libcxx.lib -o win/zlib.exe 2>>win/err; then
            mkdir -p winzlib
            cp win/zlib.exe winzlib/bgrep.exe
            cp LICENSE winzlib/LICENSE
            cp README.md winzlib/README.md
            cp THIRD-PARTY-NOTICES.md winzlib/THIRD-PARTY-NOTICES.md
            cp NOTICE winzlib/NOTICE
            mkzip "$work/winzlib/$win_asset" bgrep.exe=winzlib/bgrep.exe LICENSE=winzlib/LICENSE \
                README.md=winzlib/README.md THIRD-PARTY-NOTICES.md=winzlib/THIRD-PARTY-NOTICES.md \
                NOTICE=winzlib/NOTICE
            if objdump -p win/zlib.exe 2>/dev/null | grep -qi 'DLL Name: zlib1.dll'; then
                ok "fixture win/zlib.exe imports zlib1.dll, mingwm10.dll and libc++.dll"
                zlib_ok=1
            else
                no "fixture win/zlib.exe imports no zlib1.dll; the DLL deny-list control proves nothing"
            fi
        fi

        # a 32-bit PE: correct MZ, wrong machine, so it must never ship as windows-x86_64
        mkdir -p win32
        if clang --target=i686-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win.c -o win32/bgrep.exe 2>/dev/null; then
            mkzip "$work/winbadbdev/$compiler_zip" bin/blood.exe=win/bgrep.exe bin/bdev.exe=win32/bgrep.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            cp LICENSE win32/LICENSE
            cp README.md win32/README.md
            cp THIRD-PARTY-NOTICES.md win32/THIRD-PARTY-NOTICES.md
            cp NOTICE win32/NOTICE
            mkzip "$work/win32/$win_asset" bgrep.exe=win32/bgrep.exe LICENSE=win32/LICENSE \
                README.md=win32/README.md THIRD-PARTY-NOTICES.md=win32/THIRD-PARTY-NOTICES.md \
                NOTICE=win32/NOTICE
        else
            pe_ok=2
        fi

        # a PE that imports the MSVC runtime and the api-ms-win CRT shims. They ship with every
        # Windows since 10, so needing them is not a MinGW/MSYS dependency: this one must pass.
        printf 'LIBRARY VCRUNTIME140.dll\nEXPORTS\n  __CxxFrameHandler\n' > win/vcruntime.def
        lld-link /lib /def:win/vcruntime.def /out:win/vcruntime140.lib /machine:x64 2>>win/err
        printf 'LIBRARY api-ms-win-crt-runtime-l1-1-0.dll\nEXPORTS\n  _initterm\n' > win/apicrt.def
        lld-link /lib /def:win/apicrt.def /out:win/apicrt.lib /machine:x64 2>>win/err
        printf 'void __CxxFrameHandler(void);\nvoid _initterm(void);\n' > win/msvc.c
        printf 'int main(void) { __CxxFrameHandler(); _initterm(); return 0; }\n' >> win/msvc.c
        if clang --target=x86_64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win/msvc.c \
            win/vcruntime140.lib win/apicrt.lib -o win/msvc.exe 2>>win/err; then
            if objdump -p win/msvc.exe 2>/dev/null | grep -qi 'DLL Name: VCRUNTIME140.dll' &&
                objdump -p win/msvc.exe 2>/dev/null | grep -qi 'DLL Name: api-ms-win-crt-runtime-l1-1-0.dll'; then
                msvc_ok=1
            else
                no "fixture win/msvc.exe imports no VCRUNTIME140.dll + api-ms-win-crt-runtime-l1-1-0.dll; the MSVC allowlist control proves nothing"
            fi
            mkdir -p winmsvc
            cp win/msvc.exe winmsvc/bgrep.exe
            cp LICENSE winmsvc/LICENSE
            cp README.md winmsvc/README.md
            cp THIRD-PARTY-NOTICES.md winmsvc/THIRD-PARTY-NOTICES.md
            cp NOTICE winmsvc/NOTICE
            mkzip "$work/winmsvc/$win_asset" bgrep.exe=winmsvc/bgrep.exe LICENSE=winmsvc/LICENSE \
                README.md=winmsvc/README.md THIRD-PARTY-NOTICES.md=winmsvc/THIRD-PARTY-NOTICES.md \
                NOTICE=winmsvc/NOTICE
        else
            pe_ok=2
        fi

        # the executable one directory down: install-<tool>.ps1 extracts from the archive root
        mkdir -p winnest/bin
        cp win/bgrep.exe winnest/bin/bgrep.exe
        cp LICENSE winnest/LICENSE
        cp README.md winnest/README.md
        cp THIRD-PARTY-NOTICES.md winnest/THIRD-PARTY-NOTICES.md
        cp NOTICE winnest/NOTICE
        mkzip "$work/winnest/$win_asset" bin/bgrep.exe=winnest/bin/bgrep.exe LICENSE=winnest/LICENSE \
            README.md=winnest/README.md THIRD-PARTY-NOTICES.md=winnest/THIRD-PARTY-NOTICES.md \
            NOTICE=winnest/NOTICE

        # no LICENSE inside the zip
        mkdir -p winnolic
        cp win/bgrep.exe winnolic/bgrep.exe
        cp README.md winnolic/README.md
        cp THIRD-PARTY-NOTICES.md winnolic/THIRD-PARTY-NOTICES.md
        cp NOTICE winnolic/NOTICE
        mkzip "$work/winnolic/$win_asset" bgrep.exe=winnolic/bgrep.exe README.md=winnolic/README.md \
            THIRD-PARTY-NOTICES.md=winnolic/THIRD-PARTY-NOTICES.md NOTICE=winnolic/NOTICE

        # no THIRD-PARTY-NOTICES.md inside the zip
        mkdir -p winnotp
        cp win/bgrep.exe winnotp/bgrep.exe
        cp LICENSE winnotp/LICENSE
        cp README.md winnotp/README.md
        cp NOTICE winnotp/NOTICE
        mkzip "$work/winnotp/$win_asset" bgrep.exe=winnotp/bgrep.exe LICENSE=winnotp/LICENSE \
            README.md=winnotp/README.md NOTICE=winnotp/NOTICE

        # a README naming the private repository, inside the Windows asset this time
        mkdir -p winleaky
        cp win/bgrep.exe winleaky/bgrep.exe
        cp LICENSE winleaky/LICENSE
        cp THIRD-PARTY-NOTICES.md winleaky/THIRD-PARTY-NOTICES.md
        cp NOTICE winleaky/NOTICE
        printf 'Source: %s\n' "$repo_other" > winleaky/README.md
        mkzip "$work/winleaky/$win_asset" bgrep.exe=winleaky/bgrep.exe LICENSE=winleaky/LICENSE \
            README.md=winleaky/README.md THIRD-PARTY-NOTICES.md=winleaky/THIRD-PARTY-NOTICES.md \
            NOTICE=winleaky/NOTICE

        printf 'Source: %s\n' "$repo_other" > win-evil.md
        printf 'Clean doc\n' > win-clean.md
        mkzip_fat "$work/winzipdash/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            '-x=win-clean.md' '-x evil.md=win-clean.md' 'evil.md=win-evil.md'
        mkzip_fat "$work/winzipspaceleak/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            'my doc.md=win-evil.md'
        mkzip_fat "$work/winzipspaceok/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            'my doc.md=win-clean.md'
        mkzip_fat "$work/winzipglobleak/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            '*.md=win-evil.md'
        mkzip_fat "$work/winzipbrackleak/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            '[1].md=win-evil.md' '1.md=win-clean.md'

        mkzip "$work/winlfhname/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            'lfhname:bgrep.exe:extra.txt=win-clean.md'
        mkzip "$work/winlfhenc/$win_asset" bgrep.exe=win/bgrep.exe LICENSE=win/LICENSE \
            README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE \
            'lfhenc:extra.txt=win-clean.md'

        # an ARM64 PE32+ fixture (COFF machine 0xAA64) for windows-arm64 parity and cross-arch guards
        if clang --target=aarch64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
            -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win.c -o win/bgrep-arm64.exe 2>>win/err; then
            arm64_pe_ok=1
            compiler_arm64_zip=blood-0.0.3-windows-arm64.zip
            mkzip "$work/winarm64good/$win_arm64_asset" bgrep.exe=win/bgrep-arm64.exe LICENSE=win/LICENSE \
                README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            mkzip "$work/winarm64alias/bgrep-0.0.0-win-arm64.zip" bgrep.exe=win/bgrep-arm64.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            mkzip "$work/winarm64plain/bgrep.zip" bgrep.exe=win/bgrep-arm64.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            mkzip "$work/winarm64compiler/$compiler_arm64_zip" bin/blood.exe=win/bgrep-arm64.exe \
                bin/bdev.exe=win/bgrep-arm64.exe LICENSE=win/LICENSE README.md=win/README.md \
                THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            mkzip "$work/winarm64badbdev/$compiler_arm64_zip" bin/blood.exe=win/bgrep-arm64.exe \
                bin/bdev.exe=win/bgrep.exe LICENSE=win/LICENSE README.md=win/README.md \
                THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt=win/NOTICE
            mkzip "$work/winarm64asx64/$win_asset" bgrep.exe=win/bgrep-arm64.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            mkzip "$work/winx64asarm64/$win_arm64_asset" bgrep.exe=win/bgrep.exe \
                LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
            if file -b win/bgrep-arm64.exe | grep -Eq 'PE32\+ executable.*(console).*(Aarch64|AArch64|aarch64|ARM64)'; then
                ok "fixture win/bgrep-arm64.exe is a PE32+ ARM64 executable"
            else
                no "fixture win/bgrep-arm64.exe is not PE32+ ARM64: $(file -b win/bgrep-arm64.exe)"
            fi
            if lld-link /lib /def:win/winpthread.def /out:win/winpthread-arm64.lib /machine:arm64 2>>win/err &&
                clang --target=aarch64-pc-windows-msvc -fuse-ld=lld-link -nostdlib \
                    -Wl,/entry:main -Wl,/subsystem:console -Wl,/nodefaultlib win/mingw.c \
                    win/winpthread-arm64.lib -o win/mingw-arm64.exe 2>>win/err; then
                _arm64_has_imp=0
                if command -v llvm-readobj >/dev/null 2>&1; then
                    llvm-readobj --coff-imports win/mingw-arm64.exe 2>/dev/null | grep -qi 'Name: libwinpthread-1.dll' && _arm64_has_imp=1
                elif command -v llvm-objdump >/dev/null 2>&1; then
                    llvm-objdump -p win/mingw-arm64.exe 2>/dev/null | grep -qi 'DLL Name: libwinpthread-1.dll' && _arm64_has_imp=1
                elif command -v aarch64-linux-gnu-objdump >/dev/null 2>&1; then
                    aarch64-linux-gnu-objdump -p win/mingw-arm64.exe 2>/dev/null | grep -qi 'DLL Name: libwinpthread-1.dll' && _arm64_has_imp=1
                elif objdump -i 2>/dev/null | grep -q 'pei-aarch64'; then
                    objdump -p win/mingw-arm64.exe 2>/dev/null | grep -qi 'DLL Name: libwinpthread-1.dll' && _arm64_has_imp=1
                fi
                if [ "$_arm64_has_imp" = 1 ]; then
                    arm64_mingw_ok=1
                    mkzip "$work/winarm64mingw/$win_arm64_asset" bgrep.exe=win/mingw-arm64.exe \
                        LICENSE=win/LICENSE README.md=win/README.md THIRD-PARTY-NOTICES.md=win/THIRD-PARTY-NOTICES.md NOTICE=win/NOTICE
                    ok "fixture win/mingw-arm64.exe imports libwinpthread-1.dll"
                fi
            fi
        fi
    fi
else
    skipped "no clang + lld-link + unzip, so the Windows .zip controls were not built"
fi

printf '\ncontrols:\n'
expect_ok "clean linux-x86_64 (v3) tarball passes" "good/$asset"
expect_ok "--max-glibc 2.34 accepts the clean fixture" "good/$asset" --max-glibc 2.34
expect_fail "--max-glibc below the fixture max fails closed" "good/$asset" glibc --max-glibc 2.2
expect_ok "clean linux-x86_64-baseline tarball passes" "base/$baseline_asset"
expect_fail "ownership 1000/1000 fails" "owner/$asset" owner
expect_fail "a tarball with no LICENSE fails" "nolic/$asset" manifest
expect_fail "a tarball with no THIRD-PARTY-NOTICES.md fails" "notp/$asset" manifest
expect_fail "DT_RELR in an asset fails" "relr/$asset" relr
expect_fail "a dynamic ELF with no GLIBC version needs fails closed" "nover/$asset" glibc
real_readelf=$(command -v readelf)
mkdir -p fakebin
cat > fakebin/readelf <<'READELF'
#!/bin/sh
case " $* " in
    *" -l "*)
        if [ "${FAIL_READELF_L:-0}" = 1 ]; then
            [ "${SILENT_READELF_L:-0}" = 1 ] || printf 'boom: readelf -l failed\n' >&2
            exit 1
        fi
        exec "$REAL_READELF" "$@"
        ;;
    *" -n "*)
        if [ "${FAIL_READELF_N:-0}" = 1 ]; then
            [ "${SILENT_READELF_N:-0}" = 1 ] || printf 'boom: readelf -n failed\n' >&2
            exit 1
        fi
        exec "$REAL_READELF" "$@"
        ;;
    *" -V "*)
        [ "${SILENT_READELF_FAILURE:-0}" != 1 ] || exit 1
        "$REAL_READELF" "$@" || exit $?
        if [ "${FAIL_READELF_N:-0}" = 1 ]; then
            exit 0
        fi
        if [ -n "${FAKE_BDEV_GLIBC:-}" ]; then
            case " $* " in
                */blood-dev" "*) printf '  0x0010:   Name: GLIBC_%s  Flags: none  Version: 4\n' "$FAKE_BDEV_GLIBC" ;;
            esac
        else
            printf '  0x0010:   Name: GLIBC_ABI_DT_RELR  Flags: none  Version: 4\n'
        fi
        ;;
    *) exec "$REAL_READELF" "$@" ;;
esac
READELF
chmod 0755 fakebin/readelf
saved_path=$PATH
REAL_READELF=$real_readelf
export REAL_READELF
PATH="$work/fakebin:$PATH"
export PATH
expect_fail "a GLIBC_ABI_DT_RELR version need fails even without a DT_RELR tag" "good/$asset" relr
export SILENT_READELF_FAILURE=1
expect_fail "readelf -V failing without stderr fails closed" "good/$asset" glibc
unset SILENT_READELF_FAILURE
export FAIL_READELF_L=1
_rel_rc=0
_rel_out=$(sh "$gate" "good/$asset" 2>&1) || _rel_rc=$?
case $_rel_out in
    *"[interp] "*"-l failed on it: boom: readelf -l failed"*)
        case $_rel_out in
            *"statically linked"*) no "a failing readelf -l still printed statically linked" ;;
            *) [ "$_rel_rc" -ne 0 ] && ok "readelf -l failure fails closed on interp" || no "a failing readelf -l exited 0" ;;
        esac
        ;;
    *) no "a failing readelf -l did not report [interp] failure"; show_out "$_rel_out" ;;
esac
export SILENT_READELF_L=1
expect_fail "readelf -l failing without stderr fails closed" "good/$asset" interp
unset FAIL_READELF_L SILENT_READELF_L
export FAIL_READELF_N=1
_ren_rc=0
_ren_out=$(sh "$gate" "base/$baseline_asset" 2>&1) || _ren_rc=$?
case $_ren_out in
    *"[isa] "*"-n failed on it: boom: readelf -n failed"*)
        [ "$_ren_rc" -ne 0 ] && ok "readelf -n failure on -baseline fails closed on isa" || no "a failing readelf -n on -baseline exited 0"
        ;;
    *) no "a failing readelf -n on -baseline did not report [isa] failure"; show_out "$_ren_out" ;;
esac
export SILENT_READELF_N=1
expect_fail "readelf -n failing without stderr on -baseline fails closed" "base/$baseline_asset" isa
unset FAIL_READELF_N SILENT_READELF_N
export FAKE_BDEV_GLIBC=2.99
expect_fail "a compiler tarball whose blood-dev exceeds --max-glibc fails closed" "compgood/$compiler_tar" glibc --max-glibc 2.34
unset FAKE_BDEV_GLIBC
PATH=$saved_path
export PATH
mkdir -p faketar
cat > faketar/tar <<'TAR'
#!/bin/sh
case " $* " in
    *" -xf "*)
        [ -z "${FAKETAR_LOG:-}" ] || printf '%s\n' "$*" >> "$FAKETAR_LOG"
        if [ -n "${FAKETAR_FAIL_FIRST:-}" ]; then
            case " $* " in
                *" -T "*)
                    printf 'boom: fake tar -T failed\n' >&2
                    exit 1
                    ;;
            esac
        fi
        "$REAL_TAR" "$@" || exit $?
        if [ -n "${FAKETAR_DROP_DOC:-}" ]; then
            _dest=
            _prev=
            for _a in "$@"; do
                if [ "$_prev" = "-C" ]; then _dest=$_a; fi
                _prev=$_a
            done
            if [ -n "$_dest" ]; then
                rm -f -- "$_dest/${FAKETAR_DROP_DOC#./}"
            fi
        fi
        exit 0
        ;;
esac
exec "$REAL_TAR" "$@"
TAR
chmod 0755 faketar/tar
REAL_TAR=$(command -v tar)
export REAL_TAR
FAKETAR_LOG=$work/faketar/args.log
export FAKETAR_LOG
PATH="$work/faketar:$saved_path"
export PATH
: > "$FAKETAR_LOG"
expect_ok "a tarball with an extra clean doc passes under a GNU tar wrapper" "extradoclean/$asset"
if grep -q -e '--verbatim-files-from' "$FAKETAR_LOG" && grep -q -e '--no-wildcards' "$FAKETAR_LOG"; then
    ok "GNU tar -xf receives --verbatim-files-from and --no-wildcards"
else
    no "GNU tar -xf did not receive --verbatim-files-from and --no-wildcards"
fi
export FAKETAR_DROP_DOC=extra.md
_fdrop_rc=0
_fdrop_out=$(sh "$gate" "extradoclean/$asset" 2>&1) || _fdrop_rc=$?
unset FAKETAR_DROP_DOC
if printf '%s\n' "$_fdrop_out" | grep -qE '^ok +.*\[leak\]'; then
    no "a dropped extra doc still printed ok for [leak]"
else
    if [ "$_fdrop_rc" -ne 0 ] && printf '%s\n' "$_fdrop_out" | grep -qE '^FAIL .*\[manifest\].*was not extracted at its expected path'; then
        ok "a dropped extra doc fails manifest as not extracted"
    else
        no "a dropped extra doc did not fail manifest as not extracted"
        show_out "$_fdrop_out"
    fi
fi
: > "$FAKETAR_LOG"
export FAKETAR_FAIL_FIRST=1
_ffail_rc=0
_ffail_out=$(sh "$gate" "compgood/$compiler_tar" --max-glibc 2.34 2>&1) || _ffail_rc=$?
unset FAKETAR_FAIL_FIRST
if [ "$_ffail_rc" -eq 0 ]; then
    no "the gate accepted a compiler tarball whose tar -xf failed"
else
    case $_ffail_out in
        *"blood-dev"*) no "a failed tar -xf kept going and named blood-dev" ;;
        *)
            if printf '%s\n' "$_ffail_out" | grep -qE '^FAIL .*\[manifest\].*cannot unpack .*boom: fake tar -T failed'; then
                ok "a failed first tar -xf fails manifest"
            else
                no "a failed first tar -xf did not fail manifest on the injected -T failure"
                show_out "$_ffail_out"
            fi
            ;;
    esac
fi
_fx_count=$(grep -c -e ' -T ' "$FAKETAR_LOG" || :)
if [ "$_fx_count" = 1 ] && grep -q -e '/x-blood ' "$FAKETAR_LOG" && ! grep -q -e 'x-blood-dev' "$FAKETAR_LOG"; then
    ok "a failed first tar -xf stops after one extraction"
else
    no "a failed first tar -xf ran $_fx_count -T extraction(s) or extracted an unexpected member"
fi
PATH=$saved_path
export PATH
mkdir -p fakefind
cat > fakefind/find <<'FIND'
#!/bin/sh
if [ "${SILENT_FIND_FAILURE:-0}" != 1 ]; then
    printf 'boom: find denied\n' >&2
fi
exit 1
FIND
chmod 0755 fakefind/find
PATH="$work/fakefind:$saved_path"
export PATH
_find_rc=0
_find_out=$(sh "$gate" "good/$asset" 2>&1) || _find_rc=$?
case $_find_out in
    *"[leak] find cannot list docs: boom: find denied"*)
        case $_find_out in
            *"docs name no unreleased tooling"*) no "a failing find still printed ok for doc-leak scan" ;;
            *) [ "$_find_rc" -ne 0 ] && ok "a failing find fails closed on the doc-leak scan" || no "a failing find exited 0" ;;
        esac
        ;;
    *) no "a failing find did not report [leak] find cannot list docs"; show_out "$_find_out" ;;
esac
SILENT_FIND_FAILURE=1
export SILENT_FIND_FAILURE
expect_fail "a silent find failure fails closed on the doc-leak scan" "good/$asset" leak
unset SILENT_FIND_FAILURE
mkdir -p fakesed
cat > fakesed/sed <<'SED'
#!/bin/sh
case " $* " in
    *"homebrew-tap"*)
        printf 'boom: sed failed\n' >&2
        exit 1
        ;;
esac
exec "$REAL_SED" "$@"
SED
chmod 0755 fakesed/sed
REAL_SED=$(command -v sed)
export REAL_SED
PATH="$work/fakesed:$saved_path"
export PATH
_sed_rc=0
_sed_out=$(sh "$gate" "good/$asset" 2>&1) || _sed_rc=$?
case $_sed_out in
    *"[leak] cannot read "*"boom: sed failed"*)
        case $_sed_out in
            *"docs name no unreleased tooling"* | *"no private reference"*) no "a failing sed still printed ok for leak scan" ;;
            *) [ "$_sed_rc" -ne 0 ] && ok "a failing public_repos_blank fails closed on leak scans" || no "a failing sed exited 0" ;;
        esac
        ;;
    *) no "a failing public_repos_blank did not report [leak] cannot read"; show_out "$_sed_out" ;;
esac
unset REAL_SED
mkdir -p fakestrings
cat > fakestrings/strings <<'STRINGS'
#!/bin/sh
printf 'boom: strings failed\n' >&2
exit 1
STRINGS
chmod 0755 fakestrings/strings
PATH="$work/fakestrings:$saved_path"
export PATH
_str_rc=0
_str_out=$(sh "$gate" "good/$asset" 2>&1) || _str_rc=$?
case $_str_out in
    *"[leak] strings cannot scan "*"boom: strings failed"*)
        case $_str_out in
            *"no private reference"*) no "a failing strings still printed ok for leak scan" ;;
            *) [ "$_str_rc" -ne 0 ] && ok "a failing strings fails closed on check_leak" || no "a failing strings exited 0" ;;
        esac
        ;;
    *) no "a failing strings did not report [leak] strings cannot scan"; show_out "$_str_out" ;;
esac
REAL_GREP=$(PATH=$saved_path command -v grep)
export REAL_GREP
mkdir -p fakegrep
cat > fakegrep/grep <<'GREP'
#!/bin/sh
case " $* " in
    *" -aiEn "*)
        printf 'boom: grep failed\n' >&2
        exit 2
        ;;
esac
exec "$REAL_GREP" "$@"
GREP
chmod 0755 fakegrep/grep
PATH="$work/fakegrep:$saved_path"
export PATH
_grp_rc=0
_grp_out=$(sh "$gate" "good/$asset" 2>&1) || _grp_rc=$?
case $_grp_out in
    *"[leak] grep cannot scan "*"boom: grep failed"*)
        case $_grp_out in
            *"no private reference"*) no "a failing grep still printed ok for leak scan" ;;
            *) [ "$_grp_rc" -ne 0 ] && ok "grep exit 2 fails closed on check_leak" || no "a failing grep exited 0" ;;
        esac
        ;;
    *) no "a failing grep did not report [leak] grep cannot scan"; show_out "$_grp_out" ;;
esac
unset REAL_GREP
PATH=$saved_path
export PATH
expect_fail "VEX code in a -baseline asset fails" "baseline/$baseline_asset" isa
expect_ok "rep bsf (tzcnt) in a -baseline asset passes" "baselinetz/$baseline_asset"
expect_fail "x86-64 code named linux-arm64 fails" "arm/$arm_asset" arch
expect_fail "tarball tagged windows-arm64 fails target check" "good/$asset" target --target windows-arm64
expect_fail "tarball tagged windows-aarch64 alias fails target check" "good/$asset" target --target windows-aarch64
expect_fail "tarball tagged win-arm64 alias fails target check" "good/$asset" target --target win-arm64
expect_fail "an AppleDouble sidecar fails" "ad/$asset" manifest
expect_fail "a README naming a private repo fails" "leaky/$asset" leak
expect_fail "a mixed-case private repo fails" "leakcase/$asset" leak
expect_fail "a README naming any other org repository fails" "releaseleak/$asset" leak
expect_fail "a README naming a near miss of the public tap fails" "tapnear/$asset" leak
expect_fail "a README naming a tailnet host fails" "tailleak/$asset" leak
expect_fail "a README naming /Users/Alice fails closed" "homecase/$asset" leak
expect_fail "a private path in an extra text doc fails" "extradoc/$asset" leak
expect_fail "a private path in THIRD-PARTY-NOTICES.md fails" "tpnleak/$asset" leak
_tartout_rc=0
_tartout_out=$(sh "$gate" "tartout/$asset" 2>&1) || _tartout_rc=$?
if printf '%s\n' "$_tartout_out" | grep -q 'SECRET_TAR_T_INJECTION'; then
    no "a leading-dash -T tar member injected secret contents"
elif printf '%s\n' "$_tartout_out" | grep -qE '^ok +.*\[leak\]'; then
    no "a leading-dash -T tar member still printed ok for [leak]"
else
    if [ "$_tartout_rc" -ne 0 ] && printf '%s\n' "$_tartout_out" | grep -qE '^FAIL .*\[manifest\].*leading-dash'; then
        ok "a leading-dash -T tar member fails manifest as leading-dash"
    else
        no "a leading-dash -T tar member did not fail manifest as leading-dash"
        show_out "$_tartout_out"
    fi
fi
_tarcout_rc=0
_tarcout_out=$(sh "$gate" "tarcout/$asset" 2>&1) || _tarcout_rc=$?
if printf '%s\n' "$_tarcout_out" | grep -qE '^ok +.*\[leak\]'; then
    no "a leading-dash -C tar member still printed ok for [leak]"
else
    if [ "$_tarcout_rc" -ne 0 ] && printf '%s\n' "$_tarcout_out" | grep -qE '^FAIL .*\[manifest\].*leading-dash'; then
        ok "a leading-dash -C tar member fails manifest as leading-dash"
    else
        no "a leading-dash -C tar member did not fail manifest as leading-dash"
        show_out "$_tarcout_out"
    fi
fi
if [ ! -e "$work/tar-c-escape.txt/escape.md" ]; then
    ok "a leading-dash -C tar member does not write into the -C target"
else
    no "a leading-dash -C tar member wrote escape.md into the -C target"
fi
_tarexcl_rc=0
_tarexcl_out=$(sh "$gate" "tarexclout/$asset" 2>&1) || _tarexcl_rc=$?
if printf '%s\n' "$_tarexcl_out" | grep -qE '^ok +.*\[leak\]'; then
    no "a leading-dash --exclude tar member still printed ok for [leak]"
else
    if [ "$_tarexcl_rc" -ne 0 ] && printf '%s\n' "$_tarexcl_out" | grep -qE '^FAIL .*\[manifest\].*leading-dash'; then
        ok "a leading-dash --exclude tar member fails manifest as leading-dash"
    else
        no "a leading-dash --exclude tar member did not fail manifest as leading-dash"
        show_out "$_tarexcl_out"
    fi
fi
expect_fail_leading_dash "a ./ leading-dash tar member fails manifest as leading-dash" "taredotout/$asset"
expect_fail_leading_dash "a nested leading-dash tar member fails manifest as leading-dash" "tarnestout/$asset"
expect_fail "a tar member with a space naming a private repo fails" "tarspl/$asset" leak
expect_fail "a wildcard-named tar member naming a private repo fails" "targlob/$asset" leak
expect_ok "a tar member with a space holding a clean doc passes" "tarsplok/$asset"
expect_ok "a README naming the public compiler repo, the tap and blood build passes" "publicdoc/$asset"
expect_fail "a README naming an unreleased tool fails" "leakdoc/$asset" leak
expect_ok "a bdev README naming the compiler passes --name bdev" "bdevdoc/bdev-0.0.0-linux-x86_64.tar.gz" --name bdev
expect_ok "a hyphenated blood-tools tarball resolves blood-tools without --name" "btoolsgood/blood-tools-0.2.0-linux-x86_64.tar.gz"
expect_fail "a blood-tools README naming a private repo fails" "btoolsleak/blood-tools-0.2.0-linux-x86_64.tar.gz" leak
expect_ok "a README naming Linuxbrew's own root passes" "brewok/$asset"
expect_fail "a README naming /home/linuxbrewx fails closed" "homel/$asset" leak
expect_fail "a README naming /home/builder fails closed" "homex/$asset" leak
expect_ok "a README naming nested relative home/users repo paths and -L brew root passes" "nestedok/$asset"
expect_fail "a README with a nested repo path followed by a builder home fails closed" "nestedplus/$asset" leak
expect_fail "a README starting a line with a builder home fails closed" "homestart/$asset" leak
expect_fail "a README naming dot-relative home traversal fails closed" "homedot/$asset" leak
expect_fail "a README naming parent-relative Users traversal fails closed" "homedotdot/$asset" leak
expect_fail "a README naming HOME= env home path fails closed" "homeenv/$asset" leak
expect_fail "a README naming uppercase HOME= env home path fails closed" "homeenvup/$asset" leak
expect_fail "a README naming empty-authority file:// Users URI fails closed" "usersuri/$asset" leak
expect_fail "a README naming host-authority file://localhost Users URI fails closed" "usersurihost/$asset" leak
expect_fail "a README naming C: drive Users path fails closed" "userswin/$asset" leak
expect_fail "a README naming quoted home path fails closed" "homequot/$asset" leak
expect_fail "a README naming attached -I home flag fails closed" "homeflag/$asset" leak
expect_fail "a README naming attached -Wl,-R home flag fails closed" "homerpath/$asset" leak
expect_fail "a README naming shell default colon-dash home path fails closed" "homedefaultcolon/$asset" leak
expect_fail "a README naming shell default dash home path fails closed" "homedefaultdash/$asset" leak
expect_fail "a README naming bare dash home path fails closed" "homedash/$asset" leak
expect_fail "a README naming line-leading bare dash Users path fails closed" "usersleaddash/$asset" leak
expect_fail "a README naming /var/home path fails closed" "homevar/$asset" leak
expect_fail "a README naming /usr/home path fails closed" "homeusr/$asset" leak
expect_fail "a README naming /export/home path fails closed" "homeexport/$asset" leak
expect_fail "a README naming APFS /System/Volumes/Data/Users path fails closed" "usersapfs/$asset" leak
expect_fail "a README naming MSYS /c/Users path fails closed" "usersmsys/$asset" leak
expect_fail "a README naming WSL /mnt/c/Users path fails closed" "usersmnt/$asset" leak
expect_fail "a README naming Cygwin /cygdrive/c/Users path fails closed" "userscyg/$asset" leak
expect_fail "a README naming underscore-prefixed home user fails closed" "homeunder/$asset" leak
expect_fail "a README naming numeric home user fails closed" "homenum/$asset" leak
expect_fail "a README naming non-ASCII-prefixed home path fails closed" "homeutf8/$asset" leak
expect_fail "a README naming public repo URL followed by double-slash home path fails closed" "pubrepoleak/$asset" leak
expect_fail "blanking Linuxbrew root with a space keeps an adjacent home path caught" "brewglue/$asset" leak
expect_ok "a binary embedding a nested relative home repo path passes" "nestedbin/$asset"
expect_fail "a binary embedding an attached -I home flag fails closed" "flagbin/$asset" leak
expect_ok "the POSIX compiler tarball has both blood and blood-dev" "compgood/$compiler_tar" --max-glibc 2.34
expect_fail "a compiler tarball without blood-dev fails" "compnobdev/$compiler_tar" manifest
expect_fail "a compiler tarball with blood-dev in a subdirectory fails" "compnestbdev/$compiler_tar" manifest
expect_fail "a compiler tarball with non-executable blood-dev fails" "compnoexec/$compiler_tar" manifest
expect_fail "a compiler tarball with DT_RELR in blood-dev fails" "comprelrbdev/$compiler_tar" relr
expect_fail "a compiler tarball with a dynamic blood-dev lacking GLIBC version needs fails closed" "compnoverbdev/$compiler_tar" glibc
expect_fail "a compiler tarball with blood-dev missing x86-64-v3 fails" "compbasebdev/$compiler_tar" isa
expect_fail "a compiler tarball with a private string in blood-dev fails" "compleakbdev/$compiler_tar" leak
expect_ok "a compiler tarball with a 0755/0644 std-store passes" "compstore/$compiler_tar" --max-glibc 2.34
case $(sh "$gate" --max-glibc 2.34 "compstore/$compiler_tar" 2>&1) in
    *"[store] 6/6 std-store entries are user-writable; plain rm -rf removes it"*) ok "the gate removes an unpacked 0755/0644 std-store with plain rm -rf" ;;
    *) no "the gate did not check the 0755/0644 std-store" ;;
esac
expect_fail "a compiler tarball with a read-only std-store file fails" "compstorero/$compiler_tar" store
expect_fail "a compiler tarball with a group-writable std-store directory fails" "compstoregw/$compiler_tar" store
expect_fail "a compiler tarball with std-store below the archive root fails" "compstorenest/$compiler_tar" store
expect_fail "a private reference in share/skill/std.sig fails" "shsigleak/$version_asset" leak
expect_fail "a private reference in share/skill/ex.blood fails" "shbloodleak/$version_asset" leak
expect_fail "a ver= mismatch in README.md fails" "verreadme/$version_asset" manifest
expect_fail "a ver= mismatch in share/skill/SKILL.md fails" "verskill/$version_asset" manifest
expect_fail "a .version mismatch fails" "verfile/$version_asset" manifest
expect_ok "matching ver= pins and .version in a compiler tarball pass" "vergood/$version_asset" --max-glibc 2.34
expect_ok "an earlier directory with spaces containing README.md does not shadow the regular pin" "vertok/$version_asset" --max-glibc 2.34
expect_fail_diag "a symlink member beside the version pin fails manifest" "verlinksib/$version_asset" --max-glibc 2.34
expect_ok "a directory entry named share/skill/.version/ is not a version pin" "verdir/$version_asset" --max-glibc 2.34
expect_fail "duplicate README.md and ./README.md version-pin members fail" "verdup/$version_asset" manifest
expect_ok "normalized ././ and /./ member paths match compiler pins" "vernorm/$version_asset" --max-glibc 2.34
expect_fail "a symlinked share/skill/.version fails manifest" "versymlink/$version_asset" manifest
_sym_out=$(sh "$gate" --max-glibc 2.34 "versymlink/$version_asset" 2>&1)
_sym_rc=$?
if [ "$_sym_rc" -eq 0 ]; then
    no "the gate accepted a symlinked version pin"
else
    case $_sym_out in
        *"is not a regular file"*)
            case $_sym_out in
                *SYMLINK_TARGET_SECRET*) no "a symlinked version pin leaked its target contents" ;;
                *) ok "a symlinked version pin fails without dumping its target" ;;
            esac
            ;;
        *) no "the gate did not report a symlinked version pin as not a regular file" ;;
    esac
fi
expect_fail_diag "a symlinked .version pointing at a leaker fails manifest" "versymleak/$version_asset" --max-glibc 2.34
_symleak_rc=0
_symleak_out=$(sh "$gate" --max-glibc 2.34 "versymleak/$version_asset" 2>&1) || _symleak_rc=$?
if [ "$_symleak_rc" -eq 0 ]; then
    no "the gate accepted a symlinked .version pointing at a leaking file"
else
    case $_symleak_out in
        *"is not a regular file"*)
            case $_symleak_out in
                *HOST_SYMLINK_LEAK_TAR*|*"[leak]"*) no "a symlinked .version leaked its target contents" ;;
                *) ok "a symlinked .version fails closed without dumping its target" ;;
            esac
            ;;
        *) no "the gate did not report the symlinked .version as not a regular file"; show_out "$_symleak_out" ;;
    esac
fi
expect_fail_diag "a symlinked share/skill/std.sig fails manifest even with clean target" "shsigsym/$version_asset" --max-glibc 2.34
expect_fail_diag "a hardlink member in a tarball fails manifest" "verhardlink/$version_asset" --max-glibc 2.34
expect_fail "a NUL byte in share/skill/.version fails manifest" "vernul/$version_asset" manifest
case $(sh "$gate" --max-glibc 2.34 "vernul/$version_asset" 2>&1) in
    *"contains a NUL byte"*) ok "the gate reports the NUL byte in a version pin" ;;
    *) no "the gate did not report the NUL byte in a version pin" ;;
esac
case $(sh "$gate" --max-glibc 2.34 "vergood/$version_asset" 2>&1) in
    *"[manifest] version pins match 0.0.2"*) ok "the gate reports matching compiler version pins" ;;
    *) no "the gate did not report matching compiler version pins" ;;
esac

if [ "$pe_ok" = 1 ]; then
    expect_ok "clean windows-x86_64 .zip passes" "wingood/$win_asset"
    expect_ok "the Windows compiler zip has both programs in bin/" "wincompiler/$compiler_zip"
    if [ "$win_v3_ok" = 1 ]; then
        expect_ok "a Windows CLI tool zip may still use x86-64-v3" "wingood-v3/$win_asset"
        if objdump -i 2>/dev/null | grep -q 'pei-x86-64'; then
            expect_fail "VEX code in Windows compiler blood.exe fails isa" "wincompiler-v3-blood/$compiler_zip" isa
            expect_fail "VEX code in Windows compiler bdev.exe fails isa" "wincompiler-v3-bdev/$compiler_zip" isa
            expect_fail "movbe in Windows compiler blood.exe fails isa" "wincompiler-movbe/$compiler_zip" isa
            expect_fail "popcnt in Windows compiler blood.exe fails isa" "wincompiler-popcnt/$compiler_zip" isa
        else
            skipped "objdump lacks pei-x86-64 support; Windows compiler ISA controls skipped"
        fi
    else
        no "Windows x86-64-v3 PE fixture failed to build: $(head -n 1 win/v3.err)"
    fi
    expect_ok "a FAT-origin compiler zip with a matching ver= pin passes" "winfatok/$compiler_zip"
    expect_fail "a FAT-origin compiler zip with a mismatched ver= pin fails" "winfatbad/$compiler_zip" manifest
    expect_fail_diag "a .zip symlink member fails manifest" "winsym/$compiler_zip"
    expect_fail_diag "a .zip symlinked std.sig fails manifest even with clean target" "winsigsym/$compiler_zip"
    _symos_rc=0
    _symos_out=$(sh "$gate" "winsymos/$compiler_zip" 2>&1) || _symos_rc=$?
    if [ "$_symos_rc" -eq 0 ]; then
        no "the gate accepted an AtheOS-host .zip symlink member"
    else
        case $_symos_out in
            *HOST_SYMLINK_LEAK_TAR*|*"[leak]"*) no "an AtheOS-host .zip symlink member leaked its target contents" ;;
            *)
                if printf '%s\n' "$_symos_out" | grep -qE '^FAIL .*\[manifest\].*is not a regular file'; then
                    ok "an AtheOS-host .zip symlink member fails manifest as not a regular file"
                else
                    no "the gate did not report an AtheOS-host .zip symlink member as not a regular file"
                    show_out "$_symos_out"
                fi
                ;;
        esac
    fi
    _winsym_rc=0
    _winsym_out=$(sh "$gate" "winsym/$compiler_zip" 2>&1) || _winsym_rc=$?
    if [ "$_winsym_rc" -eq 0 ]; then
        no "the gate accepted a .zip with a symlink member"
    else
        case $_winsym_out in
            *"is not a regular file"*)
                case $_winsym_out in
                    *HOST_SYMLINK_LEAK_TAR*|*"[leak]"*) no "a .zip symlink member leaked its target contents" ;;
                    *) ok "a .zip symlink member fails closed without dumping its target" ;;
                esac
                ;;
            *) no "the gate did not report a .zip symlink member as not a regular file"; show_out "$_winsym_out" ;;
        esac
    fi
    expect_spoofed_eocd "a zip with a spoofed trailing EOCD fails manifest"
    expect_fail_manifest_msg "a zip whose local header name disagrees with the central directory fails manifest" "winlfhname/$win_asset" "local header .* name disagrees"
    expect_fail_manifest_msg "a zip with an encrypted local header fails manifest" "winlfhenc/$win_asset" "encrypted"
    if command -v bsdtar >/dev/null 2>&1 && command -v unzip >/dev/null 2>&1; then
        nobsdtar=$work/no-bsdtar-bin
        nounzip=$work/no-unzip-bin
        mkdir -p "$nobsdtar" "$nounzip"
        _old_ifs=$IFS
        IFS=:
        for _d in $PATH; do
            case $_d in /*) ;; *) continue ;; esac
            [ -d "$_d" ] || continue
            for _t in "$_d"/*; do
                [ -f "$_t" ] && [ -x "$_t" ] || continue
                _bn=${_t##*/}
                if [ "$_bn" != bsdtar ] && [ ! -e "$nobsdtar/$_bn" ]; then
                    ln -s "$_t" "$nobsdtar/$_bn" 2>/dev/null || :
                fi
                if [ "$_bn" != unzip ] && [ ! -e "$nounzip/$_bn" ]; then
                    ln -s "$_t" "$nounzip/$_bn" 2>/dev/null || :
                fi
            done
        done
        IFS=$_old_ifs
        PATH=$nobsdtar
        export PATH
        expect_fail_diag "a .zip symlink still fails manifest with bsdtar hidden" "winsym/$compiler_zip"
        expect_fail_diag "an AtheOS-host .zip symlink still fails manifest with bsdtar hidden" "winsymos/$compiler_zip"
        expect_ok "a FAT-origin compiler zip still passes with bsdtar hidden" "winfatok/$compiler_zip"
        expect_fail_manifest_msg "a zip whose local header name disagrees with the central directory still fails manifest with bsdtar hidden" "winlfhname/$win_asset" "local header .* name disagrees"
        expect_fail_manifest_msg "a zip with an encrypted local header still fails manifest with bsdtar hidden" "winlfhenc/$win_asset" "encrypted"
        expect_fail "a space-named zip doc still fails leak with bsdtar hidden" "winzipspaceleak/$win_asset" leak
        expect_fail_leading_dash "a leading-dash zip member still fails manifest with bsdtar hidden" "winzipdash/$win_asset"
        expect_fail "a wildcard-named zip doc still fails leak with bsdtar hidden" "winzipglobleak/$win_asset" leak
        expect_fail "a bracket-named zip doc still fails leak with bsdtar hidden" "winzipbrackleak/$win_asset" leak
        expect_ok "a space-named clean zip doc still passes with bsdtar hidden" "winzipspaceok/$win_asset"
        PATH=$nounzip
        export PATH
        expect_fail_diag "an AtheOS-host .zip symlink fails manifest with unzip hidden" "winsymos/$compiler_zip"
        expect_ok "a FAT-origin compiler zip passes with unzip hidden" "winfatok/$compiler_zip"
        expect_spoofed_eocd "a zip with a spoofed trailing EOCD fails manifest with unzip hidden"
        PATH=$saved_path
        export PATH
    else
        skipped "both bsdtar and unzip are needed for dual-lister zip controls"
    fi
    expect_fail "a compiler zip without bdev.exe fails" "winnobdev/$compiler_zip" manifest
    expect_fail "a compiler zip with a 32-bit bdev.exe fails" "winbadbdev/$compiler_zip" pe
    if [ "$msvc_ok" = 1 ]; then
        expect_ok "a .zip importing VCRUNTIME140.dll + api-ms-win-crt-* passes" "winmsvc/$win_asset"
    else
        skipped "the MSVC import fixture did not link, so the MSVC allowlist control was not run"
    fi
    expect_fail "a .zip importing libwinpthread fails" "winmingw/$win_asset" dll
    if [ "$zlib_ok" = 1 ]; then
        expect_fail "a .zip importing zlib1/mingwm/libc++ fails" "winzlib/$win_asset" dll
    else
        skipped "the zlib1/mingwm/libc++ fixture did not link, so that deny-list control was not run"
    fi
    expect_fail "a 32-bit PE in a windows .zip fails" "win32/$win_asset" pe
    expect_fail "a .zip with bgrep.exe in a folder fails" "winnest/$win_asset" manifest
    expect_fail "a .zip with no LICENSE fails" "winnolic/$win_asset" manifest
    expect_fail "a .zip with no THIRD-PARTY-NOTICES.md fails" "winnotp/$win_asset" manifest
    expect_fail "a .zip README naming a private repo fails" "winleaky/$win_asset" leak
    _wzd_rc=0
    _wzd_out=$(sh "$gate" "winzipdash/$win_asset" 2>&1) || _wzd_rc=$?
    if printf '%s\n' "$_wzd_out" | grep -qE '^ok +.*\[leak\]'; then
        no "a leading-dash zip member still printed ok for [leak]"
    else
        if [ "$_wzd_rc" -ne 0 ] && printf '%s\n' "$_wzd_out" | grep -qE '^FAIL .*\[manifest\].*leading-dash'; then
            ok "a leading-dash zip member fails manifest as leading-dash"
        else
            no "a leading-dash zip member did not fail manifest as leading-dash"
            show_out "$_wzd_out"
        fi
    fi
    expect_fail "a space-named zip doc naming a private repo fails leak" "winzipspaceleak/$win_asset" leak
    expect_ok "a space-named clean zip doc passes" "winzipspaceok/$win_asset"
    expect_fail "a wildcard-named zip doc naming a private repo fails leak" "winzipglobleak/$win_asset" leak
    expect_fail "a bracket-named zip doc naming a private repo fails leak" "winzipbrackleak/$win_asset" leak
    mkdir -p fakezip
    if command -v bsdtar >/dev/null 2>&1; then
        REAL_ZIPPER=$(command -v bsdtar)
        cat > fakezip/bsdtar <<'ZIP'
#!/bin/sh
printf '%s\n' "$*" >> "$FAKEZIP_LOG"
if [ "${FAKEZIP_FAIL_BLOOD:-0}" = 1 ]; then
    case " $* " in
        *" -xf "*)
            case " $* " in
                *"bin/blood.exe"*)
                    printf 'boom: fake bsdtar extraction failed\n' >&2
                    exit 1
                    ;;
            esac
            ;;
    esac
fi
exec "$REAL_ZIPPER" "$@"
ZIP
        chmod 0755 fakezip/bsdtar
    else
        REAL_ZIPPER=$(command -v unzip)
        cat > fakezip/unzip <<'ZIP'
#!/bin/sh
printf '%s\n' "$*" >> "$FAKEZIP_LOG"
if [ "${FAKEZIP_FAIL_BLOOD:-0}" = 1 ]; then
    case " $* " in
        *" -o -qq "*)
            case " $* " in
                *"bin/blood.exe"*)
                    printf 'boom: fake unzip extraction failed\n' >&2
                    exit 1
                    ;;
            esac
            ;;
    esac
fi
exec "$REAL_ZIPPER" "$@"
ZIP
        chmod 0755 fakezip/unzip
    fi
    export REAL_ZIPPER
    FAKEZIP_LOG=$work/fakezip/args.log
    export FAKEZIP_LOG
    : > "$FAKEZIP_LOG"
    PATH="$work/fakezip:$saved_path"
    export PATH
    export FAKEZIP_FAIL_BLOOD=1
    _fzip_rc=0
    _fzip_out=$(sh "$gate" "wincompiler/$compiler_zip" 2>&1) || _fzip_rc=$?
    unset FAKEZIP_FAIL_BLOOD
    if [ "$_fzip_rc" -eq 0 ]; then
        no "the gate accepted a compiler zip whose blood.exe extraction failed"
    else
        case $_fzip_out in
            *"bdev.exe"*) no "a failed blood.exe zip extraction still named bdev.exe" ;;
            *)
                if printf '%s\n' "$_fzip_out" | grep -qE '^FAIL .*\[manifest\].*cannot unpack bin/blood\.exe: boom: fake (bsdtar|unzip) extraction failed'; then
                    ok "a failed blood.exe zip extraction fails manifest"
                else
                    no "a failed blood.exe zip extraction did not fail manifest on the injected error"
                    show_out "$_fzip_out"
                fi
                ;;
        esac
    fi
    if grep -q -e 'bin/blood.exe' "$work/fakezip/args.log"; then
        ok "the fake zip lister wrapper logged its arguments"
    else
        no "the fake zip lister wrapper did not log bin/blood.exe"
    fi
    if grep -q -e 'bdev.exe' "$work/fakezip/args.log"; then
        no "a failed blood.exe zip extraction still asked the zip lister for bdev.exe"
    else
        ok "a failed blood.exe zip extraction never asked the zip lister for bdev.exe"
    fi
    PATH=$saved_path
    export PATH
    if [ "$arm64_pe_ok" = 1 ]; then
        expect_ok "clean windows-arm64 .zip passes" "winarm64good/$win_arm64_asset"
        expect_ok "win-arm64 alias resolves to windows-arm64" "winarm64alias/bgrep-0.0.0-win-arm64.zip"
        expect_ok "--target windows-aarch64 alias accepts windows-arm64 .zip" "winarm64plain/bgrep.zip" --target windows-aarch64
        expect_ok "unnamed ARM64 PE .zip detects windows-arm64 from file(1)" "winarm64plain/bgrep.zip"
        expect_ok "the Windows ARM64 compiler zip has both programs in bin/" "winarm64compiler/$compiler_arm64_zip"
        expect_fail "a Windows ARM64 compiler zip with an x86-64 bdev.exe fails" "winarm64badbdev/$compiler_arm64_zip" pe
        expect_fail "an ARM64 PE named windows-x86_64 fails" "winarm64asx64/$win_asset" pe
        expect_fail "an x86-64 PE named windows-arm64 fails" "winx64asarm64/$win_arm64_asset" pe
        if [ "$arm64_mingw_ok" = 1 ]; then
            expect_fail "a windows-arm64 .zip importing libwinpthread fails" "winarm64mingw/$win_arm64_asset" dll
        else
            skipped "no ARM64 PE import reader, so the windows-arm64 DLL deny-list control was not run"
        fi
    else
        skipped "the ARM64 PE fixture did not link, so the windows-arm64 .zip controls were not run"
    fi
    mkdir -p fakepe
    printf '#!/bin/sh\nif [ -z "${SILENT_PE_FAILURE:-}" ]; then echo "boom: corrupt COFF" >&2; fi\nexit 1\n' > fakepe/llvm-readobj
    chmod 0755 fakepe/llvm-readobj
    PATH="$work/fakepe:$PATH"
    export PATH
    expect_fail "a failing llvm-readobj fails closed on PE imports" "wingood/$win_asset" dll
    if [ "$arm64_pe_ok" = 1 ]; then
        expect_fail "a failing llvm-readobj fails closed on windows-arm64 PE imports" "winarm64good/$win_arm64_asset" dll
    fi
    export SILENT_PE_FAILURE=1
    expect_fail "a silent llvm-readobj failure fails closed on PE imports" "wingood/$win_asset" dll
    unset SILENT_PE_FAILURE
    PATH=$saved_path
    export PATH
elif [ "$pe_ok" = 2 ]; then
    skipped "the PE fixtures did not all link, so the Windows .zip controls were not run"
fi

# ---- Hardening controls: prefix labels, raw-byte names, duplicate keys, ZIP64 locators, CD metadata ----

# pack_member ASSET DIR MEMBER — pack the five required files plus one extra member with a raw name.
pack_member() {
    ( cd "$2" && tar --numeric-owner --owner=0 --group=0 -czf "$work/$1" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE "$3" 2>/dev/null )
}

# mkzip_meta OUT VARIANT NAME=FILE... — stored-entry writer like mkzip, with central-directory
# variants for hardening tests. VARIANT locator appends a self-consistent ZIP64 EOCD record and
# locator between the central directory and the EOCD, keeping the standard EOCD fields non-sentinel;
# VARIANT comment appends an EOCD comment holding a spoofed MS-DOS-host central-directory record.
# A NAME prefix overrides that entry:
#   dir:NAME            unix directory entry (040000 mode, trailing slash added)
#   dirnoslash:NAME     unix directory entry (040000 mode, trailing slash kept off)
#   filewithslash:NAME  unix regular file entry whose name gets a trailing slash
#   fatdirnoslash:NAME  MS-DOS/FAT entry with the 0x10 directory attribute and no trailing slash
#   disk1:NAME          entry whose central-directory disk_start is 1
#   host1:NAME          entry whose host OS is 1 (Amiga)
#   host12:NAME         entry whose host OS is 12 (QDOS)
#   host30:NAME         entry whose host OS is 30 (AtheOS)
#   host0zero:NAME      entry whose host OS is 0 (MS-DOS) with external_attr 0
#   host12zero:NAME     entry whose host OS is 12 (QDOS) with external_attr 0
mkzip_meta() {
    _mzm_out=$1
    _mzm_var=$2
    shift 2
    case $_mzm_out in */*) mkdir -p "${_mzm_out%/*}" ;; esac
    : > "$_mzm_out"
    : > "$_mzm_out.cd"
    _mzm_off=0
    _mzm_size_cd=0
    _mzm_n=0
    _mzm_i=0
    for _mzm_spec in "$@"; do
        _mzm_i=$((_mzm_i + 1))
        _name=${_mzm_spec%%=*}
        _file=${_mzm_spec#*=}
        _kind=file
        _disk=0
        _host_os=3
        _zero_attr=0
        case $_name in
            dir:*) _name=${_name#dir:}; _kind=dir ;;
            dirnoslash:*) _name=${_name#dirnoslash:}; _kind=dirnoslash ;;
            filewithslash:*) _name=${_name#filewithslash:}; _kind=filewithslash ;;
            fatdirnoslash:*) _name=${_name#fatdirnoslash:}; _kind=fatdirnoslash; _host_os=0 ;;
            disk1:*) _name=${_name#disk1:}; _disk=1 ;;
            host1:*) _name=${_name#host1:}; _host_os=1 ;;
            host12:*) _name=${_name#host12:}; _host_os=12 ;;
            host30:*) _name=${_name#host30:}; _host_os=30 ;;
            host0zero:*) _name=${_name#host0zero:}; _host_os=0; _zero_attr=1 ;;
            host12zero:*) _name=${_name#host12zero:}; _host_os=12; _zero_attr=1 ;;
        esac
        _mode=$(stat -c %a "$_file")
        _madeby=$((_host_os * 256 + 20))
        case $_kind in
            dir)
                case $_name in */) ;; *) _name="$_name/" ;; esac
                _eattr=$(((040000 + 0$_mode) * 65536))
                ;;
            dirnoslash)
                _eattr=$(((040000 + 0$_mode) * 65536))
                ;;
            filewithslash)
                case $_name in */) ;; *) _name="$_name/" ;; esac
                _eattr=$(((0100000 + 0$_mode) * 65536))
                ;;
            fatdirnoslash)
                _eattr=16
                ;;
            *)
                _eattr=$(((0100000 + 0$_mode) * 65536))
                ;;
        esac
        if [ "$_zero_attr" = 1 ]; then
            _eattr=0
        fi
        _mzm_dir_data=1
        case $_kind in
            dir | dirnoslash | fatdirnoslash) _mzm_dir_data=0 ;;
        esac
        if [ "$_mzm_dir_data" = 1 ]; then
            _fsize=$(wc -c < "$_file" | tr -d ' ')
            _crc=$(crc32 "$_file")
        else
            _fsize=0
            _crc=0
        fi
        _nlen=$(printf '%s' "$_name" | wc -c | tr -d ' ')
        {
            printf 'PK\003\004'
            b16 20; b16 0; b16 0; b16 0; b16 23946
            b32 "$_crc"; b32 "$_fsize"; b32 "$_fsize"
            b16 "$_nlen"; b16 0
            printf '%s' "$_name"
        } >> "$_mzm_out"
        if [ "$_mzm_dir_data" = 1 ]; then
            cat "$_file" >> "$_mzm_out"
        fi
        {
            printf 'PK\001\002'
            b16 "$_madeby"; b16 20; b16 0; b16 0; b16 0; b16 23946
            b32 "$_crc"; b32 "$_fsize"; b32 "$_fsize"
            b16 "$_nlen"; b16 0; b16 0; b16 "$_disk"; b16 0
            b32 "$_eattr"
            b32 "$_mzm_off"; printf '%s' "$_name"
        } >> "$_mzm_out.cd"
        _mzm_off=$((_mzm_off + 30 + _nlen + _fsize))
        _mzm_size_cd=$((_mzm_size_cd + 46 + _nlen))
        _mzm_n=$((_mzm_n + 1))
    done
    cat "$_mzm_out.cd" >> "$_mzm_out"
    if [ "$_mzm_var" = locator ]; then
        _z64_off=$((_mzm_off + _mzm_size_cd))
        {
            printf 'PK\006\006'
            b32 44; b32 0
            b16 45; b16 45
            b32 0; b32 0
            b32 "$_mzm_n"; b32 0
            b32 "$_mzm_n"; b32 0
            b32 "$_mzm_size_cd"; b32 0
            b32 "$_mzm_off"; b32 0
            printf 'PK\006\007'
            b32 0
            b32 "$_z64_off"; b32 0
            b32 1
        } >> "$_mzm_out"
    fi
    if [ "$_mzm_var" = comment ]; then
        {
            printf 'PK\005\006'
            b16 0; b16 0; b16 "$_mzm_n"; b16 "$_mzm_n"
            b32 "$_mzm_size_cd"; b32 "$_mzm_off"; b16 55
            printf 'PK\001\002\024\000'
            b16 20; b16 0; b16 0; b16 0; b16 23946
            b32 0; b32 0; b32 0
            b16 9; b16 0; b16 0; b16 0; b16 0
            b32 0; b32 0
            printf 'bgrep.exe'
        } >> "$_mzm_out"
    else
        {
            printf 'PK\005\006'
            b16 0; b16 0; b16 "$_mzm_n"; b16 "$_mzm_n"
            b32 "$_mzm_size_cd"; b32 "$_mzm_off"; b16 0
        } >> "$_mzm_out"
    fi
    rm -f "$_mzm_out.cd"
}

# A member name with sed metacharacters must neither execute sed commands nor suppress hits.
stage hsedinj bgrep-v3
printf 'Built at %s/work by bdev.\n' "$home_dir" > 'hsedinj/x|;e touch sed_pwn;#.md'
( cd hsedinj && tar --numeric-owner --owner=0 --group=0 -czf "$work/hsedinj/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 'x|;e touch sed_pwn;#.md' 2>/dev/null )
expect_fail "a sed-metachar member name leaking a private path fails leak" "hsedinj/$asset" leak
if printf '%s\n' "$_out" | grep -qF -- 'x|;e touch sed_pwn;#.md:1:' &&
    printf '%s\n' "$_out" | grep -q 'private reference'; then
    ok "a sed-metachar member name emitted its literal prefixed leak hit"
else
    no "a sed-metachar member name did not emit its literal prefixed leak hit"
    show_out "$_out"
fi
if [ ! -e "$work/sed_pwn" ]; then
    ok "a sed-metachar member name did not run the injected touch command"
else
    no "a sed-metachar member name ran the injected touch command"
fi

stage hsedsup bgrep-v3
printf 'Measure it with %s.\n' "$bench_cmd" > 'hsedsup/x|;d;#.md'
( cd hsedsup && tar --numeric-owner --owner=0 --group=0 -czf "$work/hsedsup/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 'x|;d;#.md' 2>/dev/null )
_hsedsup_rc=0
_hsedsup_out=$(sh "$gate" "hsedsup/$asset" 2>&1) || _hsedsup_rc=$?
if [ "$_hsedsup_rc" -ne 0 ] && printf '%s\n' "$_hsedsup_out" | grep -qE '^FAIL .*\[leak\]'; then
    if printf '%s\n' "$_hsedsup_out" | grep -q 'docs name no unreleased tooling'; then
        no "a sed-delete member name suppressed the unreleased-tooling doc scan"
    else
        ok "a sed-delete member name cannot suppress the unreleased-tooling doc scan"
    fi
    if printf '%s\n' "$_hsedsup_out" | grep -qF -- 'x|;d;#.md:1:' &&
        printf '%s\n' "$_hsedsup_out" | grep -q 'unreleased-tooling reference'; then
        ok "a sed-delete member name emitted its literal prefixed leak hit"
    else
        no "a sed-delete member name did not emit its literal prefixed leak hit"
        show_out "$_hsedsup_out"
    fi
else
    no "a sed-delete member name naming an unreleased tool was not rejected under [leak]"
    show_out "$_hsedsup_out"
fi

stage hsedok bgrep-v3
printf 'Clean doc\n' > 'hsedok/x|;d;#.md'
( cd hsedok && tar --numeric-owner --owner=0 --group=0 -czf "$work/hsedok/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 'x|;d;#.md' 2>/dev/null )
expect_ok "a clean tar member with sed metacharacters passes" "hsedok/$asset"

# Invalid member-name bytes and duplicate raw/normalized member keys.
hraw_doc=$work/hraw-doc.md
printf 'Clean doc\n' > "$hraw_doc"
hraw_utf8=$(printf 'caf\303\251.md')
hraw_bs=$(printf 'c\\d.md')
hraw_ctl=$(printf 'bad\001.md')
hraw_del=$(printf 'bad\177.md')

stage hrawtarutf bgrep-v3
printf 'Clean doc\n' > "hrawtarutf/$hraw_utf8"
pack_member "hrawtarutf/$asset" hrawtarutf "$hraw_utf8"
expect_fail_manifest_msg "a tar with a non-ASCII member name fails manifest" "hrawtarutf/$asset" "contains a disallowed byte"

stage hrawtarbs bgrep-v3
printf 'Clean doc\n' > "hrawtarbs/$hraw_bs"
pack_member "hrawtarbs/$asset" hrawtarbs "$hraw_bs"
expect_fail_manifest_msg "a tar with a backslash member name fails manifest" "hrawtarbs/$asset" "contains a disallowed byte"

stage hrawtardup bgrep-v3
mkdir -p hrawtardup/sub
printf 'Clean doc\n' > hrawtardup/sub/a.md
( cd hrawtardup && tar --numeric-owner --owner=0 --group=0 -czf "$work/hrawtardup/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE sub/a.md sub/./a.md 2>/dev/null )
expect_fail_manifest_msg "a tar with normalized duplicate member names fails manifest" "hrawtardup/$asset" "more than once"

stage htarcase bgrep-v3
cp bgrep-v3 htarcase/BGREP
( cd htarcase && tar --numeric-owner --owner=0 --group=0 -czf "$work/htarcase/$asset" bgrep BGREP LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
expect_fail_manifest_msg "a tar with case-folding duplicate member names fails manifest" "htarcase/$asset" "more than once"

stage htardrive bgrep-v3
mkdir -p 'htardrive/C:'
printf 'Clean doc\n' > 'htardrive/C:/evil.dat'
pack_member "htardrive/$asset" htardrive 'C:/evil.dat'
expect_fail_manifest_msg "a tar with a Windows drive-letter member name fails manifest" "htardrive/$asset" "drive-letter"

# A THIRD-PARTY-NOTICES.md directory must be rejected as not a regular file.
stage hthirdtardir bgrep-v3
rm -f hthirdtardir/THIRD-PARTY-NOTICES.md
mkdir hthirdtardir/THIRD-PARTY-NOTICES.md
( cd hthirdtardir && tar --numeric-owner --owner=0 --group=0 -czf "$work/hthirdtardir/$asset" -- bgrep LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE 2>/dev/null )
expect_fail_manifest_msg "a tarball with a THIRD-PARTY-NOTICES.md directory fails manifest" "hthirdtardir/$asset" "is not a regular file"

if command -v bsdtar >/dev/null 2>&1 || command -v unzip >/dev/null 2>&1; then
    mkzip "$work/hrawziputf/$win_asset" "$hraw_utf8=$hraw_doc" "caf??.md=$hraw_doc"
    expect_fail_manifest_msg "a zip with a non-ASCII member name fails manifest" "hrawziputf/$win_asset" "contains a disallowed byte"

    mkzip "$work/hrawzipbs/$win_asset" "$hraw_bs=$hraw_doc"
    expect_fail_manifest_msg "a zip with a backslash member name fails manifest" "hrawzipbs/$win_asset" "contains a disallowed byte"

    mkzip "$work/hrawzipctl/$win_asset" "$hraw_ctl=$hraw_doc"
    expect_fail_manifest_msg "a zip with a control byte in a member name fails manifest" "hrawzipctl/$win_asset" "contains a disallowed byte"

    mkzip "$work/hrawzipdel/$win_asset" "$hraw_del=$hraw_doc"
    expect_fail_manifest_msg "a zip with a DEL byte in a member name fails manifest" "hrawzipdel/$win_asset" "contains a disallowed byte"

    mkzip "$work/hrawzipdup/$win_asset" "sub/a.md=$hraw_doc" "sub/./a.md=$hraw_doc"
    expect_fail_manifest_msg "a zip with normalized duplicate member names fails manifest" "hrawzipdup/$win_asset" "more than once"

    mkzip "$work/hrawziprawdup/$win_asset" "dup.md=$hraw_doc" "dup.md=$hraw_doc"
    expect_fail_manifest_msg "a zip with duplicate raw member names fails manifest" "hrawziprawdup/$win_asset" "more than once"

    # ZIP64 locator, per-entry disk_start, and directory-kind vs trailing-slash / DOS attribute parity.
    zexec=$work/z-exec.exe
    cp LICENSE "$zexec"
    chmod 0755 "$zexec"
    mk_zip_full() { # OUT VARIANT [extra NAME=FILE...]
        _mkz_out=$1
        _mkz_var=$2
        shift 2
        mkzip_meta "$_mkz_out" "$_mkz_var" \
            "bgrep.exe=$zexec" "LICENSE=LICENSE" "README.md=README.md" \
            "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "NOTICE=NOTICE" "$@"
    }

    mk_zip_full "$work/hziploc/$win_asset" locator
    expect_fail_manifest_msg "a zip with a ZIP64 EOCD locator fails manifest" "hziploc/$win_asset" "ZIP64 end-of-central-directory locator is not supported"

    mk_zip_full "$work/hzipdisk/$win_asset" normal "disk1:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip member starting on disk 1 fails manifest" "hzipdisk/$win_asset" "multi-disk archives are not supported"

    mk_zip_full "$work/hzipdirnoslash/$win_asset" normal "dirnoslash:dir=$zexec"
    expect_fail_manifest_msg "a zip directory entry without a trailing slash fails manifest" "hzipdirnoslash/$win_asset" "directory missing trailing slash"

    mk_zip_full "$work/hzipfileslash/$win_asset" normal "filewithslash:bad=$zexec"
    expect_fail_manifest_msg "a zip regular-file entry with a trailing slash fails manifest" "hzipfileslash/$win_asset" "regular file ends with trailing slash"

    mk_zip_full "$work/hzipfatdir/$win_asset" normal "fatdirnoslash:dir=$zexec"
    expect_fail_manifest_msg "a FAT-origin zip DOS directory attribute without a trailing slash fails manifest" "hzipfatdir/$win_asset" "DOS directory attribute disagrees with trailing slash"

    mkzip_meta "$work/hzipthirddir/$win_asset" normal \
        "bgrep.exe=$zexec" "LICENSE=LICENSE" "README.md=README.md" \
        "dir:THIRD-PARTY-NOTICES.md=$zexec" "NOTICE=NOTICE"
    expect_fail_manifest_msg "a zip with a THIRD-PARTY-NOTICES.md directory fails manifest" "hzipthirddir/$win_asset" "is not a regular file"

    mk_zip_full "$work/hzipamiga/$win_asset" normal "host1:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip member with host OS 1 (Amiga) fails manifest" "hzipamiga/$win_asset" "unsupported host OS 1"

    mk_zip_full "$work/hzipqdoszero/$win_asset" normal "host12zero:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a QDOS-host zip member without a unix mode fails manifest" "hzipqdoszero/$win_asset" "is not a regular file or directory"

    mkzip_meta "$work/hzipqdos/$win_asset" normal \
        "host12:bgrep.exe=$hraw_doc" "LICENSE=LICENSE" "README.md=README.md" \
        "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "NOTICE=NOTICE"
    expect_fail_manifest_msg "a QDOS-host zip executable without the execute bit fails manifest" "hzipqdos/$win_asset" "is not executable"

    mkzip_meta "$work/hzipmixhost/$win_asset" normal \
        "bgrep.exe=$hraw_doc" "LICENSE=LICENSE" "README.md=README.md" \
        "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "host0zero:NOTICE=NOTICE"
    expect_fail_manifest_msg "a trailing MS-DOS-host zip entry cannot hide a non-executable unix-host executable" "hzipmixhost/$win_asset" "is not executable"

    mkzip_meta "$work/hzipspoofcd/$win_asset" comment \
        "bgrep.exe=$hraw_doc" "LICENSE=LICENSE" "README.md=README.md" \
        "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "NOTICE=NOTICE"
    expect_fail_manifest_msg "a spoofed DOS central-directory record in the EOCD comment cannot hide a non-executable unix-host executable" "hzipspoofcd/$win_asset" "is not executable"

    mkzip_meta "$work/hzipatheos/$win_asset" normal \
        "host30:bgrep.exe=$zexec" "LICENSE=LICENSE" "README.md=README.md" \
        "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "NOTICE=NOTICE"
    _hzipath_out=$(sh "$gate" "hzipatheos/$win_asset" 2>&1 || :)
    if printf '%s\n' "$_hzipath_out" | grep -qF 'bgrep.exe is executable' &&
        ! printf '%s\n' "$_hzipath_out" | grep -qE '^FAIL .*\[manifest\]'; then
        ok "an AtheOS-host zip executable passes the manifest check"
    else
        no "an AtheOS-host zip executable did not pass the manifest check"
        show_out "$_hzipath_out"
    fi

    mk_hzip_hard() { # OUT [extra NAME=FILE...]
        _mkh_out=$1
        shift
        mkzip "$_mkh_out" "bgrep.exe=$zexec" "LICENSE=LICENSE" "README.md=README.md" \
            "THIRD-PARTY-NOTICES.md=THIRD-PARTY-NOTICES.md" "NOTICE=NOTICE" "$@"
    }
    mk_hzip_hard "$work/hziplfhname/$win_asset" "lfhname:bgrep.exe:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip whose local header name disagrees with its central directory fails manifest" "hziplfhname/$win_asset" "local header .* name disagrees"

    mk_hzip_hard "$work/hzipenc/$win_asset" "lfhenc:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip with an encrypted local header fails manifest" "hzipenc/$win_asset" "encrypted"

    mk_hzip_hard "$work/hzipcdx7075/$win_asset" "cdx7075:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip central-directory 0x7075 extra field fails manifest" "hzipcdx7075/$win_asset" "0x7075"

    mk_hzip_hard "$work/hziplfhx7075/$win_asset" "lfhx7075:extra.txt=$hraw_doc"
    expect_fail_manifest_msg "a zip local-header 0x7075 extra field fails manifest" "hziplfhx7075/$win_asset" "0x7075"

    mk_hzip_hard "$work/hzipdirdata/$win_asset" "dirdata:sub/=$hraw_doc"
    expect_fail_manifest_msg "a zip directory entry with non-zero data fails manifest" "hzipdirdata/$win_asset" "non-zero data"

    mk_hzip_hard "$work/hzipcase/$win_asset" "BGREP.EXE=$hraw_doc"
    expect_fail_manifest_msg "a zip with case-folding duplicate member names fails manifest" "hzipcase/$win_asset" "more than once"

    mk_hzip_hard "$work/hzipcolon/$win_asset" "C:/evil.dat=$hraw_doc"
    expect_fail_manifest_msg "a zip with a colon in a member name fails manifest" "hzipcolon/$win_asset" "contains a disallowed byte"
else
    skipped "neither bsdtar nor unzip is installed, so the raw .zip manifest controls were not run"
fi

_help_rc=0
_help_out=$(sh "$gate" --help 2>&1) || _help_rc=$?
if [ "$_help_rc" -eq 0 ] &&
    printf '%s\n' "$_help_out" | grep -qF -- '--aarch64-sysroot' &&
    printf '%s\n' "$_help_out" | grep -qF -- 'leading-dash' &&
    printf '%s\n' "$_help_out" | grep -qF -- 'dot-slash-slash'; then
    ok "check-release-tarball --help documents --aarch64-sysroot and disallowed path components"
else
    no "check-release-tarball --help is missing --aarch64-sysroot or disallowed path component names"
    show_out "$_help_out"
fi

expect_args_exit2() { # what, args...
    _what=$1
    shift
    _rc=0
    sh "$gate" "$@" >/dev/null 2>"$work/args.err" || _rc=$?
    if [ "$_rc" -eq 2 ] && grep -q -- '--aarch64-sysroot' "$work/args.err"; then
        ok "$_what"
    else
        no "$_what: expected exit 2 with a --aarch64-sysroot error on stderr, got exit $_rc"
        show_out "$(cat "$work/args.err" 2>/dev/null)"
    fi
}
expect_args_exit2 "--aarch64-sysroot missing a value exits 2 on stderr" --aarch64-sysroot
expect_args_exit2 "--aarch64-sysroot empty value exits 2 on stderr" --aarch64-sysroot= "$asset"
expect_args_exit2 "--aarch64-sysroot leading dash exits 2 on stderr" --aarch64-sysroot=-bad "$asset"

win_wf=$here/../.github/workflows/windows.yml
if [ ! -f "$win_wf" ]; then
    skipped ".github/workflows/windows.yml is absent (Windows release CPU baseline control skipped)"
else
    if awk '
        /^  [a-zA-Z0-9_-]+:/ {
            job = $1
            sub(/:$/, "", job)
            in_emit_step = 0
            in_emit_env = 0
            in_win_env = 0
            next
        }
        /^[[:space:]]*#/ { next }
        job == "cold-bootstrap-emit" {
            if (/^      - name: Stage 1 \(K2\) emits x86_64-pc-windows-msvc LLVM IR/) { in_emit_step = 1; next }
            if (in_emit_step && /^      - /) { in_emit_step = 0; in_emit_env = 0 }
            if (in_emit_step && /^        env:/) { in_emit_env = 1; next }
            if (in_emit_env && /^        [^ ]/) { in_emit_env = 0 }
            if (in_emit_env && /^          BLOOD_CPU:[[:space:]]*["\047]?x86-64["\047]?[[:space:]]*$/) emit_cpu = 1
            if (in_emit_step && /grep/ && /MANIFEST\.txt/) {
                chk = $0
                sub(/\|\|.*$/, "", chk)
                if (chk ~ /-march=x86-64([^a-zA-Z0-9-]|$)/) emit_chk = 1
            }
        }
        job == "cold-bootstrap-windows" {
            if (/^    env:/) { in_win_env = 1; next }
            if (in_win_env && /^    [^ ]/) { in_win_env = 0 }
            if (in_win_env && /^      BLOOD_CPU:[[:space:]]*["\047]?x86-64["\047]?[[:space:]]*$/) win_cpu = 1
        }
        job == "cold-bootstrap-gate" {
            if (/check-release-tarball\.sh/ && /--strict([[:space:]]|$)/ && /--name blood([[:space:]]|$)/ && /--target windows-x86_64([[:space:]]|$)/) gate_ok = 1
        }
        END {
            if (emit_cpu && emit_chk && win_cpu && gate_ok) exit 0
            printf "emit_cpu=%d emit_chk=%d win_cpu=%d gate_ok=%d\n", emit_cpu+0, emit_chk+0, win_cpu+0, gate_ok+0 > "/dev/stderr"
            exit 1
        }
    ' "$win_wf" 2>"$work/win-wf.err"; then
        ok "windows.yml cold-bootstrap pins BLOOD_CPU=x86-64 and runs the strict release gate"
    else
        no "windows.yml cold-bootstrap is missing BLOOD_CPU=x86-64 or strict gate: $(cat "$work/win-wf.err")"
    fi
fi

# Bundled std-store/**/*.so shared libraries in Linux compiler tarballs must pass the same ELF,
# DT_RELR, numeric --max-glibc, and leak checks (without requiring an x86-64-v3 property note).
printf 'static int rt_add(int a, int b) { return a + b; }\nint (*rt_fn)(int, int) = rt_add;\nint rt_call(int a) { return rt_fn(a, 1); }\n' > "$work/rt_so.c"
printf 'const char *rt_tag(void) { return "%s"; }\n' "$repo_private" > "$work/rt_so_leak.c"
if gcc -shared -fPIC -O2 -march=x86-64 -Wl,-z,nopack-relative-relocs "$work/rt_so.c" -o "$work/rt-ok.so" 2>/dev/null &&
    gcc -shared -fPIC -O2 -march=x86-64 -Wl,-z,pack-relative-relocs "$work/rt_so.c" -o "$work/rt-relr.so" 2>/dev/null &&
    gcc -shared -fPIC -O2 -march=x86-64 -Wl,-z,nopack-relative-relocs "$work/rt_so_leak.c" -o "$work/rt-leak.so" 2>/dev/null; then
    for _case in ok relr leak bad; do
        _dir="$work/compstoreso_$_case"
        stage_compiler_store "$_dir"
        mkdir -p "$_dir/std-store/k2-std/0123/dev-runtime"
        chmod 0755 "$_dir/std-store/k2-std/0123/dev-runtime"
        case $_case in
            ok) cp "$work/rt-ok.so" "$_dir/std-store/k2-std/0123/dev-runtime/libblood_rt_dev.so" ;;
            relr) cp "$work/rt-relr.so" "$_dir/std-store/k2-std/0123/dev-runtime/libblood_rt_dev.so" ;;
            leak) cp "$work/rt-leak.so" "$_dir/std-store/k2-std/0123/dev-runtime/libblood_rt_dev.so" ;;
            bad) printf 'not an elf\n' > "$_dir/std-store/k2-std/0123/dev-runtime/libblood_rt_dev.so" ;;
        esac
        chmod 0644 "$_dir/std-store/k2-std/0123/dev-runtime/libblood_rt_dev.so"
        pack_compiler_store "compstoreso_$_case/$compiler_tar" "$_dir"
    done
    expect_ok "a compiler tarball with a clean std-store .so (no x86-64-v3 note) passes" "compstoreso_ok/$compiler_tar" --max-glibc 2.34
    if readelf -d "$work/rt-relr.so" 2>/dev/null | grep -q '(RELR)'; then
        expect_fail "a compiler tarball with DT_RELR in std-store .so fails" "compstoreso_relr/$compiler_tar" relr --max-glibc 2.34
    else
        no "fixture rt-relr.so carries no DT_RELR; the linker ignored -z pack-relative-relocs"
    fi
    expect_fail "a compiler tarball with a private string in std-store .so fails" "compstoreso_leak/$compiler_tar" leak --max-glibc 2.34
    expect_fail "a compiler tarball with a non-ELF std-store .so fails" "compstoreso_bad/$compiler_tar" elf --max-glibc 2.34
    # Mixed ./ prefix alongside std-store/ must still be extracted and gated on GNU tar.
    _mix="$work/compstoreso_mix"
    stage_compiler_store "$_mix"
    printf 'not an elf\n' > "$_mix/std-store/evil.so"
    chmod 0644 "$_mix/std-store/evil.so"
    (
        cd "$_mix" &&
        tar --numeric-owner --owner=0 --group=0 --exclude='std-store/evil.so' -cf "$work/compstoreso_mix/mix.tar" blood blood-dev std-store LICENSE README.md THIRD-PARTY-NOTICES.md NOTICE &&
        tar --numeric-owner --owner=0 --group=0 -rf "$work/compstoreso_mix/mix.tar" ./std-store/evil.so &&
        gzip -c "$work/compstoreso_mix/mix.tar" > "$work/compstoreso_mix/$compiler_tar"
    )
    expect_fail "a compiler tarball with mixed-prefix ./std-store/evil.so fails" "compstoreso_mix/$compiler_tar" elf --max-glibc 2.34
    _real_re=$(command -v readelf)
    mkdir -p "$work/re-so-glibc"
    cat > "$work/re-so-glibc/readelf" <<EOF_RE
#!/bin/sh
"$_real_re" "\$@" || exit \$?
case " \$* " in
    *" -V "*"libblood_rt_dev.so "*) printf '  0x0010:   Name: GLIBC_2.99  Flags: none  Version: 9\\n' ;;
esac
EOF_RE
    chmod 0755 "$work/re-so-glibc/readelf"
    _old_path=$PATH
    PATH="$work/re-so-glibc:$PATH"
    expect_fail "a compiler tarball whose std-store .so exceeds --max-glibc fails" "compstoreso_ok/$compiler_tar" glibc --max-glibc 2.34
    PATH=$_old_path
    # Versioned regular-file SONAMEs (*.so.[0-9]*) under std-store must also be gated.
    for _vcase in leak bad; do
        _vdir="$work/compstoreso_ver_$_vcase"
        stage_compiler_store "$_vdir"
        mkdir -p "$_vdir/std-store/k2-std/0123/dev-runtime"
        chmod 0755 "$_vdir/std-store/k2-std/0123/dev-runtime"
        if [ "$_vcase" = leak ]; then
            cp "$work/rt-leak.so" "$_vdir/std-store/k2-std/0123/dev-runtime/libfoo.so.1"
            chmod 0644 "$_vdir/std-store/k2-std/0123/dev-runtime/libfoo.so.1"
        else
            printf 'not an elf\n' > "$_vdir/std-store/k2-std/0123/dev-runtime/libfoo.so.1.2"
            chmod 0644 "$_vdir/std-store/k2-std/0123/dev-runtime/libfoo.so.1.2"
        fi
        pack_compiler_store "compstoreso_ver_$_vcase/$compiler_tar" "$_vdir"
    done
    expect_fail "a compiler tarball with a private string in std-store .so.1 fails" "compstoreso_ver_leak/$compiler_tar" leak --max-glibc 2.34
    expect_fail "a compiler tarball with a non-ELF std-store .so.1.2 fails" "compstoreso_ver_bad/$compiler_tar" elf --max-glibc 2.34
    # A PT_INTERP-less std-store .so with no GLIBC versions fails closed on any DT_NEEDED other than
    # non-glibc libgcc_s.so.1 (including libm.so.6 and libmvec.so.1).
    mkdir -p "$work/re-so-needed"
    for _dso in libm.so.6 libmvec.so.1 libgcc_s.so.1; do
        cat > "$work/re-so-needed/readelf" <<EOF_RE_NEEDED
#!/bin/sh
case " \$* " in
    *" -d "*"libblood_rt_dev.so "*) printf ' 0x0000000000000001 (NEEDED) Shared library: [$_dso]\\n'; exit 0 ;;
    *" -V "*"libblood_rt_dev.so "*) printf 'No version information found in this file.\\n'; exit 0 ;;
esac
exec "$_real_re" "\$@"
EOF_RE_NEEDED
        chmod 0755 "$work/re-so-needed/readelf"
        PATH="$work/re-so-needed:$PATH"
        if [ "$_dso" = libgcc_s.so.1 ]; then
            expect_ok "a compiler tarball whose std-store .so needs only libgcc_s.so.1 without GLIBC versions passes" "compstoreso_ok/$compiler_tar" --max-glibc 2.34
        else
            expect_fail "a compiler tarball whose std-store .so needs $_dso without GLIBC versions fails" "compstoreso_ok/$compiler_tar" glibc --max-glibc 2.34
        fi
        PATH=$_old_path
    done
else
    no "could not compile std-store .so test fixtures"
fi

printf '\n'
total=$((okc + badc))
if [ "$badc" -gt 0 ]; then
    printf 'check-release-tarball-test: %d/%d controls behaved, %d skipped, %d lied\n' "$okc" "$total" "$skips" "$badc"
    exit 1
fi
printf 'check-release-tarball-test: %d/%d controls behaved, %d skipped\n' "$okc" "$total" "$skips"
