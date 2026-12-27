#!/bin/sh
# tools/release-readme-test.sh — prove tools/release-readme.sh's shipped README is public and right.
#
#   tools/release-readme-test.sh [--strict]
#
# The helper only prints text, so this gate builds nothing; it pins the two rules both tarball
# builders depend on:
#
#   about  the one-line description is the public `about` column of tools/win-release-targets.tsv,
#          never a `///` doc comment scraped from apps/<tool>/package.blood (bdu's own line
#          names the internal `apps/bdu/` path); a tool with no row gets the clean fallback
#   sums   the verify line hashes the archive and names the tool's Anomaly Releases manifest for
#          the channel the tarball is built for (--channel dev or stable, default stable), the one
#          place its checksums are published, never a SHA256SUMS file
#   home   the closing link is the tool's `homepage` in .github/release/tools.json (bpm and
#          blood-tools link the site root), or https://blood-lang.org/<tool> with no row or homepage
#
# Exits 0 when every control behaved, 1 naming the control that lied. POSIX sh, zero Python.
set -u
LC_ALL=C
export LC_ALL

strict=0
[ "${CI:-}" = true ] && strict=1
while [ "$#" -gt 0 ]; do
    case $1 in
        --strict) strict=1 ;;
        -h|--help)
            awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0"
            exit 0
            ;;
        *)
            printf 'release-readme-test: unknown option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
    shift
done

here=$(CDPATH= cd "$(dirname "$0")" && pwd) || exit 2
readme=$here/release-readme.sh
targets=$here/win-release-targets.tsv
root=$(CDPATH= cd "$here/.." && pwd) || exit 2
for f in "$readme" "$targets"; do
    [ -f "$f" ] || {
        printf 'release-readme-test: no %s\n' "$f" >&2
        exit 2
    }
done

if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in
        /*) resolved_tmp=$(CDPATH='' cd -P -- "$TMPDIR" && pwd -P) ;;
        *)  resolved_tmp=$(CDPATH='' cd -P -- "./$TMPDIR" && pwd -P) ;;
    esac || exit 2
    [ -n "$resolved_tmp" ] || exit 2
    TMPDIR=$resolved_tmp; export TMPDIR
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/release-readme.XXXXXX") || exit 2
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

total=0
fail=0
skips=0
pass() { total=$((total + 1)); printf 'ok    %s\n' "$1"; }
bad() { total=$((total + 1)); fail=$((fail + 1)); printf 'FAIL  %s\n' "$1"; }
skip() { skips=$((skips + 1)); printf 'skip  %s\n' "$1"; }

about_of() { # tool -> its TSV about cell
    awk -F '\t' -v t="$1" '$1 == t { print $2; exit }' "$targets"
}

note='This build runs on any x86-64 CPU (SSE2 baseline). On a modern x86-64 machine
linux-x64 is faster; on aarch64 Linux install linux-arm64.'

# --- linux ------------------------------------------------------------------------------------
if sh "$readme" linux bgrep 1.2.3 bgrep-1.2.3-linux-x64.tar.gz "$note" \
    >"$work/linux.md" 2>"$work/linux.err"; then
    pass "linux README renders"
else
    bad "linux README failed to render: $(head -n 1 "$work/linux.err")"
    : >"$work/linux.md"
fi

want=$(about_of bgrep)
if [ -n "$want" ] && grep -qxF "$want" "$work/linux.md"; then
    pass "linux README carries bgrep's public about line"
else
    bad "linux README does not carry bgrep's public about line"
fi
if grep -qxF '    sha256sum bgrep-1.2.3-linux-x64.tar.gz' "$work/linux.md" &&
    grep -qxF 'https://anoma.ly/release/bgrep/cli/stable.json:' "$work/linux.md"; then
    pass "linux README verifies against the release manifest"
else
    bad "linux README does not verify against the release manifest"
fi
if grep -q 'SHA256SUMS' "$work/linux.md"; then
    bad "linux README names a checksum file nobody publishes"
else
    pass "linux README names no checksum file"
fi
if grep -qF '    tar -xzf bgrep-1.2.3-linux-x64.tar.gz' "$work/linux.md"; then
    pass "linux README names the archive it ships in"
else
    bad "linux README does not name the archive it ships in"
fi

# --- the manifest scrape control --------------------------------------------------------------
if [ ! -r "$root/apps/bdu/package.blood" ]; then
    skip "apps/bdu/package.blood is absent in this sparse checkout (scrape control skipped)"
elif grep -qF 'apps/bdu/' "$root/apps/bdu/package.blood"; then
    sh "$readme" linux bdu 0.1.0 bdu-0.1.0-linux-x64.tar.gz "$note" \
        >"$work/bdu.md" 2>"$work/bdu.err"
    if grep -q 'apps/' "$work/bdu.md" || grep -q '///' "$work/bdu.md"; then
        bad "bdu README leaked an app's internal doc comment"
    else
        pass "bdu README carries no scraped package.blood line"
    fi
    want=$(about_of bdu)
    if [ -n "$want" ] && grep -qxF "$want" "$work/bdu.md"; then
        pass "bdu README carries the TSV about line instead"
    else
        bad "bdu README does not carry the TSV about line"
    fi
else
    skip "bdu package.blood names no internal path (scrape control skipped)"
fi

# --- the fallback -----------------------------------------------------------------------------
if sh "$readme" linux not-a-real-tool 0.1.0 not-a-real-tool-0.1.0-linux-x64.tar.gz "$note" \
    >"$work/fallback.md" 2>"$work/fallback.err"; then
    pass "a tool with no TSV row still renders"
else
    bad "a tool with no TSV row failed to render"
    : >"$work/fallback.md"
fi
if grep -qxF 'not-a-real-tool — a fast native CLI written in Blood.' "$work/fallback.md"; then
    pass "a tool with no TSV row gets the clean generic about line"
else
    bad "a tool with no TSV row did not get the clean generic about line"
fi

# --- the homepage -----------------------------------------------------------------------------
home_of() { # tool -> the README's closing link, or nothing when it fails to render
    sh "$readme" macos "$1" 1.0.0 "$1-1.0.0-macos-arm64.tar.gz" 2>/dev/null |
        sed -n 's/^Documentation and releases: //p'
}
for pair in bgrep=https://blood-lang.org/bgrep bpm=https://blood-lang.org \
    blood-tools=https://blood-lang.org not-a-real-tool=https://blood-lang.org/not-a-real-tool; do
    t=${pair%%=*}
    want=${pair#*=}
    got=$(home_of "$t")
    if [ "$got" = "$want" ]; then
        pass "$t README links $want"
    else
        bad "$t README links '$got', want $want"
    fi
done
if grep -qxF 'Documentation and releases: https://blood-lang.org/bgrep' "$work/linux.md"; then
    pass "linux README links the tool's homepage"
else
    bad "linux README does not link the tool's homepage"
fi

# --- the channel ------------------------------------------------------------------------------
for c in dev stable; do
    if sh "$readme" --channel "$c" linux bgrep 1.2.3 bgrep-1.2.3-linux-x64.tar.gz "$note" \
        >"$work/channel-$c.md" 2>/dev/null &&
        grep -qxF "https://anoma.ly/release/bgrep/cli/$c.json:" "$work/channel-$c.md"; then
        pass "--channel $c verifies against $c.json"
    else
        bad "--channel $c does not verify against $c.json"
    fi
done
if grep -q 'stable\.json' "$work/channel-dev.md"; then
    bad "--channel dev still names stable.json"
else
    pass "--channel dev names no stable.json"
fi
if cmp -s "$work/linux.md" "$work/channel-stable.md"; then
    pass "no --channel renders the same README as --channel stable"
else
    bad "no --channel does not render the same README as --channel stable"
fi

# --- macos ------------------------------------------------------------------------------------
if sh "$readme" macos bgrep 1.2.3 bgrep-1.2.3-macos-arm64.tar.gz \
    >"$work/macos.md" 2>"$work/macos.err"; then
    pass "macos README renders"
else
    bad "macos README failed to render: $(head -n 1 "$work/macos.err")"
    : >"$work/macos.md"
fi
if grep -qxF '    shasum -a 256 bgrep-1.2.3-macos-arm64.tar.gz' "$work/macos.md" &&
    grep -qxF 'https://anoma.ly/release/bgrep/cli/stable.json:' "$work/macos.md"; then
    pass "macos README verifies against the release manifest"
else
    bad "macos README does not verify against the release manifest"
fi
if grep -q 'SHA256SUMS' "$work/macos.md"; then
    bad "macos README names a checksum file nobody publishes"
else
    pass "macos README names no checksum file"
fi

# --- notices in the rendered READMEs ----------------------------------------------------------
for md in linux macos; do
    if grep -qxF -- '- `THIRD-PARTY-NOTICES.md`: third-party component notices' "$work/$md.md"; then
        pass "$md README lists THIRD-PARTY-NOTICES.md"
    else
        bad "$md README does not list THIRD-PARTY-NOTICES.md"
    fi
done

# --- the builders must use this helper --------------------------------------------------------
for b in build-linux-tarballs.sh build-macos-tarball.sh; do
    if grep -q 'tools/release-readme.sh' "$here/$b"; then
        pass "$b renders its README with tools/release-readme.sh"
    else
        bad "$b does not call tools/release-readme.sh"
    fi
    if grep -q 'tagline=' "$here/$b"; then
        bad "$b still scrapes a tagline out of package.blood"
    else
        pass "$b scrapes no tagline out of package.blood"
    fi
    if grep -q 'tools/release-readme.sh --channel "$channel"' "$here/$b"; then
        pass "$b passes its --channel to tools/release-readme.sh"
    else
        bad "$b does not pass its --channel to tools/release-readme.sh"
    fi
    if grep -qF 'cp "$third_party_notices" "$stage/THIRD-PARTY-NOTICES.md"' "$here/$b"; then
        pass "$b stages THIRD-PARTY-NOTICES.md"
    else
        bad "$b does not stage THIRD-PARTY-NOTICES.md"
    fi
    if grep -qF -- '-C "$stage" "$tool" LICENSE README.md THIRD-PARTY-NOTICES.md UNICODE-LICENSE.txt' "$here/$b"; then
        pass "$b packs THIRD-PARTY-NOTICES.md in its tarball"
    else
        bad "$b does not pack THIRD-PARTY-NOTICES.md in its tarball"
    fi
done
# The builders share rt_args: a bad channel must stop them before any build starts.
rt_probe() { # errfile args... -> rt_args's exit status, run as if from tools/
    errf=$1; shift
    sh -c 'set -eu; rt_prog=probe; . "$(dirname "$0")/release-tarball-lib.sh"; rt_args "$@"' \
        "$here/probe" "$@" >/dev/null 2>"$errf"
}
if [ ! -f "$root/apps/bgrep/package.blood" ]; then
    skip "apps/bgrep is absent in this sparse checkout (rt_args probe skipped)"
else
    if rt_probe "$work/rt-dev.err" --channel dev bgrep 1.0.0 /bin/sh "$work/out"; then
        pass "the builders accept --channel dev"
    else
        bad "the builders refuse --channel dev"
    fi
    rt_rc=0
    rt_probe "$work/rt-beta.err" --channel beta bgrep 1.0.0 /bin/sh "$work/out" || rt_rc=$?
    if [ "$rt_rc" -eq 2 ] && grep -q 'dev or stable' "$work/rt-beta.err"; then
        pass "the builders refuse an unknown channel before building"
    else
        bad "the builders did not refuse an unknown channel with 'dev or stable' (rc=$rt_rc)"
    fi
    if rt_probe "$work/rt-app.err" --channel dev --app bgrep bawk 1.0.0 /bin/sh "$work/out"; then
        pass "the builders accept --app to select the source directory"
    else
        bad "the builders refuse --app (err: $(head -n 1 "$work/rt-app.err"))"
    fi
    rt_rc=0
    rt_probe "$work/rt-badapp.err" --app bgrep/../bgrep bawk 1.0.0 /bin/sh "$work/out" || rt_rc=$?
    if [ "$rt_rc" -eq 2 ] && grep -q 'app name must be lower-case' "$work/rt-badapp.err"; then
        pass "the builders refuse a path-like --app name before building"
    else
        bad "the builders did not refuse a path-like --app name with the app-name diagnostic (rc=$rt_rc)"
    fi
    rt_rc=0
    rt_probe "$work/rt-noapp.err" --app || rt_rc=$?
    if [ "$rt_rc" -eq 2 ] && grep -q 'non-empty app directory name' "$work/rt-noapp.err"; then
        pass "the builders refuse --app without a value"
    else
        bad "the builders did not refuse --app without a value with the missing-value diagnostic (rc=$rt_rc)"
    fi
fi
# rt_workdir / rt_cleanup must run cleanup exactly once and preserve exit status / signal codes.
mkdir -p "$work/rt-tmp"
for rt_case in exit0:0 exit7:7 die:2 hup:129 int:130 term:143; do
    rt_mode=${rt_case%%:*}
    rt_want=${rt_case#*:}
    rt_err=$work/rt-$rt_mode.err
    rt_rc=0
    TMPDIR="$work/rt-tmp" BLOOD_KEEP_WORK=1 sh -c '
        set -eu
        rt_prog=probe
        tool=demo
        . "$1/release-tarball-lib.sh"
        rt_workdir
        case "$2" in
            exit0) exit 0 ;;
            exit7) exit 7 ;;
            die) die "boom" ;;
            hup) kill -HUP $$ ;;
            int) kill -INT $$ ;;
            term) kill -TERM $$ ;;
        esac
    ' _ "$here" "$rt_mode" >/dev/null 2>"$rt_err" || rt_rc=$?
    rt_hits=$(grep -c '^probe: staging kept at ' "$rt_err" || true)
    if [ "$rt_rc" -eq "$rt_want" ] && [ "$rt_hits" -eq 1 ]; then
        pass "rt_cleanup ($rt_mode) exits $rt_want and runs once"
    else
        bad "rt_cleanup ($rt_mode) rc=$rt_rc (want $rt_want), kept-lines=$rt_hits (want 1)"
    fi
done
rt_dir_file=$work/rt-rm.path
rt_rc=0
TMPDIR="$work/rt-tmp" BLOOD_KEEP_WORK=0 sh -c '
    set -eu
    rt_prog=probe
    tool=demo
    . "$1/release-tarball-lib.sh"
    rt_workdir
    printf "%s" "$work" > "$2"
    kill -TERM $$
' _ "$here" "$rt_dir_file" >/dev/null 2>&1 || rt_rc=$?
rt_rm_dir=$(cat "$rt_dir_file")
if [ "$rt_rc" -eq 143 ] && [ -n "$rt_rm_dir" ] && [ ! -e "$rt_rm_dir" ]; then
    pass "rt_cleanup (term, keep=0) removes staging dir and exits 143"
else
    bad "rt_cleanup (term, keep=0) rc=$rt_rc dir=$rt_rm_dir still-exists=$([ -e "$rt_rm_dir" ] && printf yes || printf no)"
fi
# Malformed or non-string/empty homepage entries in tools.json must fail closed (never silently fall back).
mkdir -p "$work/fake/.github/release" "$work/fake/tools"
cp "$readme" "$work/fake/tools/release-readme.sh"
for bad_case in \
    'unterminated:{"bgrep":{"homepage":"https://blood-lang.org' \
    'non-string:{"bgrep":{"homepage":null}}' \
    'bool:{"bgrep":{"homepage":true}}' \
    'empty:{"bgrep":{"homepage":""}}' \
    'truncated:{"bgrep":{"homepage":"https://blood-lang.org/bgrep"}'; do
    label=${bad_case%%:*}
    payload=${bad_case#*:}
    printf '%s' "$payload" > "$work/fake/.github/release/tools.json"
    bad_rc=0
    sh "$work/fake/tools/release-readme.sh" macos bgrep 1.0.0 bgrep-1.0.0-macos-arm64.tar.gz >/dev/null 2>&1 || bad_rc=$?
    if [ "$bad_rc" -eq 2 ]; then
        pass "malformed tools.json ($label) fails closed"
    else
        bad "malformed tools.json ($label) returned rc=$bad_rc, want 2"
    fi
done
# The release build runs the builders in a trimmed copy of the repo; tools.json must reach it.
stage=$root/.github/release/build.sh
if [ ! -f "$stage" ]; then
    skip ".github/release/build.sh is not in this checkout (staging control skipped)"
else
    if grep -q 'cp .*\.github/release/tools\.json' "$stage" && grep -q -- '--channel "$channel" --app "$app"' "$stage"; then
        pass ".github/release/build.sh stages tools.json and passes --channel and --app"
    else
        bad ".github/release/build.sh does not stage tools.json or pass --channel and --app"
    fi
    if grep -q 'cp .*LICENSE.*UNICODE-LICENSE\.txt.*THIRD-PARTY-NOTICES\.md' "$stage"; then
        pass ".github/release/build.sh stages LICENSE, UNICODE-LICENSE.txt and THIRD-PARTY-NOTICES.md"
    else
        bad ".github/release/build.sh does not stage LICENSE, UNICODE-LICENSE.txt and THIRD-PARTY-NOTICES.md"
    fi
fi
# The Windows README template lists the notices and names the channel manifest.
win_tpl=$here/win-release-readme.md
if [ ! -f "$win_tpl" ]; then
    skip "win-release-readme.md is not in this checkout (Windows README template control skipped)"
else
    if grep -qxF -- '- `THIRD-PARTY-NOTICES.md` (third-party component notices)' "$win_tpl"; then
        pass "Windows README template lists THIRD-PARTY-NOTICES.md"
    else
        bad "Windows README template does not list THIRD-PARTY-NOTICES.md"
    fi
    if grep -qF 'https://anoma.ly/release/%TOOL%/cli/%CHANNEL%.json' "$win_tpl"; then
        pass "Windows README template links the channel manifest"
    else
        bad "Windows README template does not link the channel manifest"
    fi
fi
# The Windows workflow fills %CHANNEL% and stages THIRD-PARTY-NOTICES.md into the zip.
win_wf=$root/.github/workflows/tool-windows-release.yml
if [ ! -f "$win_wf" ]; then
    skip ".github/workflows/tool-windows-release.yml is not in this checkout (Windows workflow control skipped)"
else
    if grep -qF '.Replace("%CHANNEL%", $env:CHANNEL)' "$win_wf"; then
        pass "Windows workflow substitutes %CHANNEL% with the workflow channel"
    else
        bad "Windows workflow does not substitute %CHANNEL% with the workflow channel"
    fi
    if grep -qF 'Copy-Item -LiteralPath "THIRD-PARTY-NOTICES.md"' "$win_wf"; then
        pass "Windows workflow stages THIRD-PARTY-NOTICES.md"
    else
        bad "Windows workflow does not stage THIRD-PARTY-NOTICES.md"
    fi
fi
# The AUR and Homebrew packages install the third-party notices alongside the binary.
aur_stage=$root/.github/release/stage-aur.sh
if [ ! -f "$aur_stage" ]; then
    skip ".github/release/stage-aur.sh is not in this checkout (AUR staging control skipped)"
else
    if grep -qF 'install -Dm644 "\$srcdir/THIRD-PARTY-NOTICES.md" "\$pkgdir/usr/share/licenses/\$pkgname/THIRD-PARTY-NOTICES.md"' "$aur_stage"; then
        pass ".github/release/stage-aur.sh installs THIRD-PARTY-NOTICES.md under the licence directory"
    else
        bad ".github/release/stage-aur.sh does not install THIRD-PARTY-NOTICES.md under the licence directory"
    fi
fi
brew_stage=$root/.github/release/stage-homebrew.sh
if [ ! -f "$brew_stage" ]; then
    skip ".github/release/stage-homebrew.sh is not in this checkout (Homebrew staging control skipped)"
else
    if grep -qF 'prefix.install "THIRD-PARTY-NOTICES.md"' "$brew_stage"; then
        pass ".github/release/stage-homebrew.sh installs THIRD-PARTY-NOTICES.md"
    else
        bad ".github/release/stage-homebrew.sh does not install THIRD-PARTY-NOTICES.md"
    fi
fi
# The tarball builders ship both notices; rt_notices must name them or stop when one is missing.
mkdir -p "$work/notices-ok" "$work/notices-missing" "$work/notices-no-tp"
: > "$work/notices-ok/UNICODE-LICENSE.txt"
: > "$work/notices-ok/THIRD-PARTY-NOTICES.md"
: > "$work/notices-ok/LICENSE"
notices_out=$(cd "$work/notices-ok" &&
    sh -c 'rt_prog=probe; . "$1"; rt_notices; printf "%s %s %s\n" "$unicode_notice" "$third_party_notices" "$license"' \
        sh "$root/tools/release-tarball-lib.sh" 2>"$work/notices-ok.err")
if [ "$notices_out" = "UNICODE-LICENSE.txt THIRD-PARTY-NOTICES.md LICENSE" ]; then
    pass "rt_notices names UNICODE-LICENSE.txt, THIRD-PARTY-NOTICES.md and LICENSE"
else
    bad "rt_notices set '$notices_out', want 'UNICODE-LICENSE.txt THIRD-PARTY-NOTICES.md LICENSE' (err: $(head -n 1 "$work/notices-ok.err"))"
fi
notices_rc=0
(cd "$work/notices-missing" &&
    sh -c 'rt_prog=probe; . "$1"; rt_notices' sh "$root/tools/release-tarball-lib.sh") \
    >/dev/null 2>"$work/notices-missing.err" || notices_rc=$?
if [ "$notices_rc" -eq 2 ] && grep -q 'no UNICODE-LICENSE.txt at the repository root' "$work/notices-missing.err"; then
    pass "rt_notices fails closed without UNICODE-LICENSE.txt"
else
    bad "rt_notices without UNICODE-LICENSE.txt returned rc=$notices_rc (err: $(head -n 1 "$work/notices-missing.err"))"
fi
: > "$work/notices-no-tp/UNICODE-LICENSE.txt"
: > "$work/notices-no-tp/LICENSE"
notices_tp_rc=0
(cd "$work/notices-no-tp" &&
    sh -c 'rt_prog=probe; . "$1"; rt_notices' sh "$root/tools/release-tarball-lib.sh") \
    >/dev/null 2>"$work/notices-no-tp.err" || notices_tp_rc=$?
if [ "$notices_tp_rc" -eq 2 ] && grep -q 'no THIRD-PARTY-NOTICES.md at the repository root' "$work/notices-no-tp.err"; then
    pass "rt_notices fails closed without THIRD-PARTY-NOTICES.md"
else
    bad "rt_notices without THIRD-PARTY-NOTICES.md returned rc=$notices_tp_rc (err: $(head -n 1 "$work/notices-no-tp.err"))"
fi

# --- the registry itself ----------------------------------------------------------------------
if awk -F '\t' '!/^[ \t]*#/ && NF >= 2 { print $2 }' "$targets" |
    grep -qE '/Users/|/home/|\.ts\.net|apps/|BLOOD_'; then
    bad "the TSV about column names a private or internal detail"
else
    pass "every TSV about cell is public-safe"
fi

# --- usage ------------------------------------------------------------------------------------
usage_rc() { # expected exit, args...
    _want=$1
    shift
    sh "$readme" "$@" >/dev/null 2>&1
    _got=$?
    if [ "$_got" = "$_want" ]; then
        return 0
    fi
    printf 'release-readme-test: %s exited %s, want %s\n' "$*" "$_got" "$_want" >&2
    return 1
}
if usage_rc 0 --help; then pass "usage: --help exits 0"; else bad "usage: --help exits 0"; fi
if usage_rc 2; then pass "usage: no arguments exits 2"; else bad "usage: no arguments exits 2"; fi
if usage_rc 2 linux bgrep 1.2.3 x.tar.gz; then
    pass "usage: linux without its platform note exits 2"
else
    bad "usage: linux without its platform note exits 2"
fi
if usage_rc 2 macos bgrep 1.2.3 x.tar.gz note; then
    pass "usage: macos with a platform note exits 2"
else
    bad "usage: macos with a platform note exits 2"
fi
if usage_rc 2 FreeBSD bgrep 1.2.3 x.tar.gz note; then
    pass "usage: an unknown platform exits 2"
else
    bad "usage: an unknown platform exits 2"
fi
if usage_rc 2 --channel beta macos bgrep 1.2.3 x.tar.gz; then
    pass "usage: an unknown channel exits 2"
else
    bad "usage: an unknown channel exits 2"
fi
if usage_rc 2 --channel; then
    pass "usage: --channel without a value exits 2"
else
    bad "usage: --channel without a value exits 2"
fi
if usage_rc 0 --channel dev macos bgrep 1.2.3 x.tar.gz; then
    pass "usage: --channel dev exits 0"
else
    bad "usage: --channel dev exits 0"
fi

printf '\n'
if [ "$fail" -gt 0 ]; then
    if [ "$skips" -gt 0 ]; then
        printf 'release-readme-test: FAILED: %s of %s check(s) failed (%s skipped)\n' "$fail" "$total" "$skips"
    else
        printf 'release-readme-test: FAILED: %s of %s check(s) failed\n' "$fail" "$total"
    fi
    exit 1
fi
if [ "$strict" -eq 1 ] && [ "$skips" -gt 0 ]; then
    printf 'release-readme-test: FAILED: %s skipped check(s) in strict mode\n' "$skips"
    exit 1
fi
if [ "$skips" -gt 0 ]; then
    printf 'release-readme-test: ok: %s check(s) (%s skipped)\n' "$total" "$skips"
else
    printf 'release-readme-test: ok: %s check(s)\n' "$total"
fi
