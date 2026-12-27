# tools/release-tarball-lib.sh — the steps tools/build-linux-tarballs.sh and
# tools/build-macos-tarball.sh share. Source it after setting rt_prog; POSIX sh.
#
#   rt_prog=build-macos-tarball
#   . "$(dirname "$0")/release-tarball-lib.sh"
#   rt_args "$@"        # [--channel c] [--app d] tool version blood out, root, app, pkg, entry; cds to the repo root
#   rt_need tar "install tar"
#   rt_outdir           # makes $out absolute
#   rt_workdir db logs stage
#   rt_load "$db" "$log" macos-arm64
#   rt_notices          # unicode_notice, third_party_notices, license
#   rt_gate 1 "the macOS asset" "$tarfile"

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf '%s: %s\n' "$rt_prog" "$*" >&2
    keep=1
    exit 2
}

rt_need() { # command, install hint
    command -v "$1" >/dev/null 2>&1 || die "missing $1; $2"
}

rt_args() {
    channel=stable
    app=
    while [ $# -gt 0 ]; do
        case $1 in
            -h | --help)
                usage
                exit 0
                ;;
            --channel)
                [ $# -ge 2 ] || die "--channel needs a value: dev or stable"
                channel=$2
                shift 2
                ;;
            --app)
                [ $# -ge 2 ] && [ -n "$2" ] || die "--app needs a non-empty app directory name under apps/"
                app=$2
                shift 2
                ;;
            --)
                shift
                break
                ;;
            -*)
                die "unknown option: '$1'"
                ;;
            *)
                break
                ;;
        esac
    done
    [ $# -eq 4 ] || {
        usage >&2
        exit 2
    }

    tool=$1
    version=$2
    blood=$3
    out=$4
    [ -n "$app" ] || app=$tool

    case $tool in
        '' | *[!a-z0-9-]*) die "the tool name must be lower-case letters, digits and dashes: '$tool'" ;;
        -* | *-) die "the tool name must not begin or end with a dash: '$tool'" ;;
    esac
    case $app in
        '' | *[!a-z0-9-]*) die "the app name must be lower-case letters, digits and dashes: '$app'" ;;
        -* | *-) die "the app name must not begin or end with a dash: '$app'" ;;
    esac
    case $version in
        '' | *[!0-9A-Za-z.+~-]*) die "the version must look like 0.1.0: '$version'" ;;
    esac

    root=$(CDPATH= cd "$(dirname "$0")/.." && pwd) || die "cannot locate the repository root"
    cd "$root" || die "cannot enter $root"

    pkg=apps/$app/package.blood
    [ -f "$pkg" ] || die "no such app: $pkg (apps/<app>/package.blood is the app's manifest)"
    [ -f tools/check-release-tarball.sh ] || die "tools/check-release-tarball.sh is missing"
    [ -f tools/release-readme.sh ] || die "tools/release-readme.sh is missing"
    # Render one README up front, so a bad channel or registry row fails before any build does;
    # tools/release-readme.sh owns those rules and names the fault on stderr.
    sh tools/release-readme.sh --channel "$channel" macos "$tool" "$version" "$tool.tar.gz" \
        >/dev/null || die "tools/release-readme.sh cannot render $tool's README for channel '$channel'"

    entry=$(awk '
        /^[[:space:]]*\/\// { next }
        !match($0, /(^|[,{[:space:]])entry[[:space:]]*:/) { next }
        {
            s = substr($0, RSTART + RLENGTH)
            if (!match(s, /"[^"]*"/)) next
            print substr(s, RSTART + 1, RLENGTH - 2)
            exit
        }
    ' "$pkg") || die "cannot read $pkg"
    [ -n "$entry" ] || die "$pkg has no entry: \"<def>\" line"
    printf '%s\n' "$entry" | grep -Eq '^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)+$' ||
        die "$pkg has a malformed entry def: '$entry' (expected a.b or apps.a.main)"

    case $blood in
        */*) case $blood in /*) ;; *) blood=$root/$blood ;; esac ;;
        *)
            found=$(command -v "$blood" 2>/dev/null) || die "no blood compiler named '$blood' on PATH"
            blood=$found
            ;;
    esac
    [ -x "$blood" ] || die "the blood compiler is not executable: $blood"
}

rt_outdir() {
    mkdir -p "$out" || die "cannot create $out"
    out=$(CDPATH= cd "$out" && pwd) || die "cannot enter $out"
}

rt_workdir() { # subdirectories to create under $work
    work=
    keep=${BLOOD_KEEP_WORK:-0}
    _rt_cleaned=0
    trap rt_cleanup EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    work=$(mktemp -d "${TMPDIR:-/tmp}/build-$tool.XXXXXX") || die "cannot create a temporary directory"
    for d in "$@"; do
        mkdir -p "$work/$d"
    done
}

rt_cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    [ "${_rt_cleaned:-0}" = 0 ] || return 0
    _rt_cleaned=1
    if [ -n "${work:-}" ] && [ "${keep:-0}" = 1 ]; then
        printf '%s: staging kept at %s\n' "$rt_prog" "$work" >&2
    elif [ -n "${work:-}" ]; then
        rm -rf -- "$work"
    fi
}

# Stage-loads the workspace into a database and sets $db, so the pinned seed does not check
# unrelated test files that rely on post-seed compiler fixes (matching seed-load-check).
# BLOOD_SHARED_DB reuses one database across calls and loads it only while it is empty;
# otherwise the caller's own database is loaded.
rt_load() { # database, log, label for failures
    db=$1
    if [ -n "${BLOOD_SHARED_DB:-}" ]; then
        db=$BLOOD_SHARED_DB
        if [ -d "$db" ] && [ -n "$(ls -A "$db" 2>/dev/null)" ]; then
            return 0
        fi
    fi
    mkdir -p "$db"
    if ! "$blood" --db "$db" load --stage-only . > "$2" 2>&1; then
        printf 'FAILED\n'
        tail -n 20 "$2" >&2
        die "blood load failed for $3 (full log: $2)"
    fi
}

rt_notices() {
    if [ -f UNICODE-LICENSE.txt ]; then
        unicode_notice=UNICODE-LICENSE.txt
    else
        die "no UNICODE-LICENSE.txt at the repository root"
    fi

    if [ -f THIRD-PARTY-NOTICES.md ]; then
        third_party_notices=THIRD-PARTY-NOTICES.md
    else
        die "no THIRD-PARTY-NOTICES.md at the repository root"
    fi

    if [ -f LICENSE-APACHE ] && [ -f LICENSE-MIT ]; then
        license=$work/LICENSE
        cat LICENSE-APACHE LICENSE-MIT > "$license"
    elif [ -f LICENSE ]; then
        license=LICENSE
    else
        die "no LICENSE or LICENSE-APACHE + LICENSE-MIT at the repository root"
    fi
}

rt_gate() { # asset count, what the assets are, tarballs...
    count=$1
    what=$2
    shift 2
    printf '  gate       tools/check-release-tarball.sh --strict\n'
    gate_log=$work/logs/gate.log
    status=0
    sh tools/check-release-tarball.sh --strict --name "$tool" "$@" > "$gate_log" 2>&1 || status=$?
    cat "$gate_log"
    [ "$status" -eq 0 ] || die "the release gate rejected $what (log: $gate_log)"
    if grep -q '^skip ' "$gate_log"; then
        die "the release gate skipped a check; --strict must inspect every asset"
    fi
    grep -q "^check-release-tarball: ok: $count asset(s), 0 check(s) skipped\$" "$gate_log" ||
        die "the release gate did not report $count clean asset(s) for $what (log: $gate_log)"
}