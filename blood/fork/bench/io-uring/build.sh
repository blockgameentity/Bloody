#!/bin/sh
# Stages std, the minimal pkg/ closure, and bench/io-uring into an isolated
# workspace (leaving root workspace.blood untouched) and runs build, check,
# lint, or test.
#
# Usage:
#   sh bench/io-uring/build.sh [output-path]
#   sh bench/io-uring/build.sh build [output-path]
#   sh bench/io-uring/build.sh check
#   sh bench/io-uring/build.sh lint
#   sh bench/io-uring/build.sh test [blood test args...]
#
# Environment:
#   BLOOD      Compiler binary or command on PATH (default: blood)
#   STAGE_DIR  Optional persistent directory holding ws/ and db/ for warm rebuilds
set -eu
unset CDPATH

call_dir=$(pwd -P)
here=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -P -- "$here/../.." && pwd -P)

cmd="build"
if [ "$#" -gt 0 ]; then
    case "$1" in
        build|check|lint|test)
            cmd=$1
            shift
            ;;
        -h|--help|help)
            awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
            exit 0
            ;;
        -*)
            printf 'error: unknown option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
fi

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "${call_dir%/}" "$1" ;;
    esac
}

out="$here/io-uring-bench"
if [ "$cmd" = "build" ]; then
    if [ "$#" -gt 1 ]; then
        printf 'error: build accepts at most one output path\n' >&2
        exit 2
    fi
    if [ "$#" -eq 1 ]; then
        out=$(resolve_path "$1")
    fi
elif [ "$cmd" = "check" ] || [ "$cmd" = "lint" ]; then
    if [ "$#" -gt 0 ]; then
        printf 'error: %s takes no extra arguments\n' "$cmd" >&2
        exit 2
    fi
fi

stage_marker=".io-uring-bench-stage"
stage_pkgs="html schedule tls http proto grpc bsqlite verify"

die_stage() {
    printf 'error: %s\n' "$1" >&2
    exit 2
}

reject_symlink() {
    if [ -L "$1" ]; then
        die_stage "STAGE_DIR component must not be a symlink: $1"
    fi
}

check_no_repo_overlap() {
    target=$1
    if [ "$target" = "/" ]; then
        die_stage "STAGE_DIR must not be /: $target"
    fi
    case "$target" in
        "$repo"|"$repo"/*) die_stage "STAGE_DIR must not lie inside the repository: $target" ;;
    esac
    case "$repo" in
        "$target"|"$target"/*) die_stage "STAGE_DIR must not contain the repository: $target" ;;
    esac
}

check_existing_stage_dir() {
    dir=$1
    reject_symlink "$dir"
    if [ -e "$dir" ]; then
        [ -d "$dir" ] || die_stage "STAGE_DIR component is not a directory: $dir"
        real=$(cd -P -- "$dir" && pwd -P)
        check_no_repo_overlap "$real"
        case "$real" in
            "$base"/*) ;;
            *) die_stage "STAGE_DIR component escapes STAGE_DIR: $dir -> $real" ;;
        esac
    fi
}

check_stage_entry() {
    entry=$1
    reject_symlink "$entry"
    if [ -d "$entry" ]; then
        real=$(cd -P -- "$entry" && pwd -P)
        check_no_repo_overlap "$real"
        case "$real" in
            "$base"/*) ;;
            *) die_stage "STAGE_DIR entry escapes STAGE_DIR: $entry -> $real" ;;
        esac
    fi
}

validate_stage_base() {
    check_no_repo_overlap "$base"
    reject_symlink "$base/$stage_marker"
    if [ -e "$base/$stage_marker" ] && [ ! -f "$base/$stage_marker" ]; then
        die_stage "STAGE_DIR marker is not a regular file: $base/$stage_marker"
    fi
    if ! entries=$(ls -A -- "$base"); then
        die_stage "STAGE_DIR is not readable: $base"
    fi
    if [ -n "$entries" ]; then
        if [ ! -f "$base/$stage_marker" ]; then
            die_stage "STAGE_DIR is non-empty and not owned by build.sh (missing $stage_marker): $base"
        fi
        if ! marker_val=$(cat -- "$base/$stage_marker") || [ "$marker_val" != "io-uring-bench-stage-v1" ]; then
            die_stage "STAGE_DIR marker is invalid or unreadable: $base/$stage_marker"
        fi
    fi
    for d in "$base/ws" "$base/db" "$base/ws/pkg" "$base/ws/bench"; do
        check_existing_stage_dir "$d"
    done
    for e in "$base/ws/std" "$base/ws/bench/io-uring" "$base/ws/workspace.blood"; do
        check_stage_entry "$e"
    done
    if [ -e "$base/ws/workspace.blood" ] && [ ! -f "$base/ws/workspace.blood" ]; then
        die_stage "STAGE_DIR workspace.blood is not a regular file: $base/ws/workspace.blood"
    fi
    for p in $stage_pkgs; do
        check_stage_entry "$base/ws/pkg/$p"
    done
    if ! stage_links=$(find -P "$base" -type l); then
        die_stage "STAGE_DIR could not be scanned for symlinks: $base"
    fi
    if [ -n "$stage_links" ]; then
        first_link=$(printf '%s\n' "$stage_links" | sed -n '1p')
        die_stage "STAGE_DIR must not contain symlinks: $first_link"
    fi
}

# Validate user-supplied STAGE_DIR before resolving BLOOD or creating/deleting anything.
keep_stage=0
stage_exists=0
raw_base=""
base=""
if [ -n "${STAGE_DIR:-}" ]; then
    keep_stage=1
    raw_base=$(resolve_path "$STAGE_DIR")
    while [ "$raw_base" != "/" ] && [ "${raw_base%/}" != "$raw_base" ]; do
        raw_base=${raw_base%/}
    done
    if [ -e "$raw_base" ] || [ -L "$raw_base" ]; then
        reject_symlink "$raw_base"
        [ -d "$raw_base" ] || die_stage "STAGE_DIR is not a directory: $raw_base"
        base=$(cd -P -- "$raw_base" && pwd -P)
        validate_stage_base
        stage_exists=1
    else
        probe=$raw_base
        suffix=""
        while [ ! -e "$probe" ] && [ ! -L "$probe" ]; do
            seg=$(basename -- "$probe")
            if [ "$seg" = ".." ] || [ "$seg" = "." ]; then
                die_stage "STAGE_DIR contains '.' or '..' below a missing directory: $raw_base"
            fi
            suffix=${suffix:+$seg/$suffix}
            [ -n "$suffix" ] || suffix=$seg
            probe=$(dirname -- "$probe")
        done
        [ -d "$probe" ] || die_stage "STAGE_DIR parent is not a directory: $probe"
        probe_real=$(cd -P -- "$probe" && pwd -P)
        raw_base="${probe_real%/}/$suffix"
        check_no_repo_overlap "$raw_base"
    fi
fi

blood=${BLOOD:-blood}
case "$blood" in
    */*) blood=$(resolve_path "$blood") ;;
    *)
        found=$(command -v "$blood" || true)
        if [ -z "$found" ]; then
            printf 'error: compiler not found: %s (set BLOOD)\n' "$blood" >&2
            exit 1
        fi
        blood=$(resolve_path "$found")
        ;;
esac

if [ "$keep_stage" -eq 1 ]; then
    if [ "$stage_exists" -eq 0 ]; then
        mkdir -p -- "$raw_base"
        reject_symlink "$raw_base"
        base=$(cd -P -- "$raw_base" && pwd -P)
    fi
    validate_stage_base
    if [ ! -e "$base/$stage_marker" ]; then
        (set -C; printf 'io-uring-bench-stage-v1\n' >"$base/$stage_marker")
    fi
else
    base=$(mktemp -d "${TMPDIR:-/tmp}/io-uring-bench.XXXXXX")
    base=$(cd -P -- "$base" && pwd -P)
fi

cleanup() {
    if [ "$keep_stage" -eq 0 ] && [ -n "$base" ]; then
        rm -rf "$base"
    fi
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

if [ "$keep_stage" -eq 0 ]; then
    check_no_repo_overlap "$base"
    printf 'io-uring-bench-stage-v1\n' >"$base/$stage_marker"
fi

ws="$base/ws"
db="$base/db"
for d in "$ws" "$db" "$ws/pkg" "$ws/bench"; do
    check_existing_stage_dir "$d"
    mkdir -p "$d"
    check_existing_stage_dir "$d"
done
for e in "$ws/std" "$ws/bench/io-uring" "$ws/workspace.blood"; do
    check_stage_entry "$e"
done
rm -rf "$ws/std" "$ws/bench/io-uring"
cp -R "$repo/std" "$ws/std"
for p in $stage_pkgs; do
    check_stage_entry "$ws/pkg/$p"
    rm -rf "$ws/pkg/$p"
    cp -R "$repo/pkg/$p" "$ws/pkg/$p"
done
cp -R "$here" "$ws/bench/io-uring"
rm -rf "$ws/bench/io-uring/io-uring-bench" "$ws/bench/io-uring/out"

if [ -e "$ws/workspace.blood" ] && [ ! -f "$ws/workspace.blood" ]; then
    die_stage "STAGE_DIR workspace.blood is not a regular file: $ws/workspace.blood"
fi
# Write a fresh file and rename so a hard-linked workspace.blood is never truncated.
ws_tmp=$(mktemp "$ws/.workspace.blood.XXXXXX")
cat >"$ws_tmp" <<'EOF'
Workspace {
    members: ["std", "pkg/html", "pkg/schedule", "pkg/tls", "pkg/tls/io", "pkg/http", "pkg/proto", "pkg/grpc", "pkg/bsqlite", "pkg/verify", "bench/io-uring"]
}
EOF
mv -f "$ws_tmp" "$ws/workspace.blood"

cd -P -- "$ws"
if ! db_entries=$(ls -A -- "$db"); then
    die_stage "STAGE_DIR/db is not readable: $db"
fi
if [ ! -e "$db/store" ] && [ -z "$db_entries" ]; then
    BLOOD_STD_STORE=0 "$blood" --db "$db" load --stage-only .
    frozen="--read-only-store"
else
    frozen=""
fi

case "$cmd" in
    check)
        # shellcheck disable=SC2086
        BLOOD_STD_STORE=0 "$blood" --db "$db" $frozen check bench/io-uring/
        ;;
    lint)
        # shellcheck disable=SC2086
        BLOOD_STD_STORE=0 "$blood" --db "$db" $frozen lint --json bench/io-uring/
        ;;
    test)
        # shellcheck disable=SC2086
        BLOOD_STD_STORE=0 "$blood" --db "$db" $frozen test "$@" bench/io-uring/src/bench_tests.blood
        ;;
    build)
        mkdir -p "$(dirname -- "$out")"
        # shellcheck disable=SC2086
        BLOOD_STD_STORE=0 "$blood" --db "$db" $frozen build --release bench.io_uring.main -o "$out"
        ;;
esac
