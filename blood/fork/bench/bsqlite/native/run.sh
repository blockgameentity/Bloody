#!/bin/sh
# Stage std, pkg/bsqlite, and bench/bsqlite/native into a workspace and run
# blood check / bench / profile / build without modifying root workspace.blood.
#
# Usage:
#   sh bench/bsqlite/native/run.sh bench [blood bench args...]
#   sh bench/bsqlite/native/run.sh profile [blood profile args...]
#   sh bench/bsqlite/native/run.sh check
#   sh bench/bsqlite/native/run.sh build -o OUT
#
# Environment:
#   BLOOD      Compiler binary or name on PATH (default: blood)
#   STAGE_DIR  Optional persistent directory holding both ws/ and db/ so a warm
#              store matches its staged checkout root across repeated runs.
set -eu
unset CDPATH

CALL_DIR=$(pwd -P)
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)

CMD=${1:-bench}
if [ "$#" -gt 0 ]; then
    shift
fi

case "$CMD" in
    bench|profile|check|build) ;;
    -h|--help|help)
        sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        printf 'usage: %s [bench|profile|check|build] [args...]\n' "$0" >&2
        exit 2
        ;;
esac

resolve_path() {
    case "$1" in
        ""|-|/*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "${CALL_DIR%/}" "$1" ;;
    esac
}

resolve_diff_asm() {
    case "$1" in
        ""|-|:*|/*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "${CALL_DIR%/}" "$1" ;;
    esac
}

resolve_path_or_tag() {
    val=$1
    force_path=$2
    if [ "$force_path" -eq 1 ]; then
        resolve_path "$val"
        return
    fi
    case "$val" in
        ""|-) printf '%s\n' "$val" ;;
        /*) printf '%s\n' "$val" ;;
        */*|.|..|*.json|*.jsonl) printf '%s/%s\n' "${CALL_DIR%/}" "$val" ;;
        *\\*)
            if [ "$CMD" = "profile" ]; then
                printf '%s/%s\n' "${CALL_DIR%/}" "$val"
            else
                printf '%s\n' "$val"
            fi
            ;;
        *) printf '%s\n' "$val" ;;
    esac
}

if [ -z "${BLOOD:-}" ]; then
    found=$(command -v blood || true)
    [ -n "$found" ] || { printf 'run.sh: set BLOOD or put blood on PATH\n' >&2; exit 1; }
    BLOOD=$(resolve_path "$found")
else
    case "$BLOOD" in
        */*) BLOOD=$(resolve_path "$BLOOD") ;;
        *)
            found=$(command -v "$BLOOD" || true)
            [ -n "$found" ] || { printf 'run.sh: BLOOD command not found: %s\n' "$BLOOD" >&2; exit 1; }
            BLOOD=$(resolve_path "$found")
            ;;
    esac
fi

KEEP_STAGE=0
CREATED_TOP=""
if [ -n "${STAGE_DIR:-}" ]; then
    BASE=$(resolve_path "$STAGE_DIR")
    if [ ! -e "$BASE" ]; then
        # Record the highest missing ancestor so rejection only removes what we created.
        probe=$BASE
        while [ ! -e "$probe" ]; do
            CREATED_TOP=$probe
            parent=$(dirname -- "$probe")
            [ "$parent" = "$probe" ] && break
            probe=$parent
        done
        mkdir -p "$BASE"
    fi
    KEEP_STAGE=1
else
    BASE=$(mktemp -d "${TMPDIR:-/tmp}/bsqlite-bench.XXXXXX")
fi
BASE=$(cd -- "$BASE" && pwd -P)

# Refuse staging inside any copied source tree or directly overlapping $ROOT.
bad_stage=0
if [ "$BASE/ws" = "$ROOT" ] || [ "$BASE" = "$ROOT" ]; then
    bad_stage=1
fi
for src in "$ROOT/std" "$ROOT/pkg/bsqlite" "$SCRIPT_DIR"; do
    case "$BASE" in
        "$src"|"$src"/*) bad_stage=1 ;;
    esac
done
if [ "$bad_stage" -eq 1 ]; then
    printf 'run.sh: STAGE_DIR (%s) must not overlap %s or its copied sources\n' "$BASE" "$ROOT" >&2
    if [ "$KEEP_STAGE" -eq 0 ]; then
        rm -rf "$BASE" 2>/dev/null || true
    elif [ -n "$CREATED_TOP" ]; then
        rm -rf "$CREATED_TOP" 2>/dev/null || true
    fi
    exit 2
fi

cleanup() {
    if [ "$KEEP_STAGE" -eq 0 ]; then
        chmod -R u+w "$BASE" 2>/dev/null || true
        rm -rf "$BASE"
    fi
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 129' HUP
trap 'trap - EXIT; cleanup; exit 130' INT
trap 'trap - EXIT; cleanup; exit 143' TERM

# Pre-scan before `--` for mode flags whose presence affects defaults or `--save`.
PASS_RELEASE=0
HAS_SAMPLY=0
if [ "$CMD" = "profile" ] || [ "$CMD" = "build" ]; then
    PASS_RELEASE=1
fi
for arg in "$@"; do
    [ "$arg" = "--" ] && break
    if [ "$CMD" = "profile" ]; then
        case "$arg" in
            --release|--prove|--profdata|--profdata=*|--static) PASS_RELEASE=0 ;;
            --samply) HAS_SAMPLY=1 ;;
        esac
    elif [ "$CMD" = "build" ]; then
        case "$arg" in
            --release|--dev) PASS_RELEASE=0 ;;
        esac
    fi
done

# Rewrite caller-relative file flags before changing directory into $WS.
REWRITE=1
argc=$#
while [ "$argc" -gt 0 ]; do
    arg=$1
    shift
    argc=$((argc - 1))
    if [ "$REWRITE" -eq 0 ]; then
        set -- "$@" "$arg"
        continue
    fi
    if [ "$arg" = "--" ]; then
        REWRITE=0
        set -- "$@" "$arg"
        continue
    fi
    case "$arg" in
        -o|--sums|--folded|--profdata|--twin|--std-store|--self-profile-trace)
            if [ "$argc" -gt 0 ]; then
                val=$1; shift; argc=$((argc - 1))
                set -- "$@" "$arg" "$(resolve_path "$val")"
            else
                set -- "$@" "$arg"
            fi
            ;;
        --emit-header)
            if [ "$argc" -gt 0 ]; then
                case "$1" in
                    -*) set -- "$@" "$arg" ;;
                    *) val=$1; shift; argc=$((argc - 1)); set -- "$@" "$arg" "$(resolve_path "$val")" ;;
                esac
            else
                set -- "$@" "$arg"
            fi
            ;;
        --diff-asm)
            if [ "$argc" -gt 0 ]; then
                val=$1; shift; argc=$((argc - 1))
                set -- "$@" "$arg" "$(resolve_diff_asm "$val")"
            else
                set -- "$@" "$arg"
            fi
            ;;
        --save)
            if [ "$argc" -gt 0 ]; then
                val=$1; shift; argc=$((argc - 1))
                set -- "$@" "$arg" "$(resolve_path_or_tag "$val" "$HAS_SAMPLY")"
            else
                set -- "$@" "$arg"
            fi
            ;;
        --compare)
            if [ "$argc" -gt 0 ]; then
                val=$1; shift; argc=$((argc - 1))
                set -- "$@" "$arg" "$(resolve_path_or_tag "$val" 0)"
            else
                set -- "$@" "$arg"
            fi
            ;;
        -o=*) set -- "$@" "-o=$(resolve_path "${arg#-o=}")" ;;
        --sums=*) set -- "$@" "--sums=$(resolve_path "${arg#--sums=}")" ;;
        --folded=*) set -- "$@" "--folded=$(resolve_path "${arg#--folded=}")" ;;
        --profdata=*) set -- "$@" "--profdata=$(resolve_path "${arg#--profdata=}")" ;;
        --twin=*) set -- "$@" "--twin=$(resolve_path "${arg#--twin=}")" ;;
        --std-store=*) set -- "$@" "--std-store=$(resolve_path "${arg#--std-store=}")" ;;
        --self-profile-trace=*) set -- "$@" "--self-profile-trace=$(resolve_path "${arg#--self-profile-trace=}")" ;;
        --emit-header=*) set -- "$@" "--emit-header=$(resolve_path "${arg#--emit-header=}")" ;;
        --diff-asm=*) set -- "$@" "--diff-asm=$(resolve_diff_asm "${arg#--diff-asm=}")" ;;
        --save=*) set -- "$@" "--save=$(resolve_path_or_tag "${arg#--save=}" "$HAS_SAMPLY")" ;;
        --compare=*) set -- "$@" "--compare=$(resolve_path_or_tag "${arg#--compare=}" 0)" ;;
        *) set -- "$@" "$arg" ;;
    esac
done

WS="$BASE/ws"
USE_DB="$BASE/db"
rm -rf "$WS/std" "$WS/pkg/bsqlite" "$WS/bench/bsqlite/native"
mkdir -p "$WS/pkg" "$WS/bench/bsqlite" "$USE_DB"
cp -R "$ROOT/std" "$WS/std"
cp -R "$ROOT/pkg/bsqlite" "$WS/pkg/bsqlite"
cp -R "$SCRIPT_DIR" "$WS/bench/bsqlite/native"
printf 'Workspace { members: ["std", "pkg/bsqlite", "bench/bsqlite/native"] }\n' >"$WS/workspace.blood"

cd -- "$WS"
rc=0
case "$CMD" in
    check)
        "$BLOOD" --db "$USE_DB" check bench/bsqlite/native/ "$@" || rc=$?
        ;;
    bench)
        "$BLOOD" --db "$USE_DB" bench bench/bsqlite/native/bench.blood "$@" || rc=$?
        ;;
    profile)
        if [ "$PASS_RELEASE" -eq 1 ]; then
            "$BLOOD" --db "$USE_DB" profile bsqlite_bench.main --release "$@" || rc=$?
        else
            "$BLOOD" --db "$USE_DB" profile bsqlite_bench.main "$@" || rc=$?
        fi
        ;;
    build)
        if [ "$PASS_RELEASE" -eq 1 ]; then
            "$BLOOD" --db "$USE_DB" build --release bsqlite_bench.main "$@" || rc=$?
        else
            "$BLOOD" --db "$USE_DB" build bsqlite_bench.main "$@" || rc=$?
        fi
        ;;
esac
exit "$rc"