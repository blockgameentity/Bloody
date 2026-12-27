#!/bin/sh
# tools/tls-audit-dump.sh — reproduce LLVM IR and disassembly for Blood's TLS/crypto target.
#
# Usage:
#   tools/tls-audit-dump.sh [options] <out-dir>
#
# Options:
#   --harness NAME   Verification target: binsec (default) or wycheproof
#   --blood PATH     Path or command name for the blood compiler (default: blood)
#   --cc PATH        C/LLVM compiler driver (default: $BLOOD_CC, clang, or cc)
#   --objdump PATH   Disassembler (default: llvm-objdump, else objdump)
#   --target TRIPLE  Target triple passed to `blood build --target`
#   --cpu CPU        CPU profile exported as BLOOD_CPU (default: $BLOOD_CPU or compiler default)
#   --lto MODE       LTO mode for the binary build: off (default), thin, or full
#   --opt LEVEL      Optimization level for the binary build: 0, 1, 2, or 3
#   --ir-only        Emit LLVM IR and metadata only; skip linking and disassembly
#   --force          Replace existing dump outputs inside a non-empty <out-dir>
#                    (requires a valid .tls-audit-dump-marker ownership file)
#   --dry-run        Print the resolved configuration and commands without executing builds
#   -h, --help       Show this help text and exit
#
# Notes:
#   - Stages `package.blood`, `std/`, `pkg/verify/`, `pkg/tls/`, and the chosen harness into a temporary
#     workspace with `cp -R -P` (without following symlinks) and a fresh `--db` store.
#     The source checkout is never modified.
#   - Rejects symlink <out-dir> (including dangling symlinks), `/`, the repository root,
#     and `$HOME`. Writes `.tls-audit-dump-marker` containing `blood-tls-audit-dump-v1`
#     when populating <out-dir>; `--force` refuses any non-empty directory without a
#     matching regular marker file.
#   - Scrubs all ambient `BLOOD_*` variables (retaining only `BLOOD_JOBS` and `BLOOD_OFFLINE`,
#     plus the resolved `--cc` and `--cpu` values) and `LLVM_PROFILE_FILE`, and forces
#     `BLOOD_STD_STORE=0`, `BLOOD_OBJ_CACHE=0`, `BLOOD_DAEMON=0`, and a staged `0700`
#     `XDG_CACHE_HOME` (leaving `BLOOD_CACHE_DIR` unset) so builds compile directly from the
#     staged checkout with no cached objects or ambient `BLOOD_*` overrides. Ambient `BLOOD_LTO` and
#     `BLOOD_NO_LTO` are ignored; pass `--lto` to select a non-default LTO mode.
#   - `--lto` and `--opt` apply only to the linked binary build; `blood build --emit-ir`
#     exports plain un-LTO'd release IR and rejects `--lto` and `--opt`.
#   - Runs `objdump -d` and `nm -n` from inside <out-dir> on relative `bin/<harness>` so
#     `asm/` outputs and `SHA256SUMS.txt` are independent of the output directory path.
#   - `metadata.txt` records `git rev-parse HEAD`, working-tree cleanliness, `blood --version`,
#     `cc --version`, and the target triple. Wall-clock timestamps and absolute local paths
#     are omitted from `metadata.txt` to preserve deterministic output across runs.
#
# Outputs written under <out-dir>:
#   .tls-audit-dump-marker Ownership marker (`blood-tls-audit-dump-v1`; excluded from SHA256SUMS.txt)
#   metadata.txt           Commit, toolchain versions, target triple, and build flags
#   ir/                    LLVM IR shards (`0000-*.ll`), `MANIFEST.txt`, and `bootstrap.sh`
#   bin/<harness>          Release executable with symbols (omitted under --ir-only)
#   asm/<harness>.s        Output of `objdump -d` / `llvm-objdump -d` (omitted under --ir-only)
#   asm/<harness>.nm.txt   Output of `nm -n` when `nm` is installed (omitted under --ir-only)
#   SHA256SUMS.txt         Sorted SHA-256 digests of the generated dump outputs
#
# Exit status: 0 on success, 1 on build/runtime failure, 2 on invalid usage or missing tool.
set -eu
LC_ALL=C
export LC_ALL

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

die() {
    printf 'tls-audit-dump: %s\n' "$*" >&2
    exit 1
}

die_usage() {
    printf 'tls-audit-dump: %s\n' "$*" >&2
    exit 2
}

require_value() {
    if [ "$2" -lt 2 ]; then
        die_usage "option $1 requires an argument"
    fi
}

MARKER_FILE=".tls-audit-dump-marker"
MARKER_VALUE="blood-tls-audit-dump-v1"

strip_trailing_slashes() {
    _p=$1
    while :; do
        case "$_p" in
            / | .) break ;;
            */) _p=${_p%/} ;;
            */.) _p=${_p%/.} ;;
            *) break ;;
        esac
        [ -n "$_p" ] || _p="/"
    done
    printf '%s\n' "$_p"
}

reject_unsafe_out_dir() {
    _cand=$1
    [ "$_cand" != "/" ] || die_usage "refusing to write directly into /"
    [ "$_cand" != "$repo_root" ] || die_usage "refusing to write directly into repository root: $_cand"
    if [ -n "$home_phys" ] && [ "$_cand" = "$home_phys" ]; then
        die_usage "refusing to write directly into HOME: $_cand"
    fi
}

cleanup() {
    trap '' HUP INT TERM
    trap - EXIT
    if [ -n "${sums_tmp:-}" ] && [ -e "$sums_tmp" ]; then
        rm -f -- "$sums_tmp"
    fi
    if [ -n "${stage_dir:-}" ] && [ -e "$stage_dir" ]; then
        rm -rf -- "$stage_dir"
    fi
}

resolve_cmd() {
    _spec=$1
    _label=$2
    case "$_spec" in
        */*)
            [ -f "$_spec" ] || die_usage "$_label not found: $_spec"
            [ -x "$_spec" ] || die_usage "$_label is not executable: $_spec"
            _dir=$(CDPATH='' cd -- "$(dirname -- "$_spec")" && pwd -P)
            printf '%s/%s\n' "$_dir" "$(basename -- "$_spec")"
            ;;
        *)
            _found=$(command -v "$_spec" 2>/dev/null || true)
            [ -n "$_found" ] || die_usage "$_label not found on PATH: $_spec"
            printf '%s\n' "$_found"
            ;;
    esac
}

print_quoted_cmd() {
    _first=1
    for _arg in "$@"; do
        if [ "$_first" -eq 0 ]; then
            printf ' '
        fi
        _first=0
        case "$_arg" in
            *[!A-Za-z0-9_./:=+-]* | '')
                printf "'%s'" "$(printf '%s' "$_arg" | sed "s/'/'\\\\''/g")"
                ;;
            *)
                printf '%s' "$_arg"
                ;;
        esac
    done
    printf '\n'
}

harness="binsec"
blood_spec="blood"
cc_spec="${BLOOD_CC:-}"
objdump_spec=""
target=""
cpu="${BLOOD_CPU:-}"
lto="off"
opt=""
ir_only=0
force=0
dry_run=0
out_dir=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --harness)
            require_value "$1" "$#"
            harness=$2
            shift 2
            ;;
        --harness=*)
            harness=${1#--harness=}
            shift
            ;;
        --blood)
            require_value "$1" "$#"
            blood_spec=$2
            shift 2
            ;;
        --blood=*)
            blood_spec=${1#--blood=}
            shift
            ;;
        --cc)
            require_value "$1" "$#"
            cc_spec=$2
            shift 2
            ;;
        --cc=*)
            cc_spec=${1#--cc=}
            shift
            ;;
        --objdump)
            require_value "$1" "$#"
            objdump_spec=$2
            shift 2
            ;;
        --objdump=*)
            objdump_spec=${1#--objdump=}
            shift
            ;;
        --target)
            require_value "$1" "$#"
            target=$2
            shift 2
            ;;
        --target=*)
            target=${1#--target=}
            shift
            ;;
        --cpu)
            require_value "$1" "$#"
            cpu=$2
            shift 2
            ;;
        --cpu=*)
            cpu=${1#--cpu=}
            shift
            ;;
        --lto)
            require_value "$1" "$#"
            lto=$2
            shift 2
            ;;
        --lto=*)
            lto=${1#--lto=}
            shift
            ;;
        --opt)
            require_value "$1" "$#"
            opt=$2
            shift 2
            ;;
        --opt=*)
            opt=${1#--opt=}
            shift
            ;;
        --ir-only)
            ir_only=1
            shift
            ;;
        --force)
            force=1
            shift
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            die_usage "unknown option: $1"
            ;;
        *)
            if [ -n "$out_dir" ]; then
                die_usage "unexpected extra argument: $1"
            fi
            out_dir=$1
            shift
            ;;
    esac
done

while [ "$#" -gt 0 ]; do
    if [ -n "$out_dir" ]; then
        die_usage "unexpected extra argument: $1"
    fi
    out_dir=$1
    shift
done

[ -n "$out_dir" ] || die_usage "missing required <out-dir> (run with --help for usage)"
out_dir=$(strip_trailing_slashes "$out_dir")
[ ! -L "$out_dir" ] || die_usage "refusing symlink output path: $out_dir"

case "$harness" in
    binsec)
        harness_src="tools/binsec/harness"
        harness_dst="harness"
        entry="binsec_harness.main"
        bin_name="binsec_harness"
        use_export_rt=1
        ;;
    wycheproof)
        harness_src="tools/wycheproof"
        harness_dst="tools/wycheproof"
        entry="wycheproof.main"
        bin_name="wycheproof"
        use_export_rt=0
        ;;
    *)
        die_usage "invalid --harness '$harness' (expected: binsec or wycheproof)"
        ;;
esac

case "$lto" in
    off | thin | full) ;;
    *) die_usage "invalid --lto '$lto' (expected: off, thin, or full)" ;;
esac

if [ -n "$opt" ]; then
    case "$opt" in
        0 | 1 | 2 | 3) ;;
        *) die_usage "invalid --opt '$opt' (expected: 0, 1, 2, or 3)" ;;
    esac
fi

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd -P)
home_phys=""
if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then
    home_phys=$(CDPATH='' cd -P -- "$HOME" 2>/dev/null && pwd -P) || home_phys=""
fi

[ -f "$repo_root/package.blood" ] || die "missing package.blood in repository root"
[ -d "$repo_root/std" ] || die "missing std/ in repository root"
[ -d "$repo_root/pkg/verify" ] || die "missing pkg/verify/ in repository root"
[ -d "$repo_root/pkg/tls" ] || die "missing pkg/tls/ in repository root"
[ -d "$repo_root/$harness_src" ] || die "missing $harness_src/ in repository root"

out_exists=0
if [ -e "$out_dir" ]; then
    [ -d "$out_dir" ] || die_usage "output path exists and is not a directory: $out_dir"
    _out_log=$(CDPATH='' cd -- "$out_dir" 2>/dev/null && pwd -P) || die_usage "cannot access output directory: $out_dir"
    _out_phys=$(CDPATH='' cd -P -- "$out_dir" 2>/dev/null && pwd -P) || die_usage "cannot access output directory: $out_dir"
    reject_unsafe_out_dir "$_out_log"
    reject_unsafe_out_dir "$_out_phys"
    out_dir="$_out_phys"
    out_exists=1
else
    _anc="$out_dir"
    _tail=""
    while [ ! -e "$_anc" ] && [ ! -L "$_anc" ]; do
        _base=$(basename -- "$_anc")
        case "$_base" in
            . | ..) die_usage "refusing non-existent output path containing '.' or '..': $out_dir" ;;
        esac
        if [ -n "$_tail" ]; then
            _tail="$_base/$_tail"
        else
            _tail="$_base"
        fi
        _next=$(dirname -- "$_anc")
        [ "$_next" != "$_anc" ] || break
        _anc="$_next"
    done
    [ ! -L "$_anc" ] || [ -d "$_anc" ] || die_usage "refusing dangling symlink ancestor for output path: $_anc"
    [ -d "$_anc" ] || die_usage "output path ancestor is not a directory: $_anc"
    _anc_phys=$(CDPATH='' cd -P -- "$_anc" 2>/dev/null && pwd -P) || die_usage "cannot access output path ancestor: $_anc"
    if [ "$_anc_phys" = "/" ]; then
        out_dir="/$_tail"
    else
        out_dir="$_anc_phys/$_tail"
    fi
    reject_unsafe_out_dir "$out_dir"
fi

if [ -n "$cc_spec" ]; then
    cc_label="$cc_spec"
elif command -v clang >/dev/null 2>&1; then
    cc_label="clang"
else
    cc_label="cc"
fi

if [ -n "$objdump_spec" ]; then
    objdump_label="$objdump_spec"
elif command -v llvm-objdump >/dev/null 2>&1; then
    objdump_label="llvm-objdump"
else
    objdump_label="objdump"
fi

if [ "$dry_run" -eq 1 ]; then
    printf 'harness: %s\n' "$harness"
    printf 'entry: %s\n' "$entry"
    printf 'harness_src: %s\n' "$harness_src"
    printf 'mode: %s\n' "$([ "$ir_only" -eq 1 ] && printf 'ir-only' || printf 'full')"
    printf 'target: %s\n' "${target:-host-default}"
    printf 'blood_cpu: %s\n' "${cpu:-compiler-default}"
    printf 'lto: %s (ir: off)\n' "$lto"
    printf 'opt: %s (ir: compiler-default)\n' "${opt:-compiler-default}"
    printf 'blood_std_store: 0\n'
    printf 'blood_obj_cache: 0\n'
    printf 'blood: %s\n' "$blood_spec"
    printf 'cc: %s\n' "$cc_label"
    if [ "$ir_only" -eq 0 ]; then
        printf 'objdump: %s\n' "$objdump_label"
    fi
    printf 'out_dir: %s\n' "$out_dir"
    printf 'commands:\n'
    printf '  '
    print_quoted_cmd "$blood_spec" --db '<stage>/db' load .

    set -- "$blood_spec" --db '<stage>/db' build --release --emit-ir
    if [ "$use_export_rt" -eq 1 ]; then
        set -- "$@" --export-rt
    fi
    if [ -n "$target" ]; then
        set -- "$@" --target "$target"
    fi
    set -- "$@" "$entry" -o "$out_dir/ir"
    printf '  '
    print_quoted_cmd "$@"

    if [ "$ir_only" -eq 0 ]; then
        set -- "$blood_spec" --db '<stage>/db' build --release --symbols
        if [ "$use_export_rt" -eq 1 ]; then
            set -- "$@" --export-rt
        fi
        set -- "$@" --lto "$lto"
        if [ -n "$opt" ]; then
            set -- "$@" --opt "$opt"
        fi
        if [ -n "$target" ]; then
            set -- "$@" --target "$target"
        fi
        set -- "$@" "$entry" -o "$out_dir/bin/$bin_name"
        printf '  '
        print_quoted_cmd "$@"

        printf '  (cd '
        printf '%s' "$(print_quoted_cmd "$out_dir")"
        printf ' && '
        printf '%s' "$(print_quoted_cmd "$objdump_label" -d "bin/$bin_name")"
        printf ')\n'
    fi
    exit 0
fi

command -v git >/dev/null 2>&1 || die_usage "git not found on PATH"
command -v awk >/dev/null 2>&1 || die_usage "awk not found on PATH"
blood_abs=$(resolve_cmd "$blood_spec" "blood compiler")
cc_abs=$(resolve_cmd "$cc_label" "C/LLVM compiler")

objdump_abs=""
if [ "$ir_only" -eq 0 ]; then
    objdump_abs=$(resolve_cmd "$objdump_label" "disassembler")
fi

hash_mode=""
if command -v sha256sum >/dev/null 2>&1; then
    hash_mode="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
    hash_mode="shasum"
else
    die_usage "neither sha256sum nor shasum found on PATH"
fi

if [ "$out_exists" -eq 1 ]; then
    [ ! -L "$out_dir" ] && [ -d "$out_dir" ] || die_usage "output path is not a real directory: $out_dir"
    reject_unsafe_out_dir "$out_dir"
    _listing=$(ls -A -- "$out_dir") || die "cannot list output directory: $out_dir"
    if [ -n "$_listing" ]; then
        if [ "$force" -ne 1 ]; then
            die_usage "output directory is not empty: $out_dir (pass --force to replace dump outputs)"
        fi
        _marker="$out_dir/$MARKER_FILE"
        if [ ! -f "$_marker" ] || [ -L "$_marker" ]; then
            die_usage "refusing --force on non-empty directory not created by tls-audit-dump.sh (missing regular $MARKER_FILE): $out_dir"
        fi
        _marker_got=$(cat -- "$_marker") || die_usage "cannot read $MARKER_FILE in $out_dir"
        if [ "$_marker_got" != "$MARKER_VALUE" ]; then
            die_usage "refusing --force on non-empty directory not created by tls-audit-dump.sh (invalid $MARKER_FILE): $out_dir"
        fi
        for _item in ir bin asm metadata.txt SHA256SUMS.txt SHA256SUMS.txt.tmp; do
            if [ -L "$out_dir/$_item" ]; then
                die_usage "refusing to delete symlink inside output directory: $out_dir/$_item"
            fi
        done
        rm -rf -- "${out_dir:?}/ir" "${out_dir:?}/bin" "${out_dir:?}/asm" "${out_dir:?}/metadata.txt" "${out_dir:?}/SHA256SUMS.txt" "${out_dir:?}/SHA256SUMS.txt.tmp"
    fi
else
    _parent=$(dirname -- "$out_dir")
    [ -d "$_parent" ] || mkdir -p -- "$_parent"
    if ! _mkdir_err=$(mkdir -- "$out_dir" 2>&1); then
        if [ -e "$out_dir" ] || [ -L "$out_dir" ]; then
            die_usage "output directory was created concurrently: $out_dir; re-run with --force"
        fi
        die "cannot create output directory $out_dir: $_mkdir_err"
    fi
    [ ! -L "$out_dir" ] && [ -d "$out_dir" ] || die_usage "output path is not a real directory after creation: $out_dir"
    out_dir=$(CDPATH='' cd -P -- "$out_dir" && pwd -P)
    reject_unsafe_out_dir "$out_dir"
fi

[ ! -L "$out_dir/$MARKER_FILE" ] || die_usage "refusing symlink marker file: $out_dir/$MARKER_FILE"
printf '%s\n' "$MARKER_VALUE" > "$out_dir/$MARKER_FILE"

stage_dir=""
sums_tmp=""
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
stage_dir=$(mktemp -d "${TMPDIR:-/tmp}/blood-tls-audit-dump.XXXXXX")
stage_abs=$(CDPATH='' cd -P -- "$stage_dir" && pwd -P)

ws_dir="$stage_abs/ws"
db_dir="$stage_abs/db"
cache_dir="$stage_abs/cache"
blood_env_list="$stage_abs/blood-env.txt"
mkdir -p -- "$ws_dir/pkg" "$(dirname -- "$ws_dir/$harness_dst")"
mkdir -m 0700 -- "$cache_dir"
cp -P -- "$repo_root/package.blood" "$ws_dir/package.blood"
cp -R -P -- "$repo_root/std" "$ws_dir/std"
cp -R -P -- "$repo_root/pkg/verify" "$ws_dir/pkg/verify"
cp -R -P -- "$repo_root/pkg/tls" "$ws_dir/pkg/tls"
cp -R -P -- "$repo_root/$harness_src" "$ws_dir/$harness_dst"

for _staged in "$ws_dir/std" "$ws_dir/pkg/verify" "$ws_dir/pkg/tls" "$ws_dir/$harness_dst"; do
    [ -d "$_staged" ] && [ ! -L "$_staged" ] || die "staged path is not a real directory: $_staged"
    _staged_phys=$(CDPATH='' cd -P -- "$_staged" && pwd -P)
    case "$_staged_phys" in
        "$stage_abs"/*) ;;
        *) die "staged directory escapes temporary staging root: $_staged_phys" ;;
    esac
    if [ -e "$_staged_phys/.blood" ] || [ -L "$_staged_phys/.blood" ]; then
        rm -rf -- "${_staged_phys:?}/.blood"
    fi
done
printf 'Workspace {\n    members: ["std", "pkg/verify", "pkg/tls", "%s"]\n}\n' "$harness_dst" > "$ws_dir/workspace.blood"

git_head=$(git -C "$repo_root" rev-parse HEAD)
if [ -n "$(git -C "$repo_root" status --porcelain --untracked-files=no)" ]; then
    git_status="dirty"
else
    git_status="clean"
fi

# Snapshot inherited BLOOD_* names directly from POSIX awk's ENVIRON (immune to
# multiline values) so future compiler/release knobs cannot leak past a static list.
awk 'BEGIN { for (k in ENVIRON) if (k ~ /^BLOOD_[A-Za-z0-9_]*$/) print k }' > "$blood_env_list"
scrub_blood_env() {
    while IFS= read -r _blood_var; do
        case "$_blood_var" in
            "" | BLOOD_JOBS | BLOOD_OFFLINE) ;;
            *) unset "$_blood_var" || return 1 ;;
        esac
    done < "$blood_env_list" || return 1
    unset _blood_var LLVM_PROFILE_FILE
}

blood_version=$(
    CDPATH='' cd -- "$ws_dir" &&
    scrub_blood_env &&
    "$blood_abs" --version 2>&1
)
cc_version_full=$("$cc_abs" --version 2>&1)
cc_version_first=$(printf '%s\n' "$cc_version_full" | sed -n '1p')
host_triple=$("$cc_abs" -dumpmachine 2>/dev/null || printf 'unknown')
effective_triple=${target:-$host_triple}
host_uname=$(uname -srm)
objdump_name="skipped"
objdump_version="skipped"
if [ "$ir_only" -eq 0 ]; then
    objdump_name=$(basename -- "$objdump_abs")
    objdump_version=$("$objdump_abs" --version 2>&1 | sed -n '1p' || printf 'unknown')
fi

printf 'tls-audit-dump: staging %s (%s) into %s\n' "$harness" "$entry" "$out_dir"

(
    CDPATH='' cd -- "$ws_dir"
    scrub_blood_env
    export BLOOD_STD_STORE=0
    export BLOOD_OBJ_CACHE=0
    export BLOOD_DAEMON=0
    export XDG_CACHE_HOME="$cache_dir"
    export BLOOD_DB="$db_dir"
    export BLOOD_CC="$cc_abs"
    if [ -n "$cpu" ]; then
        export BLOOD_CPU="$cpu"
    fi

    "$blood_abs" --db "$db_dir" load .

    set -- --db "$db_dir" build --release --emit-ir
    if [ "$use_export_rt" -eq 1 ]; then
        set -- "$@" --export-rt
    fi
    if [ -n "$target" ]; then
        set -- "$@" --target "$target"
    fi
    set -- "$@" "$entry" -o "$out_dir/ir"
    printf 'tls-audit-dump: emitting LLVM IR\n'
    "$blood_abs" "$@"

    if [ "$ir_only" -eq 0 ]; then
        mkdir -p "$out_dir/bin" "$out_dir/asm"
        set -- --db "$db_dir" build --release --symbols
        if [ "$use_export_rt" -eq 1 ]; then
            set -- "$@" --export-rt
        fi
        set -- "$@" --lto "$lto"
        if [ -n "$opt" ]; then
            set -- "$@" --opt "$opt"
        fi
        if [ -n "$target" ]; then
            set -- "$@" --target "$target"
        fi
        set -- "$@" "$entry" -o "$out_dir/bin/$bin_name"
        printf 'tls-audit-dump: building release binary (lto=%s, opt=%s)\n' "$lto" "${opt:-compiler-default}"
        "$blood_abs" "$@"
    fi
)

if [ "$ir_only" -eq 0 ]; then
    printf 'tls-audit-dump: disassembling with %s -d\n' "$objdump_name"
    ( CDPATH='' cd -- "$out_dir" && "$objdump_abs" -d "bin/$bin_name" ) > "$out_dir/asm/$bin_name.s"
    if command -v nm >/dev/null 2>&1; then
        ( CDPATH='' cd -- "$out_dir" && nm -n "bin/$bin_name" ) > "$out_dir/asm/$bin_name.nm.txt"
    fi
fi

{
    printf 'git_head=%s\n' "$git_head"
    printf 'git_status=%s\n' "$git_status"
    printf 'harness=%s\n' "$harness"
    printf 'harness_src=%s\n' "$harness_src"
    printf 'entry=%s\n' "$entry"
    printf 'mode=%s\n' "$([ "$ir_only" -eq 1 ] && printf 'ir-only' || printf 'full')"
    printf 'target_requested=%s\n' "${target:-host-default}"
    printf 'target_triple=%s\n' "$effective_triple"
    printf 'host_triple=%s\n' "$host_triple"
    printf 'host_uname=%s\n' "$host_uname"
    printf 'blood_cpu=%s\n' "${cpu:-compiler-default}"
    printf 'binary_lto=%s\n' "$([ "$ir_only" -eq 1 ] && printf 'skipped' || printf '%s' "$lto")"
    printf 'binary_opt=%s\n' "$([ "$ir_only" -eq 1 ] && printf 'skipped' || printf '%s' "${opt:-compiler-default}")"
    printf 'ir_lto=off\n'
    printf 'ir_opt=compiler-default\n'
    printf 'blood_std_store=0\n'
    printf 'blood_obj_cache=0\n'
    printf 'blood_tool=%s\n' "$(basename -- "$blood_abs")"
    printf 'blood_version=%s\n' "$blood_version"
    printf 'cc_tool=%s\n' "$(basename -- "$cc_abs")"
    printf 'cc_version=%s\n' "$cc_version_first"
    printf 'objdump_tool=%s\n' "$objdump_name"
    printf 'objdump_version=%s\n' "$objdump_version"
    printf '\n--- cc --version ---\n%s\n' "$cc_version_full"
} > "$out_dir/metadata.txt"

find_list="$stage_abs/sha-files-raw.txt"
norm_list="$stage_abs/sha-files-norm.txt"
sorted_list="$stage_abs/sha-files-sorted.txt"
sums_tmp="$out_dir/SHA256SUMS.txt.tmp"

(
    CDPATH='' cd -- "$out_dir"
    set -- metadata.txt ir
    if [ "$ir_only" -eq 0 ]; then
        set -- "$@" bin asm
    fi
    find "$@" -type f
) > "$find_list"

sed 's|^\./||' "$find_list" > "$norm_list"
LC_ALL=C sort "$norm_list" > "$sorted_list"

if [ ! -s "$sorted_list" ]; then
    die "no output files found to hash under $out_dir"
fi

[ ! -L "$sums_tmp" ] || die_usage "refusing symlink temporary checksum file: $sums_tmp"
: > "$sums_tmp"
(
    CDPATH='' cd -- "$out_dir"
    while IFS= read -r _rel; do
        [ -n "$_rel" ] || continue
        if [ "$hash_mode" = "sha256sum" ]; then
            sha256sum -- "$_rel" >> "$sums_tmp"
        else
            shasum -a 256 -- "$_rel" >> "$sums_tmp"
        fi
    done < "$sorted_list"
)

mv -- "$sums_tmp" "$out_dir/SHA256SUMS.txt"
sums_tmp=""

printf 'tls-audit-dump: complete (%s)\n' "$out_dir"
