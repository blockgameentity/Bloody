#!/bin/sh
# tools/stage-compiler-share.sh — stage the share/ directory and migration metadata for a
# compiler release.
#
#   --stamp-doc <readme|skill> <X.Y.Z> <in-file> <out-file>
#   --fetch-prev --tag <vX.Y.Z> --repo <git-dir> --out <dir> [--gh-repo <owner/name>] [--allow-missing]
#   --stage --root <repo> --version <X.Y.Z> --bdev <bin> --share-out <dir> --readme-out <file>
#       [--prev-dir <dir>] [--upgrade-out <file>] [--diff-out <file>] [--sigs-tar-out <file>]
#       [--require-upgrade] [--epoch <secs>]
#
# POSIX sh, tar, awk, gzip and mktemp; zero Python. Both --stamp-doc and --stage run bash on
# .github/release/compiler-seed-pr.sh (and .github/release/lib.sh). --fetch-prev requires git,
# plus gh and jq when --gh-repo is set, and sha256sum or shasum for --gh-repo asset verification.
# cygpath is used when present on Windows/MSYS/Cygwin.
set -eu
LC_ALL=C
TZ=UTC
export LC_ALL TZ
umask 022

die() {
    printf 'stage-compiler-share: %s\n' "$*" >&2
    exit 1
}
usage_error() {
    printf 'stage-compiler-share: %s\n' "$*" >&2
    usage >&2
    exit 2
}
usage() {
    cat <<'EOF'
usage:
  stage-compiler-share.sh --stamp-doc <readme|skill> <X.Y.Z> <in-file> <out-file>
  stage-compiler-share.sh --fetch-prev --tag <vX.Y.Z> --repo <git-dir> --out <dir> [--gh-repo <owner/name>] [--allow-missing]
  stage-compiler-share.sh --stage --root <repo> --version <X.Y.Z> --bdev <bin> --share-out <dir> --readme-out <file> [options]
EOF
}

reject_dir_target() {
    case $1 in
        */) die "refusing directory target: $1 (is a directory)" ;;
        . | .. | */. | */..) die "refusing directory target: $1" ;;
    esac
    case $(uname -s 2>/dev/null || printf '') in
        MINGW*|MSYS*|CYGWIN*)
            case $1 in
                *\\ | *\\. | *\\.. | [A-Za-z]: | [A-Za-z]:. | [A-Za-z]:..)
                    die "refusing directory target: $1 (is a directory)" ;;
            esac
            ;;
    esac
    case $2 in
        */) die "refusing directory target: $2 (is a directory)" ;;
        . | .. | */. | */..) die "refusing directory target: $2" ;;
    esac
    if [ ! -L "$2" ] && [ -d "$2" ]; then
        die "refusing directory target: $2 (is a directory)"
    fi
}

work=
copy_tmp=
cleanup() {
    status=$?
    [ -z "${work:-}" ] || rm -rf -- "$work" || :
    [ -z "${copy_tmp:-}" ] || rm -f -- "$copy_tmp" || :
    exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

cd_phys() {
    [ -n "$1" ] || return 1
    case $1 in
        /*|[A-Za-z]:[\\/]*) _cp=$(CDPATH='' cd -P -- "$1" && pwd -P && printf x) || return 1 ;;
        *) _cp=$(CDPATH='' cd -P -- "./$1" && pwd -P && printf x) || return 1 ;;
    esac
    _cp=${_cp%x}
    _cp=${_cp%?}
    case $_cp in
        *'
'*) return 1 ;;
    esac
    printf '%s\n' "$_cp"
}

nl='
'
cr=$(printf '\r')

valid_text() {
    [ -n "$1" ] || return 1
    case $1 in
        *"$nl"* | *"$cr"*) return 1 ;;
    esac
    return 0
}

norm_host_path() {
    [ -n "$1" ] || return 1
    valid_text "$1" || return 1
    _nhp=$1
    if command -v cygpath >/dev/null 2>&1; then
        case $(uname -s 2>/dev/null || printf '') in
            MINGW*|MSYS*|CYGWIN*)
                case $_nhp in
                    [A-Za-z]:*|*\\*)
                        _nhp=$(cygpath -u -- "$_nhp" | tr -d '\r') || return 1
                        valid_text "$_nhp" || return 1
                        ;;
                esac
                ;;
        esac
    fi
    printf '%s\n' "$_nhp"
}

# Lexically normalize a path the way the OS resolves . and .. components, without touching the
# filesystem. Backslashes become slashes, a Windows drive prefix is kept, and an absolute path
# never climbs above its root.
lex_norm_path() {
    LNP_IN="$1" awk '
        BEGIN {
            p = ENVIRON["LNP_IN"]
            drive = ""
            if (p ~ /^[A-Za-z]:$/) { print p; exit }
            if (p ~ /^[A-Za-z]:/) {
                drive = substr(p, 1, 2)
                rest = substr(p, 3)
            } else {
                rest = p
            }
            gsub(/\\/, "/", rest)
            abs = (substr(rest, 1, 1) == "/")
            top = 0
            n = split(rest, parts, "/")
            for (i = 1; i <= n; i++) {
                seg = parts[i]
                if (seg == "" || seg == ".") continue
                if (seg == "..") {
                    if (top > 0 && st[top] != "..") {
                        top--
                    } else if (!abs && drive == "") {
                        st[++top] = ".."
                    }
                    continue
                }
                st[++top] = seg
            }
            joined = ""
            for (i = 1; i <= top; i++) joined = joined (i > 1 ? "/" : "") st[i]
            if (top == 0) {
                if (drive != "") print drive
                else if (abs) print "/"
                else print "."
            } else if (drive != "") {
                print drive "/" joined
            } else if (abs) {
                print "/" joined
            } else {
                print joined
            }
        }
    '
}

refuse_root_dir() {
    _rrd=$1
    while :; do
        case $_rrd in
            */) [ "$_rrd" = "/" ] && break; _rrd=${_rrd%/} ;;
            *\\) _rrd=${_rrd%\\} ;;
            *) break ;;
        esac
    done
    case $_rrd in
        ''|/|.|..|*/.|*/..|[A-Za-z]:|/[A-Za-z]|/cygdrive/[A-Za-z]|*\\.|*\\..) die "refusing root-like directory: $1" ;;
    esac
    _rrd_norm=$(lex_norm_path "$1") || die "refusing root-like directory: $1"
    case $_rrd_norm in
        ''|/|.|..|*/.|*/..|[A-Za-z]:|/[A-Za-z]|/cygdrive/[A-Za-z]) die "refusing root-like directory: $1" ;;
    esac
    case $1 in
        /*|[A-Za-z]:*|\\*) ;;
        *)
            _rrd_cwd=$(pwd -P 2>/dev/null || pwd)
            _rrd_abs=$(lex_norm_path "$_rrd_cwd/$1") || die "refusing root-like directory: $1"
            case $_rrd_abs in
                ''|/|/[A-Za-z]|/cygdrive/[A-Za-z]) die "refusing root-like directory: $1" ;;
            esac
            ;;
    esac
}

is_macos_root_symlink() {
    [ "$(uname -s 2>/dev/null || printf '')" = "Darwin" ] || return 1
    [ -L "$1" ] || return 1
    case $1 in
        /tmp|/var|/etc) return 0 ;;
    esac
    return 1
}

assert_no_symlink_components() {
    _ansc_orig=$1
    _ansc=$1
    while :; do
        case $_ansc in
            */) [ "$_ansc" = "/" ] && break; _ansc=${_ansc%/} ;;
            *) break ;;
        esac
    done
    [ -n "$_ansc" ] || return 0
    case $_ansc in
        /*)
            _ansc_abs=1
            _ansc_rest=${_ansc#/}
            ;;
        *)
            _ansc_abs=0
            _ansc_rest=$_ansc
            ;;
    esac
    _ansc_prefix=
    while :; do
        case $_ansc_rest in
            */*) ;;
            *) break ;;
        esac
        _ansc_comp=${_ansc_rest%%/*}
        _ansc_rest=${_ansc_rest#*/}
        [ -n "$_ansc_comp" ] || continue
        if [ "$_ansc_abs" = 1 ]; then
            _ansc_prefix="$_ansc_prefix/$_ansc_comp"
        elif [ -z "$_ansc_prefix" ]; then
            _ansc_prefix=$_ansc_comp
        else
            _ansc_prefix="$_ansc_prefix/$_ansc_comp"
        fi
        if [ -L "$_ansc_prefix" ] && ! is_macos_root_symlink "$_ansc_prefix"; then
            die "refusing symlinked parent directory: $_ansc_prefix (for $_ansc_orig)"
        fi
    done
    [ ! -L "$_ansc" ] || die "refusing symlink target: $_ansc"
}

fix_path() {
    case $1 in
        -*) printf './%s\n' "$1" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

is_version() {
    valid_text "$1" || return 1
    printf '%s\n' "$1" | grep -Eq '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'
}

is_tag() {
    valid_text "$1" || return 1
    printf '%s\n' "$1" | grep -Eq '^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'
}

make_work() {
    _work_tmpdir=${TMPDIR:-/tmp}
    _work_tmpdir=$(norm_host_path "$_work_tmpdir") || die "invalid TMPDIR: ${TMPDIR:-/tmp}"
    work=$(mktemp -d "$_work_tmpdir/stage-compiler-share.XXXXXX") || die "mktemp failed"
    work=$(cd_phys "$work") || die "cannot resolve work directory"
}

file_has_no_nul() {
    LC_ALL=C tr -d '\000' < "$1" | cmp -s - "$1"
}

resolve_stamp_helper() {
    _script_dir_in=$(dirname -- "$0") || die "cannot resolve script directory"
    _script_dir_in=$(norm_host_path "$_script_dir_in") || die "invalid script directory path"
    script_dir=$(cd_phys "$_script_dir_in") || die "cannot resolve script directory"
    stamp_helper=$(cd_phys "$script_dir/..")/.github/release/compiler-seed-pr.sh
    stamp_helper=$(norm_host_path "$stamp_helper") || die "invalid stamp helper path"
    [ -f "$stamp_helper" ] && [ ! -L "$stamp_helper" ] || die "missing or symlinked stamp helper: $stamp_helper"
}

stamp_doc() {
    _kind=$1
    _ver=$2
    valid_text "$3" || die "invalid input path"
    valid_text "$4" || die "invalid output path"
    _in=$(fix_path "$3")
    _out=$(fix_path "$4")
    case $_kind in
        readme|skill) ;;
        *) die "unknown stamp-doc kind: $_kind" ;;
    esac
    is_version "$_ver" || die "invalid version: $_ver"
    valid_text "$_in" && valid_text "$_out" || die "invalid path"
    _in=$(norm_host_path "$_in") || die "invalid input path"
    _out=$(norm_host_path "$_out") || die "invalid output path"
    [ -f "$_in" ] && [ ! -L "$_in" ] || die "not a regular non-symlink file: $_in"
    [ ! -L "$_out" ] || die "refusing symlink target: $_out"
    reject_dir_target "$4" "$_out"
    file_has_no_nul "$_in" || die "input contains NUL bytes: $_in"
    resolve_stamp_helper
    set -- PATH="$PATH" LC_ALL=C
    [ -z "${TMPDIR:-}" ] || set -- "$@" TMPDIR="$TMPDIR"
    [ -z "${SYSTEMROOT:-}" ] || set -- "$@" SYSTEMROOT="$SYSTEMROOT"
    [ -z "${WINDIR:-}" ] || set -- "$@" WINDIR="$WINDIR"
    env -i "$@" bash "$stamp_helper" --stamp-doc "$_kind" "$_ver" "$_in" "$_out" || die "stamp-doc failed: $_out"
}

copy_file_atomic() {
    _csrc=$1
    valid_text "$2" || die "invalid destination path"
    _cdst=$(fix_path "$2")
    valid_text "$_cdst" || die "invalid destination path"
    _cdst=$(norm_host_path "$_cdst") || die "invalid destination path"
    [ ! -L "$_cdst" ] || die "refusing symlink target: $_cdst"
    reject_dir_target "$2" "$_cdst"
    _cdir=$(dirname -- "$_cdst")
    mkdir -p -- "$_cdir" || die "cannot create directory: $_cdir"
    case $_cdir in
        /) _ctmpl="/.stage-copy.XXXXXX" ;;
        *) _ctmpl="$_cdir/.stage-copy.XXXXXX" ;;
    esac
    copy_tmp=$(mktemp "$_ctmpl") || die "mktemp failed"
    cp -- "$_csrc" "$copy_tmp" || die "cannot copy to $_cdst"
    chmod 0644 "$copy_tmp" || die "cannot chmod $_cdst"
    mv -f -- "$copy_tmp" "$_cdst" || die "cannot install $_cdst"
    copy_tmp=
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" > "$work/sha.out" || return 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" > "$work/sha.out" || return 1
    else
        return 1
    fi
    awk 'NR == 1 { print $1; exit }' "$work/sha.out"
}

mode_stamp_doc() {
    [ $# -eq 4 ] || usage_error "--stamp-doc needs <readme|skill> <X.Y.Z> <in-file> <out-file>"
    _kind=$1
    _ver=$2
    _in_file=$3
    _out_file=$4
    case $_kind in
        readme|skill) ;;
        *) usage_error "unknown stamp-doc kind: $_kind" ;;
    esac
    is_version "$_ver" || usage_error "invalid version: $_ver"
    valid_text "$_in_file" || usage_error "invalid input path"
    valid_text "$_out_file" || usage_error "invalid output path"
    _in_file=$(fix_path "$_in_file")
    _out_file=$(fix_path "$_out_file")
    _in_file=$(norm_host_path "$_in_file") || usage_error "invalid input path"
    _out_file=$(norm_host_path "$_out_file") || usage_error "invalid output path"
    reject_dir_target "$4" "$_out_file"
    assert_no_symlink_components "$_out_file"
    stamp_doc "$_kind" "$_ver" "$_in_file" "$_out_file"
}

validate_gh_host() {
    valid_text "$1" || return 1
    _vgh=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    printf '%s\n' "$_vgh" | grep -Eq '^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:[0-9]+)?$' || return 1
    case $_vgh in
        *:*)
            _vgh_port=${_vgh##*:}
            case $_vgh_port in
                0*) return 1 ;;
            esac
            [ "${#_vgh_port}" -le 5 ] || return 1
            if [ "$_vgh_port" -lt 1 ] || [ "$_vgh_port" -gt 65535 ]; then
                return 1
            fi
            ;;
    esac
    printf '%s\n' "$_vgh"
}

origin_uses_askpass() {
    _oua_url=$1
    _oua_host=$2
    case $_oua_url in
        https://*/*) ;;
        *) return 1 ;;
    esac
    _oua_rest=${_oua_url#https://}
    _oua_auth=$(printf '%s' "${_oua_rest%%/*}" | tr '[:upper:]' '[:lower:]')
    [ "$_oua_auth" = "$_oua_host" ]
}

run_gh() {
    _rg_host=$1
    shift
    if [ "$_rg_host" = github.com ]; then
        (
            unset GH_ENTERPRISE_TOKEN GITHUB_ENTERPRISE_TOKEN
            GH_HOST=$_rg_host exec gh "$@"
        )
    else
        (
            unset GH_TOKEN GITHUB_TOKEN
            GH_HOST=$_rg_host exec gh "$@"
        )
    fi
}

run_git() {
    _rgit_host=$1
    _rgit_askpass=$2
    _rgit_token=$3
    _rgit_askpass_path=$4
    shift 4
    if [ "$_rgit_askpass" = 1 ] && [ -n "$_rgit_token" ]; then
        if [ "$_rgit_host" = github.com ]; then
            (
                unset GH_ENTERPRISE_TOKEN GITHUB_ENTERPRISE_TOKEN
                STAGE_GIT_TOKEN=$_rgit_token STAGE_GIT_HOST=$_rgit_host \
                GIT_ASKPASS=$_rgit_askpass_path GIT_TERMINAL_PROMPT=0 \
                exec git -c credential.helper= -c http.followRedirects=false "$@"
            )
        else
            (
                unset GH_TOKEN GITHUB_TOKEN
                STAGE_GIT_TOKEN=$_rgit_token STAGE_GIT_HOST=$_rgit_host \
                GIT_ASKPASS=$_rgit_askpass_path GIT_TERMINAL_PROMPT=0 \
                exec git -c credential.helper= -c http.followRedirects=false "$@"
            )
        fi
    else
        (
            unset GH_TOKEN GITHUB_TOKEN GH_ENTERPRISE_TOKEN GITHUB_ENTERPRISE_TOKEN
            unset STAGE_GIT_TOKEN STAGE_GIT_HOST GIT_ASKPASS
            GIT_TERMINAL_PROMPT=0 exec git "$@"
        )
    fi
}

verify_sigs_tar_members() {
    _v_arc=$1
    _v_lbl=$2
    tar -tf "$_v_arc" > "$work/sigs-list" 2> "$work/tar.err" || die "cannot list $_v_lbl"
    tar -tvf "$_v_arc" > "$work/sigs-long" 2>> "$work/tar.err" || die "cannot list $_v_lbl"
    awk '
        {
            if ($0 != "std.sig" && $0 != "pkg.sig") bad = 1
            if ($0 ~ /\// || $0 ~ /\.\./) bad = 1
            seen[$0] = 1
        }
        END { if (bad || NR != 2 || !seen["std.sig"] || !seen["pkg.sig"]) exit 1 }
    ' "$work/sigs-list" || die "$_v_lbl must contain exactly std.sig and pkg.sig"
    awk '{ if (substr($0, 1, 1) != "-") bad = 1 } END { exit (bad || NR != 2) ? 1 : 0 }' "$work/sigs-long" || die "$_v_lbl contains a non-regular member"
}

mode_fetch_prev() {
    _tag=
    _repo=
    _out=
    _gh_repo=
    _allow_missing=0
    _tag_set=0
    _repo_set=0
    _out_set=0
    while [ $# -gt 0 ]; do
        case $1 in
            --tag)
                [ $# -ge 2 ] || usage_error "--tag requires a value"
                [ -n "$2" ] || usage_error "--tag requires a non-empty value"
                _tag=$2; _tag_set=1; shift 2 ;;
            --tag=*)
                _tag=${1#--tag=}
                [ -n "$_tag" ] || usage_error "--tag requires a non-empty value"
                _tag_set=1; shift ;;
            --repo)
                [ $# -ge 2 ] || usage_error "--repo requires a value"
                [ -n "$2" ] || usage_error "--repo requires a non-empty value"
                _repo=$2; _repo_set=1; shift 2 ;;
            --repo=*)
                _repo=${1#--repo=}
                [ -n "$_repo" ] || usage_error "--repo requires a non-empty value"
                _repo_set=1; shift ;;
            --out)
                [ $# -ge 2 ] || usage_error "--out requires a value"
                [ -n "$2" ] || usage_error "--out requires a non-empty value"
                _out=$2; _out_set=1; shift 2 ;;
            --out=*)
                _out=${1#--out=}
                [ -n "$_out" ] || usage_error "--out requires a non-empty value"
                _out_set=1; shift ;;
            --gh-repo)
                [ $# -ge 2 ] || usage_error "--gh-repo requires a value"
                [ -n "$2" ] || usage_error "--gh-repo requires a non-empty value"
                _gh_repo=$2; shift 2 ;;
            --gh-repo=*)
                _gh_repo=${1#--gh-repo=}
                [ -n "$_gh_repo" ] || usage_error "--gh-repo requires a non-empty value"
                shift ;;
            --allow-missing) _allow_missing=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage_error "unknown option: $1" ;;
        esac
    done
    [ "$_tag_set" = 1 ] || usage_error "--fetch-prev requires --tag"
    [ "$_repo_set" = 1 ] || usage_error "--fetch-prev requires --repo"
    [ "$_out_set" = 1 ] || usage_error "--fetch-prev requires --out"
    is_tag "$_tag" || usage_error "invalid tag: $_tag"
    valid_text "$_repo" || usage_error "invalid repo path"
    valid_text "$_out" || usage_error "invalid out path"
    if [ -n "$_gh_repo" ]; then
        valid_text "$_gh_repo" || usage_error "invalid --gh-repo: $_gh_repo"
        printf '%s\n' "$_gh_repo" | grep -Eq '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$' || usage_error "invalid --gh-repo: $_gh_repo"
        _gh_owner=${_gh_repo%%/*}
        _gh_name=${_gh_repo#*/}
        case $_gh_owner in .|..|-*) usage_error "invalid --gh-repo: $_gh_repo" ;; esac
        case $_gh_name in .|..|-*) usage_error "invalid --gh-repo: $_gh_repo" ;; esac
        command -v gh >/dev/null 2>&1 || die "gh is required when --gh-repo is set"
        command -v jq >/dev/null 2>&1 || die "jq is required when --gh-repo is set"
    fi
    _repo=$(fix_path "$_repo")
    _repo=$(norm_host_path "$_repo") || usage_error "invalid repo path"
    _out=$(fix_path "$_out")
    _out=$(norm_host_path "$_out") || usage_error "invalid out path"
    while :; do
        case $_out in
            /) break ;;
            */) _out=${_out%/} ;;
            *) break ;;
        esac
    done
    refuse_root_dir "$_out"
    assert_no_symlink_components "$_out"
    _gh_host=$(validate_gh_host "${GH_HOST:-github.com}") || die "invalid GH_HOST: ${GH_HOST:-}"
    case $_gh_host in
        github.com) _git_token=${GH_TOKEN:-${GITHUB_TOKEN:-}} ;;
        *) _git_token=${GH_ENTERPRISE_TOKEN:-${GITHUB_ENTERPRISE_TOKEN:-}} ;;
    esac

    make_work
    if [ -n "$_git_token" ]; then
        cat > "$work/askpass" <<'ASKPASS_EOF'
#!/bin/sh
[ -n "${STAGE_GIT_HOST:-}" ] || exit 1
p=${1:-}
case $p in
    *"://"*) ;;
    *) exit 1 ;;
esac
before=${p%%"://"*}
after=${p#*"://"}
case $before in
    *"'"https) ;;
    *) exit 1 ;;
esac
case $after in
    *"'"*) ;;
    *) exit 1 ;;
esac
url_body=${after%%"'"*}
trailing=${after#*"'"}
case $trailing in
    ''|':'|': ') ;;
    *) exit 1 ;;
esac
case $url_body in
    ''|*\\*|*\"*|*"'"*|*[[:space:]]*) exit 1 ;;
esac
auth=${url_body%%[/?#]*}
case $auth in
    *@*) auth=${auth##*@} ;;
esac
[ -n "$auth" ] || exit 1
auth=$(printf '%s' "$auth" | tr '[:upper:]' '[:lower:]')
[ "$auth" = "$STAGE_GIT_HOST" ] || exit 1
case $p in
    [Uu]ser*) printf '%s\n' x-access-token ;;
    [Pp]ass*) printf '%s\n' "${STAGE_GIT_TOKEN:-}" ;;
    *) exit 1 ;;
esac
ASKPASS_EOF
        chmod 0700 "$work/askpass" || die "cannot chmod askpass"
    fi

    [ -d "$_repo" ] || die "repo is not a directory: $_repo"
    _repo_abs=$(cd_phys "$_repo") || die "cannot resolve repo: $_repo"
    git -C "$_repo_abs" rev-parse --git-dir >/dev/null 2>&1 || die "not a git repository: $_repo"

    if [ -e "$_out" ] && [ ! -d "$_out" ]; then
        die "out path is not a directory: $_out"
    fi
    mkdir -p -- "$_out" || die "cannot create out directory"
    _out=$(cd_phys "$_out") || die "cannot resolve out directory"
    refuse_root_dir "$_out"
    [ "$_out" != "/" ] || die "refusing root-like directory: $_out"
    rm -rf -- "$_out/sigs" "$_out/src" "$_out/none" "$_out/exclude" || die "cannot clear out directory"

    _sigs_done=0
    if [ -n "$_gh_repo" ]; then
        _rel_rc=0
        run_gh "$_gh_host" api "repos/$_gh_repo/releases/tags/$_tag" > "$work/rel.json" 2> "$work/rel.err" || _rel_rc=$?
        if [ "$_rel_rc" -eq 0 ]; then
            jq -e '.draft == false' "$work/rel.json" >/dev/null 2>&1 || die "release $_tag is not published"
            _asset_rc=0
            jq -e 'any((.assets // [])[]; .name == "api-sigs.tar.gz")' "$work/rel.json" >/dev/null 2> "$work/jq.err" || _asset_rc=$?
            if [ "$_asset_rc" -eq 0 ]; then
                _asset=1
            elif [ "$_asset_rc" -eq 1 ]; then
                _asset=0
            else
                cat "$work/jq.err" >&2
                die "cannot parse release metadata"
            fi
            if [ "$_asset" = 1 ]; then
                mkdir -p -- "$work/dl" || die "cannot create download directory"
                _dl_rc=0
                run_gh "$_gh_host" release download "$_tag" -R "$_gh_repo" -p api-sigs.tar.gz -p SHA256SUMS.txt -D "$work/dl" > "$work/dl.out" 2> "$work/dl.err" || _dl_rc=$?
                if [ "$_dl_rc" -ne 0 ]; then
                    cat "$work/dl.err" >&2
                    die "gh release download failed for $_tag"
                fi
                for _f in api-sigs.tar.gz SHA256SUMS.txt; do
                    [ -f "$work/dl/$_f" ] && [ ! -L "$work/dl/$_f" ] || die "downloaded $_f is missing or not regular"
                done
                _digest=$(awk '
                    {
                        if ($0 !~ /^[0-9a-f]{64}  [^ \t\r\n][^\r\n]*$/) bad = 1
                        dig = substr($0, 1, 64)
                        name = substr($0, 67)
                        if (++seen[name] > 1) dup = 1
                        if (name == "api-sigs.tar.gz") {
                            want = dig
                            found++
                        }
                    }
                    END {
                        if (NR == 0 || bad || dup || found != 1) exit 1
                        print want
                    }
                ' "$work/dl/SHA256SUMS.txt") || die "SHA256SUMS.txt is malformed or has no unique api-sigs.tar.gz entry"
                _actual=$(sha256_file "$work/dl/api-sigs.tar.gz") || die "cannot hash api-sigs.tar.gz"
                [ "$_actual" = "$_digest" ] || die "api-sigs.tar.gz SHA-256 mismatch"
                _sums_sha=$(sha256_file "$work/dl/SHA256SUMS.txt") || die "cannot hash SHA256SUMS.txt"
                jq -e --arg sig "sha256:$_digest" --arg sums "sha256:$_sums_sha" '
                    ([ (.assets // [])[] | select(.name == "api-sigs.tar.gz") ] | length) == 1 and
                    ([ (.assets // [])[] | select(.name == "api-sigs.tar.gz") | select(.state == "uploaded" and (.digest // "") == $sig) ] | length) == 1 and
                    ([ (.assets // [])[] | select(.name == "SHA256SUMS.txt") ] | length) == 1 and
                    ([ (.assets // [])[] | select(.name == "SHA256SUMS.txt") | select(.state == "uploaded" and (.digest // "") == $sums) ] | length) == 1
                ' "$work/rel.json" >/dev/null 2>&1 || die "release $_tag api-sigs.tar.gz or SHA256SUMS.txt asset metadata mismatch"
                _arc=$work/dl/api-sigs.tar.gz
                verify_sigs_tar_members "$_arc" "api-sigs.tar.gz"
                mkdir -p -- "$_out/sigs" || die "cannot create sigs directory"
                tar -xf "$_arc" -C "$_out/sigs" > "$work/tar-x.out" 2> "$work/tar-x.err" || die "cannot extract api-sigs.tar.gz"
                for _f in std.sig pkg.sig; do
                    _p=$_out/sigs/$_f
                    [ -f "$_p" ] && [ ! -L "$_p" ] || die "extracted $_f is missing or not regular"
                    file_has_no_nul "$_p" || die "extracted $_f contains NUL bytes"
                    chmod 0644 "$_p" || die "cannot chmod extracted $_f"
                done
                _sigs_done=1
            fi
        else
            if ! grep -q 'HTTP 404' "$work/rel.err" || ! jq -e '.status == "404"' "$work/rel.json" >/dev/null 2>&1; then
                cat "$work/rel.err" >&2
                die "gh api release lookup failed for $_tag"
            fi
        fi
    fi
    [ "$_sigs_done" = 0 ] || return 0

    _local_oid=
    _ref_rc=0
    git -C "$_repo_abs" show-ref --verify --hash "refs/tags/$_tag" > "$work/local-ref.out" 2> "$work/local-ref.err" || _ref_rc=$?
    if [ "$_ref_rc" -eq 0 ]; then
        _local_oid=$(tr -d '\r\n' < "$work/local-ref.out")
    elif [ "$_ref_rc" -eq 1 ] || grep -q 'not a valid ref' "$work/local-ref.err"; then
        _local_oid=
    else
        cat "$work/local-ref.err" >&2
        die "git show-ref failed for $_tag"
    fi
    if [ -n "$_local_oid" ]; then
        case $_local_oid in
            *[!0-9a-f]*) die "invalid local tag object id" ;;
        esac
        [ ${#_local_oid} -eq 40 ] || [ ${#_local_oid} -eq 64 ] || die "invalid local tag object id length"
        _git_dir=$_repo_abs
        _tag_oid=$_local_oid
    else
        if [ -n "$_gh_repo" ]; then
            run_gh "$_gh_host" api "repos/$_gh_repo/git/matching-refs/tags/$_tag" > "$work/refs.json" 2> "$work/refs.err" || {
                cat "$work/refs.err" >&2
                die "gh api matching-refs failed for $_tag"
            }
            jq -e 'type == "array"' "$work/refs.json" >/dev/null 2>&1 || die "unexpected matching-refs response"
            _found_rc=0
            jq -e --arg r "refs/tags/$_tag" 'any(.[]; .ref == $r)' "$work/refs.json" >/dev/null 2> "$work/jq.err" || _found_rc=$?
            if [ "$_found_rc" -eq 0 ]; then
                _found=1
            elif [ "$_found_rc" -eq 1 ]; then
                _found=0
            else
                cat "$work/jq.err" >&2
                die "cannot parse matching-refs response"
            fi
            if [ "$_found" = 0 ]; then
                if [ "$_allow_missing" = 1 ]; then
                    printf 'missing:%s\n' "$_tag" > "$_out/none"
                    chmod 0644 "$_out/none"
                    return 0
                fi
                die "tag $_tag not found in $_gh_repo"
            fi
            _origin_url="https://$_gh_host/$_gh_repo.git"
            if origin_uses_askpass "$_origin_url" "$_gh_host"; then _origin_askpass=1; else _origin_askpass=0; fi
        else
            _origin_url=$(git -C "$_repo_abs" remote get-url origin) || die "cannot read origin url"
            case $_origin_url in
                *://*|/*|*@*:*|[A-Za-z]:[\\/]*) ;;
                *) _origin_url="$_repo_abs/$_origin_url" ;;
            esac
            case $_origin_url in
                -*) die "refusing origin url starting with '-': $_origin_url" ;;
            esac
            if origin_uses_askpass "$_origin_url" "$_gh_host"; then _origin_askpass=1; else _origin_askpass=0; fi
            _ls_rc=0
            run_git "$_gh_host" "$_origin_askpass" "$_git_token" "$work/askpass" ls-remote --tags -- "$_origin_url" "refs/tags/$_tag" > "$work/lsr.out" 2> "$work/lsr.err" || _ls_rc=$?
            if [ "$_ls_rc" -ne 0 ]; then
                cat "$work/lsr.err" >&2
                die "git ls-remote failed for $_tag"
            fi
            if awk -v r="refs/tags/$_tag" '$2 == r { found = 1 } END { exit found ? 0 : 1 }' "$work/lsr.out"; then
                _found=1
            else
                _found=0
            fi
            if [ "$_found" = 0 ]; then
                if [ "$_allow_missing" = 1 ]; then
                    printf 'missing:%s\n' "$_tag" > "$_out/none"
                    chmod 0644 "$_out/none"
                    return 0
                fi
                die "tag $_tag not found in origin"
            fi
        fi
        git init --bare -q "$work/prev.git" || die "cannot create scratch repository"
        _fetch_rc=0
        run_git "$_gh_host" "$_origin_askpass" "$_git_token" "$work/askpass" -C "$work/prev.git" fetch --no-tags --depth=1 -- "$_origin_url" "refs/tags/$_tag:refs/tags/$_tag" > "$work/fetch.out" 2> "$work/fetch.err" || _fetch_rc=$?
        if [ "$_fetch_rc" -ne 0 ]; then
            cat "$work/fetch.err" >&2
            die "git fetch failed for $_tag"
        fi
        _tag_oid=$(git -C "$work/prev.git" show-ref --verify --hash "refs/tags/$_tag") || die "fetched tag $_tag is missing"
        case $_tag_oid in
            *[!0-9a-f]*) die "invalid fetched tag object id" ;;
        esac
        [ ${#_tag_oid} -eq 40 ] || [ ${#_tag_oid} -eq 64 ] || die "invalid fetched tag object id length"
        _git_dir=$work/prev.git
    fi

    _commit=$(git -C "$_git_dir" rev-parse --verify "${_tag_oid}^{commit}") || die "tag $_tag does not point to a commit"
    git -C "$_git_dir" archive "$_commit" -- std pkg > "$work/prev.tar" || die "cannot archive $_tag"
    tar -tf "$work/prev.tar" > "$work/prev-list" 2> "$work/tar.err" || die "cannot list previous archive"
    tar -tvf "$work/prev.tar" > "$work/prev-long" 2>> "$work/tar.err" || die "cannot list previous archive"
    awk '
        {
            if ($0 == "" || $0 ~ /^\// || $0 ~ /(^|\/)\.\.(\/|$)/) bad = 1
        }
        END { exit (bad || NR == 0) ? 1 : 0 }
    ' "$work/prev-list" || die "unsafe member path in previous archive"
    awk '
        {
            c = substr($0, 1, 1)
            if (c != "-" && c != "d") bad = 1
        }
        END { exit bad ? 1 : 0 }
    ' "$work/prev-long" || die "unsupported member type in previous archive"
    mkdir -p -- "$_out/src" || die "cannot create src directory"
    tar -xf "$work/prev.tar" -C "$_out/src" || die "cannot unpack previous archive"
    [ -d "$_out/src/std" ] && [ ! -L "$_out/src/std" ] || die "previous archive is missing std/"
    [ -d "$_out/src/pkg" ] && [ ! -L "$_out/src/pkg" ] || die "previous archive is missing pkg/"

    _ls_out=$(git -C "$_git_dir" ls-tree "$_commit" -- .oss-export-exclude) || die "git ls-tree failed"
    if printf '%s\n' "$_ls_out" | grep -Eq '^100[0-7]{3} blob '; then
        git -C "$_git_dir" cat-file -p "$_commit:.oss-export-exclude" > "$_out/exclude" || die "cannot extract historical exclude file"
        chmod 0644 "$_out/exclude" || die "cannot chmod exclude file"
    fi
    return 0
}

to_bdev_path() {
    if [ "${use_cygpath:-0}" = 1 ]; then
        cygpath -m "$1" || return 1
    else
        printf '%s\n' "$1"
    fi
}

run_gen_sig() {
    _rgs_out=$1
    _rgs_err=$2
    _rgs_label=$3
    shift 3
    _rgs_rc=0
    "$bdev" gen-std-sig "$@" > "$_rgs_out" 2> "$_rgs_err" || _rgs_rc=$?
    if [ "$_rgs_rc" -eq 0 ]; then
        [ -s "$_rgs_out" ] || die "gen-std-sig produced no signatures for $_rgs_label"
        grep -Eq '^[[:space:]]*[^[:space:]#]' "$_rgs_out" || die "gen-std-sig produced no signatures for $_rgs_label"
        return 0
    fi
    if [ "$_rgs_rc" -eq 1 ]; then
        _rgs_pos_rc=0
        grep -Eq '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err" || _rgs_pos_rc=$?
        _rgs_neg_rc=0
        grep -Eqv '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err" || _rgs_neg_rc=$?
        if [ "$_rgs_pos_rc" -eq 0 ] && [ "$_rgs_neg_rc" -eq 1 ] &&
            grep -Eq '^[^#[:space:]]' "$_rgs_out"; then
            _rgs_n_rc=0
            _rgs_n=$(grep -Ec '^gen-std-sig: unmatched (line|in service body):' "$_rgs_err") || _rgs_n_rc=$?
            if [ "$_rgs_n_rc" -eq 0 ]; then
                _rgs_n=$(printf '%s' "$_rgs_n" | tr -d ' ')
                printf 'stage-compiler-share: warning: gen-std-sig reported %s unmatched line(s)\n' "$_rgs_n" >&2
                return 0
            fi
        fi
    fi
    cat "$_rgs_err" >&2
    die "gen-std-sig failed (exit $_rgs_rc)"
}

gen_one_with() {
    _gen_root=$(to_bdev_path "$1") || die "cannot convert path for bdev"
    if [ -n "$4" ]; then
        _gen_excl=$(to_bdev_path "$4") || die "cannot convert exclude path for bdev"
        run_gen_sig "$3" "$work/gen-std-sig.err" "$2" --root "$_gen_root" --exclude-from "$_gen_excl" "$2"
    else
        run_gen_sig "$3" "$work/gen-std-sig.err" "$2" --root "$_gen_root" "$2"
    fi
}

path_skipped() {
    _rel=$1
    [ -n "$_rel" ] || return 0
    _first=${_rel%%/*}
    case $_first in
        check-examples|gen-errors|gen-std-sig|std.sig|pkg.sig|.version) return 0 ;;
    esac
    _rest=$_rel
    while [ -n "$_rest" ]; do
        case $_rest in
            */*) _c=${_rest%%/*}; _rest=${_rest#*/} ;;
            *) _c=$_rest; _rest= ;;
        esac
        case $_c in
            .DS_Store|._*|__MACOSX|.git*) return 0 ;;
        esac
    done
    return 1
}

write_sigs_tar() {
    valid_text "$1" || die "invalid sigs tar path"
    _dst=$(fix_path "$1")
    _dst=$(norm_host_path "$_dst") || die "invalid sigs tar path"
    [ ! -L "$_dst" ] || die "refusing symlink target: $_dst"
    reject_dir_target "$1" "$_dst"
    _ddir=$(dirname -- "$_dst")
    mkdir -p -- "$_ddir" || die "cannot create directory: $_ddir"
    mkdir -p -- "$work/sigs-pack" || die "cannot create sigs staging directory"
    for _f in pkg.sig std.sig; do
        _src=$share_out/skill/$_f
        [ -f "$_src" ] && [ ! -L "$_src" ] || die "missing generated $_f"
        cp -- "$_src" "$work/sigs-pack/$_f" || die "cannot stage $_f"
        chmod 0644 "$work/sigs-pack/$_f" || die "cannot chmod staged $_f"
    done
    if tar --version 2>/dev/null | grep -qi 'GNU tar'; then
        tar -C "$work/sigs-pack" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$epoch" --format=posix --pax-option='exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime' -cf "$work/sigs.tar" pkg.sig std.sig || die "tar failed"
    else
        if _p0=$(TZ=UTC date -u -d '@0' '+%Y%m%d%H%M.%S' 2>/dev/null) &&
            [ "$_p0" = '197001010000.00' ] &&
            _p1=$(TZ=UTC date -u -d '@86400' '+%Y%m%d%H%M.%S' 2>/dev/null) &&
            [ "$_p1" = '197001020000.00' ]; then
            _fmt=$(TZ=UTC date -u -d "@$epoch" '+%Y%m%d%H%M.%S') || die "date failed"
        elif _p0=$(TZ=UTC date -u -r 0 '+%Y%m%d%H%M.%S' 2>/dev/null) &&
            [ "$_p0" = '197001010000.00' ] &&
            _p1=$(TZ=UTC date -u -r 86400 '+%Y%m%d%H%M.%S' 2>/dev/null) &&
            [ "$_p1" = '197001020000.00' ]; then
            _fmt=$(TZ=UTC date -u -r "$epoch" '+%Y%m%d%H%M.%S') || die "date failed"
        else
            die "date failed"
        fi
        case $_fmt in
            [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].[0-9][0-9]) ;;
            *) die "date failed" ;;
        esac
        TZ=UTC touch -t "$_fmt" "$work/sigs-pack/pkg.sig" "$work/sigs-pack/std.sig" || die "touch failed"
        COPYFILE_DISABLE=1 tar -C "$work/sigs-pack" --format=ustar --uid 0 --gid 0 --uname "" --gname "" --numeric-owner --no-xattrs -cf "$work/sigs.tar" pkg.sig std.sig || die "tar failed"
    fi
    verify_sigs_tar_members "$work/sigs.tar" "sigs.tar"
    case $_ddir in
        /) _tmpl="/.stage-sigs.XXXXXX" ;;
        *) _tmpl="$_ddir/.stage-sigs.XXXXXX" ;;
    esac
    copy_tmp=$(mktemp "$_tmpl") || die "mktemp failed"
    gzip -n -9 -c "$work/sigs.tar" > "$copy_tmp" || die "gzip failed"
    chmod 0644 "$copy_tmp" || die "cannot chmod sigs tar"
    mv -f -- "$copy_tmp" "$_dst" || die "cannot install sigs tar"
    copy_tmp=
}

# Compare two paths for managed-directory collisions by producing one canonical lexical form.
# POSIX keeps backslashes literal (they are valid filename characters) and only "/" anchors a path;
# Windows/MSYS also anchors "\\" and drive prefixes and maps backslashes to "/" via lex_norm_path.
# On macOS, /tmp, /var and /etc are root symlinks; expand that leading symlink so /tmp/x and
# /private/tmp/x collapse to the same comparison key.
stage_cmp_path() {
    _scp_os=$(uname -s) || return 1
    _scp_win=0
    case $_scp_os in
        MINGW*|MSYS*|CYGWIN*) _scp_win=1 ;;
    esac
    if [ "$_scp_win" = 1 ]; then
        _scp_in=$1
        case $_scp_in in
            [A-Za-z]:[\\/]*)
                command -v cygpath >/dev/null 2>&1 || return 1
                ;;
            [A-Za-z]:*)
                return 1
                ;;
            /*|\\*) ;;
            *) _scp_in="$2/$_scp_in" ;;
        esac
        _scp_norm=$(lex_norm_path "$_scp_in") || return 1
        printf '%s\n' "$_scp_norm" | LC_ALL=C tr '[:upper:]' '[:lower:]' || return 1
        return 0
    fi
    _scp_in=$1
    case $_scp_in in
        /*) ;;
        *) _scp_in="$2/$_scp_in" ;;
    esac
    _scp_norm=$(SCP_PATH="$_scp_in" awk '
        BEGIN {
            p = ENVIRON["SCP_PATH"]
            abs = (substr(p, 1, 1) == "/")
            top = 0
            n = split(p, parts, "/")
            for (i = 1; i <= n; i++) {
                seg = parts[i]
                if (seg == "" || seg == ".") continue
                if (seg == "..") {
                    if (top > 0 && st[top] != "..") {
                        top--
                    } else if (!abs) {
                        st[++top] = ".."
                    }
                    continue
                }
                st[++top] = seg
            }
            joined = ""
            for (i = 1; i <= top; i++) joined = joined (i > 1 ? "/" : "") st[i]
            if (top == 0) {
                if (abs) print "/"
                else print "."
            } else if (abs) {
                print "/" joined
            } else {
                print joined
            }
        }
    ') || return 1
    case $_scp_norm in
        /tmp|/tmp/*) _scp_top=/tmp ;;
        /var|/var/*) _scp_top=/var ;;
        /etc|/etc/*) _scp_top=/etc ;;
        *) _scp_top= ;;
    esac
    if [ "$_scp_os" = Darwin ] && [ -n "$_scp_top" ] && [ -L "$_scp_top" ]; then
        _scp_real=$(cd_phys "$_scp_top") || return 1
        [ -n "$_scp_real" ] || return 1
        _scp_rest=${_scp_norm#"$_scp_top"}
        _scp_norm=${_scp_real%/}$_scp_rest
    fi
    case $_scp_os in
        Darwin) _scp_norm=$(printf '%s\n' "$_scp_norm" | LC_ALL=C tr '[:upper:]' '[:lower:]') || return 1 ;;
    esac
    printf '%s\n' "$_scp_norm" || return 1
}

reject_stage_output_collisions() {
    _rsoc_base=$1
    _rsoc_cwd=$2
    _rsoc_readme=$3
    _rsoc_upgrade=$4
    _rsoc_diff=$5
    _rsoc_sigs=$6
    _rsoc_base_ns=${_rsoc_base%/}
    _rsoc_s1=; _rsoc_s2=; _rsoc_s3=
    _rsoc_n=0
    for _rsoc_val in "$_rsoc_readme" "$_rsoc_upgrade" "$_rsoc_diff" "$_rsoc_sigs"; do
        [ -n "$_rsoc_val" ] || continue
        _rsoc_cmp=$(stage_cmp_path "$_rsoc_val" "$_rsoc_cwd") || die "refusing directory target: $_rsoc_val"
        _rsoc_cmp_ns=${_rsoc_cmp%/}
        case $_rsoc_cmp in
            "$_rsoc_base"|"$_rsoc_base_ns/skill"|"$_rsoc_base_ns/migrations"|"$_rsoc_base_ns/skill/"*|"$_rsoc_base_ns/migrations/"*)
                die "refusing directory target: $_rsoc_val" ;;
        esac
        case $_rsoc_base in
            "$_rsoc_cmp_ns/"*)
                die "refusing directory target: $_rsoc_val" ;;
        esac
        if [ -n "$_rsoc_cmp" ]; then
            case $_rsoc_cmp in
                "$_rsoc_s1"|"$_rsoc_s2"|"$_rsoc_s3")
                    die "refusing duplicate output target: $_rsoc_val" ;;
            esac
            _rsoc_n=$((_rsoc_n + 1))
            case $_rsoc_n in
                1) _rsoc_s1=$_rsoc_cmp ;;
                2) _rsoc_s2=$_rsoc_cmp ;;
                3) _rsoc_s3=$_rsoc_cmp ;;
            esac
        fi
    done
}

mode_stage() {
    _root=
    _version=
    _bdev=
    _share_out=
    _readme_out=
    _prev_dir=
    _upgrade_out=
    _diff_out=
    _sigs_tar_out=
    _require_upgrade=0
    epoch=0
    _root_set=0; _version_set=0; _bdev_set=0; _share_set=0; _readme_set=0
    while [ $# -gt 0 ]; do
        case $1 in
            --root)
                [ $# -ge 2 ] || usage_error "--root requires a value"
                [ -n "$2" ] || usage_error "--root requires a non-empty value"
                _root=$2; _root_set=1; shift 2 ;;
            --root=*)
                _root=${1#--root=}
                [ -n "$_root" ] || usage_error "--root requires a non-empty value"
                _root_set=1; shift ;;
            --version)
                [ $# -ge 2 ] || usage_error "--version requires a value"
                [ -n "$2" ] || usage_error "--version requires a non-empty value"
                _version=$2; _version_set=1; shift 2 ;;
            --version=*)
                _version=${1#--version=}
                [ -n "$_version" ] || usage_error "--version requires a non-empty value"
                _version_set=1; shift ;;
            --bdev)
                [ $# -ge 2 ] || usage_error "--bdev requires a value"
                [ -n "$2" ] || usage_error "--bdev requires a non-empty value"
                _bdev=$2; _bdev_set=1; shift 2 ;;
            --bdev=*)
                _bdev=${1#--bdev=}
                [ -n "$_bdev" ] || usage_error "--bdev requires a non-empty value"
                _bdev_set=1; shift ;;
            --share-out)
                [ $# -ge 2 ] || usage_error "--share-out requires a value"
                [ -n "$2" ] || usage_error "--share-out requires a non-empty value"
                _share_out=$2; _share_set=1; shift 2 ;;
            --share-out=*)
                _share_out=${1#--share-out=}
                [ -n "$_share_out" ] || usage_error "--share-out requires a non-empty value"
                _share_set=1; shift ;;
            --readme-out)
                [ $# -ge 2 ] || usage_error "--readme-out requires a value"
                [ -n "$2" ] || usage_error "--readme-out requires a non-empty value"
                _readme_out=$2; _readme_set=1; shift 2 ;;
            --readme-out=*)
                _readme_out=${1#--readme-out=}
                [ -n "$_readme_out" ] || usage_error "--readme-out requires a non-empty value"
                _readme_set=1; shift ;;
            --prev-dir)
                [ $# -ge 2 ] || usage_error "--prev-dir requires a value"
                [ -n "$2" ] || usage_error "--prev-dir requires a non-empty value"
                _prev_dir=$2; shift 2 ;;
            --prev-dir=*)
                _prev_dir=${1#--prev-dir=}
                [ -n "$_prev_dir" ] || usage_error "--prev-dir requires a non-empty value"
                shift ;;
            --upgrade-out)
                [ $# -ge 2 ] || usage_error "--upgrade-out requires a value"
                [ -n "$2" ] || usage_error "--upgrade-out requires a non-empty value"
                _upgrade_out=$2; shift 2 ;;
            --upgrade-out=*)
                _upgrade_out=${1#--upgrade-out=}
                [ -n "$_upgrade_out" ] || usage_error "--upgrade-out requires a non-empty value"
                shift ;;
            --diff-out)
                [ $# -ge 2 ] || usage_error "--diff-out requires a value"
                [ -n "$2" ] || usage_error "--diff-out requires a non-empty value"
                _diff_out=$2; shift 2 ;;
            --diff-out=*)
                _diff_out=${1#--diff-out=}
                [ -n "$_diff_out" ] || usage_error "--diff-out requires a non-empty value"
                shift ;;
            --sigs-tar-out)
                [ $# -ge 2 ] || usage_error "--sigs-tar-out requires a value"
                [ -n "$2" ] || usage_error "--sigs-tar-out requires a non-empty value"
                _sigs_tar_out=$2; shift 2 ;;
            --sigs-tar-out=*)
                _sigs_tar_out=${1#--sigs-tar-out=}
                [ -n "$_sigs_tar_out" ] || usage_error "--sigs-tar-out requires a non-empty value"
                shift ;;
            --require-upgrade) _require_upgrade=1; shift ;;
            --epoch)
                [ $# -ge 2 ] || usage_error "--epoch requires a value"
                [ -n "$2" ] || usage_error "--epoch requires a non-empty value"
                epoch=$2; shift 2 ;;
            --epoch=*)
                epoch=${1#--epoch=}
                [ -n "$epoch" ] || usage_error "--epoch requires a non-empty value"
                shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage_error "unknown option: $1" ;;
        esac
    done
    [ "$_root_set" = 1 ] || usage_error "--stage requires --root"
    [ "$_version_set" = 1 ] || usage_error "--stage requires --version"
    [ "$_bdev_set" = 1 ] || usage_error "--stage requires --bdev"
    [ "$_share_set" = 1 ] || usage_error "--stage requires --share-out"
    [ "$_readme_set" = 1 ] || usage_error "--stage requires --readme-out"
    is_version "$_version" || usage_error "invalid version: $_version"
    valid_text "$epoch" || usage_error "invalid epoch: $epoch"
    printf '%s\n' "$epoch" | grep -Eq '^(0|[1-9][0-9]*)$' || usage_error "invalid epoch: $epoch"
    # Cap at 8589934591 (2^33 - 1, ustar's 11-octal-digit mtime limit) so bsdtar --format=ustar
    # cannot silently drop members on non-GNU hosts.
    if [ "${#epoch}" -gt 10 ] || ! awk -v e="$epoch" 'BEGIN { exit (e + 0 <= 8589934591) ? 0 : 1 }'; then
        usage_error "invalid epoch: $epoch"
    fi
    valid_text "$_root" || usage_error "invalid root path"
    _root=$(norm_host_path "$_root") || usage_error "invalid root path"
    valid_text "$_share_out" || usage_error "invalid share-out path"
    _share_out=$(norm_host_path "$_share_out") || usage_error "invalid share-out path"
    valid_text "$_readme_out" || usage_error "invalid readme-out path"
    _readme_raw=$_readme_out
    _readme_out=$(fix_path "$_readme_out")
    _readme_out=$(norm_host_path "$_readme_out") || usage_error "invalid readme-out path"
    reject_dir_target "$_readme_raw" "$_readme_out"
    assert_no_symlink_components "$_readme_out"
    if [ -n "$_prev_dir" ]; then
        valid_text "$_prev_dir" || usage_error "invalid prev-dir path"
        _prev_dir=$(norm_host_path "$_prev_dir") || usage_error "invalid prev-dir path"
        assert_no_symlink_components "$_prev_dir"
    fi
    if [ -n "$_upgrade_out" ]; then
        valid_text "$_upgrade_out" || usage_error "invalid upgrade-out path"
        _upgrade_raw=$_upgrade_out
        _upgrade_out=$(fix_path "$_upgrade_out")
        _upgrade_out=$(norm_host_path "$_upgrade_out") || usage_error "invalid upgrade-out path"
        reject_dir_target "$_upgrade_raw" "$_upgrade_out"
        assert_no_symlink_components "$_upgrade_out"
    fi
    if [ -n "$_diff_out" ]; then
        valid_text "$_diff_out" || usage_error "invalid diff-out path"
        _diff_raw=$_diff_out
        _diff_out=$(fix_path "$_diff_out")
        _diff_out=$(norm_host_path "$_diff_out") || usage_error "invalid diff-out path"
        reject_dir_target "$_diff_raw" "$_diff_out"
        assert_no_symlink_components "$_diff_out"
    fi
    if [ -n "$_sigs_tar_out" ]; then
        valid_text "$_sigs_tar_out" || usage_error "invalid sigs-tar-out path"
        _sigs_tar_raw=$_sigs_tar_out
        _sigs_tar_out=$(fix_path "$_sigs_tar_out")
        _sigs_tar_out=$(norm_host_path "$_sigs_tar_out") || usage_error "invalid sigs-tar-out path"
        reject_dir_target "$_sigs_tar_raw" "$_sigs_tar_out"
        assert_no_symlink_components "$_sigs_tar_out"
    fi

    _root=$(cd_phys "$_root") || die "cannot resolve root: $_root"
    assert_no_symlink_components "$_root/skills"
    assert_no_symlink_components "$_root/skills/blood"
    [ -d "$_root/skills/blood" ] && [ ! -L "$_root/skills/blood" ] || die "missing or symlinked skills/blood"
    [ -f "$_root/skills/blood/SKILL.md" ] && [ ! -L "$_root/skills/blood/SKILL.md" ] || die "missing or symlinked skills/blood/SKILL.md"
    [ -f "$_root/README.md" ] && [ ! -L "$_root/README.md" ] || die "missing or symlinked README.md"

    valid_text "$_bdev" || usage_error "invalid bdev path"
    _bdev=$(fix_path "$_bdev")
    _bdev=$(norm_host_path "$_bdev") || usage_error "invalid bdev path"
    case $_bdev in
        */*) ;;
        *) _bdev=$(command -v "$_bdev" 2>/dev/null) || _bdev= ;;
    esac
    [ -n "$_bdev" ] && [ -f "$_bdev" ] && [ -x "$_bdev" ] || die "bdev binary is missing or not executable: $_bdev"
    bdev=$_bdev
    use_cygpath=0
    if command -v cygpath >/dev/null 2>&1; then
        _uname_s=$(uname -s 2>/dev/null || printf '')
        case $_uname_s in
            MINGW*|MSYS*|CYGWIN*) use_cygpath=1 ;;
        esac
        case $bdev in
            *.exe|*.EXE) use_cygpath=1 ;;
        esac
    fi

    _share_raw=$(fix_path "$_share_out")
    _share_raw=$(norm_host_path "$_share_raw") || usage_error "invalid share-out path"
    while :; do
        case $_share_raw in
            /) break ;;
            */) _share_raw=${_share_raw%/} ;;
            *) break ;;
        esac
    done
    refuse_root_dir "$_share_raw"
    assert_no_symlink_components "$_share_raw"
    _cwd_phys=$(pwd -P 2>/dev/null || pwd)
    _share_cmp=$(stage_cmp_path "$_share_raw" "$_cwd_phys") || die "cannot normalize share-out path"
    reject_stage_output_collisions "$_share_cmp" "$_cwd_phys" "$_readme_out" "$_upgrade_out" "$_diff_out" "$_sigs_tar_out"
    mkdir -p -- "$_share_raw" || die "cannot create share-out directory"
    share_out=$(cd_phys "$_share_raw") || die "cannot resolve share-out directory"
    refuse_root_dir "$share_out"
    [ "$share_out" != "/" ] || die "refusing root share-out directory"
    _readme_out=$(fix_path "$_readme_out")

    _share_phys=$(stage_cmp_path "$share_out" "$_cwd_phys") || die "cannot normalize share-out path"
    reject_stage_output_collisions "$_share_phys" "$_cwd_phys" "$_readme_out" "$_upgrade_out" "$_diff_out" "$_sigs_tar_out"

    make_work
    rm -rf -- "$share_out/skill" "$share_out/migrations" || die "cannot clear share-out"
    mkdir -p -- "$share_out/skill" "$share_out/migrations" || die "cannot create share-out directories"

    _skill_src=$_root/skills/blood
    valid_text "$_skill_src" || die "invalid skills/blood path"
    _links=$work/symlinks
    find "$_skill_src" -type l -print > "$_links" || die "find failed"
    [ ! -s "$_links" ] || die "refusing symlink under skills/blood"
    _odd=$work/odd
    find "$_skill_src" '!' -type f '!' -type d -print > "$_odd" || die "find failed"
    [ ! -s "$_odd" ] || die "refusing non-regular entry under skills/blood"

    _nl_flag=$work/skill-nl
    rm -f -- "$_nl_flag"
    find "$_skill_src" -exec sh -c '
        flag=$1; nl=$2; cr=$3; shift 3
        for p in "$@"; do
            case $p in
                *"$nl"*|*"$cr"*) : > "$flag"; exit 0 ;;
            esac
        done
    ' sh "$_nl_flag" "$nl" "$cr" {} + || die "find failed"
    [ ! -e "$_nl_flag" ] || die "refusing newline or carriage return in skills/blood entry name"

    find "$_skill_src" -type d -print > "$work/skill-dirs" || die "find failed"
    find "$_skill_src" -type f -print > "$work/skill-files" || die "find failed"
    while IFS= read -r _p || [ -n "$_p" ]; do
        if [ "$_p" = "$_skill_src" ]; then continue; fi
        case $_p in
            "$_skill_src"/*) _rel=${_p#"$_skill_src"/} ;;
            *) die "unexpected path outside skills/blood: $_p" ;;
        esac
        case $_rel in
            ''|/*|.|..|*/.|*/..|./*|../*|*/./*|*/../*|*//*) die "unsafe relative skill directory: $_rel" ;;
        esac
        if path_skipped "$_rel"; then continue; fi
        mkdir -p -- "$share_out/skill/$_rel" || die "cannot create skill directory"
    done < "$work/skill-dirs"
    while IFS= read -r _p || [ -n "$_p" ]; do
        case $_p in
            "$_skill_src"/*) _rel=${_p#"$_skill_src"/} ;;
            *) die "unexpected path outside skills/blood: $_p" ;;
        esac
        case $_rel in
            ''|/*|.|..|*/.|*/..|./*|../*|*/./*|*/../*|*//*) die "unsafe relative skill file: $_rel" ;;
        esac
        if path_skipped "$_rel"; then continue; fi
        mkdir -p -- "$(dirname -- "$share_out/skill/$_rel")" || die "cannot create skill parent directory"
        cp -- "$_p" "$share_out/skill/$_rel" || die "cannot copy skill file: $_rel"
    done < "$work/skill-files"

    stamp_doc skill "$_version" "$share_out/skill/SKILL.md" "$share_out/skill/SKILL.md"
    stamp_doc readme "$_version" "$_root/README.md" "$_readme_out"
    printf '%s\n' "$_version" > "$share_out/skill/.version" || die "cannot write .version"

    _exclude_from=
    if [ -e "$_root/.oss-export-exclude" ] || [ -L "$_root/.oss-export-exclude" ]; then
        [ -f "$_root/.oss-export-exclude" ] && [ ! -L "$_root/.oss-export-exclude" ] || die "refusing non-regular .oss-export-exclude"
        _exclude_from=$_root/.oss-export-exclude
    fi
    gen_one_with "$_root" std "$share_out/skill/std.sig" "$_exclude_from"
    gen_one_with "$_root" pkg "$share_out/skill/pkg.sig" "$_exclude_from"
    [ -f "$share_out/skill/std.sig" ] && [ ! -L "$share_out/skill/std.sig" ] || die "missing generated std.sig"
    [ -f "$share_out/skill/pkg.sig" ] && [ ! -L "$share_out/skill/pkg.sig" ] || die "missing generated pkg.sig"

    [ ! -L "$_root/releases" ] || die "refusing symlink: $_root/releases"
    [ ! -L "$_root/releases/pending" ] || die "refusing symlink: $_root/releases/pending"
    assert_no_symlink_components "$_root/releases"
    assert_no_symlink_components "$_root/releases/pending"
    _pending=$_root/releases/pending/v$_version.md
    _upgrade=$share_out/migrations/UPGRADE.md
    if [ -e "$_pending" ] || [ -L "$_pending" ]; then
        [ -f "$_pending" ] && [ ! -L "$_pending" ] || die "pending release notes are not a regular file: $_pending"
        [ -s "$_pending" ] || die "pending release notes are empty: $_pending"
        file_has_no_nul "$_pending" || die "pending release notes contain NUL bytes: $_pending"
        _pending_bdev=$(to_bdev_path "$_pending") || die "cannot convert path for bdev"
        "$bdev" release-diff --check "$_pending_bdev" --max-bytes 4096 || die "release-diff validation failed for $_pending"
        copy_file_atomic "$_pending" "$_upgrade"
    else
        if [ "$_require_upgrade" = 1 ]; then
            die "missing required release notes: $_pending"
        fi
        printf '# Upgrading to Blood %s\n\nDraft check build: `releases/pending/v%s.md` has not been added yet.\n' "$_version" "$_version" > "$_upgrade" || die "cannot write placeholder UPGRADE.md"
        _upgrade_bdev=$(to_bdev_path "$_upgrade") || die "cannot convert path for bdev"
        "$bdev" release-diff --check "$_upgrade_bdev" --max-bytes 4096 || die "release-diff validation failed for placeholder UPGRADE.md"
    fi

    _mig_src=$_root/releases/migrations
    if [ -e "$_mig_src" ] || [ -L "$_mig_src" ]; then
        [ -d "$_mig_src" ] && [ ! -L "$_mig_src" ] || die "releases/migrations is not a regular directory: $_mig_src"
        assert_no_symlink_components "$_mig_src"
        _mig_nl=$work/mig-nl
        rm -f -- "$_mig_nl"
        find "$_mig_src" -exec sh -c '
            flag=$1; nl=$2; cr=$3; shift 3
            for p in "$@"; do
                case $p in
                    *"$nl"*|*"$cr"*) : > "$flag"; exit 0 ;;
                esac
            done
        ' sh "$_mig_nl" "$nl" "$cr" {} + || die "find failed"
        [ ! -e "$_mig_nl" ] || die "refusing newline or carriage return in releases/migrations entry name"
        find "$_mig_src" -print > "$work/mig-raw" || die "find failed"
        LC_ALL=C sort < "$work/mig-raw" > "$work/mig-entries" || die "sort failed"
        while IFS= read -r _mp || [ -n "$_mp" ]; do
            if [ "$_mp" = "$_mig_src" ]; then continue; fi
            case $_mp in
                "$_mig_src"/*) _mname=${_mp#"$_mig_src"/} ;;
                *) die "unexpected path outside releases/migrations: $_mp" ;;
            esac
            [ -f "$_mp" ] && [ ! -L "$_mp" ] || die "release migration is not a regular file: $_mp"
            case $_mname in
                */*) die "unexpected nested entry under releases/migrations: $_mname" ;;
                to-*.blood)
                    _mver=${_mname#to-}
                    _mver=${_mver%.blood}
                    is_version "$_mver" || die "invalid release migration filename (expected to-X.Y.Z.blood): $_mname"
                    ;;
                *) die "unexpected file under releases/migrations (expected to-X.Y.Z.blood): $_mname" ;;
            esac
            [ -s "$_mp" ] || die "release migration is empty: $_mp"
            file_has_no_nul "$_mp" || die "release migration contains NUL bytes: $_mp"
            _mp_bdev=$(to_bdev_path "$_mp") || die "cannot convert path for bdev"
            "$bdev" release-diff --check "$_mp_bdev" --max-bytes 16777216 || die "leak check failed for $_mp"
            copy_file_atomic "$_mp" "$share_out/migrations/$_mname"
        done < "$work/mig-entries"
    fi

    _api_diff=$share_out/migrations/api-diff.txt
    _made_diff=0
    if [ -n "$_prev_dir" ]; then
        _prev_root=$(cd_phys "$_prev_dir") || die "cannot resolve prev-dir: $_prev_dir"
        _has_none=0
        _has_sigs=0
        _has_src=0
        if [ -e "$_prev_root/none" ] || [ -L "$_prev_root/none" ]; then
            [ -f "$_prev_root/none" ] && [ ! -L "$_prev_root/none" ] || die "prev-dir none is not a regular file"
            _has_none=1
        fi
        if [ -e "$_prev_root/sigs" ] || [ -L "$_prev_root/sigs" ]; then
            [ -d "$_prev_root/sigs" ] && [ ! -L "$_prev_root/sigs" ] || die "prev-dir sigs is not a directory"
            [ -f "$_prev_root/sigs/std.sig" ] && [ ! -L "$_prev_root/sigs/std.sig" ] || die "prev-dir sigs/std.sig is missing or not regular"
            [ -f "$_prev_root/sigs/pkg.sig" ] && [ ! -L "$_prev_root/sigs/pkg.sig" ] || die "prev-dir sigs/pkg.sig is missing or not regular"
            _has_sigs=1
        fi
        if [ -e "$_prev_root/src" ] || [ -L "$_prev_root/src" ]; then
            [ -d "$_prev_root/src" ] && [ ! -L "$_prev_root/src" ] || die "prev-dir src is not a directory"
            [ -d "$_prev_root/src/std" ] && [ ! -L "$_prev_root/src/std" ] || die "prev-dir src/std is missing or symlinked"
            [ -d "$_prev_root/src/pkg" ] && [ ! -L "$_prev_root/src/pkg" ] || die "prev-dir src/pkg is missing or symlinked"
            _has_src=1
        fi
        _forms=$((_has_none + _has_sigs + _has_src))
        [ "$_forms" -eq 1 ] || die "prev-dir must contain exactly one of sigs/, src/, none"
        if [ "$_has_none" = 1 ]; then
            printf '%s\n' '# initial release: no prior baseline' '# full API signatures are in std.sig and pkg.sig' > "$_api_diff" || die "cannot write api-diff.txt"
            _made_diff=1
        elif [ "$_has_sigs" = 1 ]; then
            _old_a=$(to_bdev_path "$_prev_root/sigs/std.sig") || die "cannot convert path for bdev"
            _old_b=$(to_bdev_path "$_prev_root/sigs/pkg.sig") || die "cannot convert path for bdev"
            _new_a=$(to_bdev_path "$share_out/skill/std.sig") || die "cannot convert path for bdev"
            _new_b=$(to_bdev_path "$share_out/skill/pkg.sig") || die "cannot convert path for bdev"
            _diff_dst=$(to_bdev_path "$_api_diff") || die "cannot convert path for bdev"
            "$bdev" release-diff --old "$_old_a" --old "$_old_b" --new "$_new_a" --new "$_new_b" --out "$_diff_dst" || die "release-diff failed"
            _made_diff=1
        else
            _prev_excl=
            if [ -e "$_prev_root/exclude" ] || [ -L "$_prev_root/exclude" ]; then
                [ -f "$_prev_root/exclude" ] && [ ! -L "$_prev_root/exclude" ] || die "prev-dir exclude is not a regular file"
                _prev_excl=$_prev_root/exclude
            fi
            gen_one_with "$_prev_root/src" std "$work/prev-std.sig" "$_prev_excl"
            gen_one_with "$_prev_root/src" pkg "$work/prev-pkg.sig" "$_prev_excl"
            _old_a=$(to_bdev_path "$work/prev-std.sig") || die "cannot convert path for bdev"
            _old_b=$(to_bdev_path "$work/prev-pkg.sig") || die "cannot convert path for bdev"
            _new_a=$(to_bdev_path "$share_out/skill/std.sig") || die "cannot convert path for bdev"
            _new_b=$(to_bdev_path "$share_out/skill/pkg.sig") || die "cannot convert path for bdev"
            _diff_dst=$(to_bdev_path "$_api_diff") || die "cannot convert path for bdev"
            "$bdev" release-diff --old "$_old_a" --old "$_old_b" --new "$_new_a" --new "$_new_b" --out "$_diff_dst" || die "release-diff failed"
            _made_diff=1
        fi
    else
        printf '%s\n' '# initial release: no prior baseline' '# full API signatures are in std.sig and pkg.sig' > "$_api_diff" || die "cannot write api-diff.txt"
        _made_diff=1
    fi
    [ "$_made_diff" = 1 ] || die "api-diff.txt was not staged"
    [ -f "$_api_diff" ] && [ ! -L "$_api_diff" ] || die "missing staged api-diff.txt"

    for _f in "$_api_diff" "$share_out/skill/std.sig" "$share_out/skill/pkg.sig"; do
        _fb=$(to_bdev_path "$_f") || die "cannot convert path for bdev"
        "$bdev" release-diff --check "$_fb" --max-bytes 0 || die "leak check failed for $_f"
    done

    for _sd in skill migrations; do
        _sdir=$share_out/$_sd
        [ -d "$_sdir" ] && [ ! -L "$_sdir" ] || die "missing staged $_sd directory"
        find "$_sdir" -type d -exec chmod 0755 {} + || die "cannot normalize directory modes"
        find "$_sdir" -type f -exec chmod 0644 {} + || die "cannot normalize file modes"
    done

    if [ -n "$_upgrade_out" ]; then
        copy_file_atomic "$_upgrade" "$_upgrade_out"
    fi
    if [ -n "$_diff_out" ]; then
        copy_file_atomic "$_api_diff" "$_diff_out"
    fi
    if [ -n "$_sigs_tar_out" ]; then
        write_sigs_tar "$_sigs_tar_out"
    fi
    return 0
}

case ${1:-} in
    --stamp-doc) shift; mode_stamp_doc "$@" ;;
    --fetch-prev) shift; mode_fetch_prev "$@" ;;
    --stage) shift; mode_stage "$@" ;;
    -h|--help) usage; exit 0 ;;
    '') usage_error "missing mode" ;;
    *) usage_error "unknown option: $1" ;;
esac
