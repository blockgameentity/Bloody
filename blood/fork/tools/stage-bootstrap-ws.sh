#!/bin/sh
# tools/stage-bootstrap-ws.sh <dst> [root] — stage the minimal compiler bootstrap
# workspace listed in tools/bootstrap-members.txt into <dst> using real directory
# copies (never symlinks), leaving the git checkout untouched.
set -eu
LC_ALL=C; export LC_ALL

usage() {
    printf 'usage: %s <dst> [root]\n' "$0" >&2
    exit 2
}
die() {
    printf 'stage-bootstrap-ws.sh: %s\n' "$*" >&2
    exit 1
}

# Resolve an existing directory physically (`-P` so `symlink/..` is never
# collapsed lexically before chdir). Prefixes relative paths with `./` so
# a literal `-` directory never resolves to `$OLDPWD` or triggers CDPATH.
cd_phys() {
    [ -n "$1" ] || return 1
    case $1 in
        /*) _cp=$(cd -P -- "$1" && pwd -P && printf x) || return 1 ;;
        *)  _cp=$(cd -P -- "./$1" && pwd -P && printf x) || return 1 ;;
    esac
    _cp=${_cp%x}
    _cp=${_cp%?}
    case $_cp in
        *'
'*) return 1 ;;
    esac
    printf '%s
' "$_cp"
}

# Resolve a path (which may not exist yet) to a canonical physical path by
# resolving its nearest existing ancestor via `cd_phys`. Refuses `..` traversal
# inside the non-existent suffix so paths cannot silently escape.
resolve_abs() {
    raw=$1
    p=$raw
    while :; do
        case $p in
            /) break ;;
            */) p=${p%/} ;;
            *) break ;;
        esac
    done
    tail=''
    while [ ! -e "$p" ] && [ ! -L "$p" ]; do
        base=$(basename -- "$p")
        parent=$(dirname -- "$p")
        case $base in
            ..) die "refusing '..' through nonexistent path: $raw" ;;
            . | '') ;;
            *) tail="/$base$tail" ;;
        esac
        [ "$parent" = "$p" ] && break
        p=$parent
    done
    if [ -d "$p" ]; then
        base_abs=$(cd_phys "$p") || die "cannot resolve path: $raw"
    else
        parent=$(dirname -- "$p")
        base=$(basename -- "$p")
        parent_abs=$(cd_phys "$parent") || die "cannot resolve path: $raw"
        case $parent_abs in
            /) base_abs="/$base" ;;
            *) base_abs="$parent_abs/$base" ;;
        esac
    fi
    case $base_abs in
        /) printf '/%s\n' "${tail#/}" ;;
        *) printf '%s%s\n' "$base_abs" "$tail" ;;
    esac
}

check_dst_safe() {
    cand=$1
    [ "$cand" != "/" ] || die "refusing root destination: $dst_raw"
    case "$cand/" in
        "$root_abs/"*) die "destination must be outside source root: $dst_raw" ;;
    esac
    case "$root_abs/" in
        "$cand/"*) die "destination must not contain source root: $dst_raw" ;;
    esac
}

[ $# -ge 1 ] && [ $# -le 2 ] || usage
dst_raw=$1
case $dst_raw in
    '' | *'
'*) die "refusing destination: $dst_raw" ;;
esac
# Strip trailing slashes (preserving '/') so `rm -rf` never behaves differently
# on a symlinked directory with a trailing slash.
dst=$dst_raw
while :; do
    case $dst in
        /) break ;;
        */) dst=${dst%/} ;;
        *) break ;;
    esac
done
case $dst in
    / | . | .. | */. | */..) die "refusing destination: $dst_raw" ;;
esac

here=$(cd_phys "$(dirname -- "$0")") || die "cannot resolve script directory"
root=${2:-$(cd_phys "$here/..")}
members_file=$here/bootstrap-members.txt

[ -d "$root" ] || die "source root is not a directory: $root"
[ -f "$root/package.blood" ] && [ ! -L "$root/package.blood" ] || die "missing or symlinked $root/package.blood"
[ -f "$members_file" ] && [ ! -L "$members_file" ] || die "missing or symlinked $members_file"

root_abs=$(cd_phys "$root") || die "cannot resolve source root: $root"
[ "$root_abs" != "/" ] || die "refusing root source directory: $root"

dst_abs=$(resolve_abs "$dst")
check_dst_safe "$dst_abs"
# If $dst itself is a symlink (e.g. a link inside $root pointing outside),
# also check the symlink entry's own location so `rm -rf` cannot remove it from $root.
if [ -L "$dst" ]; then
    dst_parent_abs=$(cd_phys "$(dirname -- "$dst")") || die "cannot resolve path: $dst_raw"
    dst_base=$(basename -- "$dst")
    case $dst_parent_abs in
        /) dst_link_abs="/$dst_base" ;;
        *) dst_link_abs="$dst_parent_abs/$dst_base" ;;
    esac
    check_dst_safe "$dst_link_abs"
fi

# Validate every member path (real directory physically inside $root_abs, no symlinks
# or duplicates) before removing an existing destination.
nl='
'
members=''
count=0
while IFS= read -r member || [ -n "$member" ]; do
    trimmed=${member#"${member%%[! 	]*}"}
    case $trimmed in
        '' | '#'*) continue ;;
    esac
    case $member in
        /* | */ | *//* | -* | . | ./* | */. | */./* | .. | ../* | */.. | */../* | *[!A-Za-z0-9._/-]*) die "invalid member path: $member" ;;
    esac
    case "$nl$members" in
        *"$nl$member$nl"*) die "duplicate member path: $member" ;;
    esac
    [ -d "$root/$member" ] && [ ! -L "$root/$member" ] || die "missing or symlinked member directory: $root/$member"
    member_abs=$(cd_phys "$root/$member") || die "cannot resolve member directory: $root/$member"
    [ "$member_abs" = "$root_abs/$member" ] || die "member directory traverses symlink outside layout: $root/$member"
    [ -f "$root/$member/package.blood" ] && [ ! -L "$root/$member/package.blood" ] || die "missing or symlinked $root/$member/package.blood"
    members="$members$member$nl"
    count=$((count + 1))
done < "$members_file"

[ "$count" -gt 0 ] || die "no members listed in $members_file"

rm -rf -- "$dst"
mkdir -p -- "$dst"

# Probe --reflink=auto (GNU/Linux) then -cp (BSD/macOS APFS clonefile) on root
# package.blood, falling back cleanly to portable cp -Rp without hiding real copy errors
# on member directories.
copy_mode=portable
if cp -a --reflink=auto -- "$root/package.blood" "$dst/package.blood" 2>/dev/null; then
    copy_mode=reflink
elif cp -cp -- "$root/package.blood" "$dst/package.blood" 2>/dev/null; then
    copy_mode=clone
else
    cp -p -- "$root/package.blood" "$dst/package.blood"
fi

# Skip copying a member when a strict path-prefix ancestor is also listed; otherwise cp would
# nest child/child (or parent/parent when a child precedes its ancestor).
has_copied_ancestor() {
    _target=$1
    while IFS= read -r _anc || [ -n "$_anc" ]; do
        [ -n "$_anc" ] || continue
        case "$_target" in
            "$_anc"/*) return 0 ;;
        esac
    done <<EOF
${members%"$nl"}
EOF
    return 1
}

ws_members=''
while IFS= read -r member || [ -n "$member" ]; do
    [ -n "$member" ] || continue
    if [ -n "$ws_members" ]; then
        ws_members="$ws_members, \"$member\""
    else
        ws_members="\"$member\""
    fi
    if has_copied_ancestor "$member"; then
        continue
    fi
    mkdir -p -- "$dst/$(dirname -- "$member")"
    if [ "$copy_mode" = reflink ]; then
        cp -a --reflink=auto -- "$root/$member" "$dst/$member"
    elif [ "$copy_mode" = clone ]; then
        cp -cRp -- "$root/$member" "$dst/$member"
    else
        cp -Rp -- "$root/$member" "$dst/$member"
    fi
done <<EOF
${members%"$nl"}
EOF
printf 'Workspace { members: [%s] }\n' "$ws_members" > "$dst/workspace.blood"
