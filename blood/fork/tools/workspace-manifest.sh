# shellcheck shell=sh
# tools/workspace-manifest.sh — shared POSIX helper matching `blood.is_workspace_manifest_text`
# (`compiler/syntax/parse/lex.blood`) and `PKG_MANIFEST_MAX_BYTES` (`16_777_216`): classifies
# whether a bounded (<= 16 MiB), NUL-free, strict RFC 3629 UTF-8 stream opens
# with a `Workspace {` or `.Workspace {` manifest constructor after optional UTF-8 BOM, `#!`
# shebang, ASCII whitespace (space, TAB, LF, VT, FF, CR), and `//` / `///` comment lines.
#
# Sourced by `tools/ci-select-compiler-tests.sh`.

workspace_manifest_bom=$(printf '\357\273\277')
workspace_manifest_max_bytes=16777216

# AWK UTF-8 and streaming head classifier used by `is_workspace_manifest_stream`.
workspace_manifest_prefix_awk='
function wm_valid_utf8_line(s) {
    if (s !~ /[\200-\377]/) return 1
    gsub(/([\001-\177]+|[\302-\337][\200-\277]|\340[\240-\277][\200-\277]|[\341-\354\356-\357][\200-\277][\200-\277]|\355[\200-\237][\200-\277]|\360[\220-\277][\200-\277][\200-\277]|[\361-\363][\200-\277][\200-\277][\200-\277]|\364[\200-\217][\200-\277][\200-\277])+/, "", s)
    return s == ""
}

function wm_feed_line(raw, is_first,    nseg, si, segs, seg) {
    if (is_first && bom != "" && substr(raw, 1, length(bom)) == bom) {
        raw = substr(raw, length(bom) + 1)
    }
    if (index(raw, "\r") > 0) {
        nseg = split(raw, segs, "\r")
    } else {
        nseg = 1
        segs[1] = raw
    }
    for (si = 1; si <= nseg && wm_state < 3; si++) {
        seg = segs[si]
        if (is_first && si == 1 && substr(seg, 1, 2) == "#!") {
            continue
        }
        while (wm_state < 3 && seg != "") {
            sub(/^[ \t\013\014]+/, "", seg)
            if (seg == "" || substr(seg, 1, 2) == "//") break
            if (wm_state == 0) {
                if (substr(seg, 1, 1) == ".") {
                    wm_state = 1
                    seg = substr(seg, 2)
                } else if (seg ~ /^Workspace([^A-Za-z0-9_]|$)/) {
                    wm_state = 2
                    seg = substr(seg, 10)
                } else {
                    wm_state = -1
                    return 0
                }
            } else if (wm_state == 1) {
                if (seg ~ /^Workspace([^A-Za-z0-9_]|$)/) {
                    wm_state = 2
                    seg = substr(seg, 10)
                } else {
                    wm_state = -1
                    return 0
                }
            } else if (wm_state == 2) {
                if (substr(seg, 1, 1) == "{") {
                    wm_state = 3
                    break
                } else {
                    wm_state = -1
                    return 0
                }
            }
        }
    }
    return 1
}

'

is_workspace_manifest_stream() {
    _wm_tmp=$(mktemp "${TMPDIR:-/tmp}/blood-ws-manifest.XXXXXX") || return 1
    _wm_rc=1
    _wm_limit=$((workspace_manifest_max_bytes + 1))
    if head -c "$_wm_limit" > "$_wm_tmp" 2>/dev/null; then
        _wm_n=$(wc -c < "$_wm_tmp" | tr -d ' \t\n')
        if [ "$_wm_n" -le "$workspace_manifest_max_bytes" ]; then
            _wm_no_nul=$(LC_ALL=C tr -d '\000' < "$_wm_tmp" | wc -c | tr -d ' \t\n')
            if [ "$_wm_no_nul" -eq "$_wm_n" ]; then
                if LC_ALL=C awk -v bom="$workspace_manifest_bom" "
$workspace_manifest_prefix_awk
BEGIN { wm_state = 0; wm_bad = 0 }
{
    if (!wm_valid_utf8_line(\$0)) { wm_bad = 1; exit 1 }
    if (wm_state < 3 && !wm_feed_line(\$0, NR == 1)) { wm_bad = 1; exit 1 }
}
END {
    if (!wm_bad && wm_state == 3) exit 0
    exit 1
}
" < "$_wm_tmp"; then
                    _wm_rc=0
                fi
            fi
        fi
    fi
    rm -f "$_wm_tmp"
    return "$_wm_rc"
}
