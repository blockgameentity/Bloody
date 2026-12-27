# shellcheck shell=sh
# Shared refusal-verdict checker for `pkg/*/refusals/check.sh`. Sourced, never executed.
# Requires `repo` to point at the checkout root (containing `compiler/bir/types.blood`).
# Pure POSIX sh (no `local`, arrays, or bashisms); all scratch variables use the `rv_` prefix.
#
# Derive REFUSAL_TRAP_RE from `pub const TRAPS` in compiler/bir/types.blood so the table has a
# single source of truth. EvalGap is caught separately: wire.blood emits
# `[expand] rejected derive_attr: <what> (...)`, which fails either the single-expected-diagnostic
# check or the expected-reason check.
REFUSAL_TRAP_RE=
if [ -z "${repo:-}" ]; then
    printf 'refusal-verdict: repo must be set before sourcing tools/refusal-verdict.sh\n' >&2
    exit 1
fi
rv_traps_file=${repo%/}/compiler/bir/types.blood
if [ ! -f "$rv_traps_file" ] || [ ! -r "$rv_traps_file" ]; then
    printf 'refusal-verdict: cannot read %s\n' "$rv_traps_file" >&2
    exit 1
fi
rv_trap_names=$(LC_ALL=C awk '
    /^pub const TRAPS:[[:space:]]*\[TrapRow;[[:space:]]*[0-9]+\][[:space:]]*=[[:space:]]*\[[[:space:]]*$/ {
        if (seen || in_traps) { bad = 1; exit 1 }
        if (!match($0, /;[[:space:]]*[0-9]+\]/)) { bad = 1; exit 1 }
        cnt = substr($0, RSTART, RLENGTH)
        gsub(/[^0-9]/, "", cnt)
        want = cnt + 0
        in_traps = 1
        next
    }
    in_traps && /^[[:space:]]*\][[:space:]]*$/ {
        in_traps = 0
        seen = 1
        next
    }
    in_traps {
        if ($0 ~ /^[[:space:]]*$/ || $0 ~ /^[[:space:]]*\/\//) next
        if ($0 ~ /^[[:space:]]*TrapRow[[:space:]]*\{[[:space:]]*name:[[:space:]]*"[a-z][a-z0-9_]*",[^}]*\},?[[:space:]]*(\/\/.*)?$/) {
            match($0, /name:[[:space:]]*"[a-z][a-z0-9_]*"/)
            s = substr($0, RSTART, RLENGTH)
            sub(/^name:[[:space:]]*"/, "", s)
            sub(/"$/, "", s)
            if (dup[s]++) { bad = 1; exit 1 }
            out = (out == "" ? s : out "|" s)
            n++
            next
        }
        bad = 1
        exit 1
    }
    END {
        if (bad || !seen || in_traps || want < 1 || n != want) exit 1
        print out
    }
' < "$rv_traps_file") || {
    printf 'refusal-verdict: failed to extract TRAPS from %s\n' "$rv_traps_file" >&2
    exit 1
}
case "$rv_trap_names" in
    '' | *[!abcdefghijklmnopqrstuvwxyz0123456789_'|']* | '|'* | *'||'* | *'|')
        printf 'refusal-verdict: unexpected trap name list from %s\n' "$rv_traps_file" >&2
        exit 1
        ;;
esac
REFUSAL_TRAP_RE='(^|[^a-zA-Z0-9_])('"$rv_trap_names"')([^a-zA-Z0-9_]|$)'
unset rv_traps_file rv_trap_names

_rv_show_diag() {
    if [ -n "$rv_stage_lines" ]; then
        printf '%s\n' "$rv_stage_lines"
    else
        printf '%s\n' "$rv_out" | head -n 5
    fi
}

_rv_grep() {
    rv_grc=0
    grep "$@" || rv_grc=$?
    [ "$rv_grc" -eq 0 ] || [ "$rv_grc" -eq 1 ]
}

# Resolves a `blood` executable path containing `/` to its canonical parent directory plus
# basename, leaving bare command names untouched for PATH lookup. Writes the result into
# `rv_blood` (avoiding a caller-side subshell; `dirname`/`basename`/`pwd` still strip trailing
# newlines on paths containing `/`). Guards against `parent = "-"`
# (which `cd -- -` would interpret as `$OLDPWD`) and `base = "/"`.
refusal_resolve_blood() {
    rv_blood=$1
    case "$rv_blood" in
        */*)
            rv_parent=$(dirname -- "$rv_blood") || return 1
            rv_base=$(basename -- "$rv_blood") || return 1
            if [ "$rv_parent" = "-" ]; then
                rv_parent="./-"
            fi
            rv_dir=$(unset CDPATH && cd -- "$rv_parent" && pwd -P) || return 1
            if [ "$rv_base" = "/" ]; then
                rv_blood="/"
            elif [ "$rv_dir" = "/" ]; then
                rv_blood="/$rv_base"
            else
                rv_blood="$rv_dir/$rv_base"
            fi
            ;;
    esac
    return 0
}

refusal_check_verdict() {
    rv_name=$1
    rv_rc=$2
    rv_out=$3
    rv_kind=$4
    rv_anchor=${5-}
    rv_expect_reason=${6-}
    case "$rv_kind" in
        ''|*[!a-z0-9_]*)
            printf 'FAIL %s: invalid refusal kind '\''%s'\''\n' "$rv_name" "$rv_kind"
            return 1
            ;;
    esac
    case "$rv_rc" in
        0)
            printf 'FAIL %s: accepted\n' "$rv_name"
            return 1
            ;;
        1) ;;
        '' | 0* | *[!0-9]*)
            printf 'FAIL %s: invalid compiler exit status %s\n' "$rv_name" "$rv_rc"
            return 1
            ;;
        [2-9] | [1-9][0-9] | 1[01][0-9] | 12[0-7])
            printf 'FAIL %s: unexpected compiler exit status %s\n' "$rv_name" "$rv_rc"
            if [ -n "$rv_out" ]; then
                printf '%s\n' "$rv_out" | head -n 5
            fi
            return 1
            ;;
        *)
            printf 'FAIL %s: compiler crashed (exit %s)\n' "$rv_name" "$rv_rc"
            if [ -n "$rv_out" ]; then
                printf '%s\n' "$rv_out" | head -n 5
            fi
            return 1
            ;;
    esac
    rv_nl=$(printf '\n_')
    rv_nl=${rv_nl%_}
    case "$rv_anchor" in
        *"$rv_nl"*)
            printf 'FAIL %s: invalid anchor (contains newline)\n' "$rv_name"
            return 1
            ;;
    esac
    case "$rv_expect_reason" in
        *"$rv_nl"*)
            printf 'FAIL %s: invalid expected reason (contains newline)\n' "$rv_name"
            return 1
            ;;
    esac
    rv_stage_lines=$(printf '%s\n' "$rv_out" | _rv_grep -E '^\[[a-z_][a-z_]*\] ') || {
        printf 'FAIL %s: grep failed\n' "$rv_name"
        return 1
    }
    rv_trap_lines=$(printf '%s\n' "$rv_out" | _rv_grep -E '^(\[[a-z_][a-z_]*\] |blood trap:|error:)') || {
        printf 'FAIL %s: grep failed\n' "$rv_name"
        return 1
    }
    if [ -z "${REFUSAL_TRAP_RE:-}" ]; then
        printf 'FAIL %s: REFUSAL_TRAP_RE is empty\n' "$rv_name"
        return 1
    fi
    if [ -n "$rv_trap_lines" ]; then
        rv_bad_traps=$(printf '%s\n' "$rv_trap_lines" | _rv_grep -E "$REFUSAL_TRAP_RE") || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
    else
        rv_bad_traps=
    fi
    rv_raw_traps=$(printf '%s\n' "$rv_out" | _rv_grep -E '^blood trap:') || {
        printf 'FAIL %s: grep failed\n' "$rv_name"
        return 1
    }
    if [ -n "$rv_stage_lines" ]; then
        rv_non_rej=$(printf '%s\n' "$rv_stage_lines" | _rv_grep -Ev '^\[[a-z_][a-z_]*\] rejected ') || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
    else
        rv_non_rej=
    fi
    # `blood check` appends `error: 1 definition(s) refused` once on post-load single-definition refusals; any other error line or summary count fails closed
    rv_refused_summary_count=$(printf '%s\n' "$rv_out" | _rv_grep -Fxc 'error: 1 definition(s) refused') || {
        printf 'FAIL %s: grep failed\n' "$rv_name"
        return 1
    }
    rv_refused_summary_count=$(printf '%s' "$rv_refused_summary_count" | tr -d '[:space:]')
    rv_err_lines=$(printf '%s\n' "$rv_out" | _rv_grep -E '^error:') || {
        printf 'FAIL %s: grep failed\n' "$rv_name"
        return 1
    }
    if [ -n "$rv_err_lines" ]; then
        rv_raw_errors=$(printf '%s\n' "$rv_err_lines" | _rv_grep -Fxv 'error: 1 definition(s) refused') || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
    else
        rv_raw_errors=
    fi
    if [ -n "$rv_bad_traps" ]; then
        printf 'FAIL %s: deriver trap or eval gap\n' "$rv_name"
        printf '%s\n' "$rv_bad_traps"
        return 1
    elif [ -n "$rv_raw_traps" ]; then
        printf 'FAIL %s: deriver trap\n' "$rv_name"
        printf '%s\n' "$rv_raw_traps"
        return 1
    elif [ -n "$rv_non_rej" ]; then
        printf 'FAIL %s: unexpected non-rejected diagnostic\n' "$rv_name"
        printf '%s\n' "$rv_non_rej"
        return 1
    elif [ -n "$rv_raw_errors" ]; then
        printf 'FAIL %s: unexpected unprefixed error\n' "$rv_name"
        printf '%s\n' "$rv_raw_errors"
        return 1
    elif [ "$rv_refused_summary_count" != "0" ] && [ "$rv_refused_summary_count" != "1" ]; then
        printf 'FAIL %s: expected at most 1 refusal summary, got %s\n' "$rv_name" "$rv_refused_summary_count"
        if [ -n "$rv_err_lines" ]; then
            printf '%s\n' "$rv_err_lines"
        fi
        return 1
    fi
    if [ -n "$rv_stage_lines" ]; then
        rv_matched_kind=$(printf '%s\n' "$rv_stage_lines" | _rv_grep -E "^\[[a-z_][a-z_]*\] rejected ${rv_kind}([^a-z0-9_]|$)") || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
    else
        rv_matched_kind=
    fi
    if [ -z "$rv_matched_kind" ]; then
        printf 'FAIL %s: wanted %s\n' "$rv_name" "$rv_kind"
        _rv_show_diag
        return 1
    fi
    rv_matched=$rv_matched_kind
    if [ -n "$rv_anchor" ]; then
        rv_matched_anchor=$(printf '%s\n' "$rv_matched" | _rv_grep -F -- "$rv_anchor") || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
        if [ -z "$rv_matched_anchor" ]; then
            printf 'FAIL %s: diagnostic not anchored to %s\n' "$rv_name" "$rv_anchor"
            _rv_show_diag
            return 1
        fi
        rv_matched=$rv_matched_anchor
    fi
    if [ -n "$rv_expect_reason" ]; then
        rv_matched_reason=$(printf '%s\n' "$rv_matched" | _rv_grep -F -- "$rv_expect_reason") || {
            printf 'FAIL %s: grep failed\n' "$rv_name"
            return 1
        }
        if [ -z "$rv_matched_reason" ]; then
            printf "FAIL %s: wanted reason containing '%s'\n" "$rv_name" "$rv_expect_reason"
            _rv_show_diag
            return 1
        fi
    fi
    rv_stage_count=$(printf '%s\n' "$rv_stage_lines" | wc -l | tr -d '[:space:]')
    if [ "$rv_stage_count" != "1" ]; then
        printf 'FAIL %s: expected 1 diagnostic, got %s\n' "$rv_name" "$rv_stage_count"
        printf '%s\n' "$rv_stage_lines"
        return 1
    fi
    printf 'ok   %s: %s\n' "$rv_name" "$rv_kind"
    return 0
}
