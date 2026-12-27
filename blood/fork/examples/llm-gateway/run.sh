#!/usr/bin/env bash
set -euo pipefail
target=65536
soft=$(ulimit -Sn 2>/dev/null || true)
hard=$(ulimit -Hn 2>/dev/null || true)
if [ "$hard" != "unlimited" ]; then
    case $hard in
        ''|*[!0-9]*) target="" ;;
        *)
            if [ "$hard" -lt "$target" ]; then
                target=$hard
            fi
            ;;
    esac
fi
if [ -n "$target" ] && [ "$soft" != "unlimited" ]; then
    case $soft in
        ''|*[!0-9]*) ;;
        *)
            if [ "$soft" -lt "$target" ]; then
                ulimit -Sn "$target" 2>/dev/null || true
            fi
            ;;
    esac
fi
exec "$(dirname "$0")/llm-gateway" "$@"
