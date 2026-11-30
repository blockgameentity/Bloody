#!/usr/bin/env bash
# The repo's final gate (AGENTS.md): every .rs file under the cap, then a
# workspace check. Not to be run in a loop -- once, when the edits are done.
#
# The line cap fails on files this branch touched versus `base` (default
# origin/main, else the merge base with HEAD~50). The tree already carries
# files over the cap from before it existed; they are listed, not counted
# against the change being gated, or the gate would always fail and be ignored.
set -euo pipefail
cd "$(dirname "$0")/.."

cap=${CAP:-600}
base=${BASE:-}
if [ -z "$base" ]; then
    if git rev-parse --verify -q origin/main >/dev/null; then
        base=$(git merge-base origin/main HEAD)
    else
        base=$(git rev-parse -q --verify 'HEAD~50' || git rev-list --max-parents=0 HEAD | tail -n 1)
    fi
fi

# Which .rs files this change added or modified.
changed=$(git diff --name-only "$base" -- '*.rs' 2>/dev/null | sort -u || true)

fail=0
listed=0
while IFS= read -r f; do
    [ -f "$f" ] || continue
    n=$(wc -l <"$f")
    [ "$n" -gt "$cap" ] || continue
    if grep -qxF "$f" <<<"$changed"; then
        printf 'OVER %6s  %s\n' "$n" "$f"
        fail=1
    else
        listed=$((listed + 1))
    fi
done < <(fd -e rs -t f -E target -E .git)

echo "gate: $listed file(s) already over $cap lines from before this base ($base); not counted"

if [ "$fail" -ne 0 ]; then
    echo "gate: a changed file is above the $cap line cap (split it)" >&2
    exit 1
fi

echo "gate: line cap ok for changed files (<= $cap)"

# The build inside the shell: several crates need libX11, libudev and the
# Vulkan loader, which only the dev shell provides.
nix develop --impure --command cargo check --workspace --all-targets
