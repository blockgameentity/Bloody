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
    if ! grep -qxF "$f" <<<"$changed"; then
        listed=$((listed + 1))
        continue
    fi
    # A file that was *already* over the cap before this change is not this
    # change's fault, and refusing to touch it would mean the only way to fix
    # a large file is to never edit it. What the cap is for is a change that
    # makes a file large, so that is what fails: the file's line count at
    # `base` decides. A file that did not exist there counts as zero.
    # `wc -l` on an empty stream already prints 0, so the `|| echo 0` this used
    # to carry appended a second one whenever `git show` failed (a file this
    # change *added* has no blob at `base`) and `[ "0\n0" -gt 600 ]` is a shell
    # error, not a verdict: the gate then failed on a bash message and never
    # said which file was new.
    was=$({ git show "$base:$f" 2>/dev/null || true; } | wc -l)
    if [ "${was:-0}" -gt "$cap" ]; then
        printf 'OVER %6s  %s  (already %s at %s)\n' "$n" "$f" "$was" "${base:0:8}"
        listed=$((listed + 1))
    else
        printf 'OVER %6s  %s\n' "$n" "$f"
        fail=1
    fi
done < <(fd -e rs -t f -E target -E .git -E blood/fork)

echo "gate: $listed file(s) already over $cap lines from before this base ($base); not counted"

if [ "$fail" -ne 0 ]; then
    echo "gate: a changed file is above the $cap line cap (split it)" >&2
    exit 1
fi

echo "gate: line cap ok for changed files (<= $cap)"

# The build inside the shell: several crates need libX11, libudev and the
# Vulkan loader, which only the dev shell provides. Going through scripts/shell
# also enforces the shared cargo build lock, nice -n 19, and CARGO_BUILD_JOBS cap.
exec "$PWD/scripts/shell" cargo check --workspace --all-targets
