#!/usr/bin/env bash
# run-cgroup.sh [options]: runs the pure-Blood suite inside a transient cgroup v2 scope with a CPU
# quota, a task cap and, optionally, a CPU set (Linux with systemd). The runner and benchmark
# binaries are built first, outside the scope, so compilers are neither throttled nor counted
# against the task cap.
#
#   CPU_QUOTA=200% TASKS_MAX=128 bench/scheduler-eval/run-cgroup.sh --out /tmp/report.json
#   ALLOWED_CPUS=0-1 CPU_QUOTA=200% TASKS_MAX=128 bench/scheduler-eval/run-cgroup.sh --out /tmp/report.json
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cpu_quota=${CPU_QUOTA:-200%}
tasks_max=${TASKS_MAX:-128}
allowed_cpus=${ALLOWED_CPUS:-}

fail() {
    printf 'run-cgroup.sh: %s\n' "$*" >&2
    exit 2
}

[ "$(uname -s)" = Linux ] || fail "cgroup v2 limits need Linux"
[ -f /sys/fs/cgroup/cgroup.controllers ] || fail "the unified cgroup v2 hierarchy is not mounted at /sys/fs/cgroup"
command -v systemd-run > /dev/null || fail "systemd-run is not installed"

bin_dir=$(sh "$here/run.sh" --print-bin-dir "$@")

# A missing toolchain leaves its rows out (status 3); any other failure stops here.
built=0
sh "$here/run.sh" --build-only "$@" || built=$?
[ "$built" -eq 0 ] || [ "$built" -eq 3 ] || exit "$built"
[ -x "$bin_dir/se-runner" ] || fail "runner missing after --build-only: $bin_dir/se-runner"

controllers=(cpu pids)
scope=(systemd-run --scope --quiet --collect -p "CPUQuota=$cpu_quota" -p "TasksMax=$tasks_max")
if [ -n "$allowed_cpus" ]; then
    controllers+=(cpuset)
    scope+=(-p "AllowedCPUs=$allowed_cpus")
fi
if [ "$(id -u)" -ne 0 ]; then
    uid=$(id -u)
    delegated=/sys/fs/cgroup/user.slice/user-$uid.slice/user@$uid.service/cgroup.controllers
    for controller in "${controllers[@]}"; do
        grep -qw "$controller" "$delegated" 2> /dev/null ||
            fail "the $controller controller is not delegated to user sessions: run as root, or add it to Delegate= for user@.service"
    done
    scope+=(--user)
fi

printf 'run-cgroup.sh: CPUQuota=%s TasksMax=%s%s\n' "$cpu_quota" "$tasks_max" "${allowed_cpus:+ AllowedCPUs=$allowed_cpus}"
if [ -z "$allowed_cpus" ]; then
    printf 'run-cgroup.sh: note: CPUQuota caps aggregate CPU/period only; pass ALLOWED_CPUS=... to cap instantaneous parallelism for equal-width comparisons\n'
fi
exec "${scope[@]}" -- "$bin_dir/se-runner" --suite-dir "$here" --skip-build "$@"