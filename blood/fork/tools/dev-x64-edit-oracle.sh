#!/bin/bash
# Seeded edit-to-exit oracle. Run at the repo root on Linux with bash >= 5.
# No explicit --db: include automatic discovery + sync in every timed build.
set -eu -o pipefail
: "${BLOOD_COMPILER:?stage-1 compiler}" "${BLOOD_ORACLE_DIR:?new results directory}"
: "${EPOCHREALTIME:?bash >= 5 required}"
compiler=$(realpath "$BLOOD_COMPILER")
test -x "$compiler" && test -d apps/bwc && test -d std || exit 2
export LC_ALL=C.UTF-8 BLOOD_TEST_VM=0 BLOOD_NO_VERDICT_CACHE=1 BLOOD_DEV_STRICT=1 BLOOD_BACKTRACE=0
unset BLOOD_DB BLOOD_BRANCH BLOOD_DEV_CAPTURE BLOOD_DEV_CAPTURE_PID BLOOD_DEV_STATS
umask 077
mkdir "$BLOOD_ORACLE_DIR"
out=$(cd "$BLOOD_ORACLE_DIR" && pwd)
seed=${1:-1709}
steps=${2:-20}
[[ $seed =~ ^(0|[1-9][0-9]{0,9})$ && $steps =~ ^[1-9][0-9]{1,2}$ ]] || exit 2
(( seed <= 0xffffffff )) || exit 2
(( steps >= 10 && steps <= 128 )) || exit 2
printf 'seed=%d edits=%d\n' "$seed" "$steps" | tee "$out/inputs"
# Write the identical sequence once. A previously uncalled helper is in the
# workspace from the start, but only becomes reachable on the fourth edit.
state=$seed
next() { state=$(((1664525 * state + 1013904223) & 0xffffffff)); }
line=0; width=1; mask=91
for ((i=0;i<=steps;i++)); do
    next
    n=$((100+state%5000+i*5000))
    kind=body; expected=1
    case $i in
        0) kind=base; expected=0;;
        2) kind=overflow; line="${n}u64"; for ((k=0;k<18;k++)); do next; line+=" ^ $((1+state%1000))u64"; done;;
        3) kind=shrink; line="${n}u64";;
        4) kind=reach; line="line_origin(${n}u64)"; expected=2;;
        5) kind=callee; mask=$n;;
        6) kind=other-file; width=8;;
        7) kind=two-files; width=9; line="line_origin(${n}u64)"; expected=2;;
        8) kind=revert; width=8;;
        9) kind=callee-overflow; mask=$n; for ((k=0;k<21;k++)); do next; mask+="u64 ^ $((1+state%1000))"; done;;
        *) if (( i==1 )); then line="${n}u64"; elif (( i%2 )); then mask=$n; else line="line_origin(${n}u64)"; fi;;
    esac
    tag=$out/$i
    printf '%s %s %s %s %s\n' "$i" "$kind" "$line" "$mask" "$width" >>"$out/inputs"
    printf '%s %s\n' "$kind" "$expected" >"$tag.edit"
    sed "s/Counts { lines: 0, words: 0, bytes: 0/Counts { lines: $line, words: 0, bytes: 0/" apps/bwc/count.blood >"$tag.count"
    printf '\npriv fn line_origin(n: u64) -> u64 { n ^ %su64 }\n' "$mask" >>"$tag.count"
    sed "s/let minimum: u64 = 1u64/let minimum: u64 = ${width}u64/" apps/bwc/main.blood >"$tag.main"
done

# Command log, process output and exit status are recorded separately. Measure
# from just before writing the changed source(s) to actual program exit. Inputs
# are already in memory. No external commands in-window except build and run.
execute() {
    local executable=$1 log=$2
    rc=0
    "./$executable" input >"$log.out" 2>"$log.err" || rc=$?
    end=$EPOCHREALTIME
    printf '%s\n' "$rc" >"$log.status"
    test "$rc" = 0
    test -s "$log.out"
}
compare() {
    local field
    for field in out err status; do cmp "$1.$field" "$2.$field"; done
}
field() { sed -n "s/.* $1=\\([0-9][0-9]*\\).*/\\1/p" "$log.stats"; }
for lane in live llvm fresh; do
    root=$out/$lane
    mkdir -p "$root/apps"
    cp -R std "$root/"
    cp -R apps/bwc "$root/apps/"
    printf 'Workspace { members: ["std", "apps/bwc"] }\n' >"$root/workspace.blood"
    printf 'one two three\né seven\n' >"$root/input"
    (
        cd "$root"
        export BLOOD_DEV_FRESH=0 BLOOD_DEV_BACKEND=x64 BLOOD_OBJ_CACHE="$root/objcache"
        prev_count=; prev_main=
        if test "$lane" = fresh; then export BLOOD_DEV_FRESH=1; fi
        if test "$lane" = llvm; then export BLOOD_DEV_BACKEND=llvm; fi
        for ((i=0;i<=steps;i++)); do
            tag=$out/$i; log=$tag.$lane
            read -r kind expected <"$tag.edit"
            export BLOOD_DEV_STATS="$log.stats"
            count=$(<"$tag.count"); main=$(<"$tag.main")
            start=$EPOCHREALTIME
            if [[ $count != "$prev_count" ]]; then printf '%s\n' "$count" >apps/bwc/count.blood; fi
            if [[ $main != "$prev_main" ]]; then printf '%s\n' "$main" >apps/bwc/main.blood; fi
            "$compiler" build --dev bwc.main -o program >"$log.build" 2>&1 || { tail -12 "$log.build"; exit 1; }
            built=$EPOCHREALTIME
            execute program "$log"
            printf '%s %s %s\n' "$start" "$built" "$end" >"$log.window"
            prev_count=$count; prev_main=$main
            cmp "$tag.count" apps/bwc/count.blood
            cmp "$tag.main" apps/bwc/main.blood
            start=${start/./}; built=${built/./}; end=${end/./}
            (( end>built && built>start )) || exit 1
            printf '%s %s %d %d %d %d' "$lane" "$kind" "$i" "$((built-start))" "$((end-built))" "$((end-start))"
            if test "$lane" = live; then
                grep -q '^backend=x64 .* direct_roots=1 roots=1 indexed=true ' "$log.stats"
                pid=$(field pid); test -n "$pid"
                if (( i==0 )); then
                    grep -q '^backend=x64 mode=cold route=cold ' "$log.stats"
                    first=$pid
                    cp program previous
                else
                    test "$first" = "$pid" && test "$(field tools)" = 0 && test "$(field functions)" = "$expected" && test "$(field installed)" = "$expected" || { cat "$log.stats"; exit 1; }
                    if test "$kind" = reach; then
                        grep -q ' mode=patch route=extend ' "$log.stats"
                        test "$(field added)" = 1
                    else
                        grep -q ' mode=patch route=leaf ' "$log.stats"
                        test "$(field added)" = 0
                    fi
                    if [[ $kind = *overflow ]]; then test "$(field overflow)" -gt 0; fi
                    if cmp -s "$log.out" "$out/$((i-1)).live.out"; then echo 'ineffective edit' >&2; exit 1; fi
                fi
                printf ' '; cat "$log.stats"
            else
                printf '\n'
                if test "$lane" = fresh; then
                    grep -q '^backend=x64 mode=cold .* direct_roots=1 roots=1 ' "$log.stats"
                    test "$(field functions)" -gt 2
                else
                    test ! -e "$log.stats"
                    test "$(head -c 4 program)" = $'\177ELF'
                fi
                compare "$tag.live" "$log"
            fi
        done
        if test "$lane" = live; then
            execute previous "$out/old"
            compare "$out/old" "$out/0.live"
            execute program "$out/latest"
            compare "$out/latest" "$out/$steps.live"
        fi
    ) | tee -a "$out/times"
done
printf 'lane kind edit build_us execute_us total_us [stats]\n' >"$out/columns"
echo 'ok: live snapshots agree with fresh lowering and LLVM at every edit'
