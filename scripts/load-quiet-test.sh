#!/usr/bin/env bash
# scripts/load-quiet-test.sh    fixtures for load-quiet, `load --strict`, `load --warm` and `warmd --wait`: a made-up /proc, a stub
# sleep, pgrep, gpu, heavy and victory. Starts no load and no warm, takes only a lock of its own, waits for nothing.
set -u
src=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d) || exit 1
trap 'rm -rf "$t"' EXIT
mkdir -p "$t/bin" "$t/proc/pressure" "$t/tree/scripts"
cp "$src/load" "$src/load-quiet" "$t/tree/scripts/"
printf '#!/bin/sh\necho started >>"%s/started"\n' "$t" >"$t/tree/scripts/gpu"
printf '#!/bin/sh\necho "warmd $*"\nexit "${FAKE_WARM:-0}"\n' >"$t/tree/scripts/warmd"
printf '#!/bin/sh\nexit 0\n' >"$t/bin/nvidia-smi"
printf '#!/bin/sh\n[ -n "${FAKE_COMPILER:-}" ] || exit 1\necho "7 $FAKE_COMPILER"\n' >"$t/bin/pgrep"
# A sleep moves the made-up machine on by 10 s and SWAP_STEP pages, and runs the test's own $t/step.
cat >"$t/bin/sleep" <<'S'
#!/usr/bin/env bash
read -r n <"$FIX/n"; n=$((n + 1)); echo $n >"$FIX/n"
echo "$((1000 + n * 10)).00 0.00" >"$FIX/proc/uptime"
printf 'pswpin %d\npswpout 500\n' $((1000 + n * ${SWAP_STEP:-0})) >"$FIX/proc/vmstat"
[ -f "$FIX/step" ] && . "$FIX/step"
exit 0
S
chmod +x "$t"/bin/* "$t/tree/scripts/gpu" "$t/tree/scripts/warmd"
export FIX=$t PATH="$t/bin:$PATH" LOAD_QUIET_PROC=$t/proc LOAD_WAIT_MIN=2
psi() { printf 'some avg10=%s avg60=0.00 avg300=0.00 total=1\nfull avg10=%s avg60=0.00 avg300=0.00 total=1\n' "$2" "$3" >"$t/proc/pressure/$1"; }
reset() {
    rm -f "$t/step" "$t/started"; echo 0 >"$t/n"
    echo "MemAvailable: $((24 * 1048576)) kB" >"$t/proc/meminfo"; echo "3.10 3 3 1/1 1" >"$t/proc/loadavg"
    echo "1000.00 0.00" >"$t/proc/uptime"; printf 'pswpin 1000\npswpout 500\n' >"$t/proc/vmstat"
    psi memory 0.10 0.00; psi io 50.00 0.50
}
bad=0; total=0
# want <name> <exit code> <text in the output, or ''> <command...>
want() {
    local name=$1 code=$2 text=$3 out rc; shift 3; total=$((total + 1))
    out=$("$@" 2>&1); rc=$?
    if [ $rc = "$code" ] && [[ $out == *"$text"* ]]; then echo "ok    $name"; else bad=$((bad + 1)); printf 'FAIL  %s: rc=%s\n%s\n' "$name" "$rc" "$out"; fi
}
gate=$src/load-quiet
reset; want "quiet machine" 0 "quiet (strict)" "$gate"
total=$((total + 1)); [ "$(cat "$t/n")" = 6 ] && echo "ok    six checks after the first sample" || { bad=$((bad + 1)); echo "FAIL  $(cat "$t/n") sleeps"; }
reset; echo "MemAvailable: $((20 * 1048576 - 1)) kB" >"$t/proc/meminfo"; want "available memory" 3 "19.99 GiB available < 20 GiB" "$gate"
want "available memory, own limit" 0 "" env LOAD_QUIET_AVAIL_GIB=18.5 "$gate"
reset; psi memory 1.01 0.00; want "memory PSI some" 3 "memory PSI some avg10 1.01% > 1%" "$gate"
want "memory PSI some, own limit" 0 "" env LOAD_QUIET_MEM_SOME=1.5 "$gate"
reset; psi memory 0.90 0.51; want "memory PSI full" 3 "memory PSI full avg10 0.51% > 0.5%" "$gate"
reset; psi io 60.00 36.02; want "IO PSI full" 3 "IO PSI full avg10 36.02% > 2%" "$gate"
want "IO PSI off" 0 "" env LOAD_QUIET_IO_FULL=100 "$gate"
pages=$((65 * 10 * 1048576 / $(getconf PAGESIZE)))
reset; want "swap rate" 3 "swap in+out 65.00 MiB/s > 64 MiB/s" env SWAP_STEP=$pages "$gate"
reset; want "swap rate, own limit" 0 "" env SWAP_STEP=$pages LOAD_QUIET_SWAP_MIBS=70 "$gate"
reset; echo "12.01 1 1 1/1 1" >"$t/proc/loadavg"; want "load" 3 "load 12.01 > 12" "$gate"
reset; want "compiler" 3 "compiler running: rustc" env FAKE_COMPILER=rustc "$gate"
reset; rm "$t/proc/pressure/memory"; want "no PSI blocks" 3 "memory PSI some is unreadable" "$gate"
reset; echo '[ $n = 4 ] && echo "20.00 1 1 1/1 1" >"$FIX/proc/loadavg"; [ $n = 5 ] && echo "3.00 1 1 1/1 1" >"$FIX/proc/loadavg"' >"$t/step"
want "one busy check starts the count again" 0 "" "$gate"
total=$((total + 1)); [ "$(cat "$t/n")" = 10 ] && echo "ok    counted again from the busy check" || { bad=$((bad + 1)); echo "FAIL  $(cat "$t/n") sleeps"; }
reset; want "too short a wait ends" 3 "never quiet in 0 min" env LOAD_WAIT_MIN=0 "$gate"
want "bad limit" 2 "LOAD_QUIET_MEM_FULL='x'" env LOAD_QUIET_MEM_FULL=x "$gate"
want "endless wait refused" 2 "LOAD_WAIT_MIN" env LOAD_WAIT_MIN=99999 "$gate"
load=$t/tree/scripts/load
runs() { "$@"; local rc=$?; [ -e "$t/started" ] && echo "one load started" || echo "no load started"; return $rc; }
reset; psi io 60.00 36.02; want "load --strict blocked" 3 "no load started" runs "$load" --strict x
reset; want "load --strict admitted" 0 "one load started" runs "$load" --strict x
reset; psi io 60.00 36.02; want "load --now has no gate" 0 "one load started" runs "$load" --now x
reset; want "--now with --strict" 2 "no load started" runs "$load" --now --strict x
want "bad limit before anything" 2 "no load started" runs env LOAD_QUIET_LOAD=x "$load" --strict --warm x
want "bad void limit" 2 "LOAD_VOID_" env LOAD_VOID_RECLAIM=x "$load" --dry x
reset; want "load --warm waits for the lock" 0 "warmd --wait 7" runs env LOAD_WARM_WAIT_MIN=7 "$load" --warm --now x
want "a warm that ran lets the load start" 0 "one load started" runs "$load" --warm --now x
reset; want "no load after a warm that did not run" 4 "no load started" runs env FAKE_WARM=75 "$load" --warm --now x
want "says that the warm did not run" 4 "the warm did not run in 90 min" env FAKE_WARM=75 "$load" --warm --now x
want "no load after a failed warm" 4 "no load started" runs env FAKE_WARM=1 "$load" --warm --now x
want "bad warm wait" 2 "LOAD_WARM_WAIT_MIN" env LOAD_WARM_WAIT_MIN=1h "$load" --warm --dry x
# warmd itself, over a stub victory whose warm is a no-op, and a lock of its own.
wt=$t/warm; mkdir -p "$wt/scripts" "$wt/crates/victory-vulkan/src" "$wt/cache" "$wt/lock"
cp "$src/warmd" "$wt/scripts/"; git -C "$wt" init -q
echo 'pub const STATE_VERSION: &str = "warm-state-1";' >"$wt/crates/victory-vulkan/src/cache_identity.rs"
cat >"$wt/scripts/heavy" <<V
#!/bin/sh
[ -e "$wt/slow" ] && rm "$wt/slow" && exec tail -f /dev/null
echo warmed >>"$wt/warmed"
V
cat >"$wt/victory" <<V
#!/bin/sh
case "\$*" in config) echo "cache_dir = $wt/cache"; echo "game_dir = $wt" ;; *--translator-id*) echo t1 ;; esac
V
chmod +x "$wt/scripts/heavy" "$wt/victory"
warmd() { rm -f "$wt/warmed" "$wt/cache/warmd.state"; env VICTORY_GPU_LOCK_DIR="$wt/lock" WARMD_NEED=0 "$wt/scripts/warmd" --bin "$wt/victory" "$@"; local rc=$?; [ -e "$wt/warmed" ] && echo "warm ran" || echo "nothing warmed"; return $rc; }
reset; want "warmd --wait, lock free" 0 "warm ran" warmd --wait 1
exec 6>"$wt/lock/gpu.lock"; flock 6
want "warmd alone still skips" 0 "nothing warmed" warmd
want "warmd --wait 0 says it did not warm" 75 "NOT WARMED: a GPU run holds" warmd --wait 0
want "warmd --wait gives up" 75 "the 1 min of waiting are used up" warmd --wait 1
# Descriptor 6 is inherited, so the stub sleep can let go of the lock and take it again.
reset; echo '[ $n = 3 ] && flock -u 6' >"$t/step"
want "warmd --wait warms once the lock is free" 0 "warm ran" warmd --wait 1
flock -u 6; : >"$wt/slow"
reset; echo 'case $n in 1) flock -n 6 ;; 2) flock -u 6 ;; esac' >"$t/step"
want "a warm stopped by a GPU run is started again" 0 "warm ran" warmd --wait 1
want "bad --wait" 2 "not a whole number" warmd --wait 1h
echo "$((total - bad)) of $total passed"
[ $bad = 0 ]
