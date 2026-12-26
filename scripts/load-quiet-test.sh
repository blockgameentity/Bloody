#!/usr/bin/env bash
# scripts/load-quiet-test.sh    fixtures for load-quiet and `load --strict`: a made-up /proc, a stub sleep, pgrep and gpu.
# Starts no load, takes no lock, waits for nothing.
set -u
src=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d) || exit 1
trap 'rm -rf "$t"' EXIT
mkdir -p "$t/bin" "$t/proc/pressure" "$t/tree/scripts"
cp "$src/load" "$src/load-quiet" "$t/tree/scripts/"
printf '#!/bin/sh\necho started >>"%s/started"\n' "$t" >"$t/tree/scripts/gpu"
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
chmod +x "$t"/bin/* "$t/tree/scripts/gpu"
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
runs() { "$@"; local rc=$?; [ -e "$t/started" ] && echo "load started" || echo "no load started"; return $rc; }
reset; psi io 60.00 36.02; want "load --strict blocked" 3 "no load started" runs "$load" --strict x
reset; want "load --strict admitted" 0 "load started" runs "$load" --strict x
reset; psi io 60.00 36.02; want "load --now has no gate" 0 "load started" runs "$load" --now x
reset; want "--now with --strict" 2 "no load started" runs "$load" --now --strict x
want "bad limit before anything" 2 "no load started" runs env LOAD_QUIET_LOAD=x "$load" --strict --warm x
want "bad void limit" 2 "LOAD_VOID_" env LOAD_VOID_RECLAIM=x "$load" --dry x
echo "$((total - bad)) of $total passed"
[ $bad = 0 ]
