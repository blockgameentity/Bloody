# Usage: python3 -I gen.py 480 DIR; then scripts/shell bash time.sh DIR (absolute). The programs must print one answer.
export RUSTC_WRAPPER= BLOOD_CC=${BLOOD_CC:-$(ls -d /nix/store/*clang-wrapper-21*/bin/clang | head -1)}
D=$1; B=$HOME/.blood/bin/blood; export CARGO_BUILD_JOBS=12
t(){ local n="$1"; shift; local s=$(date +%s%N); "$@" >/dev/null 2>$D/err || echo "FAILED $n: $(rg -m3 error $D/err)"; printf '%-30s %6d ms\n' "$n" $((($(date +%s%N)-s)/1000000)); }
b(){ (cd $D/bl && nice $B "$@"); }
r(){ (cd $D/rs && nice cargo "$@"); }
export CARGO_PROFILE_RELEASE_INCREMENTAL=true
r build --release --target-dir target/inc >/dev/null 2>&1
for i in 5 7 9; do
 sed -i -E "s/costly \* [0-9]+/costly * $i/" $D/bl/m$i.blood $D/rs/src/m$i.rs
 t "blood check" b check; t "rust check" r check
 t "blood dev" b build --dev -o ../bd; t "rust dev" r build
 t "blood release" b build --release -o ../b; t "rust release, incremental" r build --release --target-dir target/inc
 echo "answers: $($D/b 2>&1) $($D/bd 2>&1) $($D/rs/target/inc/release/big) $($D/rs/target/debug/big)"; done
uptime; ls -la $D/b $D/bd $D/rs/target/release/big $D/rs/target/debug/big | awk '{print $5,$9}'
b build --release --opt 3 -o ../b3 >/dev/null 2>&1
s(){ local best=999999; for k in 1 2 3 4 5 6 7; do local a=$(date +%s%N); taskset -c 6 "$1" >/dev/null 2>&1; local e=$((($(date +%s%N)-a)/1000)); [ $e -lt $best ] && best=$e; done; echo "run $1: $best us"; }
r build --release >/dev/null 2>&1
s $D/b; s $D/b3; s $D/rs/target/release/big; s $D/rs/target/inc/release/big; s $D/bd; s $D/rs/target/debug/big
