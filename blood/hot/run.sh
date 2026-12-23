# scripts/shell bash blood/hot/run.sh : microseconds, fastest run of each test, Blood then Rust.
cd "$(dirname "$0")"; out=$(mktemp -d)
export RUSTC_WRAPPER= RUSTFLAGS="-C target-cpu=x86-64-v3" BLOOD_CC=${BLOOD_CC:-$(ls -d /nix/store/*clang-wrapper-21*/bin/clang | head -1)}
~/.blood/bin/blood build --release --opt 3 -o $out/b && cargo build --release --manifest-path rs/Cargo.toml --target-dir $out/t || exit 1
echo blood; taskset -c 12 $out/b; echo rust; taskset -c 12 $out/t/release/hot; echo "rust, own number formatting and inline names"; taskset -c 12 $out/t/release/inline
