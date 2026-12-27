//! What a signature scan costs, which decides whether a remapper can look for
//! its patches at every start or has to defer them.
//!
//! `Signature::find` splits the range across threads and stops at two rare bytes of a
//! signature (`VICTORY_BLOOD_PROBE_REDUCE=0`: at its first), so the numbers here are about memory bandwidth more than
//! about the algorithm: 64 MiB is walked in a couple of milliseconds, which is
//! why a run scans for its signatures at start and nowhere else.
//!
//! Run: `cargo bench -p victory-remap`.

use victory_remap::{Found, Signature};

fn main() {
    divan::main();
}

/// A 64 MiB buffer with one needle at `at`, and a needle-shaped pattern that is
/// four bytes plus four wildcards so the scan cannot take a shortcut.
fn corpus() -> Vec<u8> {
    let mut bytes = vec![0x90u8; 64 * 1024 * 1024];
    bytes[48 * 1024 * 1024..][..8].copy_from_slice(&[0x48, 0x8B, 0x0D, 0x11, 0, 0, 0, 0xE8]);
    bytes
}

#[divan::bench]
fn one_signature_over_64_mib(bencher: divan::Bencher) {
    let bytes = corpus();
    let signature = Signature::parse("48 8B 0D ?? ?? ?? ?? E8", "the needle", 0).expect("parses");
    bencher.bench_local(|| {
        let found = signature.find(&bytes);
        assert_eq!(found, Found::One(48 * 1024 * 1024));
        divan::black_box(found)
    });
}

/// Sixteen signatures over the same buffer: what a run does when it locates
/// every patch it has, which is the number that matters.
#[divan::bench]
fn sixteen_signatures_over_64_mib(bencher: divan::Bencher) {
    let bytes = corpus();
    // One real signature and fifteen that cannot match, so the cost is a walk
    // rather than a hundred matches.
    let mut signatures =
        vec![Signature::parse("48 8B 0D ?? ?? ?? ?? E8", "the needle", 0).expect("parses")];
    for n in 0..15u8 {
        let text = format!("00 00 00 {:02X} DE AD BE EF", 0xF0 + n);
        signatures.push(Signature::parse(&text, "absent", 0).expect("parses"));
    }
    bencher.bench_local(|| {
        let mut found = 0;
        for signature in &signatures {
            if signature.find(&bytes).is_unique() {
                found += 1;
            }
        }
        divan::black_box(found)
    });
}

/// Four signatures over a real image (`PROBE_IMAGE=<exe>`; nothing without it), where the first byte of a signature
/// is common. The buffer above holds one value, so a search for a first byte never stops there.
#[divan::bench]
fn four_signatures_over_the_image(bencher: divan::Bencher) {
    let Some(path) = std::env::var_os("PROBE_IMAGE") else { return };
    let bytes = std::fs::read(path).expect("PROBE_IMAGE is readable");
    let signatures = [
        "48 8B 0D ?? ?? ?? ?? E8",
        "48 89 5C 24 ?? 48 89 74 24 ?? 57 48 83 EC 20 48 8B F9 E8",
        "00 00 00 F3 DE AD BE EF",
        "E8 ?? ?? ?? ?? 84 C0 74 ?? 48 8B",
    ]
    .map(|text| Signature::parse(text, "", 0).expect("parses"));
    bencher.bench_local(|| signatures.iter().filter(|signature| signature.find(&bytes) != Found::Missing).count());
}
