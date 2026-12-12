//! What `VICTORY_AS_ZERO` (`victory-gpu/src/dxr_zero.rs`) buys `0f82c70098f4c4df`
//! (`sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`): the same garbage
//! memory as `rt_loops_seeded`, with a stale **instance chain** laid over it
//! ([`super::fake::OVERLAY`]), once with the top level's header as the pool left it and once with
//! its 64 bytes zeroed, as the host now writes them at the title's build call.
//!
//! The program reads the root node pointer from the header (`global_load_dword` at
//! `(s24 & ~0xff | 0x30, s25 & 0xff)`, pc 0x834 / 0x4ff4), a node at `base + (ptr >> 3) * 64`,
//! and follows a kind-6 (instance) node by its dwords 12-15 (`global_load_dwordx4` at node | 48,
//! pc 0x537c: mask in the high byte of dword 12, the next root in dword 14's low 30 bits, the
//! next base >> 8 in dword 15) whatever the node test answers. The chain: root `0x0e` (node 1,
//! kind 6) whose instance names root `0x0e` at the same base again. With the header as left,
//! both sides walk it until the walk's own cap `s67` or the emitter's loop bound; with the header
//! zeroed the root pointer is 0 (`v_cmpx_gt_i32 1, v58`: no node) and the walk ends at once.
//!
//! The header's address in this harness is the fake memory's descriptor word for the structure
//! view: `0x42_4549_5600` (the translation's root load is `0x42_4549_5630`; the reference names
//! the next granule, which [`super::fake::ALIAS_GRANULES`] keys to the same data). Each test
//! asserts both sides read the overlaid root word, so the overlay is on the program's path.
//! `cargo nextest run -p victory-spirv-emit rt_header --run-ignored all --no-capture`
//! (`ARCHDIFF_TEXEL` defaults to a lane that traces; `ARCHDIFF_SEEDS`, `RT_LOOPS_SEED` as there).
//!
//! Measured (2026-12-12, default miss node test, seeds 7-9): stale chain, the reference's loop
//! at 0x3810 takes 27,320 back edges in 5M steps (5,462 in 1M) and is stopped by its step limit;
//! the translation's loop `%1779` is entered 16,034 times in 20M steps (3,203 in 4M) and stopped
//! by the simulator's limit (on the card: the emitter's 65,535 bound, or `s67` if smaller).
//! Zeroed header: reference 0-1 trips, translation 1-2 entries, every seed.

use super::fake::{ALIAS_GRANULES, OVERLAY, OVERLAY_READS, data_key};
use super::tests_rt_loops::{LOOP_LIMIT, Outcome, run};

/// The top level's header in this harness (see the module comment).
const BASE: u64 = 0x42_4549_5600;
/// Node 1 (`BASE + 64`), kind 6: an instance node.
const ROOT: u32 = (1 << 3) | 6;
/// `dxr_zero::HEADER_BYTES`.
const HEADER: u64 = 64;

fn lay(zero_header: bool) {
    ALIAS_GRANULES.with(|a| a.set(true));
    OVERLAY_READS.with(|r| r.borrow_mut().clear());
    OVERLAY.with(|o| {
        let mut o = o.borrow_mut();
        o.clear();
        if zero_header {
            for k in (0..HEADER).step_by(4) {
                o.insert(data_key(BASE + k), 0);
            }
        } else {
            o.insert(data_key(BASE + 0x30), ROOT);
        }
        // The stale instance node behind it, kept in both cases: only the header is zeroed.
        let node = BASE + 64 * u64::from(ROOT >> 3);
        o.insert(data_key(node + 48), 0xff00_0000); // every instance mask bit
        o.insert(data_key(node + 52), 0);
        o.insert(data_key(node + 56), ROOT); // the next root: itself (bit 31 clear: transform read)
        o.insert(data_key(node + 60), (BASE >> 8) as u32); // the next base: the same structure
    });
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        if std::env::var_os("ARCHDIFF_TEXEL").is_none() {
            std::env::set_var("ARCHDIFF_TEXEL", "0x80001234,0x3f000000,0x3f000000,0x3f800000");
        }
        if std::env::var_os("RT_LOOPS").is_none() {
            std::env::set_var("RT_LOOPS", "0f82c70098f4c4df");
        }
        // The stale chain runs to the step limits: small enough for a quick test.
        if !zero_header && std::env::var_os("ARCHDIFF_STEPS").is_none() {
            std::env::set_var("ARCHDIFF_STEPS", "1000000");
        }
        if !zero_header && std::env::var_os("RT_LOOPS_STEPS").is_none() {
            std::env::set_var("RT_LOOPS_STEPS", "4000000");
        }
    }
}

fn root_reads() -> u64 {
    OVERLAY_READS.with(|r| r.borrow().get(&data_key(BASE + 0x30)).copied().unwrap_or(0))
}

fn show(what: &str, out: &[Outcome]) {
    for o in out {
        println!(
            "{what}: {} seed {}: reference {} trips{}, translation {} entries ({}); root word read {} times",
            o.hash,
            o.seed,
            o.reference,
            o.reference_stop.as_deref().map(|s| format!(" (stopped: {s})")).unwrap_or_default(),
            o.translation,
            o.ended,
            root_reads()
        );
    }
}

/// The stale instance chain behind an untouched header: the walk runs to a bound, not to an end.
#[test]
#[ignore = "needs the archive"]
fn rt_header_stale_chain_runs_to_a_bound() {
    lay(false);
    let out = run("stale-chain");
    show("stale chain", &out);
    if out.is_empty() {
        return;
    }
    assert!(root_reads() > 0, "the overlaid root word was never read");
    for o in &out {
        let bounded = o.translation >= 64 || o.ended.starts_with("STOPPED");
        assert!(bounded, "{} seed {}: the translated chain ended after {} entries", o.hash, o.seed, o.translation);
        let bounded = o.reference >= 64 || o.reference_stop.is_some();
        assert!(bounded, "{} seed {}: the reference chain ended after {} trips", o.hash, o.seed, o.reference);
    }
}

/// The same memory with the header zeroed: one trip at most on both sides.
#[test]
#[ignore = "needs the archive"]
fn rt_header_zeroed_ends_the_walk() {
    lay(true);
    let out = run("zeroed-header");
    show("zeroed header", &out);
    if out.is_empty() {
        return;
    }
    assert!(root_reads() > 0, "the zeroed root word was never read");
    for o in &out {
        assert!(o.reference_stop.is_none(), "{} seed {}: reference stopped: {:?}", o.hash, o.seed, o.reference_stop);
        assert!(o.reference <= 2 && o.translation <= 2, "{} seed {}: reference {}, translation {}", o.hash, o.seed, o.reference, o.translation);
        assert!(o.translation < LOOP_LIMIT && !o.ended.starts_with("STOPPED"));
    }
}
