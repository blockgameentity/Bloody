//! Two buffers no other rule moves to VRAM, named by program and table slot (runtime, both off by default until a load has shown them):
//!
//! * `VICTORY_SHADOW_READ_INPUTS=1`: a large buffer a program *reads* whole every frame from system memory. `weatherParticle:CS_UpdateDecalArgs`
//!   (`8ec5cd4c`) loads all 131,072 particles (2 MiB) and stops at `w <= 0`: 95 us a frame whatever its counters do, which is 2 MiB at
//!   PCIe speed (22 GB/s). No program was seen writing the buffer in the runs without rain, and shadows are proposed from writes only; its first
//!   64 KiB page is shared with memory the CPU writes, so no tile holds it either.
//! * `VICTORY_SHADOW_SHORT_LISTS=1`: a written list between the small shadows (up to 1 KiB) and the medium ones (from 16 KiB).
//!   `ptx_prerender:ptfx_CS_GenerateLightAtlasArguments` (`0e1636ad`) has no atomics; each of its 1,536 lanes stores 4 of every 8 bytes
//!   of a 12 KiB list that shares its page with indirect arguments: 55 to 93 us, the ~55 ns a scattered PCIe write costs (`steady.rs`).
//!
//! The view is taken from the slot the console program loads it from, never from a scan of the table: slots behind a table hold other
//! programs' views. The shadow is one that traps its whole pages, made by the same worker under the same refusals, bans and budget.
//!
//! **Its edges are not poisoned.** The host keeps the title's bytes there, as for a small shadow: a list recorded before the move
//! and issued after it reads what was there, not garbage particles or tile counts. The price is the small shadows' documented hole: a CPU
//! store of the very value the host already holds, over a byte the GPU has changed since, is not seen.
//!
//! Counters `vram_shadow.named.{proposed,served,no_view,made}`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};

use parking_lot::Mutex;

use super::plan::{PAGE, Plan, Refuse};
use crate::descriptor::View;

/// Which switch a program belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Input,
    ShortList,
}

#[derive(Debug, PartialEq, Eq)]
struct Named {
    /// Hash prefix of the program.
    program: &'static str,
    kind: Kind,
    /// The slot of the view in the table at root parameter 0.
    slot: u64,
}

const NAMED: [Named; 2] = [
    // `s_load_dwordx4 s[0:3], s[8:9], null`
    Named { program: "8ec5cd4c", kind: Kind::Input, slot: 0 },
    // `s_load_dwordx4 s[8:11], s[4:5], 0x40`
    Named { program: "0e1636ad", kind: Kind::ShortList, slot: 2 },
];

/// An input shorter than this costs less than its shadow is worth.
const INPUT_MIN: u64 = 1 << 20;
/// Always holds a whole page to trap.
const LIST_MIN: u64 = 2 * PAGE;
/// From here a medium shadow does it.
const LIST_MAX: u64 = super::MIN_PAGES * PAGE;
/// Ranges kept: the title makes these two buffers once.
const MOST: usize = 16;

static PROPOSED: AtomicU64 = AtomicU64::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);
static NO_VIEW: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static BOOK: LazyLock<Mutex<HashSet<(u64, u64)>>> = LazyLock::new(Default::default);

/// `(read inputs, short lists)`.
fn switches() -> (bool, bool) {
    static ON: OnceLock<(bool, bool)> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
        (on("VICTORY_SHADOW_READ_INPUTS"), on("VICTORY_SHADOW_SHORT_LISTS"))
    })
}

fn pick(hash: &str, (inputs, lists): (bool, bool)) -> Option<&'static Named> {
    NAMED.iter().find(|n| hash.starts_with(n.program) && if n.kind == Kind::Input { inputs } else { lists })
}

/// The bytes of `view` if it is of the kind the program is named for and of a length worth a shadow. `buffer` is its resource's extent.
fn range_of(kind: Kind, view: &View, buffer: Option<(u64, u64)>, most: u64) -> Option<(u64, u64)> {
    let (start, len) = buffer?;
    let fits = match (kind, view) {
        (Kind::Input, View::Shader(..)) => (INPUT_MIN..=most).contains(&len),
        (Kind::ShortList, View::Unordered(..)) => (LIST_MIN..LIST_MAX).contains(&len),
        _ => false,
    };
    (fits && start >= 0x10000).then_some((start, len))
}

/// A dispatch of `list` is recorded: its named buffer, if it has one, becomes a candidate.
pub(crate) fn note(list: usize) {
    let on = switches();
    if on == (false, false) {
        return;
    }
    let Some(named) = crate::indirect_audit::with_compute_shader(list, |h, _| pick(h, on)).flatten() else { return };
    let table = crate::list::roots::parameters_in(list as crate::object::This, true).into_iter().find(|p| p.0 == 0).map(|p| p.1);
    let range = table.and_then(|table| {
        let at = table + named.slot * 32;
        // The slot is read below: it must be there.
        crate::resource::readable_end(table).filter(|&end| end >= at + 32)?;
        let (view, [buffer, _]) = crate::descriptor::live::view_and_buffers(at)?;
        range_of(named.kind, &view, buffer, super::max_bytes())
    });
    let Some((start, len)) = range else {
        NO_VIEW.fetch_add(1, Relaxed);
        return;
    };
    if super::serves(start, len) {
        SERVED.fetch_add(1, Relaxed);
        return;
    }
    {
        let mut book = BOOK.lock();
        if !book.contains(&(start, len)) {
            if book.len() >= MOST {
                return;
            }
            book.insert((start, len));
        }
    }
    PROPOSED.fetch_add(1, Relaxed);
    super::life::start_worker();
    super::propose(start, len, crate::frame::current());
}

/// Whether the range was proposed here: its edges keep the title's bytes.
pub(super) fn holds(start: u64, len: u64) -> bool {
    switches() != (false, false) && BOOK.lock().contains(&(start, len))
}

/// Whether a range of this length may be a list proposed here: its verdict is said.
pub(super) fn is_list_len(len: u64) -> bool {
    switches().1 && (LIST_MIN..LIST_MAX).contains(&len)
}

/// The plan of a range proposed here that the other rules find too short.
pub(super) fn short_plan(start: u64, len: u64) -> Option<Result<Plan, Refuse>> {
    ((LIST_MIN..LIST_MAX).contains(&len) && holds(start, len)).then(|| list_plan(start, len))
}

fn list_plan(start: u64, len: u64) -> Result<Plan, Refuse> {
    Plan::of(start, len, LIST_MIN, LIST_MAX, 1)
}

pub(super) fn made(start: u64, len: u64) {
    if holds(start, len) {
        MADE.fetch_add(1, Relaxed);
        tracing::info!(start = format_args!("{start:#x}"), len, "VICTORY_VRAM_SHADOW: a named buffer is served from VRAM (named.rs)");
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    if switches() == (false, false) {
        return;
    }
    for (n, v) in [("proposed", &PROPOSED), ("served", &SERVED), ("no_view", &NO_VIEW), ("made", &MADE)] {
        out.push((format!("vram_shadow.named.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::super::coherence::Cause;
    use super::super::model::{BASE, World};
    use super::*;

    const DECALS: &str = "8ec5cd4ce8d6c49f";
    const LIGHTS: &str = "0e1636ad601904b9";
    const MOST_BYTES: u64 = 64 << 20;

    #[test]
    fn each_switch_names_its_own_program_and_no_other() {
        assert_eq!(pick(DECALS, (false, false)), None);
        assert_eq!(pick(DECALS, (true, false)).map(|n| (n.kind, n.slot)), Some((Kind::Input, 0)));
        assert_eq!(pick(DECALS, (false, true)), None);
        assert_eq!(pick(LIGHTS, (false, true)).map(|n| (n.kind, n.slot)), Some((Kind::ShortList, 2)));
        assert_eq!(pick(LIGHTS, (true, false)), None);
        assert_eq!(pick("9cb19a0f2bf1a952", (true, true)), None);
    }

    #[test]
    fn only_the_named_kind_of_view_with_a_fitting_length_is_proposed() {
        let (srv, uav) = (View::Shader(1, None), View::Unordered(1, 0, None));
        let decals = Some((0x73_af6e_9d80, 2 << 20));
        let lights = Some((0x73_aaa4_2a00, 12_288));
        assert_eq!(range_of(Kind::Input, &srv, decals, MOST_BYTES), decals);
        assert_eq!(range_of(Kind::Input, &uav, decals, MOST_BYTES), None);
        assert_eq!(range_of(Kind::Input, &srv, lights, MOST_BYTES), None);
        assert_eq!(range_of(Kind::Input, &srv, decals, 1 << 20), None, "over the largest shadow");
        assert_eq!(range_of(Kind::ShortList, &uav, lights, MOST_BYTES), lights);
        assert_eq!(range_of(Kind::ShortList, &srv, lights, MOST_BYTES), None);
        assert_eq!(range_of(Kind::ShortList, &uav, Some((0x73_aaa4_b200, 49_152)), MOST_BYTES), None, "a medium shadow's");
        assert_eq!(range_of(Kind::ShortList, &uav, None, MOST_BYTES), None);
    }

    #[test]
    fn the_light_list_was_refused_by_every_plan_and_now_traps_its_two_whole_pages() {
        let (start, len) = (0x73_aaa4_2a00u64, 12_288u64);
        assert!(!super::super::is_small_len(len) && !super::super::is_medium_len(len));
        assert_eq!(Plan::of(start, len, super::super::min_bytes(), MOST_BYTES, super::super::MIN_PAGES), Err(Refuse::TooSmall));
        let p = list_plan(start, len).unwrap();
        assert_eq!((p.lo, p.hi), (0x73_aaa4_3000, 0x73_aaa4_5000));
        assert_eq!(p.edges(), vec![(start, 0x600), (0x73_aaa4_5000, 0xa00)]);
        assert!(!p.traps(0x73_aaa4_7200), "the indirect arguments beside it stay the host's");
        // Whatever its offset, the shortest list still has a page to trap.
        assert!((0..PAGE).step_by(4).all(|o| list_plan(0x10_0000 + o, LIST_MIN).is_ok()));
    }

    const S: u64 = BASE + 0x2a00;
    const LEN: u64 = 12_288;

    fn world() -> World {
        let mut w = World::new();
        w.cpu_write(S + 0x10, &[7; 8]);
        assert!(w.create_kept(list_plan(S, LEN).unwrap()));
        w
    }

    #[test]
    fn the_edges_keep_the_titles_bytes_for_whoever_still_reads_the_host() {
        let mut w = world();
        assert_eq!(w.cpu_read(S + 0x10, 8), vec![7; 8], "not poison");
        assert_eq!(w.gpu_read(S + 0x10, 8), vec![7; 8]);
        assert!(w.live() && w.faults == 0);
        w.assert_coherent("kept edges");
    }

    #[test]
    fn cpu_stores_are_caught_in_the_pages_and_at_the_edge() {
        let mut w = world();
        w.gpu_write(S + 0x1000, &[5; 4]);
        w.cpu_write(S + 0x1100, &[9; 4]);
        assert_eq!((w.faults, w.demotions.clone()), (1, vec![Cause::Cpu { write: true, ours: false }]));
        assert_eq!(w.cpu_read(S + 0x1000, 4), vec![5; 4], "the GPU's bytes came home");
        w.assert_coherent("a store into a trapped page");

        let mut w = world();
        w.gpu_write(S + 0x20, &[5; 4]);
        w.cpu_write(S + 0x10, &[8; 4]);
        w.tick();
        assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
        assert_eq!(w.cpu_read(S + 0x10, 4), vec![8; 4]);
        assert_eq!(w.cpu_read(S + 0x20, 4), vec![5; 4]);
        w.assert_coherent("a store on an edge");
    }
}
