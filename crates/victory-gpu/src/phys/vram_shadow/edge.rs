//! The edge bytes of a shadow changed in the host copy: say who, and keep the shadow (`VICTORY_VRAM_SHADOW_EDGE`).
//!
//! **w137 side 1 (the evidence).** `fa264909`'s two 5.99 MB UAVs (`0x734dab6a10`, `0x734e06d210`, back to back) were
//! `created`, and 1.0 s / 0.8 s later `a shadow went home ... cause=EdgeWrite ban=true`; the ban kept them in host memory
//! (4.04 ms/frame, the old figure) for the rest of the run. Six of the run's seven `EdgeWrite`s were pairs of adjacent
//! shadows (`a.start + a.len == b.start`), all inside the 0.5 s burst (20:47:10.4-10.9) in which `guest-26` stored into
//! other shadowed ranges (`write=true` at `address == lo` of 2 MiB shadows: a sequential CPU clear that wrote the head
//! edge first, then hit the trapped interior). Side 2 of the same A/B created the same two UAVs and saw no `EdgeWrite`
//! at all: the event is the title's CPU recycling GPU scratch, not a property of the range. What the log cannot say is
//! whether one byte of those edges was the CPU's or a GPU store that went through the host import; [`report`] says it
//! (changed runs, old and new bytes, how many equal the shadow's own byte, the neighbour shadows on the page).
//!
//! **The policy.** Going home with a ban for 5 changed bytes of a 6 MB range costs the whole kernel (a ban is for the
//! run), so a changed edge is *adopted* (`=adopt`, default): the CPU's bytes (exactly the runs that differ from the
//! baseline, never the poison around them) are written into the shadow, the baseline follows the host, the shadow stays
//! live and the range is not banned. A CPU store always won an edge byte in the old demotion too (`readback_bytes` with
//! `keep_cpu_edges`), so no byte changes owner; what changes is that the shadow survives. A shadow whose edges change more than
//! `VICTORY_VRAM_SHADOW_EDGE_MAX` (8) times, or in more than [`MAX_RUNS`] runs at once, is a CPU-written range after all
//! and goes home as before. `=home` / `=0` = the old policy.
//!
//! **The hole this opens (and why the cap is 8).** The baseline of an adopted byte is the CPU's value, not a new poison: a
//! poison would hand the CPU garbage when it reads back what it just wrote (a counter in the first bytes of a buffer). So a
//! later CPU store of that *same* value over a byte the GPU has since changed in the shadow is not seen (the small shadows'
//! documented hole). Eight adoptions bound how often the CPU can be writing there at all.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

use super::life::{Shadow, read_host};
use super::plan::PAGE;

/// Most runs a single check adopts; more is a rewrite of the edge (a memset, a copy), not a store.
pub(super) const MAX_RUNS: usize = 64;

/// What the tick does with a changed edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    /// The shadow goes home, the CPU's bytes kept, the range banned (before w138).
    Home,
    /// The CPU's changed bytes go into the shadow and it stays live.
    Adopt,
}

/// `VICTORY_VRAM_SHADOW_EDGE`: `adopt` (default, also when unset) or `home` / `0`.
pub(super) fn policy() -> Policy {
    static V: OnceLock<Policy> = OnceLock::new();
    *V.get_or_init(|| parse_policy(std::env::var("VICTORY_VRAM_SHADOW_EDGE").ok().as_deref()))
}

pub(super) fn parse_policy(v: Option<&str>) -> Policy {
    match v.map(str::trim) {
        Some("0") | Some("home") | Some("off") => Policy::Home,
        _ => Policy::Adopt,
    }
}

/// Adoptions one shadow may take before it is called CPU-written (`VICTORY_VRAM_SHADOW_EDGE_MAX`, 8).
fn adopt_cap() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_EDGE_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// Most runs a [`rewrites_allowed`] adoption takes (the scratch shadows' figure): both edges hold fewer than 8,192 bytes.
const REWRITE_RUNS: usize = 4096;

/// `VICTORY_SHADOW_EDGE_REWRITES=<n>` (default 2, 0 = off): a large shadow adopts up to `n` changes of more than [`MAX_RUNS`]
/// runs before one of them sends it home.
///
/// w300..w327: 39 homes with a ban of `0x734e651550` (128 runs, one dword an element) and `0x734d403c00` (81 runs), many at the first
/// check after the creation (age 0.3 s): a GPU list stamped before the shadow was live wrote the host copy once. The ban (4 s, then
/// 16 s, 64 s) cost more than the frame. The bytes are those a demotion would keep (`readback_bytes`: a changed edge byte is the
/// host's), so the adoption loses nothing the way home does not lose; a range written so again and again still goes home.
fn rewrites_allowed() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_SHADOW_EDGE_REWRITES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// The run limit of one check: a small shadow has none, a large one [`REWRITE_RUNS`] while it has rewrites left.
pub(super) fn run_limit(small: bool, rewrites: u32, allowed: u32) -> usize {
    match (small, rewrites < allowed) {
        (true, _) => usize::MAX,
        (false, true) => REWRITE_RUNS,
        (false, false) => MAX_RUNS,
    }
}

/// One edge whose host bytes differ from the baseline.
pub(super) struct Change {
    /// Offset of the edge in the shadowed range.
    pub off: u64,
    pub base: Vec<u8>,
    pub now: Vec<u8>,
}

/// Bytes to write into the shadow: `(offset in the range, bytes)`.
pub(super) type Patch = (u64, Vec<u8>);

/// The maximal runs `(offset, len)` in which `now` differs from `base`; `None` when the lengths differ.
/// Exact on purpose: a byte that did not change holds the poison (or a stale refresh), never the shadow's truth.
pub(super) fn changed_runs(base: &[u8], now: &[u8]) -> Option<Vec<(usize, usize)>> {
    if base.len() != now.len() {
        return None;
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < base.len() {
        if base[i] == now[i] {
            i += 1;
            continue;
        }
        let from = i;
        while i < base.len() && base[i] != now[i] {
            i += 1;
        }
        out.push((from, i - from));
    }
    Some(out)
}

/// The shadow writes of a set of changed edges: every changed run, at its offset in the range. `None`: more than
/// [`MAX_RUNS`] runs or a length mismatch (not adoptable).
#[cfg(test)]
pub(super) fn patches(changes: &[Change]) -> Option<Vec<Patch>> {
    patches_max(changes, MAX_RUNS)
}

/// [`patches`] with the run limit of the shadow (`scratch.rs` raises it for a GPU scratch range).
pub(super) fn patches_max(changes: &[Change], max_runs: usize) -> Option<Vec<Patch>> {
    let mut out = Vec::new();
    for c in changes {
        for (o, n) in changed_runs(&c.base, &c.now)? {
            out.push((c.off + o as u64, c.now[o..o + n].to_vec()));
            if out.len() > max_runs {
                return None;
            }
        }
    }
    Some(out)
}

/// What a check of the edges found.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Every edge is as the baseline says.
    Clean,
    /// Changed and taken into the shadow; the baselines follow the host.
    Adopted,
    /// Changed and not adoptable: the shadow goes home.
    Home,
}

static C_CHANGES: AtomicU64 = AtomicU64::new(0);
static C_ADOPTED: AtomicU64 = AtomicU64::new(0);
static C_ADOPTED_BYTES: AtomicU64 = AtomicU64::new(0);
static C_REWRITES: AtomicU64 = AtomicU64::new(0);
static C_EQUAL: AtomicU64 = AtomicU64::new(0);
static C_HOME: AtomicU64 = AtomicU64::new(0);
static C_OVER_CAP: AtomicU64 = AtomicU64::new(0);
static C_WITH_NEIGHBOUR: AtomicU64 = AtomicU64::new(0);
static C_HEAD: AtomicU64 = AtomicU64::new(0);
static C_TAIL: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("changes", &C_CHANGES),
        ("adopted", &C_ADOPTED),
        ("adopted_bytes", &C_ADOPTED_BYTES),
        ("rewrites_adopted", &C_REWRITES),
        ("equal_to_shadow_bytes", &C_EQUAL),
        ("home", &C_HOME),
        ("over_cap", &C_OVER_CAP),
        ("with_neighbour_shadow", &C_WITH_NEIGHBOUR),
        ("head", &C_HEAD),
        ("tail", &C_TAIL),
    ] {
        out.push((format!("vram_shadow.edge.{n}"), v.load(Relaxed)));
    }
}

/// The changed edges of a live shadow (the gate is held); `None`: a host byte cannot be read (not a clean check).
pub(super) fn changes(sh: &Shadow) -> Option<Vec<Change>> {
    let mut out = Vec::new();
    for (off, base) in sh.edges.lock().iter() {
        let now = read_host(&sh.segs, *off, base.len() as u64)?;
        if now != *base {
            out.push(Change { off: *off, base: base.clone(), now });
        }
    }
    Some(out)
}

/// Checks the edges of a live shadow whose gate the caller holds, and adopts what changed (policy and cap permitting).
pub(super) fn reconcile(sh: &Shadow) -> Outcome {
    let Some(ch) = changes(sh) else { return Outcome::Home };
    if ch.is_empty() {
        return Outcome::Clean;
    }
    C_CHANGES.fetch_add(1, Relaxed);
    let taken = sh.adopted.load(Relaxed);
    // A small shadow is counters: "every word changed" is a list with the old address or a clear, once, and a ban costs more than a
    // frame of counts (w303). The adoption cap still sends one home that is written again and again.
    let runs = run_limit(sh.plan.is_small(), sh.rewrites.load(Relaxed), rewrites_allowed());
    let (cap, max_runs) = super::scratch::limits(sh.scratch, adopt_cap(), runs);
    let patch = patches_max(&ch, max_runs);
    let adopt = policy() == Policy::Adopt && taken < cap && patch.is_some();
    if policy() == Policy::Adopt && taken >= cap {
        C_OVER_CAP.fetch_add(1, Relaxed);
    }
    let use_split = super::args::split::enabled();
    if use_split {
        for c in &ch {
            super::args::split::note_edge_classification(sh.plan.start + c.off, c.now.len() as u64);
        }
    }
    let d = report(sh, &ch, adopt, max_runs);
    C_EQUAL.fetch_add(d.equal, Relaxed);
    // Echo skip (VICTORY_ARGS_SHADOW_SPLIT=1): every changed host byte already equals the live
    // shadow's VRAM byte bit-for-bit, so update the baseline without uploading or burning an adopt strike.
    if use_split && policy() == Policy::Adopt && d.bytes > 0 && !d.unread && d.equal == d.bytes && super::args::split::allow_edge_echo_skip(sh.id, d.bytes) {
        let mut edges = sh.edges.lock();
        for c in ch {
            if let Some((_, b)) = edges.iter_mut().find(|(o, _)| *o == c.off) {
                *b = c.now;
            }
        }
        return Outcome::Adopted;
    }
    let Some(patch) = patch.filter(|_| adopt) else {
        C_HOME.fetch_add(1, Relaxed);
        return Outcome::Home;
    };
    if sh.buf.upload_patches(&patch).is_err() {
        C_HOME.fetch_add(1, Relaxed);
        return Outcome::Home;
    }
    if !sh.plan.is_small() && !sh.scratch && patch.len() > MAX_RUNS {
        sh.rewrites.fetch_add(1, Relaxed);
        C_REWRITES.fetch_add(1, Relaxed);
    }
    C_ADOPTED_BYTES.fetch_add(patch.iter().map(|(_, b)| b.len() as u64).sum(), Relaxed);
    let mut edges = sh.edges.lock();
    for c in ch {
        if let Some((_, b)) = edges.iter_mut().find(|(o, _)| *o == c.off) {
            *b = c.now;
        }
    }
    sh.adopted.fetch_add(1, Relaxed);
    C_ADOPTED.fetch_add(1, Relaxed);
    Outcome::Adopted
}

fn hex(b: &[u8]) -> String {
    b.iter().take(16).map(|x| format!("{x:02x}")).collect()
}

/// Lines of [`report`] per run (the first ones carry the answer; a CPU clear repeats it per shadow).
const MAX_LINES: u64 = 48;

#[derive(Default)]
pub(super) struct Diff {
    pub runs: usize,
    pub bytes: u64,
    pub equal: u64,
    pub unread: bool,
    pub first: Option<(u64, String, String)>,
}

/// One transfer per changed edge, even for interleaved counter words. Never
/// copy unchanged bytes back to the device. Over-cap rewrites still have
/// useful host statistics, but skip the transfer as they did before.
#[cfg(test)]
pub(super) fn diff(ch: &[Change], read: impl FnMut(u64, &mut [u8]) -> bool) -> Diff {
    diff_max(ch, MAX_RUNS, read)
}

pub(super) fn diff_max(ch: &[Change], max_runs: usize, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Diff {
    let mut result = Diff::default();
    let mut spans = Vec::new();
    for c in ch {
        let Some(runs) = changed_runs(&c.base, &c.now) else {
            continue;
        };
        result.runs += runs.len();
        if let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) {
            spans.push((c, first, last + n, runs));
        }
    }
    for (c, start, end, runs) in spans {
        let mut dev = vec![0; end - start];
        let ok = result.runs <= max_runs && read(c.off + start as u64, &mut dev);
        if !ok {
            result.unread = true;
        }
        for (off, n) in runs {
            let new = &c.now[off..off + n];
            let old = &dev[off - start..off - start + n];
            if ok {
                result.equal += old.iter().zip(new).filter(|(a, b)| a == b).count() as u64;
            }
            result.first.get_or_insert_with(|| {
                (
                    c.off + off as u64,
                    hex(new),
                    if ok { hex(old) } else { "unread".into() },
                )
            });
            result.bytes += n as u64;
        }
    }
    result
}

fn report(sh: &Shadow, ch: &[Change], adopt: bool, max_runs: usize) -> Diff {
    let plan = sh.plan;
    let d = diff_max(ch, max_runs, |off, dev| sh.buf.read(off, dev).is_ok());
    let Diff { runs, bytes, equal, ref first, .. } = d;
    let head = ch.iter().any(|c| c.off == 0);
    let tail = ch.iter().any(|c| c.off != 0);
    if head {
        C_HEAD.fetch_add(1, Relaxed);
    }
    if tail {
        C_TAIL.fetch_add(1, Relaxed);
    }
    // A live shadow on the page of either end: back-to-back UAVs of one allocation share the seam page.
    let published = super::PUBLISHED.load();
    let mate = [plan.start, plan.end.saturating_sub(1)].iter().any(|&a| {
        let page = a / PAGE * PAGE;
        published.overlapping(page, PAGE).iter().any(|&(_, id)| id != sh.id)
    });
    if mate {
        C_WITH_NEIGHBOUR.fetch_add(1, Relaxed);
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < MAX_LINES {
        let (at, new, shadow) = first.clone().unwrap_or((0, String::new(), String::new()));
        tracing::info!(
            start = format_args!("{:#x}", plan.start),
            len = plan.len(),
            small = plan.is_small(),
            head,
            tail,
            runs,
            bytes,
            first_at = at,
            new = %new,
            shadow = %shadow,
            equal_to_shadow = equal,
            neighbour_shadow_on_page = mate,
            age_ms = sh.born.elapsed().as_millis() as u64,
            adopted_before = sh.adopted.load(Relaxed),
            scratch = sh.scratch,
            adopt,
            "VICTORY_VRAM_SHADOW: edge bytes changed in the host copy"
        );
    }
    d
}
