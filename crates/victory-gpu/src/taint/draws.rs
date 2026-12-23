//! Draw-side taint (`VICTORY_TAINT_DRAWS`): a draw (direct, indirect or mesh)
//! whose root or table views name a range a dropped producer should have
//! written reads that producer's stale bytes: instance data, transforms,
//! meshlet lists. Indirect *arguments* are covered by [`super::skip_indirect`];
//! this covers everything else a draw reads.
//!
//! - unset / `0`: off, nothing is looked at;
//! - `count`: counted and logged, never skipped;
//! - `1`: draws reading ranges of a pending compile are skipped;
//! - `all`: also ranges a dispatch skipped by policy would have written.
//!
//! What it cannot see: bindless reads through the resource heap (SM 6.6
//! `ResourceDescriptorHeap[i]`), whose index is only known to the shader.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Count,
    Pending,
    All,
}

pub(crate) fn parse(v: Option<&str>) -> Mode {
    match v {
        None | Some("" | "0") => Mode::Off,
        Some("count") => Mode::Count,
        Some("all") => Mode::All,
        Some(_) => Mode::Pending,
    }
}

#[inline]
pub(crate) fn mode() -> Mode {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> Mode {
        let m = parse(std::env::var("VICTORY_TAINT_DRAWS").ok().as_deref());
        let code = match m {
            Mode::Off => 1,
            Mode::Count => 2,
            Mode::Pending => 3,
            Mode::All => 4,
        };
        ON.store(code, Relaxed);
        m
    }
    match ON.load(Relaxed) {
        1 => Mode::Off,
        2 => Mode::Count,
        3 => Mode::Pending,
        4 => Mode::All,
        _ => init(),
    }
}

/// Whether a draw that hit pending taint (`pending`) or a policy skip's writes (`policy`) is skipped.
pub(crate) fn skips(mode: Mode, pending: bool, policy: bool) -> bool {
    match mode {
        Mode::Off | Mode::Count => false,
        Mode::Pending => pending,
        Mode::All => pending || policy,
    }
}

static HIT_PENDING: AtomicU64 = AtomicU64::new(0);
static HIT_POLICY: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static LOOKED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("taint.draws_looked_at", &LOOKED),
        ("taint.draws_reading_pending", &HIT_PENDING),
        ("taint.draws_reading_policy", &HIT_POLICY),
        ("taint.draws_skipped", &SKIPPED),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

/// The graphics pipeline each list has bound, by its mesh (else vertex) and pixel shader.
fn graphics() -> &'static Mutex<HashMap<usize, String>> {
    static G: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    G.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `list` bound a graphics pipeline with these `(stage, hash)` shaders.
pub(crate) fn set_graphics<'a>(list: usize, shaders: impl Iterator<Item = (&'a str, String)>) {
    if mode() == Mode::Off {
        return;
    }
    use std::fmt::Write as _;
    let mut name = String::new();
    for (stage, hash) in shaders.filter(|(s, _)| matches!(*s, "mesh" | "vertex" | "pixel")) {
        if !name.is_empty() {
            name.push('+');
        }
        let _ = write!(name, "{stage}:{}", victory_shaders::names::label(&hash));
    }
    graphics().lock().insert(list, name);
}

/// Per graphics pipeline, the draws that read a tainted range (logged every 30 s).
fn tally() -> &'static Mutex<HashMap<String, (u64, u64)>> {
    static T: OnceLock<Mutex<HashMap<String, (u64, u64)>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A draw of `list` is about to be recorded; `true` when it must not be.
pub(crate) fn skip_draw(list: usize) -> bool {
    let mode = mode();
    if mode == Mode::Off || !super::enabled() {
        return false;
    }
    super::register();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let frame = crate::frame::current();
    if super::quick::enabled() && super::quick_summary().no_draws(frame) {
        super::quick_answered();
        return false;
    }
    if !super::book_lock().any_for_draws(frame) {
        return false;
    }
    LOOKED.fetch_add(1, Relaxed);
    let r = super::roots_of(list, false);
    let spans: Vec<(u64, u64)> = r.tables.iter().chain(&r.raw).chain(&r.raw_inputs).copied().collect();
    if spans.is_empty() {
        return false;
    }
    let (pending, policy) = {
        let mut b = super::book_lock();
        let p = b.hit(frame, &spans);
        let q = if p.is_none() { b.policy_hit(frame, &spans) } else { None };
        (p, q)
    };
    let Some(hit) = pending.as_ref().or(policy.as_ref()) else { return false };
    let n = if pending.is_some() { HIT_PENDING.fetch_add(1, Relaxed) } else { HIT_POLICY.fetch_add(1, Relaxed) } + 1;
    let skip = skips(mode, pending.is_some(), policy.is_some());
    if skip {
        SKIPPED.fetch_add(1, Relaxed);
    }
    let name = graphics().lock().get(&list).cloned().unwrap_or_default();
    {
        let mut t = tally().lock();
        let e = t.entry(format!("{name} <- {}", hit.producer)).or_default();
        if pending.is_some() { e.0 += 1 } else { e.1 += 1 }
    }
    if super::say(n) {
        tracing::warn!(
            draw = name,
            producer = hit.producer,
            pending = pending.is_some(),
            tainted = format_args!("{:#x}..{:#x}", hit.start, hit.end),
            skipped = skip,
            n,
            "taint: a draw reads a range a dropped producer should have written"
        );
    }
    report();
    skip
}

/// Every 30 s: the draws that read stale producer output, by pipeline and producer.
fn report() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let due = NEXT.load(Relaxed);
    if now < due || NEXT.compare_exchange(due, now + 30, Relaxed, Relaxed).is_err() {
        return;
    }
    let t = tally().lock();
    let mut v: Vec<(&String, &(u64, u64))> = t.iter().collect();
    v.sort_by_key(|(_, (a, b))| std::cmp::Reverse(a + b));
    let lines: Vec<String> = v.iter().take(20).map(|(k, (a, b))| format!("{a} pending / {b} policy: {k}")).collect();
    tracing::warn!(top = ?lines, "taint: draws reading stale producer output (draw pipeline <- producer)");
}
