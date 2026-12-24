//! Per-pass `execute_indirect` audit and compute producer tracking.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_vulkan::stream::handles::{Buffer, buffer};

/// Frames after `world_frames_active()` first becomes true before per-pass
/// indirect audit enters steady-state telemetry mode.
pub(crate) const STEADY_STATE_OFFSET: u64 = 30;

const PAGE_SHIFT: u32 = 16; // 64 KiB page buckets
const MAX_LIST_SHADERS: usize = 1024;
const MAX_PAGE_BUCKETS: usize = 8192;
const MAX_INDIRECT_SAMPLES: usize = 32768; // a frame names ~4k argument slots; 4096 evicted all of them mid-frame
const MAX_PRODUCER_SPAN: u64 = 1 << 20;

/// Steady-state gate opening `STEADY_STATE_OFFSET` frames after `world_active`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SteadyStateGate {
    first_world_frame: Option<u64>,
}

impl SteadyStateGate {
    pub(crate) fn update(&mut self, world_active: bool, frame: u64) -> bool {
        if !world_active {
            return false;
        }
        let first = *self.first_world_frame.get_or_insert(frame);
        frame >= first.saturating_add(STEADY_STATE_OFFSET)
    }
}

/// Last compute shader dispatch recorded against a 64 KiB buffer page bucket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProducerInfo {
    pub(crate) shader_hash: String,
    pub(crate) shader_name: String,
    pub(crate) compiled: bool,
    pub(crate) frame: u64,
    pub(crate) seq: u64,
}

impl ProducerInfo {
    pub(crate) fn display_label(&self) -> String {
        let status = if self.compiled { "compiled" } else { "pipe:0x0" };
        let name = if self.shader_name.is_empty() { &self.shader_hash } else { &self.shader_name };
        format!("cs:{name} {status}")
    }
}

/// CPU-mappable snapshot of one `execute_indirect` argument buffer site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectSample {
    pub(crate) host_addr: u64,
    pub(crate) kind: u32,
    pub(crate) nonzero: bool,
    pub(crate) sample_words: [u32; 3],
    pub(crate) count_word: Option<u32>,
    pub(crate) frame: u64,
    /// The words were not read (a promoted VRAM granule, `devmem::host_may_read`): `sample_words`
    /// is zero because nothing was looked at, not because the card wrote zero.
    pub(crate) unread: bool,
}

/// Aggregated per-pass summary for one indirect draw kind in a render pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassIndirectSummary {
    pub(crate) pass_idx: usize,
    pub(crate) kind: &'static str,
    pub(crate) total: usize,
    pub(crate) non_zero: usize,
    /// Draws whose words were not read (VRAM granule): their zeros say nothing.
    pub(crate) unread: usize,
    /// Draws with no sample at all (never noted, or evicted when the table filled).
    pub(crate) missing: usize,
    pub(crate) sample_words: [u32; 3],
    pub(crate) count_word: Option<u32>,
    pub(crate) addr: Option<u64>,
    pub(crate) producer: Option<ProducerInfo>,
}

/// Testable state machine backing the global indirect & compute producer audit.
#[derive(Default)]
pub(crate) struct AuditTracker {
    gate: SteadyStateGate,
    dispatch_seq: u64,
    list_shaders: HashMap<usize, (String, String, bool)>,
    list_scratch: rustc_hash::FxHashSet<usize>,
    page_producers: HashMap<u64, ProducerInfo>,
    indirect_samples: HashMap<(Buffer, u64), IndirectSample>,
    steady_passes: BTreeMap<(usize, &'static str), PassIndirectSummary>,
}

static SCRATCH_LISTS_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(crate) fn any_scratch_bound() -> bool {
    SCRATCH_LISTS_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) != 0
}

fn note_scratch_bind(list_id: usize, shader_hash: &str) {
    if !crate::phys::vram_shadow::scratch::enabled() { return; }
    let is_scratch = crate::phys::vram_shadow::scratch::kernels()
        .iter()
        .any(|k| shader_hash.starts_with(k));
    if is_scratch || any_scratch_bound() {
        let mut t = tracker().lock();
        if is_scratch {
            if t.list_scratch.insert(list_id) {
                SCRATCH_LISTS_ACTIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else if t.list_scratch.remove(&list_id) {
            SCRATCH_LISTS_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub(crate) fn clear_compute_list(list_id: usize) {
    if !any_scratch_bound() { return; }
    if let Some(map) = list_shard(list_id).lock().as_mut() {
        map.remove(&list_id);
    }
    if let Some(t) = TRACKER.get() {
        t.lock().clear_list_shader(list_id);
    }
}

impl AuditTracker {
    pub(crate) fn set_list_shader(&mut self, list_id: usize, hash: &str, label: &str, compiled: bool) {
        if self.list_shaders.len() >= MAX_LIST_SHADERS && !self.list_shaders.contains_key(&list_id) {
            self.list_shaders.clear();
            let cleared = self.list_scratch.len();
            self.list_scratch.clear();
            if cleared != 0 {
                SCRATCH_LISTS_ACTIVE.fetch_sub(cleared, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.list_shaders.insert(list_id, (hash.to_owned(), label.to_owned(), compiled));
        let is_scratch = crate::phys::vram_shadow::scratch::enabled()
            && crate::phys::vram_shadow::scratch::kernels()
                .iter()
                .any(|k| hash.starts_with(k));
        if is_scratch {
            if self.list_scratch.insert(list_id) {
                SCRATCH_LISTS_ACTIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else if self.list_scratch.remove(&list_id) {
            SCRATCH_LISTS_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub(crate) fn clear_list_shader(&mut self, list_id: usize) {
        self.list_shaders.remove(&list_id);
        if self.list_scratch.remove(&list_id) {
            SCRATCH_LISTS_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub(crate) fn note_compute_dispatch_addrs(&mut self, list_id: usize, frame: u64, addrs: &[(u64, u64)]) {
        let Some((hash, label, compiled)) = self.list_shaders.get(&list_id).cloned() else { return };
        self.note_compute_dispatch_addrs_with(&hash, &label, compiled, frame, addrs);
    }

    fn note_compute_dispatch_addrs_with(
        &mut self,
        hash: &str,
        label: &str,
        compiled: bool,
        frame: u64,
        addrs: &[(u64, u64)],
    ) {
        if addrs.is_empty() { return; }
        self.dispatch_seq = self.dispatch_seq.wrapping_add(1);
        let info = ProducerInfo {
            shader_hash: hash.to_owned(),
            shader_name: label.to_owned(),
            compiled,
            frame,
            seq: self.dispatch_seq,
        };
        if self.page_producers.len() >= MAX_PAGE_BUCKETS {
            self.page_producers.clear();
        }
        for &(base, byte_len) in addrs {
            if base < 0x10000 { continue; }
            let first_page = base >> PAGE_SHIFT;
            let last_page = base.saturating_add(byte_len.clamp(1, MAX_PRODUCER_SPAN) - 1) >> PAGE_SHIFT;
            for page in first_page..=last_page {
                self.page_producers.insert(page, info.clone());
            }
        }
    }

    pub(crate) fn lookup_producer(&self, addr: u64) -> Option<&ProducerInfo> {
        (addr >= 0x10000).then(|| self.page_producers.get(&(addr >> PAGE_SHIFT))).flatten()
    }

    pub(crate) fn note_indirect(&mut self, buf: Option<(Buffer, u64)>, sample: IndirectSample) {
        let Some(key) = buf else { return };
        if self.indirect_samples.len() >= MAX_INDIRECT_SAMPLES && !self.indirect_samples.contains_key(&key) {
            self.indirect_samples.clear();
        }
        self.indirect_samples.insert(key, sample);
    }

    pub(crate) fn summarize_pass(&mut self, world_active: bool, frame: u64, pass_idx: usize, refs: &[(&'static str, Buffer, u64)]) -> Vec<PassIndirectSummary> {
        let steady = self.gate.update(world_active, frame);
        let mut by_kind: BTreeMap<&'static str, PassIndirectSummary> = BTreeMap::new();
        for &(kind, buf, off) in refs {
            let sample = self.indirect_samples.get(&(buf, off)).copied();
            let entry = by_kind.entry(kind).or_insert_with(|| PassIndirectSummary {
                pass_idx, kind, total: 0, non_zero: 0, unread: 0, missing: 0,
                sample_words: sample.map_or([0; 3], |s| s.sample_words),
                count_word: sample.and_then(|s| s.count_word),
                addr: sample.map(|s| s.host_addr),
                producer: None,
            });
            entry.total += 1;
            match sample {
                None => entry.missing += 1,
                Some(s) if s.unread => entry.unread += 1,
                Some(_) => {}
            }
            if let Some(s) = sample {
                if s.nonzero {
                    entry.non_zero += 1;
                    if entry.non_zero == 1 {
                        entry.sample_words = s.sample_words;
                        entry.count_word = s.count_word;
                        entry.addr = Some(s.host_addr);
                    }
                } else if entry.addr.is_none() {
                    entry.sample_words = s.sample_words;
                    entry.count_word = s.count_word;
                    entry.addr = Some(s.host_addr);
                }
            }
        }
        let mut out: Vec<PassIndirectSummary> = by_kind.into_values().collect();
        for item in &mut out {
            item.producer = item.addr.and_then(|a| self.lookup_producer(a).cloned());
            if steady {
                self.steady_passes.insert((pass_idx, item.kind), item.clone());
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn steady_entry(&self, pass_idx: usize, kind: &'static str) -> Option<&PassIndirectSummary> {
        self.steady_passes.get(&(pass_idx, kind))
    }
}

const LIST_SHARDS: usize = 64;

#[repr(align(128))]
struct ListShaderShard(Mutex<Option<rustc_hash::FxHashMap<usize, (std::sync::Arc<str>, bool)>>>);

static LIST_SHADERS: [ListShaderShard; LIST_SHARDS] = [const { ListShaderShard(Mutex::new(None)) }; LIST_SHARDS];

#[inline]
fn list_shard(list_id: usize) -> &'static Mutex<Option<rustc_hash::FxHashMap<usize, (std::sync::Arc<str>, bool)>>> {
    let idx = ((list_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % LIST_SHARDS;
    &LIST_SHADERS[idx].0
}

static TRACKER: OnceLock<Mutex<AuditTracker>> = OnceLock::new();
fn tracker() -> &'static Mutex<AuditTracker> { TRACKER.get_or_init(|| Mutex::new(AuditTracker::default())) }
fn active() -> bool {
    crate::list::indirect_stats::enabled() || crate::frame_dump::enabled()
        || crate::img_dump::enabled() || crate::args_snap::tex_trace::active()
        || crate::args_log::enabled()
}

pub(crate) fn note_compute_pipeline(list_id: usize, shader_hash: &str, compiled: bool) {
    if shader_hash.is_empty() || (!active() && !crate::list::roots::stamp_trace::enabled() && !crate::phys::vram_shadow::scratch::enabled()) { return; }
    let mut g = list_shard(list_id).lock();
    let map = g.get_or_insert_with(Default::default);
    if map.len() >= MAX_LIST_SHADERS && !map.contains_key(&list_id) {
        map.clear();
    }
    if let Some((cur, cur_c)) = map.get_mut(&list_id)
        && cur.as_ref() == shader_hash
    {
        *cur_c = compiled;
        return;
    }
    map.insert(list_id, (std::sync::Arc::from(shader_hash), compiled));
    drop(g);
    note_scratch_bind(list_id, shader_hash);
}

pub(crate) fn note_compute_pipeline_arc(list_id: usize, shader_hash: &std::sync::Arc<str>, compiled: bool) {
    if shader_hash.is_empty() || (!active() && !crate::list::roots::stamp_trace::enabled() && !crate::phys::vram_shadow::scratch::enabled()) { return; }
    let mut g = list_shard(list_id).lock();
    let map = g.get_or_insert_with(Default::default);
    if map.len() >= MAX_LIST_SHADERS && !map.contains_key(&list_id) {
        map.clear();
    }
    if let Some((cur, cur_c)) = map.get_mut(&list_id)
        && (std::sync::Arc::ptr_eq(cur, shader_hash) || cur.as_ref() == shader_hash.as_ref())
    {
        *cur_c = compiled;
        return;
    }
    map.insert(list_id, (std::sync::Arc::clone(shader_hash), compiled));
    drop(g);
    note_scratch_bind(list_id, shader_hash);
}

pub(crate) fn current_compute_shader(list_id: usize) -> Option<(String, String, bool)> {
    let (hash, compiled) = list_shard(list_id).lock().as_ref()?.get(&list_id).cloned()?;
    let label = victory_shaders::names::label(&hash);
    Some((hash.to_string(), label, compiled))
}

/// Reads the bound compute shader hash on `list_id` without cloning or building its label.
pub(crate) fn with_compute_shader<R>(list_id: usize, f: impl FnOnce(&str, bool) -> R) -> Option<R> {
    let g = list_shard(list_id).lock();
    let (hash, compiled) = g.as_ref()?.get(&list_id)?;
    Some(f(hash.as_ref(), *compiled))
}

/// Reads the bound compute shader `Arc<str>` on `list_id` without building its label.
pub(crate) fn with_compute_shader_arc<R>(list_id: usize, f: impl FnOnce(&std::sync::Arc<str>, bool) -> R) -> Option<R> {
    let g = list_shard(list_id).lock();
    let (hash, compiled) = g.as_ref()?.get(&list_id)?;
    Some(f(hash, *compiled))
}

/// Avoid cloning the shader name and label on every unrelated dispatch.
pub(crate) fn matching_compute(list_id: usize, kernels: &[String], trace: bool) -> Option<(String, bool)> {
    let g = list_shard(list_id).lock();
    let (hash, compiled) = g.as_ref()?.get(&list_id)?;
    kernels.iter().any(|k| hash.starts_with(k)).then(|| {
        (if trace { hash.to_string() } else { String::new() }, *compiled)
    })
}

fn push_table_addrs(table_host: u64, out: &mut Vec<(u64, u64)>) {
    use crate::descriptor::View;
    let Some(end) = crate::resource::readable_end(table_host) else { return };
    let max_slots = ((end.saturating_sub(table_host)) / 32).min(16);
    for i in 0..max_slots {
        let Some(view) = crate::descriptor::view(table_host + i * 32) else { continue };
        match view {
            View::Unordered(res, counter, _) => {
                if let Some(a) = crate::resource::buffer_address(res as _) { out.push((a, 64 * 1024)); }
                if counter != 0 && let Some(c) = crate::resource::buffer_address(counter as _) { out.push((c, 4096)); }
            }
            View::Shader(res, _) => {
                if let Some(a) = crate::resource::buffer_address(res as _) { out.push((a, 64 * 1024)); }
            }
            View::Constant(buf, sz) => out.push((buf, u64::from(sz))),
            View::Placed(_, res_words, desc) if res_words[0] == 1 && desc[1] == 1 => {
                let buf = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                if buf >= 0x10000 { out.push((buf, 64 * 1024)); }
            }
            _ => {}
        }
    }
}

#[inline]
fn dispatch_hooks_active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::frame_dump::enabled()
            || crate::args_snap::enabled()
            || crate::args_snap::tex_trace::active()
    })
}

pub(crate) fn note_compute_dispatch(list_id: usize) {
    // Periodic counts don't consume the producer map. Building it walks up to
    // 16 descriptors per root and clones labels under the shared tracker lock.
    // Only frame dumps read that map. Texture tracing also works on its own.
    if !dispatch_hooks_active() { return; }
    let dump = crate::frame_dump::enabled();
    let trace = crate::args_snap::enabled() || crate::args_snap::tex_trace::active();
    record_dispatch(list_id, dump, trace, || {
        crate::list::roots::parameters_in(list_id as crate::object::This, true)
    });
}

fn record_dispatch(list_id: usize, dump: bool, trace: bool, roots: impl FnOnce() -> Vec<(u32, u64)>) {
    if !dump && !trace { return; }
    let params = roots();
    let cur = current_compute_shader(list_id);
    if trace && let Some((_, ref label, _)) = cur {
        crate::args_snap::trace::dispatch(label, &params);
        crate::args_snap::tex_trace::dispatch(label, &params);
    }
    if !dump { return; }
    let Some((hash, label, compiled)) = cur else { return };
    let mut addrs = Vec::with_capacity(params.len() * 2);
    for (_slot, addr) in params {
        if addr < 0x10000 { continue; }
        addrs.push((addr, 64 * 1024));
        push_table_addrs(addr, &mut addrs);
    }
    tracker().lock().note_compute_dispatch_addrs_with(&hash, &label, compiled, crate::frame::current(), &addrs);
}

/// The title address an indirect call read its arguments from, for the buffer and
/// offset a stream names.
pub(crate) fn host_addr_of(buf: Buffer, offset: u64) -> Option<u64> {
    tracker().lock().indirect_samples.get(&(buf, offset)).map(|s| s.host_addr)
}

pub(crate) fn note_indirect(kind: u32, address: u64, count_word: Option<u32>, words: [u32; 3], nonzero: bool, unread: bool) {
    // The sample consumers are frame dumps and their optional args snapshots.
    // The independent totals live in list::indirect_stats.
    if !crate::frame_dump::enabled() { return; }
    let buf = crate::resource::device_span(address).map(|(b, off, _)| (buffer(b), off));
    tracker().lock().note_indirect(buf, IndirectSample {
        host_addr: address, kind, nonzero, sample_words: words, count_word, frame: crate::frame::current(), unread,
    });
}

pub(crate) fn summarize_pass_indirects(pass_idx: usize, refs: &[(&'static str, Buffer, u64)]) -> Vec<PassIndirectSummary> {
    if refs.is_empty() { return Vec::new(); }
    tracker().lock().summarize_pass(crate::world_frames_active(), crate::frame::current(), pass_idx, refs)
}

pub(crate) fn format_audit_line(s: &PassIndirectSummary) -> String {
    let pct = if s.total == 0 { 0.0 } else { (s.non_zero as f64 / s.total as f64) * 100.0 };
    let mut line = format!("  [INDIRECT AUDIT] {} nonzero={}/{} ({pct:.1}%)", s.kind, s.non_zero, s.total);
    match s.addr {
        Some(a) => { let _ = write!(line, " addr={a:#x}"); }
        None => line.push_str(" addr=unknown"),
    }
    let _ = write!(line, " sample=[{},{},{}]", s.sample_words[0], s.sample_words[1], s.sample_words[2]);
    if let Some(c) = s.count_word { let _ = write!(line, " count={c}"); }
    // A zero of an unread (VRAM) or unsampled draw is not evidence the card wrote zero args.
    if s.unread > 0 || s.missing > 0 { let _ = write!(line, " unread={} unsampled={}", s.unread, s.missing); }
    match &s.producer {
        Some(p) => { let _ = write!(line, " producer={}", p.display_label()); }
        None => line.push_str(" producer=unknown"),
    }
    line.push('\n');
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_state_gate_opens_thirty_frames_after_world_active() {
        let _serial = crate::test_serial::lock();
        let mut gate = SteadyStateGate::default();
        assert!(!gate.update(false, 10));
        assert!(!gate.update(true, 100));
        assert!(!gate.update(true, 129));
        assert!(gate.update(true, 130));
        assert!(gate.update(true, 200));
    }

    #[test]
    fn ordinary_dispatches_skip_root_collection_and_tracing_alone_does_not_record_pages() {
        let _serial = crate::test_serial::lock();
        let id = usize::MAX;
        let addr = 0x7d_1111_0000;
        record_dispatch(id, false, false, || panic!("ordinary dispatch collected roots"));
        list_shard(id).lock().get_or_insert_with(Default::default).insert(id, (std::sync::Arc::from("abc"), true));
        let mut collected = false;
        record_dispatch(id, false, true, || {
            collected = true;
            vec![(1, addr)]
        });
        assert!(collected);
        assert!(tracker().lock().lookup_producer(addr).is_none());
        record_dispatch(id, true, false, || vec![(1, addr)]);
        let mut audit = tracker().lock();
        assert_eq!(audit.lookup_producer(addr).unwrap().shader_hash, "abc");
        if let Some(m) = list_shard(id).lock().as_mut() {
            m.remove(&id);
        }
        audit.page_producers.remove(&(addr >> PAGE_SHIFT));
    }

    #[test]
    fn pass_audit_tracks_nonzero_rate_and_compute_producer_page_buckets() {
        let _serial = crate::test_serial::lock();
        let mut tr = AuditTracker::default();
        tr.set_list_shader(1, "9c6a0916b376a83f", "9c6a0916b376a83f(CS_MaterialTilesInitial)", false);
        tr.note_compute_dispatch_addrs(1, 700, &[(0x2_0000_0000, 128 * 1024)]);
        tr.set_list_shader(2, "a364ceef01ceb24d", "a364ceef01ceb24d(CS_ResetIndirect)", true);
        tr.note_compute_dispatch_addrs(2, 701, &[(0x3_0000_4000, 4096)]);

        assert!(tr.lookup_producer(0x1_FFFF_0000).is_none());
        let p_tiles = tr.lookup_producer(0x2_0001_0200).expect("page bucket inside 128 KiB UAV");
        assert_eq!(p_tiles.display_label(), "cs:9c6a0916b376a83f(CS_MaterialTilesInitial) pipe:0x0");

        let (b0, b1) = (buffer(0x101), buffer(0x102));
        tr.note_indirect(Some((b0, 0)), IndirectSample {
            host_addr: 0x2_0001_0200, kind: 0, nonzero: false, sample_words: [0, 0, 0], count_word: None, frame: 730, unread: false,
        });
        tr.note_indirect(Some((b1, 16)), IndirectSample {
            host_addr: 0x3_0000_4040, kind: 0, nonzero: true, sample_words: [6, 1, 0], count_word: Some(1), frame: 730, unread: false,
        });

        let refs = [("draw_indirect", b0, 0), ("draw_indirect", b1, 16)];
        assert!(!tr.summarize_pass(true, 700, 32, &refs).is_empty());
        assert!(tr.steady_entry(32, "draw_indirect").is_none(), "pre-steady-state not stored");

        let summaries = tr.summarize_pass(true, 730, 32, &refs);
        let stored = tr.steady_entry(32, "draw_indirect").expect("stored after +30 world frames");
        assert_eq!((stored.total, stored.non_zero, stored.sample_words), (2, 1, [6, 1, 0]));
        let line = format_audit_line(&summaries[0]);
        assert!(line.contains("[INDIRECT AUDIT] draw_indirect nonzero=1/2 (50.0%)"));
        assert!(line.contains("cs:a364ceef01ceb24d(CS_ResetIndirect) compiled"));
        assert!(!line.contains("unread="), "all read: no caveat");
    }

    #[test]
    fn unread_and_unsampled_draws_are_not_counted_as_zero_args() {
        let _serial = crate::test_serial::lock();
        let mut tr = AuditTracker::default();
        let (b0, b1, b2) = (buffer(0x201), buffer(0x202), buffer(0x203));
        tr.note_indirect(Some((b0, 0)), IndirectSample {
            host_addr: 0x4_0000_0000, kind: 10, nonzero: false, sample_words: [0, 0, 0], count_word: None, frame: 1, unread: true,
        });
        tr.note_indirect(Some((b1, 0)), IndirectSample {
            host_addr: 0x4_0001_0000, kind: 10, nonzero: false, sample_words: [0, 0, 0], count_word: None, frame: 1, unread: false,
        });
        let refs = [("draw_mesh_indirect", b0, 0), ("draw_mesh_indirect", b1, 0), ("draw_mesh_indirect", b2, 0)];
        let s = tr.summarize_pass(false, 1, 5, &refs);
        assert_eq!((s[0].total, s[0].non_zero, s[0].unread, s[0].missing), (3, 0, 1, 1));
        assert!(format_audit_line(&s[0]).contains("unread=1 unsampled=1"));
    }
}
