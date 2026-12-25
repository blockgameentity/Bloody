//! Opt-in software-pipelined AVX2 descriptor-table fill and call-shape stats
//! (`VICTORY_FAST_TABLE_FILL=1`, `VICTORY_TABLE_FILL_STATS=1`; both OFF by default).
//!
//! In `w257-free` (`profile-guest-{23,24,25}.folded`), `0x4d9efd0` (`descriptor_table_fill`)
//! and `0x4eec8e0` (`cctx_descriptor_table_fill_impl`) accounted for 2828 of 4070 title leaf
//! samples (69.5%) on the job threads, dominated by L3/DRAM misses on pointer chasing
//! (`block -> obj -> *(obj + 0x18/0x38) -> [32B]`).
//!
//! On CPU-only i7-14700K microbenchmarks (`title_bench2.c` / `title_bench_tlb.c` /
//! `title_bench_5t.c`), 4-stage `prefetcht0` pipelining was 1.42x–2.50x faster on 1 thread
//! (1.64x on 1 GiB cold 4 KiB pages), but 0.87x–1.03x across 5 P-core threads when DRAM
//! bandwidth was already saturated. Therefore both switches default to OFF until a live A/B
//! measures real loop counts and dirty rates.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};

use crate::table_fill::Note;

/// Layout and offset table for one of the title's two descriptor-table fill functions.
#[derive(Clone, Copy)]
pub struct Spec {
    pub name: &'static str,
    pub rva: usize,
    pub ctx_sub: usize,
    pub l1_dirty_sub: usize,
    pub l1_obj_sub: usize,
    pub l1_cb_rva: usize,
    pub l2_obj_sub: usize,
    pub l3_dirty_sub: usize,
    pub l3_obj_sub: usize,
    pub l3_cb_rva: usize,
    pub l1_default_rva: usize,
    pub l2_default_rva: usize,
    pub l3_default_rva: usize,
}

/// Graphics fill at `game_scarlett_master.exe+0x4d9efd0`.
pub const GFX_SPEC: Spec = Spec {
    name: "descriptor_table_fill",
    rva: 0x4d9efd0,
    ctx_sub: 0x12780,
    l1_dirty_sub: 0xc580,
    l1_obj_sub: 0x12740,
    l1_cb_rva: 0x4d9f1f0,
    l2_obj_sub: 0xedc0,
    l3_dirty_sub: 0xb6c0,
    l3_obj_sub: 0xd240,
    l3_cb_rva: 0x4d9f500,
    l1_default_rva: 0x75e7540,
    l2_default_rva: 0x75e7570,
    l3_default_rva: 0x75e7598,
};

/// Async compute fill at `game_scarlett_master.exe+0x4eec8e0`.
pub const CCTX_SPEC: Spec = Spec {
    name: "cctx_descriptor_table_fill_impl",
    rva: 0x4eec8e0,
    ctx_sub: 0x12300,
    l1_dirty_sub: 0xc100,
    l1_obj_sub: 0x122c0,
    l1_cb_rva: 0x4eecb20,
    l2_obj_sub: 0xe940,
    l3_dirty_sub: 0xb240,
    l3_obj_sub: 0xcdc0,
    l3_cb_rva: 0x4eecb30,
    l1_default_rva: 0x75e7540,
    l2_default_rva: 0x75e7570,
    l3_default_rva: 0x75e7598,
};

/// `(context, slot, object, bytes)`: `bytes` is the slot's dirty word (`r9`, loaded at
/// `+0x4d9f020`), how much of the constant buffer the refresh copies. Left out, the callee
/// copied whatever `r9` held (w291, a write to a wild address at `+0x4d9f442`).
type DirtyCb = extern "win64" fn(u64, u64, u64, u64) -> u64;

static BASE: AtomicUsize = AtomicUsize::new(0);
static NOTE_FN: AtomicUsize = AtomicUsize::new(0);

static CALLS: AtomicU64 = AtomicU64::new(0);
static L1_ITERS: AtomicU64 = AtomicU64::new(0);
static L2_ITERS: AtomicU64 = AtomicU64::new(0);
static L3_ITERS: AtomicU64 = AtomicU64::new(0);
static DIRTY_HITS: AtomicU64 = AtomicU64::new(0);
static NULL_DEFAULTS: AtomicU64 = AtomicU64::new(0);

static STATS_STATE: AtomicU8 = AtomicU8::new(0);
static FAST_STATE: AtomicU8 = AtomicU8::new(0);

const STATS_BATCH: u64 = 64;
const REPORT_EVERY: u64 = 131_072;

#[derive(Clone, Copy, Default)]
struct LocalStats {
    calls: u64,
    l1: u64,
    l2: u64,
    l3: u64,
    dirty: u64,
    null_def: u64,
}

thread_local! {
    static LOCAL: Cell<LocalStats> = const { Cell::new(LocalStats { calls: 0, l1: 0, l2: 0, l3: 0, dirty: 0, null_def: 0 }) };
}

fn env_is_one(name: &std::ffi::CStr, slot: &AtomicU8) -> bool {
    match slot.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // SAFETY: `getenv` reads process env; result is NUL-terminated when non-null.
            let raw = unsafe { libc::getenv(name.as_ptr()) };
            let on = !raw.is_null() && unsafe { std::ffi::CStr::from_ptr(raw) }.to_bytes() == b"1";
            slot.store(if on { 1 } else { 2 }, Relaxed);
            on
        }
    }
}

/// Whether `VICTORY_TABLE_FILL_STATS=1` is set (off by default).
pub fn stats_enabled() -> bool {
    env_is_one(c"VICTORY_TABLE_FILL_STATS", &STATS_STATE)
}

/// Whether `VICTORY_FAST_TABLE_FILL=1` is set and the CPU supports AVX2 + BMI1 (off by default).
pub fn fast_enabled() -> bool {
    env_is_one(c"VICTORY_FAST_TABLE_FILL", &FAST_STATE) && cpu_supported()
}

/// Runtime ISA check required by the fast replacement; falls back to the original otherwise.
pub fn cpu_supported() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1")
}

/// Configures the target image base and host note callback used by the Win64 trampolines.
pub fn configure(base: usize, note: Note) {
    BASE.store(base, Relaxed);
    NOTE_FN.store(note as usize, Relaxed);
}

/// Returns the `table_fill_fast.*` counters for diagnostics dumps.
pub fn fields(out: &mut Vec<(String, u64)>) {
    for (k, v) in [
        ("table_fill_fast.calls", CALLS.load(Relaxed)),
        ("table_fill_fast.l1_iters", L1_ITERS.load(Relaxed)),
        ("table_fill_fast.l2_iters", L2_ITERS.load(Relaxed)),
        ("table_fill_fast.l3_iters", L3_ITERS.load(Relaxed)),
        ("table_fill_fast.dirty_hits", DIRTY_HITS.load(Relaxed)),
        ("table_fill_fast.null_defaults", NULL_DEFAULTS.load(Relaxed)),
    ] {
        out.push((k.to_string(), v));
    }
}

#[cold]
fn flush_stats(s: LocalStats) {
    let calls = CALLS.fetch_add(s.calls, Relaxed) + s.calls;
    let l1 = L1_ITERS.fetch_add(s.l1, Relaxed) + s.l1;
    let l2 = L2_ITERS.fetch_add(s.l2, Relaxed) + s.l2;
    let l3 = L3_ITERS.fetch_add(s.l3, Relaxed) + s.l3;
    let dirty = DIRTY_HITS.fetch_add(s.dirty, Relaxed) + s.dirty;
    let null_def = NULL_DEFAULTS.fetch_add(s.null_def, Relaxed) + s.null_def;
    let prev = calls - s.calls;
    if prev / REPORT_EVERY != calls / REPORT_EVERY {
        let total = (l1 + l2 + l3).max(1) as f64;
        let denom = calls.max(1) as f64;
        tracing::info!(
            calls,
            l1_avg = format_args!("{:.2}", l1 as f64 / denom),
            l2_avg = format_args!("{:.2}", l2 as f64 / denom),
            l3_avg = format_args!("{:.2}", l3 as f64 / denom),
            dirty_pct = format_args!("{:.2}", dirty as f64 * 100.0 / total),
            null_def_pct = format_args!("{:.2}", null_def as f64 * 100.0 / total),
            "table_fill stats"
        );
    }
}

#[inline]
fn record_local(l1: u64, l2: u64, l3: u64, dirty: u64, null_def: u64) {
    LOCAL.with(|cell| {
        let mut s = cell.get();
        s.calls += 1;
        s.l1 += l1;
        s.l2 += l2;
        s.l3 += l3;
        s.dirty += dirty;
        s.null_def += null_def;
        if s.calls >= STATS_BATCH {
            flush_stats(s);
            cell.set(LocalStats::default());
        } else {
            cell.set(s);
        }
    });
}

#[inline]
unsafe fn call_note(block: u64, layout: u64, table: u64) {
    let ptr = NOTE_FN.load(Relaxed);
    if ptr != 0 {
        // SAFETY: stored by `configure` from a valid `Note` function pointer.
        let note: Note = unsafe { std::mem::transmute(ptr) };
        note(block, layout, table);
    }
}

/// Read-only incoming stats snapshot (used when `VICTORY_TABLE_FILL_STATS=1` without fast fill).
///
/// # Safety
/// `block` and `layout` must be valid for the title fill call.
pub unsafe fn sample_incoming(base: usize, spec: &Spec, block: u64, layout: u64) {
    let l = layout as *const u8;
    // SAFETY: caller guarantees valid `layout` and `block` pointers.
    let (n1, n2, n3) = unsafe { (*l.add(0xb) as usize, *l.add(0xd) as usize, *l.add(0xf) as usize) };
    let cmds = unsafe { l.add(0x18) } as *const u32;
    let b = block as usize;
    let mut dirty = 0u64;
    let mut null_def = 0u64;
    for i in 0..n1 {
        let cmd = unsafe { *cmds.add(i) };
        let slot = (cmd & 0x7ff) as usize;
        let is_dirty = unsafe { *((b - spec.l1_dirty_sub) as *const u16).add(slot) } != 0;
        if is_dirty {
            dirty += 1;
        } else if unsafe { *((b - spec.l1_obj_sub) as *const u64).add(slot) } == 0 {
            null_def += 1;
        }
    }
    for i in 0..n2 {
        let cmd = unsafe { *cmds.add(n1 + i) };
        let slot = (cmd & 0x7ff) as usize;
        if unsafe { *((b - spec.l2_obj_sub) as *const u64).add(slot) } == 0 {
            null_def += 1;
        }
    }
    for i in 0..n3 {
        let cmd = unsafe { *cmds.add(n1 + n2 + i) };
        let slot = (cmd & 0x7ff) as usize;
        let is_dirty = unsafe { *((b - spec.l3_dirty_sub) as *const u16).add(slot) } != 0;
        if is_dirty {
            dirty += 1;
        } else if unsafe { *((b - spec.l3_obj_sub) as *const u64).add(slot) } == 0 {
            null_def += 1;
        }
    }
    let _ = base;
    record_local(n1 as u64, n2 as u64, n3 as u64, dirty, null_def);
}

#[inline(always)]
fn default_index(cmd: u32) -> usize {
    if (cmd as i16) < 0 {
        4
    } else {
        ((cmd >> 12) & 0x3) as usize
    }
}

/// Scalar reference implementation matching `0x4d9efd0` and `0x4eec8e0` exactly.
///
/// # Safety
/// `base`, `block`, `layout`, and `table` must be valid for the duration of the call.
pub unsafe fn fill_scalar(base: usize, spec: &Spec, block: u64, layout: u64, table: u64) {
    let l = layout as *const u8;
    // SAFETY: caller guarantees valid title structures.
    let (n1, n2, n3) = unsafe { (*l.add(0xb) as usize, *l.add(0xd) as usize, *l.add(0xf) as usize) };
    let mut cmds = unsafe { l.add(0x18) } as *const u32;
    let b = block as usize;
    let ctx = (b - spec.ctx_sub) as u64;
    let dst_base = table as *mut u8;

    let l1_dirty = (b - spec.l1_dirty_sub) as *mut u16;
    let l1_obj = (b - spec.l1_obj_sub) as *mut u64;
    let l1_cb: DirtyCb = unsafe { std::mem::transmute(base + spec.l1_cb_rva) };
    let l1_def = (base + spec.l1_default_rva) as *const u64;
    for i in 0..n1 {
        let cmd = unsafe { *cmds.add(i) };
        let slot = (cmd & 0x7ff) as usize;
        let mut obj = unsafe { *l1_obj.add(slot) };
        let bytes = unsafe { *l1_dirty.add(slot) };
        if bytes != 0 {
            unsafe { *l1_dirty.add(slot) = 0 };
            obj = l1_cb(ctx, slot as u64, obj, u64::from(bytes));
            unsafe { *l1_obj.add(slot) = obj };
        }
        let desc_ptr = if obj != 0 {
            unsafe { *((obj as usize + 0x18) as *const *const u8) }
        } else {
            unsafe { *l1_def.add(default_index(cmd)) as *const u8 }
        };
        let off = ((cmd >> 11) & 0x7fe0) as usize;
        unsafe { std::ptr::copy_nonoverlapping(desc_ptr, dst_base.add(off), 32) };
    }
    cmds = unsafe { cmds.add(n1) };

    let l2_obj = (b - spec.l2_obj_sub) as *const u64;
    let l2_def = (base + spec.l2_default_rva) as *const u64;
    for i in 0..n2 {
        let cmd = unsafe { *cmds.add(i) };
        let slot = (cmd & 0x7ff) as usize;
        let obj = unsafe { *l2_obj.add(slot) };
        let desc_ptr = if obj != 0 {
            unsafe { *((obj as usize + 0x18) as *const *const u8) }
        } else {
            unsafe { *l2_def.add(default_index(cmd)) as *const u8 }
        };
        let off = ((cmd >> 11) & 0x7fe0) as usize;
        unsafe { std::ptr::copy_nonoverlapping(desc_ptr, dst_base.add(off), 32) };
    }
    cmds = unsafe { cmds.add(n2) };

    let l3_dirty = (b - spec.l3_dirty_sub) as *mut u16;
    let l3_obj = (b - spec.l3_obj_sub) as *mut u64;
    let l3_cb: DirtyCb = unsafe { std::mem::transmute(base + spec.l3_cb_rva) };
    let l3_def = (base + spec.l3_default_rva) as *const u64;
    for i in 0..n3 {
        let cmd = unsafe { *cmds.add(i) };
        let slot = (cmd & 0x7ff) as usize;
        let mut obj = unsafe { *l3_obj.add(slot) };
        let bytes = unsafe { *l3_dirty.add(slot) };
        if bytes != 0 {
            unsafe { *l3_dirty.add(slot) = 0 };
            obj = l3_cb(ctx, slot as u64, obj, u64::from(bytes));
            unsafe { *l3_obj.add(slot) = obj };
        }
        let desc_ptr = if obj != 0 {
            unsafe { *((obj as usize + 0x38) as *const *const u8) }
        } else {
            unsafe { *l3_def as *const u8 }
        };
        let off = ((cmd >> 11) & 0x7fe0) as usize;
        unsafe { std::ptr::copy_nonoverlapping(desc_ptr, dst_base.add(off), 32) };
    }
}

/// Software-pipelined AVX2 implementation of `0x4d9efd0` and `0x4eec8e0`.
///
/// Uses `prefetcht0` ahead on `obj[]` (12 iters), `obj + field_off` (6 iters, only when
/// `dirty == 0 && obj != 0` so stale dirty pointers are never dereferenced), and `table + off`
/// (4 iters). All dirty callbacks, `dirty = 0` clears, `obj` stores, and 32-byte writes execute
/// in strict sequential order `0..n`.
///
/// # Safety
/// Requires AVX2 + BMI1 (`cpu_supported()`), and valid `base`, `block`, `layout`, `table`.
#[target_feature(enable = "avx2", enable = "bmi1")]
pub unsafe fn fill_avx2(base: usize, spec: &Spec, block: u64, layout: u64, table: u64, stats: bool) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch, _mm256_loadu_si256, _mm256_storeu_si256};

    const AHEAD_OBJ: usize = 12;
    const AHEAD_PTR: usize = 6;
    const AHEAD_DST: usize = 4;

    let l = layout as *const u8;
    let (n1, n2, n3) = unsafe { (*l.add(0xb) as usize, *l.add(0xd) as usize, *l.add(0xf) as usize) };
    let mut cmds = unsafe { l.add(0x18) } as *const u32;
    let b = block as usize;
    let ctx = (b - spec.ctx_sub) as u64;
    let dst_base = table as *mut u8;
    let mut dirty_hits = 0u64;
    let mut null_defs = 0u64;

    // Loop 1: dirty-checked SRVs/CBVs/UAVs (`+0x18`, indexed default table).
    if n1 != 0 {
        let dirty_arr = (b - spec.l1_dirty_sub) as *mut u16;
        let obj_arr = (b - spec.l1_obj_sub) as *mut u64;
        let cb: DirtyCb = unsafe { std::mem::transmute(base + spec.l1_cb_rva) };
        let def_tbl = (base + spec.l1_default_rva) as *const u64;
        for i in 0..n1 {
            if i + AHEAD_OBJ < n1 {
                let s = (unsafe { *cmds.add(i + AHEAD_OBJ) } & 0x7ff) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(obj_arr.add(s) as *const i8) };
                unsafe { _mm_prefetch::<_MM_HINT_T0>(dirty_arr.add(s) as *const i8) };
            }
            if i + AHEAD_PTR < n1 {
                let s = (unsafe { *cmds.add(i + AHEAD_PTR) } & 0x7ff) as usize;
                if unsafe { *dirty_arr.add(s) } == 0 {
                    let p = unsafe { *obj_arr.add(s) };
                    if p != 0 {
                        _mm_prefetch::<_MM_HINT_T0>((p as usize + 0x18) as *const i8);
                    }
                }
            }
            if i + AHEAD_DST < n1 {
                let off = ((unsafe { *cmds.add(i + AHEAD_DST) } >> 11) & 0x7fe0) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(dst_base.add(off) as *const i8) };
            }
            let cmd = unsafe { *cmds.add(i) };
            let slot = (cmd & 0x7ff) as usize;
            let mut obj = unsafe { *obj_arr.add(slot) };
            let bytes = unsafe { *dirty_arr.add(slot) };
            if bytes != 0 {
                dirty_hits += 1;
                unsafe { *dirty_arr.add(slot) = 0 };
                obj = cb(ctx, slot as u64, obj, u64::from(bytes));
                unsafe { *obj_arr.add(slot) = obj };
            }
            let desc_ptr = if obj != 0 {
                unsafe { *((obj as usize + 0x18) as *const *const u8) }
            } else {
                null_defs += 1;
                unsafe { *def_tbl.add(default_index(cmd)) as *const u8 }
            };
            let off = ((cmd >> 11) & 0x7fe0) as usize;
            let v = unsafe { _mm256_loadu_si256(desc_ptr.cast()) };
            unsafe { _mm256_storeu_si256(dst_base.add(off).cast(), v) };
        }
        cmds = unsafe { cmds.add(n1) };
    }

    // Loop 2: non-dirty descriptors (`+0x18`, indexed default table).
    if n2 != 0 {
        let obj_arr = (b - spec.l2_obj_sub) as *const u64;
        let def_tbl = (base + spec.l2_default_rva) as *const u64;
        for i in 0..n2 {
            if i + AHEAD_OBJ < n2 {
                let s = (unsafe { *cmds.add(i + AHEAD_OBJ) } & 0x7ff) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(obj_arr.add(s) as *const i8) };
            }
            if i + AHEAD_PTR < n2 {
                let s = (unsafe { *cmds.add(i + AHEAD_PTR) } & 0x7ff) as usize;
                let p = unsafe { *obj_arr.add(s) };
                if p != 0 {
                    _mm_prefetch::<_MM_HINT_T0>((p as usize + 0x18) as *const i8);
                }
            }
            if i + AHEAD_DST < n2 {
                let off = ((unsafe { *cmds.add(i + AHEAD_DST) } >> 11) & 0x7fe0) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(dst_base.add(off) as *const i8) };
            }
            let cmd = unsafe { *cmds.add(i) };
            let slot = (cmd & 0x7ff) as usize;
            let obj = unsafe { *obj_arr.add(slot) };
            let desc_ptr = if obj != 0 {
                unsafe { *((obj as usize + 0x18) as *const *const u8) }
            } else {
                null_defs += 1;
                unsafe { *def_tbl.add(default_index(cmd)) as *const u8 }
            };
            let off = ((cmd >> 11) & 0x7fe0) as usize;
            let v = unsafe { _mm256_loadu_si256(desc_ptr.cast()) };
            unsafe { _mm256_storeu_si256(dst_base.add(off).cast(), v) };
        }
        cmds = unsafe { cmds.add(n2) };
    }

    // Loop 3: dirty-checked secondary descriptors (`+0x38`, single default slot).
    if n3 != 0 {
        let dirty_arr = (b - spec.l3_dirty_sub) as *mut u16;
        let obj_arr = (b - spec.l3_obj_sub) as *mut u64;
        let cb: DirtyCb = unsafe { std::mem::transmute(base + spec.l3_cb_rva) };
        let def_ptr = (base + spec.l3_default_rva) as *const u64;
        for i in 0..n3 {
            if i + AHEAD_OBJ < n3 {
                let s = (unsafe { *cmds.add(i + AHEAD_OBJ) } & 0x7ff) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(obj_arr.add(s) as *const i8) };
                unsafe { _mm_prefetch::<_MM_HINT_T0>(dirty_arr.add(s) as *const i8) };
            }
            if i + AHEAD_PTR < n3 {
                let s = (unsafe { *cmds.add(i + AHEAD_PTR) } & 0x7ff) as usize;
                if unsafe { *dirty_arr.add(s) } == 0 {
                    let p = unsafe { *obj_arr.add(s) };
                    if p != 0 {
                        _mm_prefetch::<_MM_HINT_T0>((p as usize + 0x38) as *const i8);
                    }
                }
            }
            if i + AHEAD_DST < n3 {
                let off = ((unsafe { *cmds.add(i + AHEAD_DST) } >> 11) & 0x7fe0) as usize;
                unsafe { _mm_prefetch::<_MM_HINT_T0>(dst_base.add(off) as *const i8) };
            }
            let cmd = unsafe { *cmds.add(i) };
            let slot = (cmd & 0x7ff) as usize;
            let mut obj = unsafe { *obj_arr.add(slot) };
            let bytes = unsafe { *dirty_arr.add(slot) };
            if bytes != 0 {
                dirty_hits += 1;
                unsafe { *dirty_arr.add(slot) = 0 };
                obj = cb(ctx, slot as u64, obj, u64::from(bytes));
                unsafe { *obj_arr.add(slot) = obj };
            }
            let desc_ptr = if obj != 0 {
                unsafe { *((obj as usize + 0x38) as *const *const u8) }
            } else {
                null_defs += 1;
                unsafe { *def_ptr as *const u8 }
            };
            let off = ((cmd >> 11) & 0x7fe0) as usize;
            let v = unsafe { _mm256_loadu_si256(desc_ptr.cast()) };
            unsafe { _mm256_storeu_si256(dst_base.add(off).cast(), v) };
        }
    }

    if stats {
        record_local(n1 as u64, n2 as u64, n3 as u64, dirty_hits, null_defs);
    }
}

pub extern "win64" fn stats_note_gfx(block: u64, layout: u64, table: u64) {
    let base = BASE.load(Relaxed);
    // SAFETY: invoked from the title's graphics fill prologue stub.
    unsafe {
        call_note(block, layout, table);
        sample_incoming(base, &GFX_SPEC, block, layout);
    }
}

pub extern "win64" fn stats_note_cctx(block: u64, layout: u64, table: u64) {
    let base = BASE.load(Relaxed);
    // SAFETY: invoked from the title's async compute fill prologue stub.
    unsafe {
        call_note(block, layout, table);
        sample_incoming(base, &CCTX_SPEC, block, layout);
    }
}

pub extern "win64" fn fast_entry_gfx(block: u64, layout: u64, table: u64) {
    let base = BASE.load(Relaxed);
    let stats = stats_enabled();
    // SAFETY: only installed when `cpu_supported()` returned true.
    unsafe {
        call_note(block, layout, table);
        fill_avx2(base, &GFX_SPEC, block, layout, table, stats);
    }
}

pub extern "win64" fn fast_entry_cctx(block: u64, layout: u64, table: u64) {
    let base = BASE.load(Relaxed);
    let stats = stats_enabled();
    // SAFETY: only installed when `cpu_supported()` returned true.
    unsafe {
        call_note(block, layout, table);
        fill_avx2(base, &CCTX_SPEC, block, layout, table, stats);
    }
}

/// Returns the matching replacement entrypoint when `VICTORY_FAST_TABLE_FILL=1`.
pub fn fast_entry_for(rva: usize) -> Option<Note> {
    if rva == GFX_SPEC.rva {
        Some(fast_entry_gfx)
    } else if rva == CCTX_SPEC.rva {
        Some(fast_entry_cctx)
    } else {
        None
    }
}

/// Returns the matching stats-sampling note wrapper when `VICTORY_TABLE_FILL_STATS=1`.
pub fn stats_note_for(rva: usize) -> Option<Note> {
    if rva == GFX_SPEC.rva {
        Some(stats_note_gfx)
    } else if rva == CCTX_SPEC.rva {
        Some(stats_note_cctx)
    } else {
        None
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
#[path = "table_fill_fast_tests.rs"]
mod tests;
