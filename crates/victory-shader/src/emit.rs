//! The translator's settings, for the cache key and for a test.
//!
//! This was `victory-shader`'s `emit` module — the DXIL emitter — until
//! `victory-spirv-emit` replaced it. What outlives the emitter is the part
//! that was never about *how* a shader is encoded: the switches the
//! translator reads, and `binding`'s model of what a translated shader binds.
//!
//! The split exists because of the dependency direction: `victory-spirv-emit`
//! depends on this crate (it translates `ir`, `structure`, `resource` and `io`
//! from here), so [`HostShader`](../victory_spirv_emit/struct.HostShader.html)
//! and `translate` live there — they hold the module. The switches live here
//! because a translation is cached by a key that must include every switch the
//! translator read, and the cache is not the emitter's business.
//!
//! Nothing here encodes anything, so nothing here is backend-specific.

pub use crate::binding::{ROOT_CBV_SPACE, SAMPLER_SPACE, StaticSampler, USER_DATA_SPACE, UserData};

/// The default bound on an analysis loop, overridable with `VICTORY_LOOP_LIMIT`.
pub const DEFAULT_LOOP_LIMIT: u32 = 65_535;

/// Where a title's root parameters are handed over: the first dword.
pub const USER_MEMORY_BASE: u32 = 0;

/// The dword a mesh program reads its dispatch thread count from.
pub const USER_DISPATCH_THREADS_X: u32 = 0;

/// Where a pipeline's root address is handed over.
pub const USER_ROOT_ADDRESS: u32 = 1;

/// Where a view's address is handed over.
pub const USER_VIEW_ADDRESS: u32 = 2;

/// Where a view's index bias is handed over.
pub const USER_VIEW_BIAS: u32 = 3;

/// The pixel mask's dword, for a stage that has one.
pub const USER_PIXEL_MASK: u32 = 4;

/// A view of a signed integer format.
pub const VIEW_SIGNED: u32 = 1;

/// A view of an unsigned integer format.
pub const VIEW_INTEGER: u32 = 2;

/// The slot (of the 64 in a parameter slice) that carries the base of the
/// resource descriptor heap, which the root signature gives no slot of its own.
pub const RESOURCE_HEAP_SLOT: u32 = 60;

/// The slot that carries the base of the sampler descriptor heap (`VICTORY_SAMPLER_HEAP`). The
/// layout calls it root slot 0, which is the title's first table.
pub const SAMPLER_HEAP_SLOT: u32 = 55;

/// `VICTORY_SAMPLER_HEAP` (default on since 2026-12-26, keyed): a `SamplerHeap` root parameter is read from
/// [`SAMPLER_HEAP_SLOT`], where the host publishes the heap `SetDescriptorHeaps` named. `=0`: the
/// parameter's own slot, so samplers are read out of the descriptor table there. Shader and host
/// must agree.
///
/// A list with no sampler heap leaves the slot 0, and only the pointer guard makes a read through 0
/// the console's zero: without one it faults the card. So the switch has no effect (the parameter's
/// own slot, as before it) with `VICTORY_PTR_CHECK=0` or a guard that admits everything.
pub fn sampler_heap() -> bool {
    sampler_heap_in(|k| std::env::var(k).ok())
}

/// [`sampler_heap`] of the environment `var` answers for (a replay asks for the capture's).
pub fn sampler_heap_in(var: impl Fn(&str) -> Option<String>) -> bool {
    !var("VICTORY_SAMPLER_HEAP").is_some_and(|v| v.trim() == "0")
        && !var("VICTORY_PTR_CHECK").is_some_and(|v| v.is_empty() || v == "0")
        && var("VICTORY_PTR_FORM").as_deref() != Some("stub")
}

/// First block slot of the descriptor-heap table indices (`VICTORY_DESC_HEAP`):
/// `block[TABLE_INDEX_BASE + root slot]` is the heap index, in descriptors, of
/// the table root argument `root slot` points to (root slots 0..=20).
pub const TABLE_INDEX_BASE: u32 = 32;

/// The sampler heap index of immediate sampler 0 (`VICTORY_DESC_HEAP`); sampler
/// `n` of a translation is `IMMEDIATE_SAMPLER_BASE + n` unless the pipeline
/// specializes constant `SpecId n`.
pub const IMMEDIATE_SAMPLER_BASE: u32 = 2048;

/// How many 32-byte resource descriptors a heap holds on the RTX 4090: the
/// 32 MiB user range minus the driver's 96,768 B reserve (G4). A table index
/// plus offset at or past it must never reach the heap.
pub const HEAP_USER_SLOTS: u32 = 1_045_552;

/// The sampler heap's descriptors (128 KiB minus 512 B reserved, 32 B each).
pub const SAMPLER_USER_SLOTS: u32 = 4_080;

/// Sampler heap slots below this hold literal S# (`desc_heap::sampler_slots`, probed from a
/// stateless first choice); from here up a run-time hash of the S# words picks
/// `SAMPLER_FIRST_HASHED + bucket % SAMPLER_HASHED_SLOTS` (shader and host agree).
pub const SAMPLER_FIRST_HASHED: u32 = 256;

/// Slots of the hashed range.
pub const SAMPLER_HASHED_SLOTS: u32 = SAMPLER_USER_SLOTS - SAMPLER_FIRST_HASHED;

/// The slot that carries the device address of `VICTORY_PTR_CHECK`'s
/// imported-range table, when the pointer guard is on.
///
/// A parameter-block slot because a console root argument already reaches the
/// shader through this block; slots 61-63 are the slice stamping's, which is
/// off unless `VICTORY_SLICE_STAMP=1`. The host writes this one only when the
/// pointer check is on: unset, it holds whatever the title left there, and the
/// guard's own null test refuses every access rather than dereferencing it.
pub const POINTER_CHECK_SLOT: u32 = 62;

/// `VICTORY_SPARSE_DIRECT`: the sparse window every shader address is folded
/// into. 2^39 bytes (512 GiB: the largest window the RTX 4090 binds, gate G7).
pub const SPARSE_WINDOW_BITS: u32 = 39;
/// The window's size in bytes.
pub const SPARSE_WINDOW_BYTES: u64 = 1 << SPARSE_WINDOW_BITS;
/// Never-bound virtual bytes after the window, so `folded base + u32 offset +
/// access width` stays inside the sparse buffer (reads 0, writes dropped): 4 GiB
/// of offset plus 1 MiB of width.
pub const SPARSE_PAD_BYTES: u64 = (4 << 30) + (1 << 20);
/// Byte offset in the guard header (the block `POINTER_CHECK_SLOT` names) of
/// the window's device address, one `u64`, written by the host.
pub const SPARSE_HEADER_BASE_AT: u32 = 24;

/// Title memory's slot in the view table: which table entry a translated
/// shader reads a title address through.
pub const SLOT_MEMORY: u32 = 0;

/// Where per-lane page faults are recorded.
pub const SLOT_FAULTS: u32 = 1;

/// Where a sampled texture's marks are recorded.
pub const SLOT_SAMPLED: u32 = 2;

/// Where two lanes' memory views meet.
pub const SLOT_MEET: u32 = 3;

/// The strides a view table entry is indexed by.
pub const SLOT_STRIDES: [u32; 4] = [1, 2, 4, 8];

/// How many strides [`SLOT_STRIDES`] has.
pub const SLOT_STRIDES_COUNT: u32 = SLOT_STRIDES.len() as u32;

/// The strides a descriptor table entry is indexed by.
pub const SLOT_TABLE_STRIDES: [u32; 4] = [1, 2, 4, 8];

/// Title memory page faults, as the debug slot counts them.
pub const MEMORY_FAULTS: u32 = 0;

/// Title memory pages, as the debug slot counts them.
pub const MEMORY_PAGES: u32 = 1;

/// Title memory that is read-only, as the debug slot marks it.
pub const MEMORY_READ_ONLY: u32 = 2;

/// Every environment switch the translator reads, comma separated.
///
/// This is the cache key's contract: a translation is keyed on the value of
/// each of these, so a module built under one setting is never served to a
/// run that asked for another. [`tests::every_switch_named_is_one_this_reads`]
/// keeps the list and the code in step.
pub const SWITCHES: &str = "VICTORY_LOOP_LIMIT,VICTORY_EARLY_DEPTH,VICTORY_GROUP_SYNC,VICTORY_SHADER_OPT,VICTORY_BVH_NO_HIT,VICTORY_BVH_RAY_QUERY,VICTORY_RAYTRACING,VICTORY_SAMPLED_MARKS,VICTORY_VIEW_HEAP_LIMIT,VICTORY_RAW_VIEWS,VICTORY_ROBUST_NULL_DESCRIPTOR,VICTORY_ROBUST_BUFFER_ACCESS,VICTORY_REGISTER_ADDRESS,VICTORY_ADDRESS_PHI,VICTORY_MESH_FALLBACK,VICTORY_F16";

// The program being translated, per thread: one slot, so [`with_program`]
// and [`program`] see the same one (a function-local `static` would give
// each its own, which is a mistake this module made once). Per thread
// because pipelines are translated on several at once, and a probe that
// names one program (`VICTORY_FRAGMENT_TEST_ONLY`) must not read another's.
thread_local! {
    static PROGRAM: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Runs `f` with `hash` as the program being translated, for a trace.
///
/// The slot is cleared afterwards whether `f` panicked or not: a trace that
/// named one program forever would be worse than no trace.
pub fn with_program<T>(hash: &str, f: impl FnOnce() -> T) -> T {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            PROGRAM.with_borrow_mut(String::clear);
        }
    }
    PROGRAM.with_borrow_mut(|held| hash.clone_into(held));
    let _clear = Clear;
    f()
}

/// The program being translated, if [`with_program`] named one.
pub fn program() -> String {
    PROGRAM.with_borrow(Clone::clone)
}

/// A switch that is **on unless set to `0`**: unset is on, `0` is off, and
/// anything else is on.
///
/// The repository's switch rule is that a new path is off until it is
/// measured; once it *is* measured on the whole pack, this is how it becomes
/// the default without losing the off, which the readers' tests and a
/// comparison run still need.
fn on_unless_zero(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| v != "0")
}

/// Reads a switch as a number, `default` when it is unset or unparseable.
fn number(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Reads a switch as a boolean: `1` is on.
fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

fn cached_flag(state: &std::sync::atomic::AtomicU8, name: &str) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match state.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = flag(name);
            state.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn cached_number(
    state: &std::sync::atomic::AtomicU8,
    val: &std::sync::atomic::AtomicU32,
    name: &str,
    default: u32,
) -> u32 {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    if state.load(Acquire) == 0 {
        let n = number(name, default);
        val.store(n, Relaxed);
        state.store(1, Release);
        return n;
    }
    val.load(Relaxed)
}

/// The bound on an analysis loop.
pub fn loop_limit() -> u32 {
    number("VICTORY_LOOP_LIMIT", DEFAULT_LOOP_LIMIT)
}

/// How many views the view heap holds: a caller's override, else the switch.
#[inline]
pub fn view_heap_limit() -> u32 {
    let over = VIEW_HEAP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if over != 0 {
        return over;
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static VAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    cached_number(&STATE, &VAL, "VICTORY_VIEW_HEAP_LIMIT", 65_536)
}

/// Sets the view heap's limit, or `0` to go back to the switch.
pub fn set_view_heap_limit(limit: u32) {
    VIEW_HEAP_OVERRIDE.store(limit, std::sync::atomic::Ordering::Relaxed);
}

/// A caller's override of [`view_heap_limit`], `0` for none.
static VIEW_HEAP_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether the host's shaders run on AMD RDNA hardware.
///
/// It decides the float behaviour a translated shader may assume, which is
/// why it is part of the cache key rather than a runtime detail.
#[inline]
pub fn host_rdna() -> bool {
    HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tells the translator the host is RDNA.
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether early depth is on (`VICTORY_EARLY_DEPTH`, on unless `=0`).
pub fn early_depth() -> bool {
    on_unless_zero("VICTORY_EARLY_DEPTH")
}

/// The barrier a group sync writes.
#[inline]
pub fn group_sync() -> u8 {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static VAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    cached_number(&STATE, &VAL, "VICTORY_GROUP_SYNC", 0) as u8
}

/// The shader optimisation level.
#[inline]
pub fn shader_opt() -> u32 {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static VAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    cached_number(&STATE, &VAL, "VICTORY_SHADER_OPT", u32::MAX)
}

/// Whether a ray that misses on purpose reports a hit.
#[inline]
pub fn bvh_no_hit() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    cached_flag(&STATE, "VICTORY_BVH_NO_HIT")
}

/// Whether the console's node test is lowered to a Vulkan ray query instead of
/// the miss. Default ON when ray tracing is enabled (and device supports
/// `VK_KHR_ray_query`); `VICTORY_BVH_RAY_QUERY=0` or `VICTORY_RAYTRACING=off`
/// disables it. Changes the emitted module, so both are in the cache key.
pub fn bvh_ray_query() -> bool {
    let off = |name: &str| {
        std::env::var(name).is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
    };
    !(off("VICTORY_BVH_RAY_QUERY") || off("VICTORY_RAYTRACING"))
}

/// Whether modules are written for the Vulkan memory model where the device has it
/// (`victory-spirv-emit/src/vk_memory.rs`). Off unless asked for; in both cache keys.
pub fn vk_memory_model() -> bool {
    flag("VICTORY_VK_MEMORY_MODEL")
}

/// Whether an address the program computes in a register is carried as one
/// ([`crate::resource::REGISTER`]) instead of being refused.
///
/// The title's BVH traversal reads its node tree by a raw 40-bit address
/// computed in a register, which is legal on the console and is the whole
/// design (`docs/fork-ray-tracing.md`, "Title memory by raw address from
/// shaders"). **On by default**: with it and the node test, 56 of the pack's 64
/// ray-tracing programs translate and `spirv-val` accepts every one, and the
/// pack's refusals fall from 373 to 269 with no reason appearing that was not
/// already there. `VICTORY_REGISTER_ADDRESS=0` restores the refusal.
///
/// It decides what the resource tracker accepts, so it is in the cache key.
pub fn register_address() -> bool {
    on_unless_zero("VICTORY_REGISTER_ADDRESS")
}

/// Whether an address whose low dword is a phi join is carried as one the
/// program computes in registers ([`crate::resource::REGISTER`]) instead of
/// being refused as "an address from a phi".
///
/// The tracker keeps one value per place, so a base control flow picks per edge
/// is a phi it had no room for. The register file already holds the join -- the
/// edge that ran wrote it -- and a phi whose every edge is a computed dword is
/// that address, so the emitter lowers it exactly as it lowers any other
/// register address. **On by default**: measured on the whole pack it takes
/// `an address from a phi` from 28 to 4 and the pack from 308 refusals to 284,
/// with no reason appearing that was not already there.
/// `VICTORY_ADDRESS_PHI=0` restores the refusal. It decides what the tracker
/// accepts, so it is in the cache key.
pub fn address_phi() -> bool {
    on_unless_zero("VICTORY_ADDRESS_PHI")
}

/// Whether per-lane marks are recorded for a sampled texture. It costs a
/// store per sample, so it is off unless asked for.
#[inline]
pub fn sampled_marks_on() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    cached_flag(&STATE, "VICTORY_SAMPLED_MARKS")
}

/// The switches' values, as a cache key records them: the loop limit, the
/// view heap's limit, where raw views start, whether the host is RDNA, which
/// of the console's memory rules the *driver* carries, and the host's maximum
/// wave width.
///
/// The last three are here because they change the emitted code: a module that
/// clamps its raw offsets is not the module a device with
/// `robustBufferAccess2` wants, and a 64-lane module must not be served to a
/// 32-lane host (PLAN §24 R7).
pub fn host_settings() -> [u32; 7] {
    [
        loop_limit(),
        view_heap_limit(),
        raw_views(),
        u32::from(host_rdna()),
        u32::from(robust_null_descriptor()),
        u32::from(robust_buffer_access()),
        host_max_wave(),
    ]
}

/// Whether the *device* already answers zero for an unbound descriptor, so
/// the emitter need not guard a fetch (`VK_EXT_robustness2`'s
/// `nullDescriptor`).
///
/// Off unless a backend says otherwise: a translation that assumes a rule the
/// device does not implement reads whatever the descriptor memory held.
pub fn robust_null_descriptor() -> bool {
    ROBUST_NULL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the *device* already clamps an access outside a buffer to zero, so
/// the emitter need not clamp a raw offset (`robustBufferAccess2`).
pub fn robust_buffer_access() -> bool {
    ROBUST_ACCESS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tells the translator which of the console's memory rules the device
/// carries ([`crate::emit::robust_null_descriptor`] and
/// [`robust_buffer_access`]).
///
/// A backend calls this once, from what it negotiated at device creation
/// (`victory_vulkan::robust::Clamps`). Both are off by default, which is the
/// safe translation: the emitter's own clamps are what a device with no
/// `VK_EXT_robustness2` needs.
pub fn set_robustness(null_descriptor: bool, buffer_access: bool) {
    ROBUST_NULL.store(null_descriptor, std::sync::atomic::Ordering::Relaxed);
    ROBUST_ACCESS.store(buffer_access, std::sync::atomic::Ordering::Relaxed);
}

static ROBUST_NULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ROBUST_ACCESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The largest byte offset a translated access may name when the emitter has
/// to clamp it itself: a title's buffers are smaller than this on every
/// machine this backend runs on, and a clamp the driver cannot elide is
/// cheaper than a fault.
pub const RAW_OFFSET_MAX: u32 = 0x7fff_ffff;

/// A console rectangle list completes its fourth vertex in a geometry stage
/// when the host has one; without it the CPU expands the list instead
/// (`victory-gpu`'s `primitive`).
pub fn rect_list_gs() -> bool {
    false
}

/// `VICTORY_SAMPLED_MARKS=1` (off by default): the dword a translated shader
/// marks when it reads a texture through a view-heap slot.
pub const SAMPLED_MARKS: u32 = 1;

/// Where the raw twins of the heap's views start, as a caller sets it.
pub fn set_raw_views(base: u32) {
    RAW_VIEWS.store(base, std::sync::atomic::Ordering::Relaxed);
}

/// Where the raw twins of the heap's views start.
#[inline]
pub fn raw_views() -> u32 {
    let set = RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed);
    if set != 0 {
        return set;
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static VAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    cached_number(&STATE, &VAL, "VICTORY_RAW_VIEWS", 0)
}

static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's maximum wave size, as a caller states it.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

/// The host GPU's `WaveLaneCountMax`; zero means "not stated".
///
/// A host that reports 32 lets a console wave64 compute program whose
/// cross-lane code stays inside 32-lane halves run in 32-lane waves, which is
/// faster — and is why the setting exists at all.
pub fn host_max_wave() -> u32 {
    HOST_WAVE_HERE.with(std::cell::Cell::get).unwrap_or_else(|| HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed))
}

/// `f` with this thread's host wave stated as `lanes`, whatever the process says:
/// a test translating one program for two widths at once (the whole-workgroup
/// differential runs a 32-lane and a 64-lane host side by side on many threads).
pub fn with_host_max_wave<T>(lanes: u32, f: impl FnOnce() -> T) -> T {
    let before = HOST_WAVE_HERE.with(|c| c.replace(Some(lanes)));
    let out = f();
    HOST_WAVE_HERE.with(|c| c.set(before));
    out
}

thread_local! {
    static HOST_WAVE_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// How many times a translated program's lanes met.
///
/// Zero: these were the DXIL emitter's own counters, and `victory-spirv-emit`
/// does not report them yet. Kept rather than removed because `victory-gpu`
/// logs it on every defragmentation, and "none" is a better log line than a
/// missing one. It is a statistic, not a decision, so it changes no
/// translation.
pub fn defrag_meet_sites() -> u32 {
    0
}

/// Shader LDS reads and writes that received their own half-meet, as a
/// `(reads, writes)` pair. Zero for the reason [`defrag_meet_sites`] gives.
pub fn defrag_lds_sites() -> (u32, u32) {
    (0, 0)
}

/// How many programs took each early-depth path, as `[tested, wrote, skipped]`.
/// Zero for the reason [`defrag_meet_sites`] gives.
pub fn early_depth_counts() -> [u64; 3] {
    [0, 0, 0]
}

/// Whether mesh shaders are linked at all. `false`, as
/// [`mesh_requires_link`].
pub fn mesh_link_enabled() -> bool {
    false
}

/// Links a mesh program's stages against the pixel program it feeds.
///
/// `Err`: linking was the DXIL emitter patching oversized mesh output
/// signatures into a new container, and a SPIR-V module states its interface
/// itself, so a pipeline is created from both stages with no patch. A caller
/// that asks is told so rather than handed unlinked bytes, because silently
/// returning those would make a pipeline that misses outputs.
pub fn link_mesh(_program: &[u8], _pixel: Option<&[u8]>) -> Result<Vec<u8>, String> {
    Err("a SPIR-V module needs no mesh link: its interface states its outputs".to_owned())
}

/// Links a pixel program with its vertex stage; `Err`, as [`link_mesh`].
pub fn link_pixel(_program: &[u8]) -> Result<Vec<u8>, String> {
    Err("a SPIR-V module needs no pixel link: its interface states its outputs".to_owned())
}

/// Whether this program must be linked before a pipeline can use it. `false`:
/// nothing in a SPIR-V module is deferred to a link step.
pub fn mesh_requires_link(_program: &[u8]) -> bool {
    false
}

/// Runs `f` (a translation) with pixel programs made for draws under the
/// console's sample mask.
///
/// Thread-local: a translation is per-thread, so the setting must not leak
/// into another thread's program.
pub fn with_pixel_mask<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PIXEL_MASK.set(self.0);
        }
    }
    let _restore = Restore(pixel_mask());
    PIXEL_MASK.set(on);
    f()
}

thread_local! {
    static PIXEL_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether pixel programs are being made for a masked draw.
pub fn pixel_mask() -> bool {
    PIXEL_MASK.get()
}


/// `VICTORY_MESH_FALLBACK=compute`: a mesh program is translated as a compute
/// shader that stores its exports into a scratch buffer, drawn afterwards by a
/// vertex-pulling vertex shader (`victory_spirv_emit::mesh_pull`), for GPUs
/// with no mesh stage. A caller states "the device has no mesh shaders" with
/// [`set_mesh_fallback_forced`]; a test or a tool asks for one thread with
/// [`with_mesh_fallback`]. Off by default; keyed in the caches only while on.
#[inline]
pub fn mesh_fallback() -> bool {
    MESH_FALLBACK_HERE.with(std::cell::Cell::get).unwrap_or_else(|| {
        if MESH_FALLBACK_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        match STATE.load(std::sync::atomic::Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let on = std::env::var("VICTORY_MESH_FALLBACK").is_ok_and(|v| v == "compute");
                STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                on
            }
        }
    })
}

/// The device has no mesh stage (or the caller wants the fallback): every mesh program from now on is the compute form.
pub fn set_mesh_fallback_forced(on: bool) {
    MESH_FALLBACK_FORCED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `f` with this thread's mesh fallback stated, whatever the process says.
pub fn with_mesh_fallback<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = MESH_FALLBACK_HERE.with(|c| c.replace(Some(on)));
    let out = f();
    MESH_FALLBACK_HERE.with(|c| c.set(before));
    out
}

thread_local! {
    static MESH_FALLBACK_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static F16_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

static MESH_FALLBACK_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static F16_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_F16=f32`: packed and scalar 16-bit float ALU is computed in 32-bit
/// float and rounded to half where a result is stored, instead of with the
/// `Float16` capability (Pascal runs f16 at 1/64 rate, and a host without
/// `shaderFloat16` cannot create the module). Forced with [`set_f16_f32_forced`].
#[inline]
pub fn f16_f32() -> bool {
    F16_HERE.with(std::cell::Cell::get).unwrap_or_else(|| {
        if F16_FORCED.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        match STATE.load(std::sync::atomic::Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let on = std::env::var("VICTORY_F16").is_ok_and(|v| v == "f32");
                STATE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                on
            }
        }
    })
}

/// The device has no (fast) `shaderFloat16`: lower f16 ALU to f32.
pub fn set_f16_f32_forced(on: bool) {
    F16_FORCED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `f` with this thread's f16 lowering stated.
pub fn with_f16_f32<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = F16_HERE.with(|c| c.replace(Some(on)));
    let out = f();
    F16_HERE.with(|c| c.set(before));
    out
}

/// `VICTORY_TEX_FEEDBACK=1`: byte offset in the pointer-guard header of the `u64` device address of the
/// sampled-slot bitmap (0 = none published: no mark). A translated `image_sample`/`image_load` sets bit
/// `slot & (SAMPLED_MARK_BITS - 1)` (the Set 1 slot it read from the stamped descriptor), after an
/// `OpAtomicLoad` shows it clear, so a hot texture costs one cached load per sample, not an atomic.
pub const HEADER_SAMPLED_AT: u32 = 32;

/// Bits of the sampled-slot bitmap: the Set 1 slot count (`victory_spirv_emit`'s `SAMPLED_COUNT`).
pub const SAMPLED_MARK_BITS: u32 = 262_144;

// Guard-header map (one u64 each): 16 = devmem write bitmap (`victory_devmem::bitmap::HEADER_BITMAP_AT`),
// 24 = sparse window base, 32 = sampled-slot bitmap. Two features once shared byte 24.
const _: () = assert!(SPARSE_HEADER_BASE_AT != HEADER_SAMPLED_AT && SPARSE_HEADER_BASE_AT != 16 && HEADER_SAMPLED_AT != 16);

/// `VICTORY_PTR_PAGEDIR=1`: byte offset in the pointer-guard header of the page directory's word, one `u64`:
/// the directory's device address (256-byte aligned) with flag bits in its low byte, [`PAGEDIR_PRESENT`] and
/// [`PAGEDIR_COMPLETE`]; 0 = no directory (every access takes the guard's exact table scan).
pub const PAGEDIR_HEADER_AT: u32 = 40;
/// Bit of the header word: a directory is published at the address in the word's high bits.
pub const PAGEDIR_PRESENT: u64 = 1 << 1;
/// Bit of the header word: no import reaches at or past `2^PAGEDIR_SPAN_BITS`, so an address there is
/// refused by the directory alone (no table scan).
pub const PAGEDIR_COMPLETE: u64 = 1;
/// Mask of the header word's flag byte (the directory is 256-byte aligned).
pub const PAGEDIR_FLAGS: u64 = 0xff;
/// A directory page: 64 KiB of device address space (`address >> PAGEDIR_PAGE_BITS`).
pub const PAGEDIR_PAGE_BITS: u32 = 16;
/// The directory covers device addresses below `2^PAGEDIR_SPAN_BITS` (1 TiB; the RTX 4090's sparse address
/// space and every buffer device address seen so far are below it). An address at or past it takes the table
/// scan unless the header says [`PAGEDIR_COMPLETE`].
pub const PAGEDIR_SPAN_BITS: u32 = 40;
/// Bits of state per page: [`PAGE_NONE`], [`PAGE_FULL`], [`PAGE_PARTIAL`].
pub const PAGEDIR_STATE_BITS: u32 = 2;
/// Pages per `u32` directory word.
pub const PAGEDIR_PAGES_PER_WORD: u32 = 32 / PAGEDIR_STATE_BITS;
/// `u32` words of the directory: `2^(40-16) / 16` = 2^20, 4 MiB.
pub const PAGEDIR_WORDS: usize = 1 << (PAGEDIR_SPAN_BITS - PAGEDIR_PAGE_BITS - 4);
/// Page state: no import touches the page; an access there is refused (the console's zero / a dropped store).
pub const PAGE_NONE: u32 = 0;
/// Page state: the whole page lies inside one merged import; an access wholly in the page is admitted.
pub const PAGE_FULL: u32 = 1;
/// Page state: an import edge lies inside the page; an access there takes the exact table scan.
pub const PAGE_PARTIAL: u32 = 2;

const _: () = assert!(
    PAGEDIR_HEADER_AT % 8 == 0
        && PAGEDIR_HEADER_AT != 16
        && PAGEDIR_HEADER_AT != SPARSE_HEADER_BASE_AT
        && PAGEDIR_HEADER_AT != HEADER_SAMPLED_AT
        && PAGEDIR_HEADER_AT + 8 <= 256
        && PAGEDIR_PAGES_PER_WORD == 16
);

/// `VICTORY_TITLE_ADDR=1`: bit of a stamped buffer address (slot `+16`) that says it is a *title* address
/// the shader translates, not a device address: `TITLE_ADDR_TAG | (title - TITLE_WINDOW_BASE)`.
pub const TITLE_ADDR_TAG: u64 = 1 << 63;
/// Guard-header offset of the title page table's device address (one `u64`, 0 = none: a tagged address
/// reads as unmapped).
pub const TITLE_PAGES_HEADER_AT: u32 = 48;
/// First title address the table covers. XMem places the title's arenas in `0x70_0000_0000..0x80_0000_0000`.
pub const TITLE_WINDOW_BASE: u64 = 0x70_0000_0000;
/// The table covers `2^36` bytes from the base (64 GiB); a title address outside is stamped as before.
pub const TITLE_SPAN_BITS: u32 = 36;
/// One entry maps `2^16` bytes (the XMem and VRAM-tile granule).
pub const TITLE_PAGE_BITS: u32 = 16;
/// An entry is the granule's device address shifted right by this, as a `u32` (0 = unmapped): one aligned
/// word, so a shader never reads a half-written entry.
pub const TITLE_ENTRY_SHIFT: u32 = 12;

const _: () = assert!(
    TITLE_PAGES_HEADER_AT % 8 == 0
        && TITLE_PAGES_HEADER_AT > PAGEDIR_HEADER_AT
        && TITLE_PAGES_HEADER_AT + 8 <= 256
        && TITLE_WINDOW_BASE.is_multiple_of(1 << TITLE_PAGE_BITS)
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The cache key names every switch, so a switch cannot be added to the
    /// code and forgotten by the key — which would serve a module built under
    /// one setting to a run that asked for another.
    #[test]
    fn every_switch_named_is_one_this_reads() {
        let source = include_str!("emit.rs");
        for name in SWITCHES.split(',').filter(|s| !s.is_empty()) {
            assert!(name.starts_with("VICTORY_"), "{name} is not a switch");
            assert!(
                source.contains(name),
                "{name} is in SWITCHES but never read"
            );
        }
    }

    #[test]
    fn the_off_by_default_switches_are_off() {
        assert!(!sampled_marks_on());
        assert!(early_depth());
        assert!(!bvh_no_hit());
        assert!(bvh_ray_query());
        assert!(
            register_address(),
            "a register address is carried by default"
        );
        assert!(!host_rdna());
        assert!(!rect_list_gs());
    }

    #[test]
    fn the_defaults_are_what_a_key_records() {
        assert_eq!(loop_limit(), DEFAULT_LOOP_LIMIT);
        assert_eq!(host_settings().len(), 7);
        assert_eq!(SLOT_STRIDES_COUNT, 4);
    }

    #[test]
    fn host_max_wave_is_keyed() {
        let before = host_settings();
        set_host_max_wave(32);
        assert_eq!(host_max_wave(), 32);
        let wave32 = host_settings();
        assert_ne!(wave32[6], before[6], "wave width changes the cache key");
        set_host_max_wave(0);
        assert_eq!(host_settings(), before);
    }

    /// An override has to be a real override: a `OnceLock` cannot be re-read,
    /// so a test that needs two limits would otherwise depend on run order.
    #[test]
    fn a_view_heap_override_wins_and_gives_way() {
        let before = view_heap_limit();
        set_view_heap_limit(1234);
        assert_eq!(view_heap_limit(), 1234);
        set_view_heap_limit(0);
        assert_eq!(view_heap_limit(), before);
    }

    /// Robustness is off unless a backend says otherwise, and saying so is
    /// what the cache key records — a device that carries the rules must not
    /// be served a module that clamps by hand.
    #[test]
    fn robustness_is_the_devices_answer_and_is_keyed() {
        let before = host_settings();
        assert!(!robust_null_descriptor());
        assert!(!robust_buffer_access());
        set_robustness(true, true);
        assert!(robust_null_descriptor());
        assert!(robust_buffer_access());
        let robust = host_settings();
        assert_ne!(&robust[4..], &before[4..], "the key follows the device");
        set_robustness(false, false);
        assert_eq!(host_settings(), before);
        // One rule and not the other is a real state: a driver can offer
        // `nullDescriptor` and no `robustBufferAccess2`.
        set_robustness(true, false);
        assert!(robust_null_descriptor());
        assert!(!robust_buffer_access());
        set_robustness(false, false);
    }

    #[test]
    fn a_program_hook_is_cleared_after_the_call() {
        assert_eq!(with_program("abc", program), "abc");
        assert_eq!(program(), "", "the hook does not leak past the call");
    }
}
