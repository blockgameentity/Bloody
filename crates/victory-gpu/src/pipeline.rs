//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::Arc;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

mod create;
pub(crate) use create::{create_compute, create_compute_x, create_described, create_graphics, create_stream, known_input_elements};
#[cfg(test)]
pub(crate) use create::StreamDesc;
#[cfg(test)]
use create::{hand_out, subobject};
mod skip;
pub(crate) use skip::{binary_shaders_enabled, is_skipped, skip_reason, skipped_among};
#[cfg(test)]
use skip::binary_opt_in;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// Its name: the first 8 bytes of its XXH3-128 (`victory_core::hash`), in
    /// hex, as logged and as VICTORY_SKIP_PIPELINES and the workarounds name it.
    /// Computed lazily so archived containers that are never bound cost zero hashing.
    hash: OnceLock<String>,
    container: std::borrow::Cow<'static, [u8]>,
    /// The vertex attributes this shader reads, `(location, components)`:
    /// set when its pipeline is first made, read when the list states its
    /// vertex input (`pipeline::dynamic`). Empty for any other stage.
    inputs: OnceLock<Arc<[(u32, u8)]>>,
    /// A quad-masked twin of a pixel shader (`quad_mask`): the plain shader's
    /// hash and the kept pixels. Its own `hash` names the variant.
    twin: Option<(String, u8)>,
    /// The unordered views its programs name (`crate::gpu_writes`), found at its first bind that asks.
    pub(crate) unordered: OnceLock<crate::gpu_writes::program::Program>,
    /// An in-run A/B's module in place of the translation (`ab_shader`); its own `hash` names it too.
    module: Option<Arc<victory_shaders::fast_cache::CachedSpirv>>,
}

impl Shader {
    /// The hash whose translation this shader is made of: its own, or the
    /// plain shader's for a quad-masked twin (`quad_mask`).
    pub(crate) fn source_hash(&self) -> &str {
        self.twin.as_ref().map_or_else(|| self.hash(), |(source, _)| source.as_str())
    }

    /// The kept pixels of a quad-masked twin.
    pub(crate) fn quad_pixels(&self) -> Option<u8> {
        self.twin.as_ref().map(|(_, pixels)| *pixels)
    }

    /// The vertex attributes the translation of this shader declared, once known.
    pub(crate) fn inputs(&self) -> Arc<[(u32, u8)]> {
        self.inputs.get().cloned().unwrap_or_default()
    }

    pub(crate) fn set_inputs(&self, inputs: &[(u32, u8)]) {
        let _ = self.inputs.set(inputs.into());
    }

    /// The console's bytes for this shader, which the emitter translates.
    pub(crate) fn container(&self) -> &[u8] {
        &self.container
    }

    /// The first 16 hex digits of this container's XXH3-128 hash.
    pub(crate) fn hash(&self) -> &str {
        self.hash
            .get_or_init(|| victory_core::hash::hash(&self.container).to_hex()[..16].to_owned())
            .as_str()
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash())
    }
}

/// Every container seen, by its XXH3-128.
static SHADERS: Mutex<Option<rustc_hash::FxHashMap<victory_core::hash::Hash, Arc<Shader>>>> =
    Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let identity = victory_core::hash::hash(bytes);
    let mut shaders = SHADERS.lock();
    shaders
        .get_or_insert_with(Default::default)
        .entry(identity)
        .or_insert_with(|| {
            let hash = OnceLock::new();
            let _ = hash.set(identity.to_hex()[..16].to_owned());
            Arc::new(Shader {
                stage,
                hash,
                inputs: OnceLock::new(),
                twin: None,
            unordered: OnceLock::new(),
                module: None,
                container: shader_borrow::keep(identity, bytes),
            })
        })
        .clone()
}

/// The shader for a container out of the title's shader archive. Those
/// containers are `'static` and never change, so where they are names them:
/// they are borrowed directly (zero copy, zero 186 MiB heap allocation) and
/// hashed lazily only if the pipeline is actually bound.
fn archived_shader(stage: &'static str, bytes: &'static [u8]) -> Arc<Shader> {
    type Key = (usize, usize, &'static str);
    static BY_ADDRESS: Mutex<Option<rustc_hash::FxHashMap<Key, Arc<Shader>>>> = Mutex::new(None);
    let key = (bytes.as_ptr() as usize, bytes.len(), stage);
    let mut map = BY_ADDRESS.lock();
    map.get_or_insert_with(Default::default)
        .entry(key)
        .or_insert_with(|| {
            Arc::new(Shader {
                stage,
                hash: OnceLock::new(),
                inputs: OnceLock::new(),
                twin: None,
            unordered: OnceLock::new(),
                module: None,
                container: std::borrow::Cow::Borrowed(bytes),
            })
        })
        .clone()
}

/// Registers a stub shader with an explicit 16-hex hash for unit tests.
#[cfg(test)]
pub(super) fn test_shader_with_hash(stage: &'static str, hex16: &str) -> Arc<Shader> {
    let hash = OnceLock::new();
    let _ = hash.set(hex16.to_owned());
    Arc::new(Shader {
        stage,
        hash,
        inputs: OnceLock::new(),
        twin: None,
        unordered: OnceLock::new(),
        module: None,
        container: std::borrow::Cow::Borrowed(b""),
    })
}

/// `VICTORY_BVH_BUILDER=1`.
#[inline]
pub(crate) fn builder_allowed() -> bool {
    static ALLOWED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ALLOWED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_builder_allowed(&ALLOWED),
    }
}

#[cold]
fn init_builder_allowed(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: draw_state::Shaders,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// Per-pipeline D3D12 input layout elements: `(dxgi_format, byte_offset, input_slot)`.
    input_elements: Arc<[(u32, u32, u32)]>,
    /// Target 0's `CB_BLEND0_CONTROL`, from a console description's state
    /// block (`description::blend`); `None` where nothing described it.
    blend: Option<u32>,
    /// Targets 1..7's blend controls from the same block, when it named them.
    blend_rest: Arc<[u32]>,
    /// Every target's `RenderTargetWriteMask` a stream's blend subobject named,
    /// or the `CB_TARGET_MASK` of a native description (`description::masks`,
    /// possibly still waiting for the census); `0xf` each where nothing did.
    writes: description::masks::Writes,
    /// `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL`, `DB_STENCILREFMASK` from the
    /// same block (`description::depth_stencil`); `None` where nothing
    /// described them.
    depth: Option<[u32; 3]>,
    /// `PA_SU_SC_MODE_CNTL` (`raster_mode`): culled faces and front winding.
    raster: Option<u32>,
    /// A stream's depth bias, in this host's numbers (`depth_bias`).
    depth_bias: Option<[u32; 3]>,
    /// A stream's `DepthClipEnable` (`depth_clip`): `None` = old host default.
    depth_clip: Option<bool>,
    /// What a compute or graphics bind reads once (`bind_facts`).
    facts: std::sync::OnceLock<Option<bind_facts::Facts>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // A load first: every later bind of a pipeline many job threads bind would otherwise write its shared line.
    if p.bound.load(std::sync::atomic::Ordering::Relaxed) || p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if p.shaders.iter().any(|s| s.stage == "mesh") {
        crate::WORLD_DRAWN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let frame = crate::frame::current();
    let mut key16 = [0u8; 16];
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    for shader in p.shaders.iter() {
        let h = shader.hash();
        pc_graphics::note_shader(shader);
        hasher.update(shader.stage.as_bytes());
        hasher.update(h.as_bytes());
        boot_warm::note_bound_hash(h);
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %h, "first bind");
    }
    key16.copy_from_slice(&hasher.digest128().to_le_bytes());
    warm_book::note_first_bind(key16, &p.shaders);
    if let Some(bias) = p.depth_bias {
        depth_bias::note_first_bind(&p.shaders, bias);
    }
}

    /// The containers a pipeline was made from: what its first bind
    /// translates and fixes into a Vulkan pipeline ([`vulkan::bind_command`]).
    pub(crate) fn shaders_of(this: This) -> draw_state::Shaders {
        if this.is_null() {
            return Arc::default();
        }
        pipeline(this).shaders.clone()
    }

    /// The `D3D12_INPUT_LAYOUT_DESC` elements parsed from this pipeline's
    /// creation stream: `(dxgi_format, byte_offset, input_slot)`.
    pub(crate) fn input_elements_of(this: This) -> Arc<[(u32, u32, u32)]> {
        if this.is_null() {
            return Arc::default();
        }
        pipeline(this).input_elements.clone()
    }

    /// The `CB_BLEND0_CONTROL` this pipeline was described with, if any.
    pub(crate) fn blend_of(this: This) -> Option<u32> {
        if this.is_null() {
            return None;
        }
        pipeline(this).blend
    }

    /// Targets 1..7's blend controls this pipeline was described with.
    pub(crate) fn blend_rest_of(this: This) -> Arc<[u32]> {
        if this.is_null() {
            return Arc::default();
        }
        pipeline(this).blend_rest.clone()
    }

    /// Every target's `RenderTargetWriteMask` this pipeline was described
    /// with: `0xf` each where nothing described one.
    pub(crate) fn writes_of(this: This) -> [u8; 8] {
        if this.is_null() {
            return [0xf; 8];
        }
        pipeline(this).writes.current()
    }

    /// The depth and stencil words this pipeline was described with, if any.
    pub(crate) fn depth_of(this: This) -> Option<[u32; 3]> {
        if this.is_null() {
            return None;
        }
        pipeline(this).depth
    }

    /// The `PA_SU_SC_MODE_CNTL` this pipeline was described with, if any.
    pub(crate) fn raster_of(this: This) -> Option<u32> {
        if this.is_null() {
            return None;
        }
        pipeline(this).raster
    }

    /// The depth bias this pipeline was described with, if any.
    pub(crate) fn depth_bias_of(this: This) -> Option<[u32; 3]> {
        if this.is_null() {
            return None;
        }
        pipeline(this).depth_bias
    }

    /// The `DepthClipEnable` this pipeline was described with, if any.
    pub(crate) fn depth_clip_of(this: This) -> Option<bool> {
        if this.is_null() {
            return None;
        }
        pipeline(this).depth_clip
    }

    /// The host pipeline of a title pipeline; `None` if one of its shaders does

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

#[cfg(test)]
mod binary_opt_in_tests {
    use super::binary_opt_in;

    #[test]
    fn either_name_opts_in() {
        let _serial = crate::test_serial::lock();
        assert!(!binary_opt_in(|_| None));
        assert!(binary_opt_in(|n| (n == "VICTORY_BVH_BUILDER").then(|| "1".to_owned())));
        assert!(binary_opt_in(|n| (n == "VICTORY_BINARY_SHADERS").then(|| "1".to_owned())));
        assert!(!binary_opt_in(|_| Some("0".to_owned())));
    }
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

pub(crate) mod description;
pub(crate) mod description_dump_blend;
pub(crate) mod stream_state;

/// A bound title pipeline on the recorder's own device: the half of
/// `CommandBuffer::can_draw` that a bind can supply without a rendering pass.
pub(crate) mod vulkan;

/// `pipelines.superseded.*` counters (`vulkan::superseded`).
pub(crate) fn superseded_counts() -> Vec<(String, u64)> {
    vulkan::superseded::counts()
}

/// `pipelines.parts.*` counters (`linked::evict`).
pub(crate) fn part_evict_counts() -> Vec<(String, u64)> {
    linked::evict_counts()
}
/// The console samplers handed to Set 1's sampler array (`VICTORY_SAMPLER_STATE`).
pub(crate) mod sampler_state;
/// The title's topology, which the Vulkan pipelines are keyed and built on.
pub(crate) mod topology;
pub(crate) mod bind_facts;
/// A compute pipeline object for tests and benches of the bind path.
#[cfg(test)]
pub(crate) fn tests_compute_pipeline(bytes: &[u8]) -> This {
    Box::into_raw(bind_facts::tests::compute_pipeline(bytes)).cast_const().cast()
}
/// A graphics pipeline object for tests and benches of the bind path.
#[cfg(test)]
pub(crate) fn tests_graphics_pipeline(stages: &[&'static str], seed: u8) -> This {
    Box::into_raw(bind_facts::tests::graphics_pipeline(stages, seed)).cast_const().cast()
}
pub(crate) mod dynamic;
pub(crate) mod raster_mode;
pub(crate) mod depth_bias;
pub(crate) mod depth_clip;
pub(crate) mod depth_bounds;
pub(crate) mod independent_blend;
pub(crate) mod depth_census;
pub(crate) mod ignored_census;
pub(crate) mod dual_source;
mod dual_source_spirv;
pub(crate) mod quad_mask;
mod quad_mask_spirv;
mod output_kinds;
mod vertex_fit;
pub(crate) mod vertex_layout;
pub mod vk_cache;
mod vk_cache_rotate;
pub(crate) mod vk_cache_term;
/// The pipeline cache a run makes its pipelines against, kept on disk: what
/// `victory precompile` fills for it.
pub use vk_cache::cache as run_pipeline_cache;
mod linked;
/// `victory precompile`'s pipeline-library step.
pub use linked::precompile as library_precompile;
pub mod async_make;
mod async_pool;
mod known_hot;
mod recent_book;
pub(crate) mod slow_list;
mod lane_borrow;
mod par_parts;
mod store_prefetch;
pub(crate) mod shader_borrow;
pub(crate) mod thread_name;
pub(crate) mod cold_evict;
pub(crate) mod async_queue;
pub(crate) mod async_workers;
pub mod bg_policy;
pub mod bg_precompile;
mod bg_world;
pub mod boot_warm;
pub mod precompile_status;
pub mod warm_book;
pub mod warm_tally;
pub mod hot_pipelines;
pub mod warm_index;
mod warm_build;
mod warm_memory;
pub mod warm_parts;
pub mod compute_warm;
mod ab_shader;
pub(crate) mod draw_state;
pub(crate) mod hook_switch;
/// What the pipeline key costs: distinct values per key field, per run.
mod counters;
pub(crate) use counters::log_queue_depth;
pub(crate) use counters::queue_total;
pub(crate) use unbound::total as null_bind_total;
pub(crate) use vulkan::pending as pending_binds;
pub(crate) mod inject;
/// Why a bind became a bind of no pipeline.
pub(crate) mod unbound;
pub(crate) mod waits;
pub(crate) mod unwind;
mod waited_book;
mod hot_translate;
mod bind_wait;
mod draw_wait;
mod once_draw;
mod integer_inputs;
pub(crate) mod giant_permit;
mod giant_probe;
mod big_gate;
mod driver_gate;
mod driver_retry;
mod compute_fold;
mod compute_poison;
mod storage_textures;
pub(crate) mod placed_slot_pool;
mod textures;
mod textures_lookup_stats;
pub(crate) mod placed_volatile;
/// A title compute pipeline on the Vulkan device, bound at the compute point.
pub(crate) mod compute;
pub(crate) mod spirv_override;
pub mod pc_graphics;
pub use pc_graphics::{
    raytracing_enabled, set_raytracing_enabled, set_vignette_enabled, vignette_enabled,
};
/// Bare GFX10 code back to the container it came from, by its program header;
/// the precompiler writes the index a run reads.
pub mod native_index;

/// Indexes `shaders.rpf` and starts opportunistic boot shader warming for
/// known hot shaders.
pub fn use_shader_archive(archive: std::path::PathBuf, saved: Option<std::path::PathBuf>) {
    {
        boot_warm::start(archive.clone());
        store_prefetch::start(archive.clone());
        if let Some(dir) = warm_book::default_book_dir() {
            warm_book::start_warm_from_dir(dir);
        }
    }
    native_index::use_shader_archive(archive, saved);
}
/// The archive's containers, unpacked once and kept between runs.
mod native_unpacked;
/// The recorded pipelines as files, with no host API in them: what a run
/// with `VICTORY_PIPELINE_BOOK=1` wrote, readable on every host, for
/// whichever compiler is going to make them.
pub mod record;

#[cfg(test)]
mod tests;
