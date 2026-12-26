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

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];


/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let identity = victory_core::hash::hash(bytes);
    let mut shaders = SHADERS.lock();
    shaders
        .get_or_insert_with(Default::default)
        .entry(identity)
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = OnceLock::new();
            let _ = hash.set(identity.to_hex()[..16].to_owned());
            Arc::new(Shader {
                stage,
                hash,
                inputs: OnceLock::new(),
                twin: None,
                container: std::borrow::Cow::Owned(bytes.to_vec()),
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
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: OnceLock::new(),
                inputs: OnceLock::new(),
                twin: None,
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

    /// The host pipeline of a title pipeline; `None` if one of its shaders does






/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(p: &Pipeline) -> Option<String> {
    skipped_among(&p.shaders)
}

/// Whether compute pipelines whose container is not in `shaders.rpf` (the exe's and
/// DLLs' own programs, 0acb18d1) are bound: `VICTORY_BINARY_SHADERS=1` opts in. Off by
/// default: with them bound, world loads crashed 55-80 s in on corrupted title data.
#[inline]
pub(crate) fn binary_shaders_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_binary_shaders_enabled(&ON),
    }
}

#[cold]
fn init_binary_shaders_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = binary_opt_in(|name| std::env::var(name).ok());
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_BINARY_SHADERS=1` or `VICTORY_BVH_BUILDER=1` (the builder's Windows name) opts in.
/// The translator reads the same rule (`victory_shader::bvh_miss`): with the builder off no BVH
/// is ours, so every node test is translated as a miss.
fn binary_opt_in(get: impl Fn(&str) -> Option<String>) -> bool {
    victory_shader::bvh_miss::builder_on_in(get)
}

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

/// The first shader excluded by the player, rendering policy or `VICTORY_SKIP_PIPELINES`.
/// Every path that makes a bind from shaders (re-binds on a topology or
/// stride change, injection into a submitted list) asks this, so a skipped
/// pipeline cannot come back through one that kept only its shaders.
pub(crate) fn skipped_among(shaders: &[Arc<Shader>]) -> Option<String> {
    if let Some(hash) = crate::settled_movie::skipped_movie(shaders) {
        return Some(hash.to_owned());
    }
    if !binary_shaders_enabled() {
        if let Some(s) = shaders.iter().find(|s| s.stage == "compute" && victory_shaders::names::is_unnamed(s.hash())) {
            return Some(s.hash().to_string());
        }
    }
    if pc_graphics::is_rt_shader_skipped(shaders) {
        return shaders
            .iter()
            .find(|s| s.stage == "compute")
            .map(|s| s.hash().to_string());
    }
    static HAS_HASHES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let state = HAS_HASHES.load(std::sync::atomic::Ordering::Relaxed);
    if state == 1 {
        return None;
    }
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        let parsed = parse_skip_hashes(&value);
        HAS_HASHES.store(if parsed.is_empty() { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
        parsed
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.iter().any(|h| *h == shader.hash()))
        .map(|shader| shader.hash().to_string())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Why `this` is skipped by policy rather than still compiling: `None` when it
/// is not skipped (a null bind of it is a pending or refused compile).
pub(crate) fn skip_reason(this: This) -> Option<&'static str> {
    if this.is_null() {
        return None;
    }
    let shaders = &pipeline(this).shaders;
    if !binary_shaders_enabled()
        && shaders.iter().any(|s| s.stage == "compute" && victory_shaders::names::is_unnamed(s.hash()))
    {
        return Some("binary shaders off");
    }
    if pc_graphics::is_rt_shader_skipped(shaders) {
        return Some("ray tracing off");
    }
    if crate::settled_movie::skipped_movie(shaders).is_some() {
        return Some("movie decoding disabled by skip-all policy");
    }
    skipped_among(shaders).map(|_| "VICTORY_SKIP_PIPELINES")
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock();
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}


/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    hand_out_with_elements(
        shaders,
        Vec::new(),
        None,
        None,
        None,
        None,
        Arc::default(),
        [0xf; 8],
        iid,
        out,
    )
}

/// Per-vertex-shader input layouts observed via `CreatePipelineState` (stream),
/// keyed by vertex shader hash. Console-serialized pipelines (`create_described`)
/// omit the D3D12 input-layout subobject, so looking up the vertex shader's
/// previously declared layout restores formats like `DXGI_FORMAT_R16G16B16A16_FLOAT`
/// (8-byte light volume spheres/cones) instead of falling back to `R32G32_SFLOAT`.
static KNOWN_INPUT_ELEMENTS: OnceLock<Mutex<rustc_hash::FxHashMap<String, Arc<[(u32, u32, u32)]>>>> =
    OnceLock::new();

pub(crate) fn known_input_elements(vs_hash: &str) -> Option<Arc<[(u32, u32, u32)]>> {
    KNOWN_INPUT_ELEMENTS.get()?.lock().get(vs_hash).cloned()
}

fn resolve_input_elements(
    shaders: &[Arc<Shader>],
    input_elements: Vec<(u32, u32, u32)>,
) -> Arc<[(u32, u32, u32)]> {
    let vs_hash = shaders.iter().find(|s| s.stage == "vertex").map(|s| s.hash());
    if !input_elements.is_empty() {
        let elements: Arc<[(u32, u32, u32)]> = input_elements.into();
        if let Some(hash) = vs_hash {
            KNOWN_INPUT_ELEMENTS
                .get_or_init(Default::default)
                .lock()
                .insert(hash.to_string(), Arc::clone(&elements));
        }
        return elements;
    }
    vs_hash
        .and_then(known_input_elements)
        .unwrap_or_default()
}

fn hand_out_with_elements(
    mut shaders: Vec<Arc<Shader>>,
    input_elements: Vec<(u32, u32, u32)>,
    blend: Option<u32>,
    depth: Option<[u32; 3]>,
    raster: Option<u32>,
    depth_bias: Option<[u32; 3]>,
    blend_rest: Arc<[u32]>,
    writes: impl Into<description::masks::Writes>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    hot_pipelines::canonicalize_pair(&mut shaders, |s| s.stage);
    tracing::trace!(?shaders, "pipeline state");
    let input_elements = resolve_input_elements(&shaders, input_elements);
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders: shaders.into(),
        bound: std::sync::atomic::AtomicBool::new(false),
        input_elements,
        blend,
        blend_rest,
        writes: writes.into(),
        depth,
        raster,
        depth_bias,
        facts: std::sync::OnceLock::new(),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "win64" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "win64" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "win64" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// Device method 0x1c8 and 0x218: the console's own pipeline description.
///
/// The description is 16 words of `(pointer, length)` pairs
/// ([`description`]); the shader container among them is the pipeline, and it
/// goes out exactly as `create_compute`'s bytecode does. Where no block is a
/// container this refuses, which is what it did before, and says what the
/// blocks were instead.
pub(crate) extern "win64" fn create_described(
    _: This,
    desc: *const u64,
    iid: *const Iid,
    out: *mut This,
    read: fn(usize, &mut [u8]) -> bool,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    /// Every call of the two slots together, so the log stays short: a title
    /// makes tens of thousands of these, and a block list per call was 200 KB
    /// of one run's log with no two entries differing in shape.
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;

    // SAFETY: the title passes sixteen words (null is tolerated).
    let Some(words) = (unsafe { desc.cast::<[u64; description::WORDS]>().as_ref() }) else {
        return E_INVALIDARG;
    };
    let read = &read;
    let blocks = description::blocks(words, read);
    description::dump(calls, desc as usize, &blocks, read);
    match description::container(&blocks, read) {
        Some((stage, code)) => {
            let shaders = copy(stage, unsafe { &*std::ptr::from_ref(&code) })
                .into_iter()
                .collect();
            tracing::info!(stage, size = code.size, "console pipeline description");
            hand_out(
                shaders,
                iid,
                out,
            )
        }
        None => {
            // Bare native code: the containers it came from, by program
            // header, out of the title's shader archive.
            {
                let found = description::archived(&blocks);
                if !found.is_empty() {
                    let shaders: Vec<Arc<Shader>> = found
                        .iter()
                        .filter(|(_, bytes)| !bytes.is_empty())
                        .map(|&(stage, bytes)| archived_shader(stage, bytes))
                        .collect();
                    if description::dumping() {
                        tracing::info!(calls, shaders = ?shaders, "a dumped description's shaders");
                    }
                    if calls <= 8 || calls.is_power_of_two() {
                        let stages: Vec<_> = found.iter().map(|(s, _)| *s).collect();
                        tracing::info!(calls, ?stages, "a console pipeline description built from the shader archive");
                    }
                    let blend = description::blend(&blocks, read);
                    let depth = description::depth_stencil(&blocks, read);
                    description::masks::census(&blocks, read, &shaders);
                    // `CB_TARGET_MASK` where the census or `VICTORY_TARGET_MASK` puts it
                    // (`description::masks`); every channel until then.
                    let writes = description::masks::write_masks(&blocks, read, &shaders);
                    description_dump_blend::note(&blocks, read, &shaders, writes.current());
                    return hand_out_with_elements(
                        shaders,
                        Vec::new(),
                        blend,
                        depth,
                        raster_mode::described(&blocks, read),
                        // Where a native description holds its offset is not known (`depth_census`).
                        None,
                        description::blend_rest(&blocks, read),
                        writes,
                        iid,
                        out,
                    );
                }
            }
            if calls <= 4 || calls.is_power_of_two() {
                let kinds: Vec<_> = blocks.iter().map(|b| b.kind).collect();
                tracing::warn!(
                    calls,
                    blocks = blocks.len(),
                    kinds = ?kinds,
                    "no shader container in a console pipeline description; the title goes without this pipeline"
                );
            }
            // The shapes themselves, once: what a later reader has to write a
            // parser for is in the bytes, and one call of each shape is enough.
            if calls <= 4 {
                for block in &blocks {
                    tracing::warn!(
                        at = format_args!("{:x}", block.at),
                        len = block.len,
                        kind = ?block.kind,
                        first_bytes = format_args!("{:x?}", &block.head[..block.len.min(32)]),
                        "a console pipeline description's block"
                    );
                }
            }
            E_NOTIMPL
        }
    }
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "win64" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut input_elements: Vec<(u32, u32, u32)> = Vec::new();
    let (mut stream_blend, mut stream_depth, mut stream_raster) = (None, None, None);
    let mut stream_writes = [0xf; 8];
    // The bias's unit is the depth format's, which may be stated after it.
    let (mut stream_bias, mut depth_format) = (None, 0);
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        // `kind == 12` is `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT`:
        // `(pInputElementDescs: *const InputElementDesc, NumElements: u32)` at +8.
        if kind == 12 && at + 24 <= desc.size {
            #[repr(C)]
            struct RawInputLayout {
                descs: *const RawInputElement,
                count: u32,
            }
            #[repr(C)]
            struct RawInputElement {
                _semantic_name: *const u8,
                _semantic_index: u32,
                format: u32,
                input_slot: u32,
                aligned_byte_offset: u32,
                _slot_class: u32,
                _step_rate: u32,
            }
            // SAFETY: 24-byte input layout subobject lies at `at`.
            let layout = unsafe { desc.stream.add(at + 8).cast::<RawInputLayout>().read_unaligned() };
            if !layout.descs.is_null() && layout.count > 0 && layout.count <= 64 {
                // SAFETY: title passed `layout.count` input element descriptors.
                let slice = unsafe {
                    std::slice::from_raw_parts(layout.descs, layout.count as usize)
                };
                let mut cursor = [0u32; 32];
                for e in slice {
                    let slot = (e.input_slot as usize).min(31);
                    let offset = if e.aligned_byte_offset == 0xffff_ffff {
                        cursor[slot]
                    } else {
                        e.aligned_byte_offset
                    };
                    let elem_bytes = victory_vulkan::format::from_console(e.format)
                        .and_then(|f| victory_vulkan::format::byte_size(f, 1, 1))
                        .map(|b| b as u32)
                        .unwrap_or(4);
                    cursor[slot] = offset.saturating_add(elem_bytes);
                    input_elements.push((e.format, offset, e.input_slot));
                }
            }
        }
        // A subobject that holds a pointer and a count is a candidate input
        // layout: `D3D12_INPUT_LAYOUT_DESC` is exactly that, and it is where a
        // title states each attribute's format and byte offset. Reported once
        // per kind, because the description reader found no elements at all and
        // this stream is the other place the title could be saying it.
        if matches!(kind, 0 | 9 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22)
            && let Some((_, None)) = subobject(kind)
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 6 {
                // SAFETY: a 24-byte subobject lies at `at`.
                let words = unsafe {
                    std::slice::from_raw_parts(desc.stream.add(at).cast::<u64>(), 3)
                };
                // Measured on this title: none of these is a `(pointer,
                // count)` pair -- kinds 0, 9, 12, 14, 17 and 21 hold small
                // numbers and flags (`[0, 7ff26c265ee0, 1]`, `[c, 0, 0]`,
                // `[15, 800000000, ff00000000]`). So the input layout is not in
                // the stream description either, and the attribute formats stay
                // what the stride and the vertex bytes say.
                tracing::debug!(
                    kind,
                    words = format_args!("{words:x?}"),
                    "a pipeline subobject that could be an input layout"
                );
            }
        }
;
        // The blend and depth-stencil state, as the console description's
        // register words (`stream_state`): payload at +4, as `host::read`.
        if at + size <= desc.size {
            // SAFETY: a whole subobject of this kind lies at `at`.
            let data = unsafe { desc.stream.add(at + 4) };
            match kind {
                8 => {
                    unsafe { ignored_census::blend(data) };
                    stream_blend = unsafe { stream_state::blend(data) };
                    stream_writes = unsafe { stream_state::writes(data) };
                }
                10 => {
                    unsafe { ignored_census::raster(data) };
                    stream_raster = Some(unsafe { raster_mode::stream(data) });
                    stream_bias = Some(unsafe { depth_bias::stream(data) });
                }
                16 => depth_format = unsafe { data.cast::<u32>().read_unaligned() },
                11 | 21 => {
                    stream_depth = Some(unsafe { stream_state::depth_stencil(data) });
                    if kind == 21 {
                        unsafe { depth_census::stream_depth1(data) };
                    }
                }
                _ => {}
            }
        }
        at += size;
    }
    hand_out_with_elements(
        shaders,
        input_elements,
        stream_blend,
        stream_depth,
        stream_raster,
        stream_bias.and_then(|bias| depth_bias::described(bias, depth_format)),
        Arc::default(),
        stream_writes,
        iid,
        out,
    )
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
pub(crate) mod depth_census;
pub(crate) mod ignored_census;
pub(crate) mod dual_source;
mod dual_source_spirv;
pub(crate) mod quad_mask;
mod quad_mask_spirv;
mod output_kinds;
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
pub(crate) mod slow_list;
mod lane_borrow;
mod par_parts;
mod store_prefetch;
mod thread_name;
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
pub mod compute_warm;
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
mod integer_inputs;
pub(crate) mod giant_permit;
mod giant_probe;
mod big_gate;
mod driver_gate;
mod driver_retry;
mod compute_fold;
mod compute_poison;
mod storage_textures;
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
mod tests {

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.to_vec()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let _serial = crate::test_serial::lock();
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let _serial = crate::test_serial::lock();
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
    }

    #[test]
    fn pipelines_canonicalize_only_reversed_mesh_or_vertex_pixel_pairs() {
        let _serial = crate::test_serial::lock();
        let (ms, vs, ps, amp) = ([1u8; 4], [2u8; 4], [3u8; 4], [4u8; 4]);
        let mut p = std::ptr::null();
        assert_eq!(
            hand_out(vec![shader("pixel", &ps), shader("mesh", &ms)], &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);

        let mut v = std::ptr::null();
        assert_eq!(
            hand_out(vec![shader("pixel", &ps), shader("vertex", &vs)], &PIPELINE_IIDS[0], &mut v),
            S_OK
        );
        assert_eq!(shaders(v), [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]);

        let mut three = std::ptr::null();
        assert_eq!(
            hand_out(
                vec![shader("pixel", &ps), shader("mesh", &ms), shader("amplification", &amp)],
                &PIPELINE_IIDS[0],
                &mut three
            ),
            S_OK
        );
        assert_eq!(
            shaders(three),
            [("pixel", ps.to_vec()), ("mesh", ms.to_vec()), ("amplification", amp.to_vec())]
        );
    }
}
