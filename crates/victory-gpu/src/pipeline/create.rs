//! The title's pipeline creation calls.

use super::*;

/// The stage's container, if it has one.
pub(super) fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

pub(super) fn hand_out(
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
    depth_clip: Option<bool>,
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
        depth_clip,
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
    pub(super) size: usize,
    pub(super) stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
pub(super) fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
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
    let mut stream_blend_rest: Arc<[u32]> = Arc::default();
    let mut stream_writes = [0xf; 8];
    // The bias's unit is the depth format's, which may be stated after it.
    let (mut stream_bias, mut depth_format) = (None, 0);
    let mut stream_depth_clip = None;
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
                    stream_blend_rest = if independent_blend::enabled() {
                        unsafe { stream_state::blend_rest(data) }
                    } else {
                        Arc::default()
                    };
                    stream_writes = unsafe { stream_state::writes(data) };
                }
                10 => {
                    unsafe { ignored_census::raster(data) };
                    stream_raster = Some(unsafe { raster_mode::stream(data) });
                    stream_bias = Some(unsafe { depth_bias::stream(data) });
                    stream_depth_clip = depth_clip::described(unsafe { depth_clip::stream(data) });
                }
                16 => depth_format = unsafe { data.cast::<u32>().read_unaligned() },
                11 | 21 => {
                    let ds = unsafe { stream_state::depth_stencil_with_bounds(data, kind == 21) };
                    stream_depth = Some(ds);
                    if kind == 21 {
                        if ds[0] & 8 != 0 {
                            depth_bounds::note_pipeline_enabled();
                        }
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
        stream_depth_clip,
        stream_blend_rest,
        stream_writes,
        iid,
        out,
    )
}
