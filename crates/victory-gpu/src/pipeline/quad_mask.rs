//! The console's quad sample mask, per bind (`OMSetSampleMaskX`).
//!
//! The title cross-fades an object between two LODs by drawing both with
//! complementary masks: 16 sample bits per pixel of an aligned 2x2 quad, pixel
//! order (x even, y even), (x odd, y even), (x even, y odd), (x odd, y odd).
//! Host targets have one sample, so a pixel is kept when its **sample 0** bit is
//! set. Before this the mask was only logged, both LODs were drawn whole and
//! overdrew each other.
//!
//! Ported from vodka (skuza-oss/vodka, GPL-3.0), `crates/larp-gpu/src/draw.rs`
//! (`State::set_quad_mask`, `quad_class`, `quad_pipeline`): the mask is reset to
//! none by every `SetPipelineState`; a draw under a mask that leaves pixels out
//! takes a pipeline variant whose pixel stage kills those pixels
//! ([`super::quad_mask_spirv`]); until that variant is made the bind falls back
//! to the plain pipeline (a miss draws whole, as before).
//!
//! The variant is a **twin shader**: the pixel [`Shader`] under another name
//! (`<hash>` mixed with the kept set) that shares the container and is
//! translated as its source (`Shader::source_hash`), so pipeline keys, the
//! graphics-library part keys and the async slots need no new field. The warm
//! book names a twin by its source hash and kept set (`|quad:`,
//! `hot_pipelines`), so `translate --warm-pipelines` builds it ahead.
//!
//! On by default (`VICTORY_QUAD_MASK=0` off). A twin the book does not hold
//! compiles on first use at `DEFERRED_TIER` priority so primary pipelines are
//! never starved. `VICTORY_QUAD_MASK_MAX_TWINS` caps distinct admitted pixel
//! twins (default [`DEFAULT_MAX_TWINS`], `0` = unlimited); over-cap binds keep
//! the plain pipeline and increment `quad_mask.capped`, and
//! `quad_mask.twins_wanted` says what the cap would have had to be.
//!
//! The discard-only stage of a depth-only bind is outside the cap (at most 16
//! exist): a fading object's depth prepass drawn whole lays depth at the
//! left-out pixels, which the complementary LOD then fails against (holes).
//!
//! `VICTORY_QUAD_MASK_DYNAMIC=1` (default off): one twin a program ([`DYNAMIC`])
//! for every mask. It reads the left-out pixels from a push-constant word
//! (`victory_vulkan::command::QUAD_MASK_OFFSET`) that [`push_command`] states
//! where the mask changes and at every pass opening, and the recorder before
//! every draw. Ten masks made ten modules, library parts and links of a program.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use victory_vulkan::stream::Command;

use super::Shader;
use super::draw_state::State;

/// The "kept pixels" of the twin that reads its mask at run time.
pub(crate) const DYNAMIC: u8 = 0x10;

/// Default cap on distinct admitted masked twin variants (`0` = unlimited).
///
/// 96 was full within a second (w248: 41,581 capped); 384 capped w250 (wanted
/// 559); 640 capped 14/23 w400..w424 runs (wanted 716..814, peak 814 in w411,
/// 2,663..10,706 binds capped). Meanwhile `warm_build`/`store_prefetch` already
/// rewrites and holds ~820 twins at boot (w422: `rewritten=820`, mean live
/// binary 114 KiB, store file 137 KiB, import 2.44 ms). 1024 gives headroom
/// over peak demand; w248's pre-binary-store upper bound was ~2.5 MiB/twin.
pub(crate) const DEFAULT_MAX_TWINS: usize = 1024;

/// Binds that took a masked twin.
static MASKED_BINDS: AtomicU64 = AtomicU64::new(0);
/// Masks that leave pixels out, seen by `OMSetSampleMaskX` (switch on or off).
static MASKS_SEEN: AtomicU64 = AtomicU64::new(0);
/// Twin pixel modules rewritten / refused / left plain.
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Masked depth-only binds given the discard-only stage.
static DEPTH_ONLY: AtomicU64 = AtomicU64::new(0);
/// Masked binds that stayed on the plain pipeline because the twin budget was full.
static CAPPED: AtomicU64 = AtomicU64::new(0);
/// Distinct twin variants admitted so far.
static TWINS_ACTIVE: AtomicU64 = AtomicU64::new(0);
/// Distinct twin variants asked for, admitted or not.
static TWINS_WANTED: AtomicU64 = AtomicU64::new(0);

fn count(counter: &AtomicU64) -> u64 {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    counter.fetch_add(1, Ordering::Relaxed) + 1
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, counter) in [
        ("masked_binds", &MASKED_BINDS),
        ("masks_seen", &MASKS_SEEN),
        ("rewritten", &REWRITTEN),
        ("refused", &REFUSED),
        ("depth_only", &DEPTH_ONLY),
        ("capped", &CAPPED),
        ("twins", &TWINS_ACTIVE),
        ("twins_wanted", &TWINS_WANTED),
    ] {
        out.push((format!("quad_mask.{name}"), counter.load(Ordering::Relaxed)));
    }
}

fn enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// `VICTORY_QUAD_MASK` (default ON; `0`, `off`, or `false` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_QUAD_MASK").ok();
        enabled_from(raw.as_deref())
    })
}

fn parse_max_twins(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_MAX_TWINS)
}

/// Whether twins read their mask at run time (`VICTORY_QUAD_MASK_DYNAMIC`).
pub(crate) fn dynamic() -> bool {
    victory_vulkan::command::quad_mask_dynamic()
}

/// The twin a bind that keeps `pixels` takes.
fn variant(pixels: u8, dynamic: bool) -> u8 {
    if dynamic { DYNAMIC } else { pixels }
}

/// The word a dynamic twin reads for a list's mask: the pixels it leaves out, zero without a mask.
fn left_out(quad_bits: Option<u8>) -> u32 {
    quad_bits.map_or(0, |kept| u32::from(!kept & 0xf))
}

/// The push that puts a list's mask in force for a dynamic twin; `None` with the switch off, or before any
/// pipeline exists. A list without a mask pushes zero, so a twin still bound keeps every pixel.
pub(crate) fn push_command(quad_bits: Option<u8>) -> Option<Command> {
    if !(enabled() && dynamic()) {
        return None;
    }
    Some(push_for(super::vulkan::layout_handle()?, quad_bits))
}

fn push_for(layout: ash::vk::PipelineLayout, quad_bits: Option<u8>) -> Command {
    Command::PushConstants {
        layout,
        stages: victory_vulkan::command::QUAD_MASK_STAGES,
        offset: victory_vulkan::command::QUAD_MASK_OFFSET,
        constants: vec![left_out(quad_bits)],
    }
}

/// `VICTORY_QUAD_MASK_MAX_TWINS` (default [`DEFAULT_MAX_TWINS`], `0` = unlimited).
pub(crate) fn max_twins() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let val = std::env::var("VICTORY_QUAD_MASK_MAX_TWINS").ok();
        parse_max_twins(val.as_deref())
    })
}

/// Number of masked binds kept plain because the twin budget was full.
#[cfg(test)]
pub(crate) fn capped_count() -> u64 {
    CAPPED.load(Ordering::Relaxed)
}

/// Queue priority for a masked twin compile: placed in `DEFERRED_TIER` so
/// primary world, ped, and lighting pipelines are never starved behind twins.
pub(crate) fn twin_priority(spirv_bytes: usize) -> usize {
    let size = spirv_bytes.min((1 << 24) - 1);
    (super::async_queue::DEFERRED_TIER << 24) | size
}

/// Tracks distinct admitted `(source_hash, kept_pixels)` twin variants.
#[derive(Default)]
struct TwinBudget {
    /// Bitmask (`1 << pixels`, [`DYNAMIC`] included) of admitted twins per source hash.
    admitted: FxHashMap<String, u32>,
    count: usize,
    /// Twins the cap turned away, for the demand the run had.
    refused: FxHashSet<(String, u8)>,
}

impl TwinBudget {
    /// Distinct twins asked for so far.
    fn wanted(&self) -> usize {
        self.count + self.refused.len()
    }

    fn try_admit(&mut self, plain_hash: &str, pixels: u8, limit: usize) -> bool {
        let bit = 1u32 << (pixels & 0x1f);
        if self.admitted.get(plain_hash).is_some_and(|bits| bits & bit != 0) {
            return true;
        }
        if limit != 0 && self.count >= limit {
            self.refused.insert((plain_hash.to_owned(), pixels & 0x1f));
            return false;
        }
        *self.admitted.entry(plain_hash.to_owned()).or_default() |= bit;
        self.count += 1;
        true
    }
}

fn try_admit_global(plain_hash: &str, pixels: u8, limit: usize) -> bool {
    static BUDGET: Mutex<Option<TwinBudget>> = Mutex::new(None);
    let mut guard = BUDGET.lock();
    let budget = guard.get_or_insert_with(TwinBudget::default);
    let ok = budget.try_admit(plain_hash, pixels, limit);
    TWINS_WANTED.store(budget.wanted() as u64, Ordering::Relaxed);
    if ok {
        TWINS_ACTIVE.store(budget.count as u64, Ordering::Relaxed);
    } else {
        let n = count(&CAPPED);
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                hash = plain_hash,
                pixels = format_args!("{pixels:04b}"),
                limit,
                active = budget.count,
                capped = n,
                "quad mask: twin budget reached, falling back to plain pipeline"
            );
        }
    }
    ok
}

/// The pixels (bit `(x & 1) | (y & 1) << 1`) a sample mask keeps, by each
/// pixel's sample 0 bit; `None` when it keeps all four.
pub(crate) fn bits_of(mask: u64) -> Option<u8> {
    let bits = (0..4).fold(0u8, |bits, pixel| bits | (((mask >> (16 * pixel)) & 1) as u8) << pixel);
    (bits != 0xf).then_some(bits)
}

/// The twin's name: the source hash mixed with the kept set, 16 hex digits.
fn twin_hash(source: &str, pixels: u8) -> String {
    let base = u64::from_str_radix(source, 16).unwrap_or_else(|_| {
        source.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
    });
    format!("{:016x}", base ^ (u64::from(pixels & 0x1f) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// The twin of pixel shader `source` keeping `pixels`, made once.
pub(crate) fn twin_of(source: &Arc<Shader>, pixels: u8) -> Arc<Shader> {
    static TWINS: Mutex<Option<FxHashMap<(String, u8), Arc<Shader>>>> = Mutex::new(None);
    let plain = source.source_hash().to_owned();
    TWINS
        .lock()
        .get_or_insert_with(FxHashMap::default)
        .entry((plain.clone(), pixels))
        .or_insert_with(|| {
            let hash = OnceLock::new();
            let _ = hash.set(twin_hash(&plain, pixels));
            Arc::new(Shader {
                unordered: Default::default(),
                stage: source.stage,
                hash,
                container: source.container.clone(),
                inputs: OnceLock::new(),
                twin: Some((plain, pixels & 0x1f)),
                module: None,
            })
        })
        .clone()
}

/// A minimal valid DXBC pixel-shader container containing only `s_endpgm`.
/// Both GPL (`linked.rs`) and monolithic (`whole.rs`) paths translate this into
/// an empty fragment SPIR-V module, and [`pixel`] then splices the 2x2 quad
/// mask test (`OpDemoteToHelperInvocation` / `OpKill`) with no outputs and no
/// early fragment tests, matching vodka's discard-only pixel stage for
/// depth-only pipelines under `OMSetSampleMaskX`.
pub(crate) fn discard_only_container() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| {
        const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4);
        let mut stage_data = vec![0u8; STAGE_DATA];
        for mrt in 0..8 {
            let at = 0x14c + mrt * (4 + 10 * 10 * 4);
            stage_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        let code = 0xBF81_0000u32.to_le_bytes(); // s_endpgm
        let mut payload = 6u64.to_le_bytes().to_vec(); // GRAPHICS_SLOT_COUNT
        payload.resize(0x60 + 8, 0);
        for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        let record = payload.len() as u64;
        payload[0x30..0x38].copy_from_slice(&record.to_le_bytes()); // HwStage::Ps
        let code_at = record + 0x54 + STAGE_DATA as u64;
        payload.extend_from_slice(&code_at.to_le_bytes());
        payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&(1u32 << 5).to_le_bytes()); // FLAG_WAVE32
        payload.resize(record as usize + 0x50, 0);
        payload[record as usize + 0x44] = 0xc0; // FloatMode::D3D
        payload.extend_from_slice(&(28u32 | (31u32 << 20)).to_le_bytes());
        payload.extend_from_slice(&stage_data);
        payload.extend_from_slice(&code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes()); // FSSM_VERSION
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);

        // RFC 1950 zlib stream with one uncompressed stored deflate block (zero deps).
        debug_assert!(fssm.len() <= u16::MAX as usize);
        let len = fssm.len() as u16;
        let mut zlib = Vec::with_capacity(2 + 5 + fssm.len() + 4);
        zlib.extend_from_slice(&[0x78, 0x01, 0x01]);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&fssm);
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in &fssm {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

        let mut xbch = b"XBCH".to_vec();
        xbch.extend_from_slice(&3u32.to_le_bytes()); // XBCH_VERSION
        xbch.extend_from_slice(&(zlib.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&zlib);

        let mut dxil = vec![0u8; 0x18]; // XDAT_OFFSET
        dxil.extend_from_slice(b"XDAT");
        dxil.extend_from_slice(&1u32.to_le_bytes());
        dxil.extend_from_slice(&0x24u32.to_le_bytes());
        let xbch_offset = (dxil.len() + 12) as u32;
        for v in [0x0du32, xbch_offset, xbch.len() as u32] {
            dxil.extend_from_slice(&v.to_le_bytes());
        }
        dxil.extend_from_slice(&xbch);

        let total = 0x20 + 4 + 8 + dxil.len();
        let mut dxbc = Vec::with_capacity(total);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u16.to_le_bytes());
        dxbc.extend_from_slice(&0u16.to_le_bytes());
        dxbc.extend_from_slice(&(total as u32).to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&0x24u32.to_le_bytes());
        dxbc.extend_from_slice(b"DXIL");
        dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&dxil);
        dxbc
    })
}

/// The synthetic discard-only pixel [`Shader`] keeping `pixels`, made once per kept set.
pub(crate) fn discard_only_twin(pixels: u8) -> Arc<Shader> {
    static SOURCE: OnceLock<Arc<Shader>> = OnceLock::new();
    let source = SOURCE.get_or_init(|| {
        Arc::new(Shader {
            unordered: Default::default(),
            stage: "pixel",
            hash: OnceLock::new(),
            container: std::borrow::Cow::Borrowed(discard_only_container()),
            inputs: OnceLock::new(),
            twin: None,
            module: None,
        })
    });
    twin_of(source, pixels & 0x1f)
}

/// `shaders` with the pixel stage swapped for its twin under the mask in force,
/// or a discard-only pixel stage appended for depth-only pipelines. Returns
/// `None` when the switch is off, the mask keeps all four pixels, or the twin
/// budget (`VICTORY_QUAD_MASK_MAX_TWINS`) is full for a previously unseen pixel twin
/// (incrementing `quad_mask.capped` so the caller stays on the plain pipeline).
/// A depth-only bind is never capped (see the module doc).
pub(crate) fn apply(shaders: &[Arc<Shader>], draw: &State) -> Option<Vec<Arc<Shader>>> {
    let pixels = draw.quad_bits.filter(|_| enabled())?;
    apply_twin(shaders, variant(pixels, dynamic()), max_twins(), try_admit_global)
}

/// [`apply`] with fixed twins and a budget of the caller's.
#[cfg(test)]
fn apply_inner(
    shaders: &[Arc<Shader>],
    draw: &State,
    is_enabled: bool,
    limit: usize,
    admit: impl FnOnce(&str, u8, usize) -> bool,
) -> Option<Vec<Arc<Shader>>> {
    apply_twin(shaders, draw.quad_bits.filter(|_| is_enabled)?, limit, admit)
}

/// `shaders` with the twin `pixels` ([`variant`]).
fn apply_twin(
    shaders: &[Arc<Shader>],
    pixels: u8,
    limit: usize,
    admit: impl FnOnce(&str, u8, usize) -> bool,
) -> Option<Vec<Arc<Shader>>> {
    let pixel_source = shaders.iter().find(|s| s.stage == "pixel");
    if let Some(ps) = pixel_source {
        if !admit(ps.source_hash(), pixels, limit) {
            return None;
        }
        let n = count(&MASKED_BINDS);
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(pixels = format_args!("{pixels:04b}"), n, "quad mask: a bind takes the masked pixel shader");
        }
        Some(shaders.iter().map(|s| if s.stage == "pixel" { twin_of(s, pixels) } else { Arc::clone(s) }).collect())
    } else {
        let discard = discard_only_twin(pixels);
        let _ = count(&MASKED_BINDS);
        let depth_only = count(&DEPTH_ONLY);
        if depth_only <= 8 || depth_only.is_power_of_two() {
            tracing::info!(
                pixels = format_args!("{pixels:04b}"),
                depth_only,
                "quad mask: depth-only bind gets discard-only pixel stage"
            );
        }
        let mut out = Vec::with_capacity(shaders.len() + 1);
        out.extend(shaders.iter().cloned());
        out.push(discard);
        Some(out)
    }
}

/// Whether any shader of a bind is a twin (it stays out of the warm book).
pub(crate) fn any_twin(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.twin.is_some())
}

/// Whether the device demotes (`Extensions::demote_to_helper`); without it a masked pixel is killed.
static DEMOTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn init(demote: bool) {
    // `VICTORY_QUAD_MASK_DEMOTE=0`: kill the left-out pixels (old).
    let off = std::env::var_os("VICTORY_QUAD_MASK_DEMOTE").is_some_and(|v| v == "0");
    DEMOTE.store(demote && !off, Ordering::Relaxed);
}

/// The twin pixel module of `shader`: `spirv` (its source's translation) with
/// the masked pixels discarded. A plain shader, or a module the rewrite does
/// not take, gives `None` (built plain, counted).
pub(crate) fn pixel(shader: &Shader, spirv: &[u8]) -> Option<Vec<u8>> {
    let pixels = shader.quad_pixels()?;
    match super::quad_mask_spirv::masked(spirv, pixels, DEMOTE.load(Ordering::Relaxed)) {
        Ok(Some(m)) => {
            let n = count(&REWRITTEN);
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(hash = shader.source_hash(), pixels, n, "quad mask: pixel module rewritten");
            }
            Some(m)
        }
        Ok(None) => None,
        Err(why) => {
            let n = count(&REFUSED);
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(hash = shader.source_hash(), %why, "quad mask: the pixel module was not rewritten, built plain");
            }
            None
        }
    }
}

/// `OMSetSampleMaskX`: records the mask for list `this`; whether the pipeline
/// in force has to be bound again for it (the kept set changed).
pub(crate) fn set(this: crate::object::This, mask: u64) -> bool {
    let bits = bits_of(mask);
    if bits.is_some() {
        count(&MASKS_SEEN);
    }
    if !enabled() {
        return false;
    }
    let mut changed = false;
    super::draw_state::edit(this, |d| {
        if d.quad_bits != bits {
            d.quad_bits = bits;
            changed = true;
        }
    });
    changed
}

#[cfg(test)]
#[path = "quad_mask_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quad_mask_budget_tests.rs"]
mod budget_tests;

#[cfg(test)]
#[path = "quad_mask_dynamic_tests.rs"]
mod dynamic_tests;
