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
//! graphics-library part keys and the async slots need no new field. Twins are
//! not entered in the persistent warm book (a name nothing else can find).
//!
//! `VICTORY_QUAD_MASK=1` turns it on (default off); it is a translation-time
//! key, so a warm made without it does not contain the variants (they compile
//! on first use at `DEFERRED_TIER` priority so primary pipelines are never
//! starved). `VICTORY_QUAD_MASK_MAX_TWINS` caps distinct admitted twins
//! (default `96`, `0` = unlimited); over-cap binds keep the plain pipeline and
//! increment `quad_mask.capped`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::Shader;
use super::draw_state::State;

/// Default cap on distinct admitted masked twin variants (`0` = unlimited).
pub(crate) const DEFAULT_MAX_TWINS: usize = 96;

/// Binds that took a masked twin.
static MASKED_BINDS: AtomicU64 = AtomicU64::new(0);
/// Masks that leave pixels out, seen by `OMSetSampleMaskX` (switch on or off).
static MASKS_SEEN: AtomicU64 = AtomicU64::new(0);
/// Twin pixel modules rewritten / refused / left plain.
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Masked binds of a pipeline with no pixel stage (drawn whole).
static NO_PIXEL_STAGE: AtomicU64 = AtomicU64::new(0);
/// Masked binds that stayed on the plain pipeline because the twin budget was full.
static CAPPED: AtomicU64 = AtomicU64::new(0);
/// Distinct twin variants admitted so far.
static TWINS_ACTIVE: AtomicU64 = AtomicU64::new(0);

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
        ("no_pixel_stage", &NO_PIXEL_STAGE),
        ("capped", &CAPPED),
        ("twins", &TWINS_ACTIVE),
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
    /// Kept-pixel bitmask (`1 << (pixels & 0xf)`) of admitted twins per source hash.
    admitted: FxHashMap<String, u16>,
    count: usize,
}

impl TwinBudget {
    fn try_admit(&mut self, plain_hash: &str, pixels: u8, limit: usize) -> bool {
        let bit = 1u16 << (pixels & 0xf);
        if let Some(bits) = self.admitted.get_mut(plain_hash) {
            if *bits & bit != 0 {
                return true;
            }
            if limit != 0 && self.count >= limit {
                return false;
            }
            *bits |= bit;
            self.count += 1;
            return true;
        }
        if limit != 0 && self.count >= limit {
            return false;
        }
        self.admitted.insert(plain_hash.to_owned(), bit);
        self.count += 1;
        true
    }
}

fn try_admit_global(plain_hash: &str, pixels: u8, limit: usize) -> bool {
    static BUDGET: Mutex<Option<TwinBudget>> = Mutex::new(None);
    let mut guard = BUDGET.lock();
    let budget = guard.get_or_insert_with(TwinBudget::default);
    let ok = budget.try_admit(plain_hash, pixels, limit);
    if ok {
        TWINS_ACTIVE.store(budget.count as u64, Ordering::Relaxed);
    } else {
        let n = count(&CAPPED);
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                hash = plain_hash,
                pixels = format_args!("{:04b}", pixels & 0xf),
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
    format!("{:016x}", base ^ (u64::from(pixels & 0xf) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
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
                stage: source.stage,
                hash,
                container: source.container.clone(),
                inputs: OnceLock::new(),
                twin: Some((plain, pixels & 0xf)),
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
            stage: "pixel",
            hash: OnceLock::new(),
            container: std::borrow::Cow::Borrowed(discard_only_container()),
            inputs: OnceLock::new(),
            twin: None,
        })
    });
    twin_of(source, pixels & 0xf)
}

/// `shaders` with the pixel stage swapped for its twin under the mask in force,
/// or a discard-only pixel stage appended for depth-only pipelines. Returns
/// `None` when the switch is off, the mask keeps all four pixels, or the twin
/// budget (`VICTORY_QUAD_MASK_MAX_TWINS`) is full for a previously unseen twin
/// (incrementing `quad_mask.capped` so the caller stays on the plain pipeline).
pub(crate) fn apply(shaders: &[Arc<Shader>], draw: &State) -> Option<Vec<Arc<Shader>>> {
    apply_inner(shaders, draw, enabled(), max_twins(), try_admit_global)
}

fn apply_inner(
    shaders: &[Arc<Shader>],
    draw: &State,
    is_enabled: bool,
    limit: usize,
    admit: impl FnOnce(&str, u8, usize) -> bool,
) -> Option<Vec<Arc<Shader>>> {
    let pixels = draw.quad_bits.filter(|_| is_enabled)?;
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
        if !admit(discard.source_hash(), pixels, limit) {
            return None;
        }
        let _ = count(&MASKED_BINDS);
        let depth_only = count(&NO_PIXEL_STAGE);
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
mod discard_only_tests {
    use super::*;
    use victory_spirv_emit::disasm::disassemble_spv;

    fn validate_vulkan13(spirv: &[u8]) {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            panic!("spirv-val not available in PATH");
        };
        child.stdin.take().unwrap().write_all(spirv).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env vulkan1.3 failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            disassemble_spv(spirv).unwrap_or_default()
        );
    }

    #[test]
    fn discard_only_container_translates_and_validates_with_demote_and_kill() {
        let t = victory_spirv_emit::translate(discard_only_container()).expect("empty PS container translates");
        assert_eq!(t.stage, victory_shader::native::HwStage::Ps);
        assert!(t.vertex_inputs.is_empty());
        assert!(t.vertex_outputs.is_empty());
        validate_vulkan13(&t.spirv);

        for demote in [true, false] {
            for pixels in [0u8, 0b0001, 0b0101, 0b1010, 0b1110] {
                let m = super::super::quad_mask_spirv::masked(&t.spirv, pixels, demote)
                    .expect("rewrite ok")
                    .expect("fragment module rewritten");
                validate_vulkan13(&m);
                let text = disassemble_spv(&m).expect("disassembles");
                assert!(text.contains("BuiltIn FragCoord"), "{text}");
                assert!(!text.contains("EarlyFragmentTests"), "{text}");
                assert!(!text.contains("Output"), "discard-only stage has no color outputs: {text}");
                if demote {
                    assert!(text.contains("OpDemoteToHelperInvocation"), "{text}");
                    assert!(!text.contains("OpKill"), "{text}");
                } else {
                    assert!(text.contains("OpKill"), "{text}");
                    assert!(!text.contains("OpDemoteToHelperInvocation"), "{text}");
                }
            }
        }
    }

    #[test]
    fn discard_only_twin_is_shared_and_distinct_per_mask() {
        let a = discard_only_twin(0b0101);
        let b = discard_only_twin(0b0101);
        let c = discard_only_twin(0b1010);
        assert!(Arc::ptr_eq(&a, &b));
        assert_ne!(a.hash(), c.hash());
        assert_eq!(a.stage, "pixel");
        assert_eq!(a.quad_pixels(), Some(0b0101));
        assert_eq!(a.source_hash(), c.source_hash());
        assert!(any_twin(&[a]));
    }

    #[test]
    fn apply_attaches_discard_only_stage_for_depth_only_binds() {
        let vs = crate::pipeline::test_shader_with_hash("vertex", "1122334455667788");
        let ms = crate::pipeline::test_shader_with_hash("mesh", "8877665544332211");
        let mut draw = State::default();
        draw.quad_bits = Some(0b0101);
        if enabled() {
            let v = apply(&[vs.clone()], &draw).expect("depth-only VS gets discard-only PS");
            assert_eq!(v.len(), 2);
            assert!(Arc::ptr_eq(&v[0], &vs));
            assert_eq!(v[1].stage, "pixel");
            assert_eq!(v[1].quad_pixels(), Some(0b0101));

            let m = apply(&[ms.clone()], &draw).expect("depth-only MS gets discard-only PS");
            assert_eq!(m.len(), 2);
            assert!(Arc::ptr_eq(&m[0], &ms));
            assert_eq!(m[1].stage, "pixel");
            assert_eq!(m[1].quad_pixels(), Some(0b0101));
        } else {
            assert!(apply(&[vs], &draw).is_none());
        }
    }

    #[test]
    fn discard_only_container_matches_its_source_hash() {
        let twin = discard_only_twin(0b0011);
        let expected = victory_core::hash::hash(discard_only_container()).to_hex()[..16].to_owned();
        assert_eq!(twin.source_hash(), expected);
        assert_eq!(twin.container(), discard_only_container());
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn max_twins_env_parsing_supports_default_override_and_unlimited() {
        assert_eq!(parse_max_twins(None), DEFAULT_MAX_TWINS);
        assert_eq!(parse_max_twins(Some("")), DEFAULT_MAX_TWINS);
        assert_eq!(parse_max_twins(Some("bogus")), DEFAULT_MAX_TWINS);
        assert_eq!(parse_max_twins(Some("0")), 0);
        assert_eq!(parse_max_twins(Some(" 64 ")), 64);
    }

    #[test]
    fn budget_caps_new_twins_but_keeps_admitted_ones_alive() {
        let mut budget = TwinBudget::default();
        assert!(budget.try_admit("aaaa000000000001", 0b0001, 2));
        assert!(budget.try_admit("aaaa000000000001", 0b0010, 2));
        assert_eq!(budget.count, 2);

        // Already-admitted twins remain usable even when the budget is full.
        assert!(budget.try_admit("aaaa000000000001", 0b0001, 2));
        assert!(budget.try_admit("aaaa000000000001", 0b0010, 2));
        assert_eq!(budget.count, 2);

        // New mask for the same shader or a new shader is rejected once full.
        assert!(!budget.try_admit("aaaa000000000001", 0b0100, 2));
        assert!(!budget.try_admit("bbbb000000000002", 0b0001, 2));
        assert_eq!(budget.count, 2);

        // Limit 0 means unlimited.
        assert!(budget.try_admit("bbbb000000000002", 0b0001, 0));
        assert!(budget.try_admit("cccc000000000003", 0b1110, 0));
        assert_eq!(budget.count, 4);
    }

    #[test]
    fn apply_over_cap_returns_none_and_increments_capped_counter() {
        let _serial = crate::test_serial::lock();
        let vs = crate::pipeline::test_shader_with_hash("vertex", "1111222233334444");
        let ps1 = crate::pipeline::test_shader_with_hash("pixel", "aaaa111122223333");
        let ps2 = crate::pipeline::test_shader_with_hash("pixel", "bbbb111122223333");
        let mut draw = State::default();
        draw.quad_bits = Some(0b0101);

        let mut budget = TwinBudget::default();
        let capped_before = capped_count();
        fn admit_with(budget: &mut TwinBudget, hash: &str, pixels: u8, limit: usize) -> bool {
            let ok = budget.try_admit(hash, pixels, limit);
            if !ok {
                let _ = count(&CAPPED);
            }
            ok
        }

        // First twin admitted under cap 1.
        let first = apply_inner(&[vs.clone(), ps1.clone()], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
        assert!(first.is_some());
        assert!(any_twin(first.as_deref().unwrap()));
        assert_eq!(capped_count(), capped_before);

        // Re-binding the already-admitted twin still succeeds at cap 1.
        let repeat = apply_inner(&[vs.clone(), ps1], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
        assert!(repeat.is_some());
        assert_eq!(capped_count(), capped_before);

        // Second distinct twin exceeds cap 1 -> returns None (plain fallback) and counts capped.
        let over = apply_inner(&[vs.clone(), ps2], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
        assert!(over.is_none());
        assert_eq!(capped_count(), capped_before + 1);

        // Depth-only discard twin also respects the same budget.
        let depth_over = apply_inner(&[vs], &draw, true, 1, |h, p, l| admit_with(&mut budget, h, p, l));
        assert!(depth_over.is_none());
        assert_eq!(capped_count(), capped_before + 2);
    }

    #[test]
    fn twin_priority_sorts_strictly_after_all_primary_graphics_classes() {
        use crate::pipeline::async_make::{GraphicsClass, graphics_priority};
        use crate::pipeline::async_queue::DEFERRED_TIER;

        let tiny_twin = twin_priority(16);
        let huge_twin = twin_priority(10 * 1024 * 1024);
        assert_eq!(tiny_twin >> 24, DEFERRED_TIER);
        assert_eq!(huge_twin >> 24, DEFERRED_TIER);

        for primary in [
            graphics_priority(GraphicsClass::Lighting(0), 2 * 1024 * 1024),
            graphics_priority(GraphicsClass::Lighting(2), 2 * 1024 * 1024),
            graphics_priority(GraphicsClass::GBuffer, 2 * 1024 * 1024),
            graphics_priority(GraphicsClass::Secondary, 2 * 1024 * 1024),
        ] {
            assert!(
                (primary >> 24) < (tiny_twin >> 24),
                "primary tier {} must beat twin tier {}",
                primary >> 24,
                tiny_twin >> 24
            );
        }
    }

    #[test]
    fn enabled_defaults_on_and_disables_with_zero_off_or_false() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("true")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some(" 0 ")));
        assert!(!enabled_from(Some("off")));
        assert!(!enabled_from(Some("OFF")));
        assert!(!enabled_from(Some("false")));
        assert!(!enabled_from(Some(" False ")));
    }
}
