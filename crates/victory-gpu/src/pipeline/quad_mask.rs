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
//! ([`super::quad_mask_spirv`]); until that variant is made the list keeps the
//! plain pipeline (a miss draws whole, as before).
//!
//! The variant is a **twin shader**: the pixel [`Shader`] under another name
//! (`<hash>` mixed with the kept set) that shares the container and is
//! translated as its source (`Shader::source_hash`), so pipeline keys, the
//! graphics-library part keys and the async slots need no new field. Twins are
//! not entered in the persistent warm book (a name nothing else can find).
//!
//! `VICTORY_QUAD_MASK=1` turns it on (default off: CPU-proved only, no GPU run);
//! it is a translation-time key, so a warm made without it does not contain the
//! variants (they compile on first use).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::Shader;
use super::draw_state::State;

/// Binds that took a masked twin.
static MASKED_BINDS: AtomicU64 = AtomicU64::new(0);
/// Masks that leave pixels out, seen by `OMSetSampleMaskX` (switch on or off).
static MASKS_SEEN: AtomicU64 = AtomicU64::new(0);
/// Twin pixel modules rewritten / refused / left plain.
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Masked binds of a pipeline with no pixel stage (drawn whole).
static NO_PIXEL_STAGE: AtomicU64 = AtomicU64::new(0);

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
    ] {
        out.push((format!("quad_mask.{name}"), counter.load(Ordering::Relaxed)));
    }
}

/// `VICTORY_QUAD_MASK=1`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUAD_MASK").is_some_and(|v| v == "1"))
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
    static TWINS: Mutex<Option<HashMap<(String, u8), Arc<Shader>>>> = Mutex::new(None);
    let plain = source.source_hash().to_owned();
    TWINS
        .lock()
        .get_or_insert_with(HashMap::new)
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

/// `shaders` with the pixel stage swapped for its twin under the mask in force,
/// or `None` for the plain pipeline: switch off, no mask that leaves pixels
/// out, or no pixel stage to discard in.
pub(crate) fn apply(shaders: &[Arc<Shader>], draw: &State) -> Option<Vec<Arc<Shader>>> {
    let pixels = draw.quad_bits.filter(|_| enabled())?;
    if !shaders.iter().any(|s| s.stage == "pixel") {
        count(&NO_PIXEL_STAGE);
        return None;
    }
    let n = count(&MASKED_BINDS);
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(pixels = format_args!("{pixels:04b}"), n, "quad mask: a bind takes the masked pixel shader");
    }
    Some(shaders.iter().map(|s| if s.stage == "pixel" { twin_of(s, pixels) } else { Arc::clone(s) }).collect())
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
