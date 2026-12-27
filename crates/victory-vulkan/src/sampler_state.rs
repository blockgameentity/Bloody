//! Console samplers (S#) as Vulkan samplers (`VICTORY_SAMPLER_STATE`, default on;
//! `0`/`off`/`false` disables).
//!
//! Set 1 binding 1 is an array of [`SAMPLER_COUNT`] samplers. A translated
//! `image_sample*` computes `victory_shader::sampler_state::index` from the
//! four S# words in its SGPRs and samples the combined image of binding 0
//! through `array[index]` (`OpSampledImage`), so the sampler the title asked
//! for is the one used, whatever its source (a literal built in shader code,
//! a sampler heap entry the host wrote the words of). The host writes a
//! sampler into the bucket of every S# it learns of; a bucket nobody wrote
//! holds the default (the stand-in sampler / a less-equal comparison one).

use ash::vk;
use victory_shader::sampler_state::{COMPARE_HALF, SAMPLER_COUNT, Sharp, canonical, dense_index, index};

/// Whether the switch is on (and the layout carries the array).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var_os("VICTORY_SAMPLER_STATE").as_deref()))
}

pub(crate) fn enabled_from(value: Option<&std::ffi::OsStr>) -> bool {
    !value
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| ["0", "off", "false"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// The set and binding of the array in Set 1.
pub const SAMPLER_BINDING: u32 = 1;

/// What the adapter allows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caps {
    pub anisotropy: bool,
    pub max_anisotropy: f32,
    pub max_lod_bias: f32,
    pub mirror_clamp: bool,
    pub filter_minmax: bool,
}

impl Caps {
    pub fn query(device: &crate::device::Device) -> Caps {
        // SAFETY: the physical device belongs to the instance.
        let (p, f) = unsafe {
            (
                device.instance().get_physical_device_properties(device.physical()),
                device.instance().get_physical_device_features(device.physical()),
            )
        };
        Caps {
            anisotropy: f.sampler_anisotropy == vk::TRUE,
            max_anisotropy: p.limits.max_sampler_anisotropy,
            max_lod_bias: p.limits.max_sampler_lod_bias,
            mirror_clamp: device.extensions.mirror_clamp,
            filter_minmax: device.extensions.filter_minmax,
        }
    }
}

fn address(mode: u8, caps: Caps) -> vk::SamplerAddressMode {
    match mode {
        0 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        2 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        3 | 5 | 7 if caps.mirror_clamp => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        3 | 5 | 7 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        _ => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

fn compare_op(func: u8) -> vk::CompareOp {
    [
        vk::CompareOp::NEVER,
        vk::CompareOp::LESS,
        vk::CompareOp::EQUAL,
        vk::CompareOp::LESS_OR_EQUAL,
        vk::CompareOp::GREATER,
        vk::CompareOp::NOT_EQUAL,
        vk::CompareOp::GREATER_OR_EQUAL,
        vk::CompareOp::ALWAYS,
    ][usize::from(func & 7)]
}

/// The `VkSamplerCreateInfo` of S# `w`: `compare` makes the comparison
/// variant (with the S#'s function). Not expressed: `FORCE_UNNORMALIZED`,
/// custom border colours. The registry chains reduction state separately.
pub fn create_info(w: [u32; 4], compare: bool, caps: Caps) -> vk::SamplerCreateInfo<'static> {
    let s = Sharp::decode(w);
    let linear = |f: u8| if f == 1 || f == 3 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let aniso = (s.mag >= 2 || s.min >= 2) && caps.anisotropy && s.aniso_log2 > 0;
    // No mip filter reads the first level the S# minimum allows. Vulkan picks mag or min filter by
    // the *clamped* LOD, so a range of zero width would use the mag filter for every footprint: a
    // quarter level (the specification's own recipe) keeps both filters and still rounds to it.
    let (min_lod, max_lod) = if s.mip == 0 {
        (s.min_lod, s.min_lod + no_mip_range())
    } else {
        (s.min_lod, s.max_lod.max(s.min_lod))
    };
    let floor = min_lod_floor();
    let (min_lod, max_lod) = (min_lod.max(floor), max_lod.max(floor));
    vk::SamplerCreateInfo::default()
        .mag_filter(linear(s.mag))
        .min_filter(linear(s.min))
        .mipmap_mode(if s.mip == 2 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(address(s.address[0], caps))
        .address_mode_v(address(s.address[1], caps))
        .address_mode_w(address(s.address[2], caps))
        .mip_lod_bias(s.lod_bias.clamp(-caps.max_lod_bias, caps.max_lod_bias))
        .anisotropy_enable(aniso)
        .max_anisotropy(if aniso {
            ((1u32 << s.aniso_log2) as f32).min(caps.max_anisotropy)
        } else {
            1.0
        })
        .compare_enable(compare)
        .compare_op(if compare { compare_op(s.compare_func) } else { vk::CompareOp::NEVER })
        .min_lod(min_lod)
        .max_lod(max_lod)
        .border_color(match s.border {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        })
}

/// The default of an unwritten bucket: the stand-in's linear clamp, and for
/// the comparison half a less-equal comparison of the same.
pub fn default_info(compare: bool, caps: Caps) -> vk::SamplerCreateInfo<'static> {
    // Bilinear (1), linear mips (2), clamp (2), LOD 0..15.99, less-equal (3).
    let w = [0x92 | 3 << 12, 0xFFF << 12, 1 << 20 | 1 << 22 | 2 << 26, 0];
    create_info(w, compare, caps)
}

// Comparison samplers require weighted averaging. Unsupported devices keep that default too.
pub fn reduction_mode(w: [u32; 4], compare: bool, caps: Caps) -> Option<vk::SamplerReductionMode> {
    if compare || !caps.filter_minmax {
        return None;
    }
    match Sharp::decode(w).reduction {
        1 => Some(vk::SamplerReductionMode::MIN),
        2 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    }
}

/// The samplers made for the S# seen so far.
pub struct Registry {
    device: crate::device::DeviceTable,
    caps: Caps,
    made: parking_lot::RwLock<State>,
}

#[derive(Default)]
struct State {
    /// NEVER has zero comparison bits, exactly like a plain sample. The
    /// Vulkan compareEnable flag must therefore be part of the object key.
    made: crate::descriptor::fx::FxHashMap<([u32; 4], bool), vk::Sampler>,
    /// Indices already include the comparison half.
    slots: crate::descriptor::fx::FxHashMap<u32, [u32; 4]>,
    collisions: u32,
}

/// Fewer than NVIDIA's `maxSamplerAllocationCount` (4000), with room for the
/// stand-ins and the other users.
const MAX_MADE: usize = 1500;

impl Registry {
    pub fn new(device: &crate::device::Device) -> Registry {
        Registry {
            device: crate::device::DeviceTable::of(device.device()),
            caps: Caps::query(device),
            made: parking_lot::RwLock::new(State::default()),
        }
    }

    pub fn caps(&self) -> Caps {
        self.caps
    }

    /// Populate the dense slots named by specialization constants, or the
    /// hashed slots addressed by dynamic sampler words. Keep the two separate:
    /// literal metadata can omit comparison bits irrelevant to a plain sample.
    pub fn learn(&self, w: [u32; 4], literal: bool, mut write: impl FnMut(u32, vk::Sampler)) -> u32 {
        let keys = [canonical(w, false), canonical(w, true)];
        let slots = if literal {
            [dense_index(w, false), dense_index(w, true)]
        } else {
            [index(w, false), index(w, true)]
        };
        // Fast path: repeat hits for already-learned S# only take a shared read lock.
        {
            let st = self.made.read();
            if st.slots.get(&slots[0]) == Some(&keys[0])
                && st.slots.get(&slots[1]) == Some(&keys[1])
            {
                return 0;
            }
        }
        let mut fresh = 0;
        let mut st = self.made.write();
        for (i, compare) in [false, true].into_iter().enumerate() {
            let key = keys[i];
            let slot = slots[i];
            if let Some(have) = st.slots.get(&slot) {
                if *have != key {
                    st.collisions += 1;
                }
                continue;
            }
            let sampler = match st.made.get(&(key, compare)) {
                Some(s) => *s,
                None if st.made.len() >= MAX_MADE => continue,
                None => {
                    let mut info = create_info(w, compare, self.caps);
                    let mut reduction = vk::SamplerReductionModeCreateInfo::default();
                    if let Some(mode) = reduction_mode(w, compare, self.caps) {
                        reduction.reduction_mode = mode;
                        info.p_next = std::ptr::from_ref(&reduction).cast();
                    }
                    // SAFETY: the optional reduction node lives through creation on this device.
                    match unsafe { self.device.create_sampler(&info, None) } {
                        Ok(s) => {
                            st.made.insert((key, compare), s);
                            fresh += 1;
                            s
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "vkCreateSampler for an S# failed");
                            continue;
                        }
                    }
                }
            };
            st.slots.insert(slot, key);
            write(slot, sampler);
        }
        fresh
    }

    pub fn made(&self) -> usize {
        self.made.read().made.len()
    }

    pub fn collisions(&self) -> u32 {
        self.made.read().collisions
    }
}

impl Drop for Registry {
    fn drop(&mut self) {
        for s in self.made.get_mut().made.values() {
            // SAFETY: made by this registry on this device.
            unsafe { self.device.destroy_sampler(*s, None) };
        }
    }
}

const _: () = assert!(SAMPLER_COUNT == 2 * COMPARE_HALF);

#[cfg(test)]
#[path = "sampler_state_tests.rs"]
mod tests;

/// `VICTORY_SAMPLER_NOMIP_RANGE=0`: a sampler with no mip filter gets `maxLod == minLod` (old).
fn no_mip_range() -> f32 {
    static RANGE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *RANGE.get_or_init(|| {
        if std::env::var_os("VICTORY_SAMPLER_NOMIP_RANGE").is_some_and(|v| v == "0") { 0.0 } else { 0.25 }
    })
}

/// `VICTORY_SAMPLER_MIN_LOD=<lod>` (diagnostic, off): every S# sampler skips the levels finer
/// than `lod` (min and max LOD raised to it), to tell a texture whose fine levels hold no
/// texels yet (streaming) from a wrong texture: the picture fills in if the fine levels are it.
fn min_lod_floor() -> f32 {
    static FLOOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("VICTORY_SAMPLER_MIN_LOD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0)
    })
}
