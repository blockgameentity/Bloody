//! `VICTORY_MESH_PROBE`: a diagnostic on the clip-space positions mesh programs
//! export (off by default; part of the shader cache key).
//!
//! - `wcull`: a vertex whose position is not finite, or whose `|w| < EPS`, is
//!   exported as NaN, so every primitive using it is dropped by the
//!   rasteriser instead of reaching the screen edge as a sliver;
//! - `wcull:far`: also a vertex outside `FAR * |w|` in x or y.
//!
//! Each exported vertex is counted into a host buffer whose device address the
//! host writes into parameter slot [`SLOT`] (`victory_vulkan::mesh_probe`):
//! per program bucket ([`bucket`] of the program hash), `[vertices, bad w,
//! far]` as `u32`s. A null slot counts nothing.
//!
//! Per vertex, not per primitive: a primitive's three vertices are written by
//! other lanes, and reading their flags needs a workgroup barrier between the
//! vertex and primitive exports, which the translated program's divergent
//! export blocks do not allow. A NaN vertex drops its primitives just the same.

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;

/// The parameter-block slot carrying the counter buffer's address
/// (`victory_vulkan::mesh_probe::SLOT`; shared with the slice stamping, which
/// is off unless `VICTORY_SLICE_STAMP=1`).
pub const SLOT: u32 = 61;
/// Program buckets in the counter buffer.
pub const BUCKETS: u32 = 4096;
/// `u32` counters per bucket: vertices, bad w, far.
pub const WORDS: u32 = 3;
/// `|w|` below this is degenerate.
pub const EPS: f32 = 1e-5;
/// `|x|` or `|y|` beyond `FAR * |w|` is far off screen.
pub const FAR: f32 = 64.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    Off,
    WCull,
    WCullFar,
}

pub fn parse(v: Option<&str>) -> Probe {
    match v {
        Some("wcull") => Probe::WCull,
        Some("wcull:far") => Probe::WCullFar,
        _ => Probe::Off,
    }
}

pub fn probe() -> Probe {
    parse(std::env::var("VICTORY_MESH_PROBE").ok().as_deref())
}

/// The bucket of a program hash (its first 16 hex digits).
pub fn bucket(hash: &str) -> u32 {
    let digits = &hash[..hash.len().min(16)];
    (u64::from_str_radix(digits, 16).unwrap_or(0) % u64::from(BUCKETS)) as u32
}

impl Emitter<'_> {
    /// The position `value` (`vec4` of `parts`) as the probe exports it, after
    /// counting the vertex. `value` when the probe is off.
    pub(super) fn mesh_probe_position(&mut self, b: &mut Builder, value: Id, parts: &[Id]) -> Id {
        let mode = probe();
        if mode == Probe::Off || parts.len() != 4 {
            return value;
        }
        let bool_ = self.types.bool_;
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let [x, y, z, w] = [parts[0], parts[1], parts[2], parts[3]];
        let mut nonfinite = b.constant_bool(false);
        for c in [x, y, z, w] {
            let nan = b.isnan(bool_, c);
            let inf = b.isinf(bool_, c);
            let either = b.logical_or(bool_, nan, inf);
            nonfinite = b.logical_or(bool_, nonfinite, either);
        }
        let eps = b.constant_f32(EPS);
        let neg_eps = b.constant_f32(-EPS);
        let below = b.ford_less_than(bool_, w, eps);
        let above = b.ford_greater_than(bool_, w, neg_eps);
        let small = b.logical_and(bool_, below, above);
        let bad = b.logical_or(bool_, nonfinite, small);
        let zero = b.constant_f32(0.0);
        let abs = |b: &mut Builder, v: Id| {
            let neg = b.fnegate(f32_, v);
            let lt = b.ford_less_than(bool_, v, zero);
            b.select(f32_, lt, neg, v)
        };
        let aw = abs(b, w);
        let ax = abs(b, x);
        let ay = abs(b, y);
        let k = b.constant_f32(FAR);
        let reach = b.fmul(f32_, aw, k);
        let fx = b.ford_greater_than(bool_, ax, reach);
        let fy = b.ford_greater_than(bool_, ay, reach);
        let far_any = b.logical_or(bool_, fx, fy);
        let not_bad = b.logical_not(bool_, bad);
        let far = b.logical_and(bool_, far_any, not_bad);
        let cull = if mode == Probe::WCullFar { b.logical_or(bool_, bad, far) } else { bad };
        self.mesh_probe_count(b, bad, far);
        let nan = b.constant_f32(f32::NAN);
        let out: Vec<Id> = parts.iter().map(|&c| b.select(f32_, cull, nan, c)).collect();
        let _ = u32_;
        b.composite_construct(self.types.f32_4, &out)
    }

    /// Adds one vertex, and `bad` / `far` as 0 or 1, to this program's bucket.
    fn mesh_probe_count(&mut self, b: &mut Builder, bad: Id, far: Id) {
        let Some(block) = self.parameters else { return };
        let bool_ = self.types.bool_;
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let index = b.constant_u32(SLOT);
        let at = b.access_chain(ptr_ty, array, &[index]);
        let address = b.load(u64_, at);
        let null = b.constant_u64(0);
        let live = b.inotequal(bool_, address, null);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(live, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let words = self.physical_array(b);
        let dwords_ty = b.pointer(StorageClass::PhysicalStorageBuffer, words);
        let dwords = b.convert_u_to_ptr(dwords_ty, address);
        let base = bucket(&victory_shader::emit::program()) * WORDS;
        let one = b.constant_u32(1);
        let nothing = b.constant_u32(0);
        let scope = b.constant_u32(1).0; // Device
        let relaxed = b.constant_u32(0).0;
        let word_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
        let bad_n = b.select(u32_, bad, one, nothing);
        let far_n = b.select(u32_, far, one, nothing);
        for (k, n) in [(0u32, one), (1, bad_n), (2, far_n)] {
            let i = b.constant_u32(base + k);
            let p = b.access_chain(word_ptr, dwords, &[i]);
            b.atomic_iadd(u32_, p, scope, relaxed, n);
        }
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_and_the_buckets() {
        assert_eq!(parse(None), Probe::Off);
        assert_eq!(parse(Some("1")), Probe::Off);
        assert_eq!(parse(Some("wcull")), Probe::WCull);
        assert_eq!(parse(Some("wcull:far")), Probe::WCullFar);
        assert_eq!(bucket("0000000000001001"), 1);
        assert_eq!(bucket("be45bb1201a39982"), (0xbe45bb1201a39982u64 % 4096) as u32);
        assert_eq!(bucket("be45bb1201a39982ffff"), bucket("be45bb1201a39982"), "only 16 digits count");
        assert_eq!(bucket("zz"), 0);
    }
}
