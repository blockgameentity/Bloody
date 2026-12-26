//! `VICTORY_MESH_PROBE`: a diagnostic on the clip-space positions mesh programs
//! export (off by default; part of the shader cache key).
//!
//! - `wcull`: a vertex whose position is not finite, or whose `|w| < EPS`, is
//!   exported as NaN, so every primitive using it is dropped by the
//!   rasteriser instead of reaching the screen edge as a sliver;
//! - `wcull:far`: also a vertex outside `FAR * |w|` in x or y.
//! - `count`: the counters of `naninit` below, without its writes (the program draws as it
//!   would).
//! - `empty`: counts the workgroups that emit nothing ([`EMPTY_FIELDS`]), five adds per workgroup, and
//!   changes no output.
//! - `naninit`: at the allocation (`OpSetMeshOutputsEXT`) every vertex slot
//!   below the allocated count gets a NaN position. Primitive slots always
//!   start with a degenerate triangle. A real export later
//!   in the same invocation overwrites its own slot (a slot is written only by
//!   the invocation of that index), so no barrier is needed. A slot that no
//!   export wrote then draws nothing instead of whatever the output memory
//!   held (a vertex at clip `(0, 0, z, w)` is a fan converging on the screen
//!   centre).
//!
//! Each exported vertex is counted into a host buffer whose device address the
//! host writes into parameter slot [`SLOT`] (`victory_vulkan::mesh_probe`):
//! per program bucket ([`bucket`] of the program hash), [`WORDS`] `u32`s. A
//! null slot counts nothing.
//! - `wcull*`: `[vertices, bad w, far]`, the rest 0;
//! - `naninit`: `[vertex slots allocated, positions exported, primitive slots
//!   allocated, primitives exported]`, so allocated minus exported is what kept
//!   the NaN (or the degenerate triangle); then by host subgroup k =
//!   `min(LocalInvocationIndex >> 5, 3)` (the console wave is `k >> 1`, its
//!   lower 32 lanes the even k): vertex slots allocated `4 + k`, positions
//!   exported `8 + k`, a histogram of the allocated vertex count `12 + h` (0-32,
//!   33-64, 65-96, 97+), primitive slots allocated `16 + k`, primitives
//!   exported `20 + k`; invocations that reached the title's position export
//!   `24 + k` and primitive export `28 + k` (before the allocation guard). Words 32-71:
//!   readfirstlane agreement and pointer-guard refusals; 72 the refused-address cursor and
//!   80-111 the first 16 refused addresses ([`super::mesh_probe_sites`]); 112-191 the seed
//!   comparison ([`super::mesh_probe_seeds`]).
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
/// `u32` counters per bucket (see the module doc for each mode's four).
pub const WORDS: u32 = 196;
/// Words 0.. of a bucket under `empty`, in order (`victory_vulkan::mesh_probe::empty::FIELDS`).
pub const EMPTY_FIELDS: [&str; 6] = ["groups", "zero_groups", "dummy_groups", "verts", "prims", "killed_verts"];
/// `|w|` below this is degenerate.
pub const EPS: f32 = 1e-5;
/// `|x|` or `|y|` beyond `FAR * |w|` is far off screen.
pub const FAR: f32 = 64.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    Off,
    WCull,
    WCullFar,
    NanInit,
    /// `count`: every counter `naninit` keeps (and the seed comparison), without the NaN and
    /// degenerate-triangle writes: the program draws what it drew.
    Count,
    /// `empty`: workgroups by what they allocated, and the vertices exported at `(0, 0, 0, 1)`.
    Empty,
}

pub fn parse(v: Option<&str>) -> Probe {
    match v {
        Some("wcull") => Probe::WCull,
        Some("wcull:far") => Probe::WCullFar,
        Some("naninit") => Probe::NanInit,
        Some("count") => Probe::Count,
        Some("empty") => Probe::Empty,
        _ => Probe::Off,
    }
}

/// A counter of a bucket: a fixed word, or a fixed word plus a computed offset.
#[derive(Clone, Copy)]
pub(crate) enum Word {
    At(u32),
    Plus(u32, Id),
    /// The bucket's base plus a computed word.
    Dyn(Id),
}

pub fn probe() -> Probe {
    parse(std::env::var("VICTORY_MESH_PROBE").ok().as_deref())
}

/// `naninit` or `count`: the counters (and the readfirstlane, refusal and seed records) are kept.
pub fn counting() -> bool {
    // The compute form of a mesh program has no output arrays to probe.
    matches!(probe(), Probe::NanInit | Probe::Count) && !victory_shader::emit::mesh_fallback()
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
        if matches!(mode, Probe::NanInit | Probe::Count) {
            let one = b.constant_u32(1);
            let mut adds = vec![(Word::At(1), one)];
            if let Some(k) = self.mesh_probe_subgroup(b) {
                adds.push((Word::Plus(8, k), one));
            }
            self.mesh_probe_add(b, &adds);
            return self.mesh_cull_position(b, value, parts);
        }
        if mode == Probe::Empty {
            self.mesh_empty_killed(b, parts);
        }
        if matches!(mode, Probe::Off | Probe::Empty) {
            return self.mesh_cull_position(b, value, parts);
        }
        if parts.len() != 4 {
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
        let one = b.constant_u32(1);
        let nothing = b.constant_u32(0);
        let bad_n = b.select(u32_, bad, one, nothing);
        let far_n = b.select(u32_, far, one, nothing);
        self.mesh_probe_add(b, &[(Word::At(0), one), (Word::At(1), bad_n), (Word::At(2), far_n)]);
        let nan = b.constant_f32(f32::NAN);
        let out: Vec<Id> = parts.iter().map(|&c| b.select(f32_, cull, nan, c)).collect();
        b.composite_construct(self.types.f32_4, &out)
    }

    /// `naninit`: an invocation reached the title's export of a position
    /// (`24 + k`) or a primitive (`28 + k`), before the allocation guard.
    pub(super) fn mesh_probe_reached(&mut self, b: &mut Builder, primitive: bool) {
        if counting()
            && let Some(k) = self.mesh_probe_subgroup(b)
        {
            let one = b.constant_u32(1);
            self.mesh_probe_add(b, &[(Word::Plus(if primitive { 28 } else { 24 }, k), one)]);
        }
    }

    /// `naninit`: one primitive exported (in the export's write block).
    pub(super) fn mesh_probe_primitive(&mut self, b: &mut Builder) {
        if counting() {
            let one = b.constant_u32(1);
            let mut adds = vec![(Word::At(3), one)];
            if let Some(k) = self.mesh_probe_subgroup(b) {
                adds.push((Word::Plus(20, k), one));
            }
            self.mesh_probe_add(b, &adds);
        }
    }

    /// `naninit`, right after `OpSetMeshOutputsEXT(verts, prims)`: a NaN
    /// position in every vertex slot this invocation owns (`LocalInvocationIndex +
    /// k * threads`), and invocation 0 counts the allocation.
    pub(crate) fn mesh_naninit(&mut self, b: &mut Builder, verts: Id, prims: Id) {
        if probe() == Probe::Empty {
            self.mesh_empty_allocated(b, verts, prims);
            return;
        }
        if !counting() {
            return;
        }
        let write = probe() == Probe::NanInit;
        let Some(idx_row) = self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied() else {
            return;
        };
        let threads = match &self.program.io {
            victory_shader::native::StageIo::Ms(ms) => ms.threads.clamp(1, 128),
            _ => 64,
        };
        let (max_v, _) = self.mesh_limits;
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        self.flush_and_clear_ssa(b);
        let lid = b.load(u32_, idx_row.variable.id);
        if write && let Some(pos) = self.interface.position {
            let nan = b.constant_f32(f32::NAN);
            let v = b.composite_construct(self.types.f32_4, &[nan, nan, nan, nan]);
            let ptr = b.pointer(StorageClass::Output, self.types.f32_4);
            for k in 0..max_v.div_ceil(threads) {
                let off = b.constant_u32(k * threads);
                let slot = b.iadd(u32_, lid, off);
                let ok = b.ult(bool_, slot, verts);
                self.mesh_probe_if(b, ok, |b, _| {
                    let zero = b.constant_u32(0);
                    let at = b.access_chain(ptr, pos.variable.id, &[slot, zero]);
                    b.store(at, v);
                });
            }
        }
        let zero = b.constant_u32(0);
        let first = b.iequal(bool_, lid, zero);
        self.mesh_probe_if(b, first, |b, e| {
            let mut adds = vec![(Word::At(0), verts), (Word::At(2), prims)];
            // Per host subgroup k: the slots it owns, clamp(count - 32k, 0, 32).
            let c32 = b.constant_u32(32);
            for k in 0..4u32 {
                for (word, count) in [(4, verts), (16, prims)] {
                    let lo = b.constant_u32(32 * k);
                    let above = b.ugt(bool_, count, lo);
                    let d = b.isub(u32_, count, lo);
                    let d = b.select(u32_, above, d, zero);
                    let big = b.ugt(bool_, d, c32);
                    let n = b.select(u32_, big, c32, d);
                    adds.push((Word::At(word + k), n));
                }
            }
            // Histogram of the allocated vertices: 0-32, 33-64, 65-96, 97+.
            let one = b.constant_u32(1);
            let five = b.constant_u32(5);
            let three = b.constant_u32(3);
            let less = b.isub(u32_, verts, one);
            let h = b.shift_right_logical(u32_, less, five);
            let none = b.iequal(bool_, verts, zero);
            let h = b.select(u32_, none, zero, h);
            let over = b.ugt(bool_, h, three);
            let h = b.select(u32_, over, three, h);
            adds.push((Word::Plus(12, h), one));
            e.mesh_probe_add(b, &adds);
        });
        self.flush_and_clear_ssa(b);
    }

    /// `empty`, right after the allocation: invocation 0 counts the workgroup by its counts.
    fn mesh_empty_allocated(&mut self, b: &mut Builder, verts: Id, prims: Id) {
        let Some(idx_row) = self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied() else {
            return;
        };
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        self.flush_and_clear_ssa(b);
        let lid = b.load(u32_, idx_row.variable.id);
        let zero = b.constant_u32(0);
        let first = b.iequal(bool_, lid, zero);
        self.mesh_probe_if(b, first, |b, e| {
            let (one, three) = (b.constant_u32(1), b.constant_u32(3));
            let no_verts = b.iequal(bool_, verts, zero);
            let no_prims = b.iequal(bool_, prims, zero);
            let nothing = b.logical_or(bool_, no_verts, no_prims);
            // One or two vertices are no triangle: the title's (1, 1) with a null primitive.
            let few = b.ult(bool_, verts, three);
            let something = b.logical_not(bool_, nothing);
            let dummy = b.logical_and(bool_, few, something);
            let nothing_n = b.select(u32_, nothing, one, zero);
            let dummy_n = b.select(u32_, dummy, one, zero);
            e.mesh_probe_add(
                b,
                &[
                    (Word::At(0), one),
                    (Word::At(1), nothing_n),
                    (Word::At(2), dummy_n),
                    (Word::At(3), verts),
                    (Word::At(4), prims),
                ],
            );
        });
        self.flush_and_clear_ssa(b);
    }

    /// `empty`: counts a vertex exported at `(0, 0, 0, 1)`, where the title puts a hidden instance.
    fn mesh_empty_killed(&mut self, b: &mut Builder, parts: &[Id]) {
        let &[x, y, z, w] = parts else { return };
        let bool_ = self.types.bool_;
        let (zero, one) = (b.constant_f32(0.0), b.constant_f32(1.0));
        let mut killed = b.ford_equal(bool_, w, one);
        for c in [x, y, z] {
            let at_zero = b.ford_equal(bool_, c, zero);
            killed = b.logical_and(bool_, killed, at_zero);
        }
        self.mesh_probe_if(b, killed, |b, e| {
            let one = b.constant_u32(1);
            e.mesh_probe_add(b, &[(Word::At(5), one)]);
        });
    }

    /// `body` in a selection on `cond`.
    pub(crate) fn mesh_probe_if(&mut self, b: &mut Builder, cond: Id, body: impl FnOnce(&mut Builder, &mut Self)) {
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(cond, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        body(b, self);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }

    /// The host subgroup of this invocation, `min(LocalInvocationIndex >> 5, 3)`.
    pub(crate) fn mesh_probe_subgroup(&mut self, b: &mut Builder) -> Option<Id> {
        let row = self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied()?;
        let u32_ = self.types.u32_;
        let lid = b.load(u32_, row.variable.id);
        let five = b.constant_u32(5);
        let k = b.shift_right_logical(u32_, lid, five);
        let three = b.constant_u32(3);
        let over = b.ugt(self.types.bool_, k, three);
        Some(b.select(u32_, over, three, k))
    }

    /// Adds each `(word, n)` to this program's bucket, when the counter
    /// buffer's address is set.
    pub(crate) fn mesh_probe_add(&mut self, b: &mut Builder, adds: &[(Word, Id)]) {
        let adds = adds.to_vec();
        self.mesh_probe_buffer(b, move |b, e, dwords, base| {
            let u32_ = e.types.u32_;
            let scope = b.constant_u32(1).0; // Device
            let relaxed = b.constant_u32(0).0;
            let word_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
            for (w, n) in adds {
                let i = match w {
                    Word::At(k) => b.constant_u32(base + k),
                    Word::Plus(k, off) => {
                        let c = b.constant_u32(base + k);
                        b.iadd(u32_, c, off)
                    }
                    Word::Dyn(off) => {
                        let c = b.constant_u32(base);
                        b.iadd(u32_, c, off)
                    }
                };
                let p = b.access_chain(word_ptr, dwords, &[i]);
                b.atomic_iadd(u32_, p, scope, relaxed, n);
            }
        });
    }

    /// Runs `body` with the counter buffer (a `PhysicalStorageBuffer` `u32[]`) and this
    /// program's first word, when the buffer's address is set.
    pub(crate) fn mesh_probe_buffer(&mut self, b: &mut Builder, body: impl FnOnce(&mut Builder, &mut Self, Id, u32)) {
        let Some(block) = self.parameters else { return };
        let bool_ = self.types.bool_;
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
        self.mesh_probe_if(b, live, move |b, e| {
            let words = e.physical_array(b);
            let dwords_ty = b.pointer(StorageClass::PhysicalStorageBuffer, words);
            let dwords = b.convert_u_to_ptr(dwords_ty, address);
            let base = bucket(&victory_shader::emit::program()) * WORDS;
            body(b, e, dwords, base);
        });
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
        assert_eq!(parse(Some("naninit")), Probe::NanInit);
        assert_eq!(parse(Some("count")), Probe::Count);
        assert_eq!(parse(Some("empty")), Probe::Empty);
        assert_eq!(bucket("0000000000001001"), 1);
        assert_eq!(bucket("be45bb1201a39982"), (0xbe45bb1201a39982u64 % 4096) as u32);
        assert_eq!(bucket("be45bb1201a39982ffff"), bucket("be45bb1201a39982"), "only 16 digits count");
        assert_eq!(bucket("zz"), 0);
    }
}
