//! Physical memory for the test interpreter: the loads and stores the emitter
//! makes through `PhysicalStorageBuffer` pointers, answered by a fake memory
//! the caller supplies (`archdiff`), so a module with memory ops can run.

use std::collections::HashMap;

use super::{Ty, Val};

/// The optional image operands of a sample or fetch: `mask` (Bias 1, Lod 2, Grad 4, ...) and each operand's words.
#[derive(Default)]
pub struct ImageArgs {
    pub mask: u32,
    pub words: Vec<Vec<u32>>,
}

/// What the interpreter asks of its host.
pub trait Hooks {
    /// The `u64` words of the `StorageBuffer` bound at `(set, binding)`: the
    /// root parameter block. `None` leaves the variable zeroed.
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>>;
    /// `bytes` (1, 2, 4 or 8) at `address`, little endian.
    fn load(&mut self, address: u64, bytes: u32) -> u64;
    /// A store of the low `bytes` of `value`.
    fn store(&mut self, address: u64, bytes: u32, value: u64);
    /// This invocation's lane in its wave (`SubgroupLocalInvocationId`).
    fn lane(&self) -> u32;
    /// The invocation whose instruction runs next (whole-workgroup runs).
    fn invocation(&mut self, _index: usize) {}
    /// Initial words of the 5-word workgroup array a mesh shader keeps its output counts in
    /// (`mesh_sync`): a one-invocation run cannot execute the lane that makes the allocation.
    fn mesh_sync(&mut self) -> Option<Vec<u32>> {
        None
    }
    /// Channel `channel` (0..4) of the texel an image instruction (`op`: 95 fetch, 87-94 sample) returns,
    /// as 32-bit float bits; `None` (the default) answers zero.
    fn texel(&mut self, _op: u32, _channel: u32) -> Option<f32> {
        None
    }
    /// [`Self::texel`] with the coordinate operand's words (`OpImageSample*` / `OpImageFetch`).
    fn texel_at(&mut self, op: u32, channel: u32, _coord: &[u32]) -> Option<f32> {
        self.texel(op, channel)
    }
    /// [`Self::texel_at`] with the slot the image was taken from and the instruction's image operands.
    fn texel_slot(&mut self, _slot: u32, op: u32, channel: u32, coord: &[u32], _args: &ImageArgs) -> Option<f32> {
        self.texel_at(op, channel, coord)
    }
    /// An image query (`op` 103 `OpImageQuerySizeLod`, 104 `OpImageQuerySize`: the components in
    /// order; 106 `OpImageQueryLevels`: word 0); `None` (the default) answers zero.
    fn image_query(&mut self, _op: u32) -> Option<[u32; 3]> {
        None
    }
    /// An access chain into a Set 1 / Set 2 image array named descriptor slot `slot`.
    fn image_slot(&mut self, _slot: u32) {}
    /// `OpImageWrite` of a storage image: texel bits `texel` at `coord` (ignored by default).
    fn image_write(&mut self, _coord: [u32; 2], _texel: [u32; 4]) {}
    /// The same store with its third coordinate (depth or layer, 0 for a 2D one).
    fn image_write_at(&mut self, coord: [u32; 3], texel: [u32; 4]) {
        self.image_write([coord[0], coord[1]], texel);
    }
    /// The same store with the slot its image was taken from.
    fn image_write_slot(&mut self, _slot: u32, coord: [u32; 3], texel: [u32; 4]) {
        self.image_write_at(coord, texel);
    }
    /// `OpImageRead` of a storage image at `coord`, as raw texel bits; `None` answers zero.
    fn image_read(&mut self, _coord: [u32; 2]) -> Option<[u32; 4]> {
        None
    }
    /// The invocation now running (see [`Self::invocation`]) entered block `label` (`OpLabel`):
    /// how often a loop header is entered is the loop's trip count (`tests_rt_loops.rs`).
    fn label(&mut self, _label: u32) {}
    /// Register variables set before the run starts, by id (a run that begins in the middle of a
    /// program).
    fn preset(&self, _variable: u32) -> Option<super::Val> {
        None
    }
    /// The push-constant block, a member each (buffer references as
    /// `Val::Phys`); a module with one panics without it.
    fn push_constants(&mut self) -> Option<super::Val> {
        None
    }
    /// The triangles of the acceleration structure at `address`.
    fn ray_scene(&mut self, _address: u64) -> Option<Vec<super::rayq::RayTriangle>> {
        None
    }
    /// Instructions a run may take before it is called endless.
    fn step_limit(&self) -> u64 {
        50_000_000
    }
}

/// No memory at all: a module that touches any panics, as it always did.
pub struct NoMemory;

impl Hooks for NoMemory {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        None
    }
    fn load(&mut self, address: u64, _: u32) -> u64 {
        panic!("a load from {address:#x} with no memory")
    }
    fn store(&mut self, address: u64, _: u32, _: u64) {
        panic!("a store to {address:#x} with no memory")
    }
    fn lane(&self) -> u32 {
        0
    }
}

pub(super) fn size_of_ty(types: &HashMap<u32, Ty>, ty: u32) -> u32 {
    match &types[&ty] {
        Ty::Int(bits) => bits / 8,
        Ty::Half => 2,
        Ty::Float => 4,
        Ty::Double => 8,
        Ty::Vector(e, n) => n * size_of_ty(types, *e),
        other => panic!("the size of {other:?}"),
    }
}

pub(super) fn load_phys(
    types: &HashMap<u32, Ty>,
    hooks: &mut dyn Hooks,
    ty: u32,
    address: u64,
) -> Val {
    match &types[&ty] {
        Ty::Int(64) => Val::Long(hooks.load(address, 8)),
        Ty::Int(32) => Val::Int(hooks.load(address, 4) as u32),
        Ty::Float => Val::Float(f32::from_bits(hooks.load(address, 4) as u32)),
        Ty::Half => Val::Half(hooks.load(address, 2) as u16),
        Ty::Double => Val::Double(f64::from_bits(hooks.load(address, 8))),
        Ty::Vector(e, n) => {
            let step = u64::from(size_of_ty(types, *e));
            Val::Comp(
                (0..u64::from(*n))
                    .map(|k| load_phys(types, hooks, *e, address + k * step))
                    .collect(),
            )
        }
        other => panic!("a physical load of {other:?}"),
    }
}

pub(super) fn store_phys(hooks: &mut dyn Hooks, address: u64, value: &Val) {
    match value {
        Val::Long(v) => hooks.store(address, 8, *v),
        Val::Int(v) => hooks.store(address, 4, u64::from(*v)),
        Val::Float(v) => hooks.store(address, 4, u64::from(v.to_bits())),
        Val::Half(v) => hooks.store(address, 2, u64::from(*v)),
        Val::Double(v) => hooks.store(address, 8, v.to_bits()),
        Val::Comp(parts) => {
            let mut at = address;
            for part in parts {
                store_phys(hooks, at, part);
                at += match part {
                    Val::Long(_) | Val::Double(_) => 8,
                    Val::Half(_) => 2,
                    _ => 4,
                };
            }
        }
        other => panic!("a physical store of {other:?}"),
    }
}
