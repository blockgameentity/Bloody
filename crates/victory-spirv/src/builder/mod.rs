//! A typed builder over [`Module`].
//!
//! `Module` appends raw operand words; a shader emitter that did that by
//! hand would spell out every instruction's word layout and every id
//! twice. This layer names each instruction once, caches the types and
//! constants a module declares (a type is emitted once however often it is
//! asked for), and hands back the result id.
//!
//! The layer is descriptive, not semantic: it checks nothing about what a
//! shader means, so the emitter above it still decides which instructions
//! a program needs. What it does guarantee is that every id it hands out is
//! unique and every type it declares exists exactly once.

mod arith;
mod atomics;
mod const_cache;
mod constants;
mod decorate;
use const_cache::{ConstantCache, ConstantKey, hash_of};
mod fold;
pub use fold::FoldGuard;
mod function;
pub mod images;
mod memory;
pub mod ray_query;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod untyped_tests;

#[cfg(test)]
mod ray_query_tests;

pub use function::{Block, Function};
pub use images::Operands as ImageOperands;

use crate::enums::{Dim, StorageClass};
use crate::module::{Id, Module};
use crate::ops::Op;

/// One image type, as the module declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageType {
    /// The sampled type, usually a float or integer scalar.
    pub sampled: Id,
    pub dim: Dim,
    /// 0: not a depth image, 1: depth, 2: depth with a comparison result.
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    /// 0: unknown at compile time, 1: sampled, 2: storage.
    pub sampled_kind: u32,
    /// `VkFormat`, or zero for unknown. Kept as the SPIR-V literal.
    pub format: u32,
}

/// An image type as a map key: every field of [`ImageType`] as a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ImageKey([u32; 7]);

impl ImageKey {
    fn of(image: &ImageType) -> ImageKey {
        ImageKey([
            image.sampled.0,
            image.dim as u32,
            image.depth,
            u32::from(image.arrayed),
            u32::from(image.multisampled),
            image.sampled_kind,
            image.format,
        ])
    }
}

/// The types a module has declared, so each is emitted once.
#[derive(Default)]
struct Declared {
    void: Option<Id>,
    bool_: Option<Id>,
    bool_true: Option<Id>,
    bool_false: Option<Id>,
    /// By `(bits, signed)`.
    ints: rustc_hash::FxHashMap<(u32, bool), Id>,
    /// Cached common scalar types to avoid map lookups in hot folding/constant paths.
    int_u32: Option<Id>,
    int_i32: Option<Id>,
    f32_: Option<Id>,
    floats: rustc_hash::FxHashMap<u32, Id>,
    /// By the component id and the count.
    vectors: rustc_hash::FxHashMap<(u32, u32), Id>,
    matrices: rustc_hash::FxHashMap<(u32, u32), Id>,
    /// By the element id and the length (zero for a runtime array).
    arrays: rustc_hash::FxHashMap<(u32, u32), Id>,
    /// By the ids of the fields, in order.
    structs: rustc_hash::FxHashMap<Box<[u32]>, Id>,
    /// By `(storage class, pointee)`.
    pointers: rustc_hash::FxHashMap<(u32, u32), Id>,
    /// By `(result, parameter types)`.
    functions: rustc_hash::FxHashMap<(u32, Box<[u32]>), Id>,
    images: rustc_hash::FxHashMap<ImageKey, Id>,
    sampler: Option<Id>,
    sampled_images: rustc_hash::FxHashMap<u32, Id>,
    ray_query: Option<Id>,
    acceleration_structure: Option<Id>,
}

/// A module under construction: its words, its ids and its declared types.
#[derive(Default)]
pub struct Builder {
    /// The instruction buffer this builder appends to.
    pub module: Module,
    declared: Declared,
    /// Every `OpConstant` emitted, by `(type, literal words)`.
    constant_cache: ConstantCache,
    /// One-word scalar constants by id: `(type, word)`, for [`fold`] (`(0, _)` = empty).
    pub(super) scalar32: Vec<(u32, u32)>,
    /// Module-scope variables referenced by the entry point (SPIR-V 1.4+).
    interface: Vec<Id>,
    /// Input/output globals, the only interface allowed before SPIR-V 1.4.
    io_interface: Vec<Id>,
    /// The `Id` of the most recently emitted `OpLabel` in the current function.
    pub(super) current_label: Option<Id>,
}

impl Builder {
    /// An empty module.
    pub fn new() -> Self {
        Builder::default()
    }

    /// The instruction buffer, for the operations this layer does not name.
    pub fn module(&mut self) -> &mut Module {
        &mut self.module
    }

    /// A fresh id (the emitter's own scratch variables and labels).
    pub fn id(&mut self) -> Id {
        self.module.id()
    }

    /// The result type `id` was made with, if it had one.
    pub fn type_of(&self, id: Id) -> Option<Id> {
        self.module.type_of(id)
    }

    /// The type a pointer type points at, when `pointer_type` is one.
    pub fn pointee_of(&self, pointer_type: Id) -> Option<Id> {
        self.declared
            .pointers
            .iter()
            .find(|(_, id)| **id == pointer_type)
            .map(|((_, pointee), _)| Id(*pointee))
    }

    /// The function body's length in words: an insertion point for the
    /// instructions that must come before everything else in it.
    pub fn function_len(&self) -> usize {
        self.module.function_len()
    }

    /// `OpVariable` in `space` of `pointer_type`, as words, for insertion at
    /// an earlier point of the body.
    /// [`Builder::variable_words`] with an initializer.
    pub fn variable_words_init(&self, pointer_type: Id, id: Id, space: StorageClass, init: Id) -> Vec<u32> {
        vec![5 << 16 | Op::Variable as u32, pointer_type.0, id.0, space as u32, init.0]
    }

    pub fn variable_words(&self, pointer_type: Id, id: Id, space: StorageClass) -> Vec<u32> {
        vec![
            4 << 16 | Op::Variable as u32,
            pointer_type.0,
            id.0,
            space as u32,
        ]
    }

    /// Inserts the words a previous [`Builder::function_len`] position
    /// precedes.
    pub fn insert_function_words(&mut self, at: usize, words: &[u32]) {
        self.module.insert_function_words(at, words);
    }

    /// Every module-scope variable declared so far.
    pub fn globals(&self) -> &[Id] {
        &self.interface
    }

    /// Raises the module's SPIR-V version for a stage-specific interface.
    pub fn require_version(&mut self, version: u32) {
        self.module.require_version(version);
    }

    /// The module as a file, header and all.
    pub fn finish(mut self) -> Vec<u8> {
        crate::opt::optimize(&mut self.module);
        self.module.finish()
    }

    /// `%void`.
    pub fn void(&mut self) -> Id {
        if let Some(t) = self.declared.void {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeVoid, None, Some(t), &[]);
        self.declared.void = Some(t);
        t
    }

    /// `%bool`.
    pub fn bool(&mut self) -> Id {
        if let Some(t) = self.declared.bool_ {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeBool, None, Some(t), &[]);
        self.declared.bool_ = Some(t);
        t
    }

    /// An integer of `bits`, `signed` or unsigned.
    pub fn int(&mut self, bits: u32, signed: bool) -> Id {
        if bits == 32 {
            if let Some(t) = if signed { self.declared.int_i32 } else { self.declared.int_u32 } {
                return t;
            }
        } else if let Some(&t) = self.declared.ints.get(&(bits, signed)) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeInt, None, Some(t), &[bits, u32::from(signed)]);
        self.declared.ints.insert((bits, signed), t);
        if bits == 32 {
            if signed {
                self.declared.int_i32 = Some(t);
            } else {
                self.declared.int_u32 = Some(t);
            }
        }
        t
    }

    /// A float of `bits`.
    pub fn float(&mut self, bits: u32) -> Id {
        if bits == 32 {
            if let Some(t) = self.declared.f32_ {
                return t;
            }
        } else if let Some(&t) = self.declared.floats.get(&bits) {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeFloat, None, Some(t), &[bits]);
        self.declared.floats.insert(bits, t);
        if bits == 32 {
            self.declared.f32_ = Some(t);
        }
        t
    }

    /// `vec<count>` of `component`.
    pub fn vector(&mut self, component: Id, count: u32) -> Id {
        if let Some(&t) = self.declared.vectors.get(&(component.0, count)) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeVector, None, Some(t), &[component.0, count]);
        self.declared.vectors.insert((component.0, count), t);
        t
    }

    /// A matrix of `columns` columns of type `column`.
    pub fn matrix(&mut self, column: Id, columns: u32) -> Id {
        if let Some(&t) = self.declared.matrices.get(&(column.0, columns)) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeMatrix, None, Some(t), &[column.0, columns]);
        self.declared.matrices.insert((column.0, columns), t);
        t
    }

    /// An array of `length` elements of `element`.
    pub fn array(&mut self, element: Id, length: u32) -> Id {
        if let Some(&t) = self.declared.arrays.get(&(element.0, length)) {
            return t;
        }
        let t = self.module.id();
        let len = self.constant_u32(length);
        self.module
            .op(Op::TypeArray, None, Some(t), &[element.0, len.0]);
        self.declared.arrays.insert((element.0, length), t);
        t
    }

    /// A descriptor-heap runtime array, with its stride declared before it.
    pub fn heap_array(&mut self, element: Id, stride: Id) -> Id {
        let t = self.runtime_array(element);
        self.decorate_id(t, 5124, stride);
        t
    }

    /// An array whose length the pipeline fixes (`OpTypeRuntimeArray`).
    pub fn runtime_array(&mut self, element: Id) -> Id {
        if let Some(&t) = self.declared.arrays.get(&(element.0, 0)) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeRuntimeArray, None, Some(t), &[element.0]);
        self.declared.arrays.insert((element.0, 0), t);
        t
    }

    /// A plain struct of `fields`.
    pub fn struct_of(&mut self, fields: &[Id]) -> Id {
        let key: Box<[u32]> = fields.iter().map(|f| f.0).collect();
        if let Some(&t) = self.declared.structs.get(&key) {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeStruct, None, Some(t), &key);
        self.declared.structs.insert(key, t);
        t
    }

    /// A struct with a debug name, as the header's built-in blocks have.
    pub fn named_struct(&mut self, name: &str, fields: &[Id]) -> Id {
        let t = self.struct_of(fields);
        self.name(t, name);
        t
    }

    /// `space`-pointer to `pointee`.
    pub fn pointer(&mut self, space: StorageClass, pointee: Id) -> Id {
        let key = (space as u32, pointee.0);
        if let Some(&t) = self.declared.pointers.get(&key) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypePointer, None, Some(t), &[key.0, pointee.0]);
        self.declared.pointers.insert(key, t);
        t
    }

    /// `SPV_KHR_untyped_pointers`: a pointer that remembers `space` only, so
    /// one instruction can walk a descriptor heap whose element type is not
    /// known until the access (`OpTypeUntypedPointerKHR`).
    pub fn untyped_pointer(&mut self, space: StorageClass) -> Id {
        let key = (space as u32, 0);
        if let Some(&t) = self.declared.pointers.get(&key) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeUntypedPointerKHR, None, Some(t), &[key.0]);
        self.declared.pointers.insert(key, t);
        t
    }

    /// `SPV_KHR_untyped_pointers`: a module-scope variable of
    /// `untyped_pointer(space)`, which is what a descriptor heap is declared
    /// as (`OpUntypedVariableKHR`).
    ///
    /// `data` is the variable's `OpUntypedVariableKHR` data-type operand, and
    /// it is **not optional in Vulkan**: a `UniformConstant` variable without
    /// one is `VUID-StandaloneSpirv-OpUntypedVariableKHR-11347` unless it is
    /// decorated `SamplerHeapEXT`. The resource heap therefore passes the
    /// struct it indexes; the sampler heap has no data type.
    /// `data` is the `OpUntypedVariableKHR` data-type operand. G4's accepted
    /// shader (`victory-vulkan/src/gates/g4_shader.rs`) writes the heap as
    /// `OpUntypedVariableKHR %ptr_uc UniformConstant` -- **no data type** --
    /// and decorates it `BuiltIn ResourceHeapEXT`; that is the shape Vulkan
    /// takes for a resource heap. `VUID-...-11347` applies to a variable with
    /// `UniformConstant` and no heap decoration, which is the sampler heap.
    pub fn untyped_variable(&mut self, space: StorageClass, data: Option<Id>) -> Id {
        let ty = self.untyped_pointer(space);
        let v = self.module.id();
        let mut operands = vec![space as u32];
        if let Some(data) = data {
            operands.push(data.0);
        }
        self.module.op(Op::UntypedVariableKHR, Some(ty), Some(v), &operands);
        // A module-scope variable the entry point references (SPIR-V 1.4+).
        self.interface.push(v);
        v
    }


    /// A function type: `result` from `params`.
    pub fn function_type(&mut self, result: Id, params: &[Id]) -> Id {
        let key: Box<[u32]> = params.iter().map(|p| p.0).collect();
        if let Some(&t) = self.declared.functions.get(&(result.0, key.clone())) {
            return t;
        }
        let t = self.module.id();
        self.module.op_with(Op::TypeFunction, None, Some(t), |o| {
            o.push(result.0);
            o.extend(&key);
        });
        self.declared.functions.insert((result.0, key), t);
        t
    }

    /// `SPV_EXT_descriptor_heap`: a buffer descriptor in `space`.
    pub fn buffer_descriptor(&mut self, space: StorageClass) -> Id {
        let t = self.module.id();
        self.module.op(Op::TypeBufferEXT, None, Some(t), &[space as u32]);
        t
    }

    /// An image type.
    pub fn image(&mut self, image: ImageType) -> Id {
        let key = ImageKey::of(&image);
        if let Some(&t) = self.declared.images.get(&key) {
            return t;
        }
        let operands = [
            image.sampled.0,
            image.dim as u32,
            image.depth,
            u32::from(image.arrayed),
            u32::from(image.multisampled),
            image.sampled_kind,
            image.format,
        ];
        let t = self.module.id();
        self.module.op(Op::TypeImage, None, Some(t), &operands);
        self.declared.images.insert(key, t);
        t
    }

    /// `%sampler`.
    pub fn sampler(&mut self) -> Id {
        if let Some(t) = self.declared.sampler {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeSampler, None, Some(t), &[]);
        self.declared.sampler = Some(t);
        t
    }

    /// The type of a combined image and sampler of `image`.
    pub fn sampled_image_type(&mut self, image: Id) -> Id {
        if let Some(&t) = self.declared.sampled_images.get(&image.0) {
            return t;
        }
        let t = self.module.id();
        self.module
            .op(Op::TypeSampledImage, None, Some(t), &[image.0]);
        self.declared.sampled_images.insert(image.0, t);
        t
    }

    /// `%undef`, of type `ty`.
    pub fn undef(&mut self, ty: Id) -> Id {
        let t = self.module.id();
        self.module.op(Op::Undef, Some(ty), Some(t), &[]);
        t
    }
}
