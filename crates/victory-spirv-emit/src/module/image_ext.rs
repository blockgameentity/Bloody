//! Arrayed and multisampled image aliases of Set 1 / Set 2, Binding 0.
//!
//! The base aliases (`1D`, `2D`, `3D` x float/uint) live in `module.rs`. A
//! 2D-array view, a 1D-array view and a multisampled view are different
//! `OpTypeImage`s over the same descriptor array, so each is one more
//! alias, declared only when a shader uses it. The aliases are keyed by
//! `(shape, uint, storage)` so a new shape needs no new field.

use std::collections::HashMap;

use victory_spirv::enums::{Decoration, Dim, StorageClass};

use super::{CAP_IMAGE_1D, CAP_SAMPLED_1D, Module, SAMPLED_SET, Variable};

/// The shape of an extended image alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub dim: Dim,
    pub arrayed: bool,
    pub multisampled: bool,
}

/// The aliases made so far (a field of [`Module`]).
#[derive(Default)]
pub(super) struct ExtImages {
    made: HashMap<(u32, bool, bool, bool, bool), Variable>,
    /// The `R32ui` aliases of image atomics ([`Module::atomic_alias`]).
    atomic: HashMap<(u32, bool, bool), Variable>,
    /// The `Coherent` aliases of 64-bit image atomics ([`Module::coherent_alias`]).
    coherent: HashMap<(u32, bool, bool, bool), Variable>,
}

impl Module {
    /// Set 1 (`storage == false`) or Set 2 (`storage == true`) aliased as
    /// `shape`, with a float or unsigned-integer texel type.
    pub fn image_alias(&mut self, shape: Shape, uint: bool, storage: bool, count: u32) -> Variable {
        let key = (shape.dim as u32, shape.arrayed, shape.multisampled, uint, storage);
        if let Some(&v) = self.ext_images.made.get(&key) {
            return v;
        }
        if shape.dim == Dim::OneD {
            let (flag, cap) = if storage {
                (&mut self.image_1d_cap, CAP_IMAGE_1D)
            } else {
                (&mut self.sampled_1d_cap, CAP_SAMPLED_1D)
            };
            if !*flag {
                *flag = true;
                self.builder
                    .module
                    .op(victory_spirv::ops::Op::Capability, None, None, &[cap]);
            }
        }
        let scalar = if uint { self.u32_ty } else { self.f32_ty };
        let image = self.builder.image(victory_spirv::builder::ImageType {
            sampled: scalar,
            dim: shape.dim,
            depth: 0,
            arrayed: shape.arrayed,
            multisampled: shape.multisampled,
            sampled_kind: if storage { 2 } else { 1 },
            format: 0,
        });
        let element = if storage {
            image
        } else {
            self.builder.sampled_image_type(image)
        };
        let array = self.builder.array(element, count);
        let space = StorageClass::UniformConstant;
        let id = self.builder.variable(array, space, None);
        let set = if storage { 2 } else { SAMPLED_SET };
        self.builder.decorate(id, Decoration::DescriptorSet, &[set]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        if storage {
            self.builder
                .capability(victory_spirv::ops::Capability::StorageImageWriteWithoutFormat);
        }
        self.interface.push(id);
        let v = Variable { id, ty: array, space };
        self.ext_images.made.insert(key, v);
        v
    }
}

/// SPIR-V `ImageFormat` `R32ui`: an image atomic's `OpTypeImage` must name its
/// format (`VUID-StandaloneSpirv-OpImageTexelPointer-04658`).
pub const FORMAT_R32UI: u32 = 33;

impl Module {
    /// Set 2, Binding 0 aliased as `R32ui` storage images of `shape`: the type
    /// `image_atomic_*` takes its texel pointers from. Returns the variable and
    /// its `OpTypeImage`. Made once per shape.
    pub fn atomic_alias(&mut self, shape: Shape, count: u32) -> (Variable, victory_spirv::module::Id) {
        let key = (shape.dim as u32, shape.arrayed, shape.multisampled);
        let image = self.builder.image(victory_spirv::builder::ImageType {
            sampled: self.u32_ty,
            dim: shape.dim,
            depth: 0,
            arrayed: shape.arrayed,
            multisampled: shape.multisampled,
            sampled_kind: 2,
            format: FORMAT_R32UI,
        });
        if let Some(&v) = self.ext_images.atomic.get(&key) {
            return (v, image);
        }
        if shape.dim == Dim::OneD && !self.image_1d_cap {
            self.image_1d_cap = true;
            self.builder.module.op(victory_spirv::ops::Op::Capability, None, None, &[CAP_IMAGE_1D]);
        }
        let array = self.builder.array(image, count);
        let space = StorageClass::UniformConstant;
        let id = self.builder.variable(array, space, None);
        self.builder.decorate(id, Decoration::DescriptorSet, &[2]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        self.interface.push(id);
        let v = Variable { id, ty: array, space };
        self.ext_images.atomic.insert(key, v);
        (v, image)
    }
}

impl Module {
    /// Set 2, Binding 0 aliased as `Coherent` storage images of `shape` without a format: what a fragment
    /// interlock's read and write of one texel go through. Returns the variable and its `OpTypeImage`.
    pub fn coherent_alias(&mut self, shape: Shape, uint: bool, count: u32) -> (Variable, victory_spirv::module::Id) {
        let key = (shape.dim as u32, shape.arrayed, shape.multisampled, uint);
        let image = self.builder.image(victory_spirv::builder::ImageType {
            sampled: if uint { self.u32_ty } else { self.f32_ty },
            dim: shape.dim,
            depth: 0,
            arrayed: shape.arrayed,
            multisampled: shape.multisampled,
            sampled_kind: 2,
            format: 0,
        });
        if let Some(&v) = self.ext_images.coherent.get(&key) {
            return (v, image);
        }
        let array = self.builder.array(image, count);
        let space = StorageClass::UniformConstant;
        let id = self.builder.variable(array, space, None);
        self.builder.decorate(id, Decoration::DescriptorSet, &[2]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        self.builder.decorate(id, Decoration::Coherent, &[]);
        self.builder.capability(victory_spirv::ops::Capability::StorageImageReadWithoutFormat);
        self.builder.capability(victory_spirv::ops::Capability::StorageImageWriteWithoutFormat);
        self.interface.push(id);
        let v = Variable { id, ty: array, space };
        self.ext_images.coherent.insert(key, v);
        (v, image)
    }
}
