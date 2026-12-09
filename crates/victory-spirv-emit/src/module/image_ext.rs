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
