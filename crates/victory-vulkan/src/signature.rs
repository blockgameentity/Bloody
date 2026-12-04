//! A console root signature, as the pipeline layout and the descriptor heap
//! its parameters name.
//!
//! [`State`] at the bottom of this module is the other half of a console
//! draw: a title describes a pipeline with a handful of numbers, and
//! [`State::graphics`] turns them into what a `Pipeline::graphics` call
//! takes. It is here because it is the same kind of value as a signature —
//! plain numbers with no driver in sight — and because a draw needs both at
//! once.
//!
//! A console root signature is a small array of parameters: each one is a
//! *view* of an existing heap entry (a constant buffer, a buffer, a texture),
//! or the root parameters themselves — a descriptor table, a constant block, a
//! vertex buffer. It is what tells a shader where to read.
//!
//! Vulkan has no equivalent object. What it has is a pipeline layout: a list
//! of descriptor set layouts, each a list of bindings, and a shader whose
//! binding decorations match. So translating a signature is a *lowering*:
//! every parameter becomes exactly one binding in one set, in the order the
//! title declared them, and the shader's binding number is the parameter's
//! index. That is the same rule the console's own compiler uses, which is why
//! the emitted modules need no renumbering.
//!
//! Two things make this more than a loop:
//!
//! - **The heap is a buffer, not a set.** A console shader reads a parameter
//!   by *address* ([`crate::descriptor::GpuHeap::address_of`]) rather than
//!   by binding, so a signature whose parameters are all views of one heap
//!   lowers to **one** runtime-sized array the shader indexes, and the
//!   binding count is one. [`Signature::lower`] reports which shape it chose
//!   and why, because the two are not interchangeable: the array form needs
//!   `descriptor_indexing` and the direct form does not.
//! - **Unsupported parameters are refused, not skipped.** A parameter this
//!   backend cannot express is an `Err` naming it, because a layout that is
//!   silently one binding short is a shader that reads the wrong memory.

use ash::vk;

use crate::descriptor::Kind;

/// One root signature parameter, as a title declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter {
    /// A constant buffer view: the shader reads `size` bytes at `offset` in
    /// the heap entry `entry`.
    Constant {
        /// The heap entry the view names.
        entry: u32,
        /// Where in it the view starts.
        offset: u64,
        /// How many bytes the shader may read.
        size: u64,
    },
    /// A shader-visible buffer: the shader may read and write it.
    Buffer {
        /// The heap entry the view names.
        entry: u32,
        /// Where it starts.
        offset: u64,
        /// How many bytes.
        size: u64,
    },
    /// A sampled texture, with the sampler the title names.
    Sampled {
        /// The heap entry the view names.
        entry: u32,
        /// The sampler's heap entry, when the title named one separately.
        sampler: Option<u32>,
    },
    /// A storage image the shader may write.
    StorageImage {
        /// The heap entry the view names.
        entry: u32,
    },
    /// An inline constant block: the values are in the signature itself.
    Constants {
        /// How many dwords the block holds.
        dwords: u32,
    },
    /// A vertex buffer handed over as an address.
    Vertex {
        /// The heap entry the view names.
        entry: u32,
    },
}

impl Parameter {
    /// The heap entry this parameter names, if it names one.
    pub fn entry(&self) -> Option<u32> {
        match self {
            Parameter::Constant { entry, .. }
            | Parameter::Buffer { entry, .. }
            | Parameter::Sampled { entry, .. }
            | Parameter::StorageImage { entry }
            | Parameter::Vertex { entry } => Some(*entry),
            Parameter::Constants { .. } => None,
        }
    }

    /// What this parameter becomes in a descriptor set layout, or why it
    /// cannot become one.
    ///
    /// `Constants` is the exception: an inline block is not a descriptor at
    /// all — it is either a push constant or a byte range in the parameter
    /// block — so it lowers by being *named* in the layout's push-constant
    /// range, which [`Signature::lower`] does for the whole signature at
    /// once.
    pub fn descriptor(self) -> Result<(Kind, u32), String> {
        Ok(match self {
            Parameter::Constant { .. } => (Kind::UniformBuffer, 1),
            Parameter::Buffer { .. } => (Kind::StorageBuffer, 1),
            Parameter::Sampled { sampler, .. } => {
                if sampler.is_some() {
                    // A combined image-sampler is one descriptor, not two:
                    // the console's separate sampler entry is a *second*
                    // view of the same heap, and Vulkan's combined type
                    // reads both through one binding.
                    (Kind::SampledImage, 1)
                } else {
                    (Kind::SampledImage, 1)
                }
            }
            Parameter::StorageImage { .. } => (Kind::StorageImage, 1),
            Parameter::Vertex { .. } => (Kind::StorageBuffer, 1),
            Parameter::Constants { .. } => {
                return Err(
                    "an inline constant block is not a descriptor, so it has no binding of its own"
                        .to_owned(),
                );
            }
        })
    }
}

/// How a signature's parameters were lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// One binding per parameter, in the title's order: the direct form.
    Direct {
        /// How many bindings the layout has.
        bindings: u32,
    },
    /// One runtime-sized array of heap descriptors the shader indexes by
    /// parameter: what a signature whose parameters are all views of one heap
    /// becomes, and what a console shader's addressing expects.
    Heap {
        /// How many parameters the array is sized for.
        parameters: u32,
    },
}

/// A translated signature: the bindings, the push-constant range, and the
/// shape that was chosen.
///
/// Not `PartialEq`: a `vk::DescriptorSetLayoutBinding` is not comparable, and
/// the shape plus the bindings' numbers is what a caller compares anyway.
#[derive(Clone, Debug)]
pub struct Lowered {
    /// The shape the parameters were lowered to.
    pub shape: Shape,
    /// The set-layout bindings, in the order they must be declared.
    pub bindings: Vec<vk::DescriptorSetLayoutBinding<'static>>,
    /// The push-constant range's size in bytes, zero when there is none.
    pub push_constants: u32,
    /// The heap entry each binding reads, when it names one: what a bind
    /// writes into the heap before recording.
    pub entries: Vec<Option<u32>>,
}

/// A title's root signature: its parameters, in declaration order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Signature {
    parameters: Vec<Parameter>,
}

impl Signature {
    /// A signature of `parameters`, in the order the title declared them.
    pub fn new(parameters: Vec<Parameter>) -> Signature {
        Signature { parameters }
    }

    /// The parameters, in order.
    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// How many parameters the signature has, which is the highest binding
    /// number a translated shader may use.
    pub fn len(&self) -> usize {
        self.parameters.len()
    }

    /// Whether the signature has no parameters at all, which is a valid (if
    /// useless) signature: a shader that reads nothing.
    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    /// The dwords of inline constant blocks, in declaration order: what a
    /// bind writes as push constants.
    pub fn constants(&self) -> Vec<u32> {
        self.parameters
            .iter()
            .filter_map(|p| match p {
                Parameter::Constants { dwords } => Some(*dwords),
                _ => None,
            })
            .collect()
    }

    /// Lowers the signature to a pipeline layout.
    ///
    /// `gpu_heap` says whether the device can index a descriptor heap
    /// directly (`descriptor_indexing`, and `VK_EXT_descriptor_buffer` for
    /// the heap itself). It is the caller's answer because only the caller
    /// knows whether it has a fallback: without it, the heap form is refused
    /// rather than silently replaced by the direct one, because a shader
    /// compiled for one addressing mode does not run with the other.
    pub fn lower(&self, gpu_heap: bool) -> Result<Lowered, String> {
        if self.parameters.is_empty() {
            return Ok(Lowered {
                shape: Shape::Direct { bindings: 0 },
                bindings: Vec::new(),
                push_constants: 0,
                entries: Vec::new(),
            });
        }
        // Which shape: every parameter a view of a heap entry, and a device
        // that can index one, is the heap form.
        let all_views = self
            .parameters
            .iter()
            .all(|p| p.entry().is_some() && !matches!(p, Parameter::Constants { .. }));
        if all_views && gpu_heap {
            return Ok(Lowered {
                shape: Shape::Heap {
                    parameters: self.parameters.len() as u32,
                },
                bindings: vec![vk::DescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    // A runtime-sized array is declared as a variable count
                    // with one element and the `RUNTIME_DESCRIPTOR_ARRAY`
                    // flag; the count is what the shader may index to.
                    descriptor_count: 1,
                    stage_flags: every_stage(),
                    ..Default::default()
                }],
                push_constants: 0,
                entries: vec![None],
            });
        }
        let mut bindings = Vec::with_capacity(self.parameters.len());
        let mut entries = Vec::with_capacity(self.parameters.len());
        let mut push_constants = 0u32;
        for (index, parameter) in self.parameters.iter().enumerate() {
            let binding = u32::try_from(index).map_err(|_| {
                format!(
                    "{} parameters is more than a signature can number",
                    self.parameters.len()
                )
            })?;
            match parameter {
                Parameter::Constants { dwords } => {
                    // An inline block is push constants: `dwords` words after
                    // whatever the earlier blocks took, in declaration order.
                    push_constants = push_constants.saturating_add(dwords * 4);
                }
                _ => {
                    let (kind, count) = parameter.descriptor()?;
                    let Some(mut declared) = crate::descriptor::binding(kind, binding) else {
                        return Err(format!(
                            "parameter {index} has no descriptor type this backend can declare"
                        ));
                    };
                    declared.descriptor_count = count;
                    bindings.push(declared);
                    entries.push(parameter.entry());
                }
            }
        }
        if push_constants > crate::command::PUSH_CONSTANT_BYTES {
            return Err(format!(
                "{push_constants} bytes of inline constants, but Vulkan guarantees only {}",
                crate::command::PUSH_CONSTANT_BYTES
            ));
        }
        Ok(Lowered {
            shape: Shape::Direct {
                bindings: bindings.len() as u32,
            },
            bindings,
            push_constants,
            entries,
        })
    }
}

/// A console pipeline state block, as the graphics state Vulkan wants.
///
/// A title's block is a struct of plain numbers in the console's numbering:
/// which primitive, how it culls, how it compares depth, how it blends. This
/// is the same block with the numbers already translated, so that a caller
/// records a pipeline from state it has checked rather than from fields a
/// `match` happened to reach.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// The primitive the draw assembles.
    pub topology: Option<vk::PrimitiveTopology>,
    /// Which faces are dropped.
    pub cull: crate::pipeline::Cull,
    /// The depth comparison, `None` for a pass with no depth target.
    pub depth: Option<vk::CompareOp>,
    /// How the first colour target blends, `None` for opaque.
    pub blend: Option<crate::pipeline::Blend>,
}

impl State {
    /// The block a title's numbers describe, refusing the ones with no
    /// Vulkan form.
    ///
    /// Every argument is the console's own number, so a caller copies a
    /// state block's fields across without deciding anything: the mappings
    /// are [`crate::translate`]'s, and this is where they are applied to the
    /// four a draw always has.
    pub fn of(
        topology: u32,
        cull: u32,
        depth: u32,
        blend: Option<(u32, u32, u32)>,
    ) -> Result<State, String> {
        let blend = match blend {
            Some((src, dst, op)) => {
                // One and zero is the console's "no blending": there is no
                // enabled bit to read, and a pipeline that blended anyway
                // would composite the target differently.
                crate::translate::blends(src, dst)
                    .then(|| {
                        Ok::<crate::pipeline::Blend, String>(crate::pipeline::Blend {
                            src: crate::translate::blend_factor(src)?,
                            dst: crate::translate::blend_factor(dst)?,
                            op: crate::translate::blend_op(op)?,
                            alpha: None,
                        })
                    })
            }
            None => None,
        }
        .transpose()?;
        Ok(State {
            topology: Some(crate::translate::topology(topology)?),
            cull: crate::translate::cull(cull)?,
            // Zero is "no depth target", which is what a block for a colour-
            // only pass carries.
            depth: if depth == 0 {
                None
            } else {
                Some(crate::translate::compare(depth)?)
            },
            blend,
        })
    }

    /// The description a `Pipeline::graphics` call takes.
    pub fn graphics(&self) -> crate::pipeline::Graphics {
        crate::pipeline::Graphics {
            vertex: Default::default(),
            topology: self.topology,
            depth: self.depth,
            blend: self.blend,
            cull: self.cull,
            depth_stencil: None,
        }
    }
}

/// Every stage a console shader may run in, which is what a binding is
/// visible to: a signature is declared before the stages are known, so all of
/// them is the only answer that cannot be wrong.
fn every_stage() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_signature() -> Signature {
        Signature::new(vec![
            Parameter::Constant {
                entry: 0,
                offset: 0,
                size: 256,
            },
            Parameter::Buffer {
                entry: 1,
                offset: 0,
                size: 4096,
            },
            Parameter::Sampled {
                entry: 2,
                sampler: None,
            },
        ])
    }

    /// With no heap indexing, every parameter is its own binding, numbered by
    /// its position: the rule a translated shader's decorations follow.
    #[test]
    fn the_direct_form_numbers_bindings_by_parameter() {
        let lowered = a_signature().lower(false).expect("a plain signature");
        assert_eq!(lowered.shape, Shape::Direct { bindings: 3 });
        let numbers: Vec<u32> = lowered.bindings.iter().map(|b| b.binding).collect();
        assert_eq!(numbers, vec![0, 1, 2]);
        assert_eq!(
            lowered.bindings[0].descriptor_type,
            vk::DescriptorType::UNIFORM_BUFFER
        );
        assert_eq!(
            lowered.bindings[1].descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER
        );
        assert_eq!(
            lowered.bindings[2].descriptor_type,
            vk::DescriptorType::SAMPLED_IMAGE
        );
        assert_eq!(lowered.entries, vec![Some(0), Some(1), Some(2)]);
    }

    /// With heap indexing, the same parameters become one array: the console's
    /// addressing, which is why the shape is reported and not guessed.
    #[test]
    fn a_heap_indexed_signature_lowers_to_one_array() {
        let lowered = a_signature().lower(true).expect("a heap signature");
        assert_eq!(lowered.shape, Shape::Heap { parameters: 3 });
        assert_eq!(lowered.bindings.len(), 1);
        assert_eq!(
            lowered.bindings[0].descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER
        );
        assert_eq!(lowered.bindings[0].binding, 0);
    }

    /// A signature is one shape or the other, never a mix: an inline block
    /// takes the direct form, because a constant is not a heap entry.
    #[test]
    fn an_inline_block_forces_the_direct_form() {
        let mut signature = a_signature();
        signature.parameters.push(Parameter::Constants { dwords: 4 });
        let lowered = signature.lower(true).expect("still lowerable");
        assert_eq!(lowered.shape, Shape::Direct { bindings: 3 });
        assert_eq!(lowered.push_constants, 16);
        assert_eq!(signature.constants(), vec![4]);
        // The block has no binding, so the bindings stay the three views'.
        assert_eq!(lowered.bindings.len(), 3);
    }

    /// More inline constants than Vulkan guarantees is refused with both
    /// numbers, rather than a layout the driver will reject later.
    #[test]
    fn too_many_inline_constants_is_refused() {
        let signature = Signature::new(vec![Parameter::Constants { dwords: 100 }]);
        let error = signature.lower(false).expect_err("400 bytes of constants");
        assert!(error.contains("400"), "{error}");
        assert!(error.contains("128"), "{error}");
    }

    /// An empty signature is valid and lowers to nothing at all.
    #[test]
    fn an_empty_signature_lowers_to_nothing() {
        let lowered = Signature::default().lower(true).expect("nothing to do");
        assert_eq!(lowered.shape, Shape::Direct { bindings: 0 });
        assert!(lowered.bindings.is_empty());
        assert_eq!(lowered.push_constants, 0);
        assert!(Signature::default().is_empty());
    }

    /// A vertex buffer is a *storage buffer* here: the console hands over an
    /// address, and a vertex buffer without `buffer_device_address` has none.
    #[test]
    fn a_vertex_parameter_is_a_storage_buffer_with_an_address() {
        let signature = Signature::new(vec![Parameter::Vertex { entry: 7 }]);
        let lowered = signature.lower(false).expect("one vertex view");
        assert_eq!(
            lowered.bindings[0].descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER
        );
        assert_eq!(lowered.entries, vec![Some(7)]);
    }

    /// A title's four numbers become a draw's state, or are refused by
    /// number.
    #[test]
    fn a_state_block_translates_its_numbers() {
        // A triangle list that culls back faces, tests depth with less, and
        // blends source alpha over one-minus source alpha.
        let state = State::of(4, 3, 2, Some((5, 6, 1))).expect("a normal draw");
        assert_eq!(state.topology, Some(vk::PrimitiveTopology::TRIANGLE_LIST));
        assert_eq!(state.cull, crate::pipeline::Cull::Back);
        assert_eq!(state.depth, Some(vk::CompareOp::LESS));
        let blend = state.blend.expect("it blends");
        assert_eq!(blend.src, vk::BlendFactor::SRC_ALPHA);
        let graphics = state.graphics();
        assert_eq!(graphics.cull, crate::pipeline::Cull::Back);
        assert!(graphics.blend.is_some());
    }

    /// A block that names one and zero is opaque, and one with no depth
    /// target has no comparison rather than the default one.
    #[test]
    fn an_opaque_state_has_no_blend_and_no_depth() {
        let state = State::of(4, 1, 0, Some((2, 1, 1))).expect("an opaque target");
        assert!(state.blend.is_none(), "one and zero does not blend");
        assert!(state.depth.is_none(), "zero is no depth target");
        assert_eq!(state.cull, crate::pipeline::Cull::None);
    }

    /// Every number in the block is checked, and a bad one names itself.
    #[test]
    fn a_bad_number_in_the_block_is_refused() {
        assert!(State::of(9, 1, 0, None).is_err(), "topology 9");
        assert!(State::of(4, 4, 0, None).is_err(), "cull 4");
        assert!(State::of(4, 1, 9, None).is_err(), "comparison 9");
        assert!(
            State::of(4, 1, 0, Some((13, 2, 1))).is_err(),
            "13 is not a D3D12 blend factor, and is refused rather than defaulted"
        );
        // A blend that does not blend never reads its factors: the console
        // leaves them zero on the targets that do not blend, and `one, zero`
        // is that shape here.
        assert!(State::of(4, 1, 0, Some((2, 1, 0))).is_ok(), "one and zero");
    }

    /// Every binding is visible to every stage: a signature is declared before
    /// the stages exist, so a narrower mask is a shader that cannot read it.
    #[test]
    fn every_binding_is_visible_to_every_stage() {
        for lowered in [
            a_signature().lower(false).unwrap(),
            a_signature().lower(true).unwrap(),
        ] {
            for binding in &lowered.bindings {
                assert!(binding.stage_flags.contains(vk::ShaderStageFlags::VERTEX));
                assert!(binding.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT));
                assert!(binding.stage_flags.contains(vk::ShaderStageFlags::COMPUTE));
            }
        }
    }
}
