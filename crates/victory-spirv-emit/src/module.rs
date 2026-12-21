//! A SPIR-V module of one translated shader.
//!
//! SPIR-V has a rigid layout: capabilities, extensions, the memory model,
//! entry points, execution modes, debug names, decorations, **the types and
//! constants**, then the functions. A type declared after a function is
//! invalid. So every type this module can need is declared up front, and
//! the emitter below can request them in any order and get the declared id
//! back without a new instruction (the builder's caches do that).
//!
//! What is declared: `bool`, `i32`/`u32`, `f16`/`f32`/`f64`, each of those
//! as a 2-, 3- and 4-component vector, a pointer into every storage class a
//! register or interface variable lives in, and the interface itself.

mod image_ext;
pub use image_ext::Shape as ImageShape;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, Decoration, Dim, StorageClass};
use victory_spirv::module::Id;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionModel, MemoryModel, Op};

/// SPIR-V `OpCapability Sampled1D` (required for `OpTypeImage(..., 1D, ..., Sampled=1)`).
const CAP_SAMPLED_1D: u32 = 43;
/// SPIR-V `OpCapability Image1D` (required for `OpTypeImage(..., 1D, ..., Sampled=2)`).
const CAP_IMAGE_1D: u32 = 44;

/// Which stage a module is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
}

impl Stage {
    /// The SPIR-V execution model.
    pub fn model(self) -> ExecutionModel {
        match self {
            Stage::Vertex => ExecutionModel::Vertex,
            Stage::Pixel => ExecutionModel::Fragment,
            Stage::Compute => ExecutionModel::GlCompute,
            Stage::Mesh => ExecutionModel::MeshEXT,
        }
    }
}

/// One interface variable: a location or a built-in, in or out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variable {
    /// The variable, as `OpVariable` declared it.
    pub id: Id,
    /// The value's type (the pointed-to type).
    pub ty: Id,
    /// Where it lives.
    pub space: StorageClass,
}

/// The descriptor set sampled images live in: the layout's second set.
pub const SAMPLED_SET: u32 = 1;

/// A shader module under construction: its declared types, its interface
/// and the variables the emitter loads and stores.
pub struct Module {
    builder: Builder,
    stage: Stage,
    /// `bool`.
    pub bool_ty: Id,
    /// `i32` (a register dword, and every scalar value).
    pub i32_ty: Id,
    /// `u32` (indices, lane ids, bit patterns read as unsigned).
    pub u32_ty: Id,
    /// `f32`.
    pub f32_ty: Id,
    /// `vec2<f32>` … `vec4<f32>`.
    pub f32_vecs: [Id; 3],
    /// `vec2<i32>` … `vec4<i32>`.
    pub i32_vecs: [Id; 3],
    /// `vec2<bool>` … `vec4<bool>`.
    pub bool_vecs: [Id; 3],
    /// The interface variables, in declaration order.
    interface: Vec<Id>,
    /// The type of the entry point's parameter list: none.
    void: Id,
    /// The `GLSL.std.450` set imported at construction.
    glsl: Id,
    /// The compute workgroup size, once the emitter knows the console's
    /// thread group (see [`Module::set_local_size`]).
    local_size: Option<[u32; 3]>,
    depth_replacing: bool,
    /// Whether `GroupNonUniform` has been declared (see
    /// [`Module::require_subgroup`]).
    subgroup: bool,
    /// The sampled-image array, made once (see [`Module::sampled_images`]).
    sampled: Option<Variable>,
    /// The unsigned-integer sampled-image array aliased on Set 1, Binding 0.
    sampled_uint: Option<Variable>,
    /// Lazily declared 3D sampled-image arrays aliased on Set 1, Binding 0.
    sampled_3d: Option<Variable>,
    sampled_3d_uint: Option<Variable>,
    /// Lazily declared 1D sampled-image arrays aliased on Set 1, Binding 0.
    sampled_1d: Option<Variable>,
    sampled_1d_uint: Option<Variable>,
    /// The float storage-image array on Set 2, Binding 0.
    storage: Option<Variable>,
    /// The unsigned-integer storage-image array aliased on Set 2, Binding 0.
    storage_uint: Option<Variable>,
    /// Lazily declared 3D storage-image arrays aliased on Set 2, Binding 0.
    storage_3d: Option<Variable>,
    storage_3d_uint: Option<Variable>,
    /// Lazily declared 1D storage-image arrays aliased on Set 2, Binding 0.
    storage_1d: Option<Variable>,
    storage_1d_uint: Option<Variable>,
    /// Whether `Sampled1D` / `Image1D` capabilities have been emitted.
    sampled_1d_cap: bool,
    image_1d_cap: bool,
    /// Arrayed and multisampled aliases (see [`Module::image_alias`]).
    ext_images: image_ext::ExtImages,
    /// The `VICTORY_PTR_CHECK` push constant, made once (see
    /// [`Module::pointer_check`]).
    pointer_check: Option<Variable>,
    /// Mesh-shader output limits `(max_vertices, max_primitives)`.
    mesh_limits: (u32, u32),
    /// A mesh program made as a compute shader (`victory_shader::emit::mesh_fallback`).
    mesh_compute: bool,
    /// The denormal execution modes and the device bits they were planned for
    /// ([`Module::set_float_plan`], [`crate::float_controls`]).
    float_plan: (victory_shader::float_mode::Plan, u32),
    /// A primitive-ordered pixel program: `PixelInterlockOrderedEXT` ([`Module::set_interlock`]).
    interlock: bool,
    /// Early depth/stencil tests (`EarlyFragmentTests`, [`Module::set_early_fragment_tests`]).
    early_fragment_tests: bool,
    /// Conservative depth (`DepthLess`/`DepthGreater`, [`Module::set_depth_mode`]); written only with `DepthReplacing`.
    depth_mode: Option<victory_shader::depth_mode::DepthMode>,
}

impl Module {
    /// A module for `stage`, with every type it can need declared.
    pub fn new(stage: Stage) -> Module {
        let mesh_compute = stage == Stage::Mesh && victory_shader::emit::mesh_fallback();
        let mut builder = Builder::new();
        builder.capability(Capability::Shader);
        if stage == Stage::Mesh && !mesh_compute {
            builder.capability(Capability::MeshShadingEXT);
            builder.extension("SPV_EXT_mesh_shader");
        }
        // The console's addresses are integers the title computes, and a
        // shader dereferences them: that is a buffer device address, which
        // SPIR-V spells with the physical storage buffer capability and the
        // physical addressing model. `docs/vulkan-backend.md` picks it
        // because it needs no descriptor set per resource; the host only
        // has to enable `VK_EXT_buffer_device_address`.
        builder.capability(Capability::PhysicalStorageBufferAddresses);
        // A device address is 64 bits wide, so both the parameter block and
        // every `OpConvertUToPtr` need `Int64` (SPIR-V: "Using a 64-bit
        // integer type requires the Int64 capability").
        builder.capability(Capability::Int64);
        // The addressing model is the physical one; the memory model stays
        // GLSL 450's, because `VulkanMemoryModel` needs SPIR-V 1.5 and
        // Vulkan 1.2 ("not allowed by Vulkan 1.1"). Physical addressing does
        // not require it.
        // The Vulkan 1.2 promotion, not the EXT original: declaring
        // `SPV_EXT_physical_storage_buffer` makes the module require
        // `VK_EXT_buffer_device_address` specifically, and that extension may
        // not be enabled beside `VK_KHR_buffer_device_address`, which is what
        // gives the device its `bufferDeviceAddress` here.
        //
        // The extension is declared because the module's addressing model is
        // `PhysicalStorageBuffer64`; leaving it out is
        // `VUID-VkShaderModuleCreateInfo-pCode-08740`.
        builder.extension("SPV_KHR_physical_storage_buffer");
        builder.memory_model(
            AddressingModel::PhysicalStorageBuffer64,
            MemoryModel::Glsl450,
        );
        // The extended instruction set a translated shader needs for what
        // SPIR-V core has no opcode for: `min`/`max`/`clamp` on integers,
        // `floor`/`ceil`/`round`/`trunc`/`fract`, `sin`/`cos`/`exp`/`log`/
        // `sqrt`/`inverse sqrt`, `length`, and the packed 16-bit
        // conversions `f16` requires.
        let glsl = builder.ext_inst_import("GLSL.std.450");
        let bool_ty = builder.bool();
        let i32_ty = builder.int(32, true);
        let u32_ty = builder.int(32, false);
        let f32_ty = builder.float(32);
        let f32_vecs = [
            builder.vector(f32_ty, 2),
            builder.vector(f32_ty, 3),
            builder.vector(f32_ty, 4),
        ];
        let i32_vecs = [
            builder.vector(i32_ty, 2),
            builder.vector(i32_ty, 3),
            builder.vector(i32_ty, 4),
        ];
        let bool_vecs = [
            builder.vector(bool_ty, 2),
            builder.vector(bool_ty, 3),
            builder.vector(bool_ty, 4),
        ];
        let void = builder.void();
        Module {
            builder,
            stage,
            bool_ty,
            i32_ty,
            u32_ty,
            f32_ty,
            f32_vecs,
            i32_vecs,
            bool_vecs,
            glsl,
            local_size: None,
            depth_replacing: false,
            subgroup: false,
            sampled: None,
            sampled_uint: None,
            sampled_3d: None,
            sampled_3d_uint: None,
            sampled_1d: None,
            sampled_1d_uint: None,
            storage: None,
            storage_uint: None,
            storage_3d: None,
            storage_3d_uint: None,
            storage_1d: None,
            storage_1d_uint: None,
            sampled_1d_cap: false,
            image_1d_cap: false,
            ext_images: image_ext::ExtImages::default(),
            pointer_check: None,
            mesh_limits: (256, 256),
            mesh_compute,
            float_plan: Default::default(),
            interlock: false,
            early_fragment_tests: false,
            depth_mode: None,
            interface: Vec::new(),
            void,
        }
    }

    /// The denormal execution modes the entry point declares, planned for a
    /// device offering float controls `bits`.
    pub fn set_float_plan(&mut self, plan: victory_shader::float_mode::Plan, bits: u32) {
        self.float_plan = (plan, bits);
    }

    /// Declares the fragment shader interlock (capability, extension, execution mode). The
    /// Begin/End pair itself is written around the finished entry function by
    /// `emitter::interlock::wrap`.
    pub fn set_interlock(&mut self) {
        if self.interlock || self.stage != Stage::Pixel {
            return;
        }
        self.interlock = true;
        self.builder.capability(Capability::FragmentShaderPixelInterlockEXT);
        self.builder.extension("SPV_EXT_fragment_shader_interlock");
    }

    /// Declares `EarlyFragmentTests` on a pixel shader (`PS_DB_SHADER_CONTROL` `DEPTH_BEFORE_SHADER`).
    pub fn set_early_fragment_tests(&mut self) {
        if self.stage == Stage::Pixel {
            self.early_fragment_tests = true;
        }
    }

    /// States how the program's depth export relates to the fragment's own depth: the entry point gets
    /// `DepthLess` / `DepthGreater` beside `DepthReplacing` (only when the module writes `gl_FragDepth`).
    pub fn set_depth_mode(&mut self, mode: Option<victory_shader::depth_mode::DepthMode>) {
        if self.stage == Stage::Pixel {
            self.depth_mode = mode;
        }
    }

    /// Declares `GroupNonUniform`, which every subgroup built-in and
    /// operation needs, once.
    pub fn require_subgroup(&mut self) {
        if self.subgroup {
            return;
        }
        self.subgroup = true;
        self.builder.capability(Capability::GroupNonUniform);
        // `v_readfirstlane` is `OpGroupNonUniformBroadcastFirst`, a ballot op.
        self.builder.capability(Capability::GroupNonUniformBallot);
        // `OpGroupNonUniformShuffle` is a separate capability from the ballot
        // one: a module using a DPP or a swizzle needs both declared, or
        // `spirv-val` answers "Opcode GroupNonUniformShuffle requires one of
        // these capabilities: GroupNonUniformShuffle".
        self.builder.capability(Capability::GroupNonUniformShuffle);
    }

    /// The console's thread group: the workgroup a compute shader runs in.
    ///
    /// Vulkan requires one declared for a `GLCompute` entry point, and it
    /// has to be the console's, because a program's thread id, its lane
    /// masks and its shared memory are all laid out in a group of that
    /// shape. The mode itself is written in [`Module::finish`], which is
    /// where the entry point's id exists.
    pub fn set_local_size(&mut self, x: u32, y: u32, z: u32) {
        self.local_size = Some([x.max(1), y.max(1), z.max(1)]);
    }

    /// Sets the mesh shader's maximum output vertices and primitives.
    pub fn set_mesh_limits(&mut self, max_vertices: u32, max_primitives: u32) {
        self.mesh_limits = (max_vertices.clamp(1, 256), max_primitives.clamp(1, 256));
    }

    /// The mesh shader's `(max_vertices, max_primitives)` output limits.
    pub fn mesh_limits(&self) -> (u32, u32) {
        self.mesh_limits
    }

    /// Whether a mesh program is made as a compute shader (outputs go to memory).
    pub fn mesh_compute(&self) -> bool {
        self.mesh_compute
    }

    /// The stand-in for an output the compute form does not declare: the emitter
    /// keeps a row per output (it names the target) but never loads or stores it.
    fn mesh_dummy(&self) -> Variable {
        Variable { id: Id(0), ty: Id(0), space: StorageClass::Output }
    }

    /// `gl_MeshVerticesEXT`: `Output` array of `{ BuiltIn Position vec4 }` structs.
    ///
    /// `clip` and `cull` distances follow the position as `float[n]` members, where the program exports any.
    pub fn mesh_vertices(&mut self, max_vertices: u32, clip: u32, cull: u32) -> Variable {
        if self.mesh_compute {
            return self.mesh_dummy();
        }
        let v4 = self.vec(self.f32_ty, 4);
        let mut members = vec![v4];
        let mut builtins = vec![BuiltIn::Position];
        for (n, builtin) in [(clip, BuiltIn::ClipDistance), (cull, BuiltIn::CullDistance)] {
            if n > 0 {
                self.distance_capability(builtin);
                members.push(self.builder.array(self.f32_ty, n));
                builtins.push(builtin);
            }
        }
        let block = self.builder.struct_of(&members);
        self.builder.decorate(block, Decoration::Block, &[]);
        for (k, builtin) in (0u32..).zip(builtins) {
            self.builder
                .member_decorate(block, k, Decoration::BuiltIn, &[builtin as u32]);
        }
        let array = self.builder.array(block, max_vertices.max(1));
        let id = self.builder.variable(array, StorageClass::Output, None);
        self.interface.push(id);
        Variable {
            id,
            ty: array,
            space: StorageClass::Output,
        }
    }

    fn distance_capability(&mut self, builtin: BuiltIn) {
        use victory_spirv::ops::Capability;
        self.builder.capability(match builtin {
            BuiltIn::CullDistance => Capability::CullDistance,
            _ => Capability::ClipDistance,
        });
    }

    /// `gl_ClipDistance` or `gl_CullDistance` of a vertex shader: an `Output` `float[n]`.
    pub fn distances(&mut self, builtin: BuiltIn, n: u32) -> Variable {
        self.distance_capability(builtin);
        let ty = self.builder.array(self.f32_ty, n);
        let id = self.builder.variable(ty, StorageClass::Output, None);
        self.builder.decorate_builtin(id, builtin);
        self.interface.push(id);
        Variable { id, ty, space: StorageClass::Output }
    }

    /// `gl_PrimitiveTriangleIndicesEXT`: `Output` array of `uvec3`.
    pub fn mesh_primitives(&mut self, max_primitives: u32) -> Variable {
        if self.mesh_compute {
            return self.mesh_dummy();
        }
        let uvec3 = self.builder.vector(self.u32_ty, 3);
        let array = self.builder.array(uvec3, max_primitives.max(1));
        let id = self.builder.variable(array, StorageClass::Output, None);
        self.builder
            .decorate_builtin(id, BuiltIn::PrimitiveTriangleIndicesEXT);
        self.interface.push(id);
        Variable {
            id,
            ty: array,
            space: StorageClass::Output,
        }
    }

    /// A per-vertex mesh output array at `location`: `Output` array of `elem_ty`.
    pub fn mesh_output_at(&mut self, location: u32, max_vertices: u32, elem_ty: Id) -> Variable {
        if self.mesh_compute {
            return self.mesh_dummy();
        }
        let array = self.builder.array(elem_ty, max_vertices.max(1));
        let id = self.builder.variable(array, StorageClass::Output, None);
        self.builder.decorate_location(id, location);
        self.interface.push(id);
        Variable {
            id,
            ty: array,
            space: StorageClass::Output,
        }
    }

    /// The `GLSL.std.450` set's id, for `OpExtInst`.
    pub fn glsl(&self) -> Id {
        self.glsl
    }

    /// The builder, for the emitter's instructions.
    pub fn builder(&mut self) -> &mut Builder {
        &mut self.builder
    }

    /// The stage this module is for.
    pub fn stage(&self) -> Stage {
        self.stage
    }

    /// `void`.
    pub fn void(&self) -> Id {
        self.void
    }

    /// The vector type of `n` (2-4) components of `scalar`: a float scalar
    /// gives `vecN<f32>`, an integer one `vecN<i32>`, a bool one
    /// `vecN<bool>`.
    pub fn vec(&self, scalar: Id, n: u32) -> Id {
        let set = if scalar == self.f32_ty {
            &self.f32_vecs
        } else if scalar == self.bool_ty {
            &self.bool_vecs
        } else {
            &self.i32_vecs
        };
        match n {
            2 => set[0],
            3 => set[1],
            4 => set[2],
            _ => unreachable!("a vector has 2, 3 or 4 components"),
        }
    }

    /// A vertex input at `location`, of `ty`.
    pub fn input_at(&mut self, location: u32, ty: Id) -> Variable {
        let id = self.builder.variable(ty, StorageClass::Input, None);
        self.builder.decorate_location(id, location);
        self.interface.push(id);
        Variable {
            id,
            ty,
            space: StorageClass::Input,
        }
    }

    /// A fragment output at `location`, of `ty`.
    pub fn output_at(&mut self, location: u32, ty: Id) -> Variable {
        let id = self.builder.variable(ty, StorageClass::Output, None);
        self.builder.decorate_location(id, location);
        self.interface.push(id);
        Variable {
            id,
            ty,
            space: StorageClass::Output,
        }
    }

    /// A built-in variable: `gl_Position`, `gl_FragCoord`, `gl_FragDepth`.
    pub fn builtin(&mut self, builtin: BuiltIn, ty: Id) -> Variable {
        let space = match builtin {
            BuiltIn::Position | BuiltIn::FragDepth | BuiltIn::PointSize => StorageClass::Output,
            _ => StorageClass::Input,
        };
        let id = self.builder.variable(ty, space, None);
        self.builder.decorate_builtin(id, builtin);
        // A depth output replaces the interpolated depth. It takes no
        // interpolation decoration: `NoPerspective` on a fragment-stage
        // Output is VUID-StandaloneSpirv-Flat-06201.
        self.interface.push(id);
        if builtin == BuiltIn::FragDepth {
            self.depth_replacing = true;
        }
        Variable { id, ty, space }
    }

    fn declare_sampled_array(&mut self, dim: Dim, sampled_ty: Id, count: u32) -> Variable {
        if dim == Dim::OneD && !self.sampled_1d_cap {
            self.sampled_1d_cap = true;
            self.builder
                .module
                .op(Op::Capability, None, None, &[CAP_SAMPLED_1D]);
        }
        let image = self.builder.image(victory_spirv::builder::ImageType {
            sampled: sampled_ty,
            dim,
            depth: 0,
            arrayed: false,
            multisampled: false,
            sampled_kind: 1,
            format: 0,
        });
        let combined = self.builder.sampled_image_type(image);
        let array = self.builder.array(combined, count);
        let space = StorageClass::UniformConstant;
        let id = self.builder.variable(array, space, None);
        self.builder
            .decorate(id, Decoration::DescriptorSet, &[SAMPLED_SET]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        self.interface.push(id);
        Variable { id, ty: array, space }
    }

    fn declare_storage_array(&mut self, dim: Dim, sampled_ty: Id, count: u32) -> Variable {
        if dim == Dim::OneD && !self.image_1d_cap {
            self.image_1d_cap = true;
            self.builder
                .module
                .op(Op::Capability, None, None, &[CAP_IMAGE_1D]);
        }
        let image = self.builder.image(victory_spirv::builder::ImageType {
            sampled: sampled_ty,
            dim,
            depth: 0,
            arrayed: false,
            multisampled: false,
            sampled_kind: 2,
            format: 0,
        });
        let array = self.builder.array(image, count);
        let space = StorageClass::UniformConstant;
        let id = self.builder.variable(array, space, None);
        self.builder.decorate(id, Decoration::DescriptorSet, &[2]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        self.builder
            .capability(Capability::StorageImageWriteWithoutFormat);
        self.interface.push(id);
        Variable { id, ty: array, space }
    }

    /// Set 1, Binding 1: `count` samplers (`VICTORY_SAMPLER_STATE`); returns the
    /// variable and the `OpTypeSampler`. Declare it once.
    pub fn sampler_array(&mut self, count: u32) -> (Id, Id) {
        let sampler = self.builder.sampler();
        let array = self.builder.array(sampler, count);
        let id = self.builder.variable(array, StorageClass::UniformConstant, None);
        self.builder.decorate(id, Decoration::DescriptorSet, &[SAMPLED_SET]);
        self.builder.decorate(id, Decoration::Binding, &[1]);
        self.interface.push(id);
        (id, sampler)
    }

    /// The sampled images a shader can sample: `set = 1`, `binding = 0`, an
    /// array of `texture2D`.
    pub fn sampled_images(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::TwoD, self.f32_ty, count);
        self.sampled = Some(v);
        v
    }

    /// Set 1, Binding 0 aliased as unsigned-integer 2D sampled images
    /// (`utexture2D` + sampler) for `image_load` on `VK_FORMAT_*_UINT` views.
    pub fn sampled_images_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled_uint {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::TwoD, self.u32_ty, count);
        self.sampled_uint = Some(v);
        v
    }

    /// Set 1, Binding 0 aliased as 3D float sampled images (`texture3D` + sampler).
    pub fn sampled_images_3d(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled_3d {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::ThreeD, self.f32_ty, count);
        self.sampled_3d = Some(v);
        v
    }

    /// Set 1, Binding 0 aliased as 3D unsigned-integer sampled images (`utexture3D` + sampler).
    pub fn sampled_images_3d_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled_3d_uint {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::ThreeD, self.u32_ty, count);
        self.sampled_3d_uint = Some(v);
        v
    }

    /// Set 1, Binding 0 aliased as 1D float sampled images (`texture1D` + sampler).
    pub fn sampled_images_1d(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled_1d {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::OneD, self.f32_ty, count);
        self.sampled_1d = Some(v);
        v
    }

    /// Set 1, Binding 0 aliased as 1D unsigned-integer sampled images (`utexture1D` + sampler).
    pub fn sampled_images_1d_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.sampled_1d_uint {
            return existing;
        }
        let v = self.declare_sampled_array(Dim::OneD, self.u32_ty, count);
        self.sampled_1d_uint = Some(v);
        v
    }

    /// Set 2: floating-point / UNORM 2D storage images (`image2D`). Format zero
    /// means the view's format; `StorageImageWriteWithoutFormat` permits the
    /// write.
    pub fn storage_images(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage {
            return existing;
        }
        let v = self.declare_storage_array(Dim::TwoD, self.f32_ty, count);
        self.storage = Some(v);
        v
    }

    /// Set 2, Binding 0 aliased as unsigned-integer 2D storage images
    /// (`uimage2D`) for `image_store` on `VK_FORMAT_*_UINT` UAVs.
    pub fn storage_images_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage_uint {
            return existing;
        }
        let v = self.declare_storage_array(Dim::TwoD, self.u32_ty, count);
        self.storage_uint = Some(v);
        v
    }

    /// Set 2, Binding 0 aliased as 3D float storage images (`image3D`).
    pub fn storage_images_3d(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage_3d {
            return existing;
        }
        let v = self.declare_storage_array(Dim::ThreeD, self.f32_ty, count);
        self.storage_3d = Some(v);
        v
    }

    /// Set 2, Binding 0 aliased as 3D unsigned-integer storage images (`uimage3D`).
    pub fn storage_images_3d_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage_3d_uint {
            return existing;
        }
        let v = self.declare_storage_array(Dim::ThreeD, self.u32_ty, count);
        self.storage_3d_uint = Some(v);
        v
    }

    /// Set 2, Binding 0 aliased as 1D float storage images (`image1D`).
    pub fn storage_images_1d(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage_1d {
            return existing;
        }
        let v = self.declare_storage_array(Dim::OneD, self.f32_ty, count);
        self.storage_1d = Some(v);
        v
    }

    /// Set 2, Binding 0 aliased as 1D unsigned-integer storage images (`uimage1D`).
    pub fn storage_images_1d_uint(&mut self, count: u32) -> Variable {
        if let Some(existing) = self.storage_1d_uint {
            return existing;
        }
        let v = self.declare_storage_array(Dim::OneD, self.u32_ty, count);
        self.storage_1d_uint = Some(v);
        v
    }

    /// The parameter block: a storage buffer of dwords, one per root
    /// parameter.
    ///
    /// A root parameter's value on the console *is* the address of what it
    /// describes, so the block carries those addresses and the shader turns
    /// each into a physical pointer. It is a storage buffer rather than a
    /// push constant because Vulkan only guarantees 128 bytes of push
    /// constant, and the title's layouts are larger; a runtime array has no
    /// such limit and the host binds it once per pipeline.
    pub fn parameters(&mut self, count: u32) -> Variable {
        // 64-bit dwords: a console address is turned into a host *device*
        // address, and a Vulkan device address is 64 bits wide. A block of
        // `u32` made every `OpConvertUToPtr` illegal under
        // `PhysicalStorageBuffer64` ("requires the input integer to have a
        // 64-bit width for Vulkan environment"), which is how this was
        // found: two of the first frames' vertex shaders were refused for
        // nothing but their width.
        let u64_ty = self.builder.int(64, false);
        let array = self.builder.runtime_array(u64_ty);
        self.builder.decorate(array, Decoration::ArrayStride, &[8]);
        let block = self.builder.struct_of(&[array]);
        self.builder.decorate(block, Decoration::Block, &[]);
        self.builder.decorate_offset(block, 0, 0);
        // The host writes the block (one slice per draw); no shader ever does. Said so, the driver may
        // read it through the read-only data path, hold a value across the guard's device-memory
        // stores and merge the repeated reads of one slot (`VICTORY_ROOT_NONWRITABLE=0`: not said).
        if root_nonwritable() {
            self.builder.member_decorate(block, 0, Decoration::NonWritable, &[]);
        }
        let id = self
            .builder
            .variable(block, StorageClass::StorageBuffer, None);
        self.builder.decorate(id, Decoration::DescriptorSet, &[0]);
        self.builder.decorate(id, Decoration::Binding, &[0]);
        self.interface.push(id);
        Variable {
            id,
            ty: block,
            space: StorageClass::StorageBuffer,
        }
    }

    /// The `VICTORY_PTR_CHECK` table's push constant: one `u64`, the device
    /// address of the imported-range table the host owns
    /// ([`crate::emitter::ptr_check`]).
    ///
    /// A push constant, not a storage buffer, because the check must invent no
    /// binding: `victory-vulkan`'s layout carries none for it, and the
    /// push-constant range is already the host's to declare. A *pointer* and
    /// not the table itself, because the table is one 136-byte buffer the host
    /// keeps and a copy in every pipeline would need writing per draw.
    ///
    /// Answers the variable; `OpConvertUToPtr` on its member is the pointer
    /// the entries are read through.
    pub fn pointer_check(&mut self) -> Variable {
        if let Some(existing) = self.pointer_check {
            return existing;
        }
        let u64_ty = self.builder.int(64, false);
        // A push constant must be typed as a struct
        // (VUID-StandaloneSpirv-PushConstant-06808), so the one address is
        // member 0 of a one-member block.
        let block = self.builder.struct_of(&[u64_ty]);
        self.builder.decorate(block, Decoration::Block, &[]);
        // **At 128, not 0.** The console's own inline constants are push
        // constants from offset 0 and a signature may use all 128 guaranteed
        // bytes (`victory_vulkan::signature` checks them against exactly that
        // ceiling), so the guard's address lives past them in a second
        // push-constant range. A pipeline layout declares that range only when
        // the switch is on, so a checked shader and an unchecked layout cannot
        // be paired by accident.
        self.builder
            .decorate_offset(block, 0, crate::sanitize::TABLE_PUSH_OFFSET);
        let id = self
            .builder
            .variable(block, StorageClass::PushConstant, None);
        let variable = Variable {
            id,
            ty: block,
            space: StorageClass::PushConstant,
        };
        self.pointer_check = Some(variable);
        self.interface.push(id);
        variable
    }

    /// A module-scope variable of `ty` in `space` (a register file, a user
    /// data buffer), with no initializer.
    pub fn global(&mut self, ty: Id, space: StorageClass) -> Variable {
        let id = self.builder.variable(ty, space, None);
        self.interface.push(id);
        self.interface.push(id);
        Variable { id, ty, space }
    }

    /// Adds a global referenced by the entry point (SPIR-V 1.4+).
    pub fn include_global(&mut self, id: Id) {
        if !self.interface.contains(&id) {
            self.interface.push(id);
        }
    }

    /// Finishes `body` into the module and returns the file.
    ///
    /// `body` receives the entry point's function and its entry block; it
    /// writes the shader's instructions and ends the function. The entry
    /// point and the interface are written around it. The module's sections
    /// are reordered by the writer, so the order these are emitted in does
    /// not matter.
    pub fn finish<F>(mut self, name: &str, body: F) -> Vec<u8>
    where
        F: FnOnce(&mut Builder, victory_spirv::builder::Function),
    {
        let function = self.builder.function(
            name,
            self.void,
            &[],
            victory_spirv::enums::function_control::NONE,
        );
        // A fragment shader must say where its origin is; the console's
        // pixel coordinate origin is the upper left, as the hardware's is.
        if self.stage == Stage::Pixel {
            self.builder.execution_mode(
                function.id,
                victory_spirv::ops::ExecutionMode::OriginUpperLeft,
                &[],
            );
            if self.interlock {
                self.builder.execution_mode(
                    function.id,
                    victory_spirv::ops::ExecutionMode::PixelInterlockOrderedEXT,
                    &[],
                );
            }
            if self.depth_replacing {
                self.builder.execution_mode(
                    function.id,
                    victory_spirv::ops::ExecutionMode::DepthReplacing,
                    &[],
                );
                if let Some(mode) = self.depth_mode {
                    use victory_shader::depth_mode::DepthMode;
                    self.builder.execution_mode(
                        function.id,
                        match mode {
                            DepthMode::Less => victory_spirv::ops::ExecutionMode::DepthLess,
                            DepthMode::Greater => victory_spirv::ops::ExecutionMode::DepthGreater,
                        },
                        &[],
                    );
                }
            } else if self.early_fragment_tests {
                self.builder.execution_mode(
                    function.id,
                    victory_spirv::ops::ExecutionMode::EarlyFragmentTests,
                    &[],
                );
            }
        }
        // A compute shader must declare its workgroup size: Vulkan has no
        // default, and `spirv-val` rejects a `GLCompute` entry point
        // without `LocalSize`. The emitter sets the real one from the
        // console's thread group before it finishes (`set_local_size`); this
        // is the single-threaded fallback.
        if matches!(self.stage, Stage::Compute | Stage::Mesh) {
            let [x, y, z] = self.local_size.unwrap_or([1, 1, 1]);
            self.builder.execution_mode(
                function.id,
                victory_spirv::ops::ExecutionMode::LocalSize,
                &[x, y, z],
            );
        }
        if self.stage == Stage::Mesh && !self.mesh_compute {
            let (max_v, max_p) = self.mesh_limits;
            self.builder.execution_mode(
                function.id,
                victory_spirv::ops::ExecutionMode::OutputTrianglesEXT,
                &[],
            );
            self.builder.execution_mode(
                function.id,
                victory_spirv::ops::ExecutionMode::OutputVertices,
                &[max_v],
            );
            self.builder.execution_mode(
                function.id,
                victory_spirv::ops::ExecutionMode::OutputPrimitivesEXT,
                &[max_p],
            );
        }
        body(&mut self.builder, function);
        crate::float_controls::declare(&mut self.builder, function.id, &self.float_plan.0, self.float_plan.1);
        let compute = self.stage == Stage::Compute || self.mesh_compute;
        crate::spv_features::declare(
            &mut self.builder,
            function.id,
            self.stage,
            compute,
            self.local_size.unwrap_or([1, 1, 1]),
            victory_shader::spv_features::features(),
        );
        // LDS and other non-I/O globals are declared lazily while the body is
        // emitted. The builder tracks them for SPIR-V 1.4+'s expanded
        // entry-point interface rule.
        self.interface = self.builder.globals().to_vec();
        self.builder
            .entry_point(
                if self.mesh_compute { ExecutionModel::GlCompute } else { self.stage.model() },
                function.id,
                name,
                &self.interface,
            );
        // A test reads the register variables back; the snapshot form's `Private`
        // stores would otherwise let the optimiser prune them (harness artifact).
        #[cfg(test)]
        if crate::emitter::ptr_regs::private_form() {
            return victory_spirv::opt::with_function_variables_kept(|| self.builder.finish());
        }
        self.builder.finish()
    }
}

/// `VICTORY_ROOT_NONWRITABLE` (default on, `=0` = the block is not decorated; keyed in both shader
/// caches): the parameter block is declared `NonWritable`, which it is in every translation.
pub(crate) fn root_nonwritable() -> bool {
    !std::env::var_os("VICTORY_ROOT_NONWRITABLE").is_some_and(|v| v == "0")
}
