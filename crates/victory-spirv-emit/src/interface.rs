//! The shader's interface: the console's input and output signatures as
//! SPIR-V locations and built-ins.
//!
//! A console shader names its rows by hardware register (`v0`, `v2`,
//! `exp param0`), not by a location. The host pipeline needs locations, so
//! the signature rows become consecutive locations in the order the
//! container lists them, and a row that is a system value becomes the
//! matching built-in. The pipeline object created from the same signature
//! uses the same numbering, so the two agree.
//!
//! The pull model's barycentrics are not a vertex attribute: they are
//! `gl_BaryCoord*`, which a shader reading them takes as a built-in.

use victory_spirv::det::HashMap;

use victory_shader::io::{Interp, Io, Target};
use victory_shader::native::HwStage;
use victory_spirv::enums::{BuiltIn, Decoration};

use victory_spirv::module::Id;

use crate::module::{Module, Stage, Variable};

/// One interface row: where it comes from, where it goes and what it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    /// The location the emitter writes or reads, or `None` for a built-in.
    pub location: Option<u32>,
    pub builtin: Option<BuiltIn>,
    /// The variable and its type.
    pub variable: Variable,
    /// Components the row carries (1-4).
    pub components: u8,
}

/// What an output is, so a later export finds it again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    Color(u8),
    Depth,
    Position(u8),
    Param { row: u8 },
    Primitive,
}

/// Every interface row of a shader, by what produces and consumes it.
#[derive(Default)]
pub struct Interface {
    /// Pixel: interpolated inputs by signature row and channel.
    pixel_inputs: HashMap<(u8, u8), Row>,
    /// Outputs by export target.
    outputs: HashMap<Key, Row>,
    /// `gl_SubgroupInvocationID`: the console's lane index.
    pub subgroup_lane_id: Option<Row>,
    /// `gl_Position`.
    pub position: Option<Row>,
    /// `gl_FragCoord`.
    pub frag_coord: Option<Row>,
    /// `gl_FragDepth`.
    pub frag_depth: Option<Row>,
    /// `gl_VertexIndex` and the other system values.
    builtins: HashMap<BuiltIn, Row>,
    /// The vertex attributes by `(row, channel)`, each a `vec4` the pipeline
    /// fills from the vertex buffer the title bound.
    attributes: HashMap<(u8, u8), Row>,
    /// The next free location.
    next: u32,
    /// Locations of flat mesh outputs, when a mesh program is made as compute.
    mesh_flat: Vec<u32>,
}

impl Interface {
    /// `gl_SubgroupInvocationID`, made on first use: every console wave is
    /// one Vulkan subgroup.
    pub fn subgroup_lane(&mut self) -> Option<Id> {
        self.subgroup_lane_id.map(|row| row.variable.id)
    }
}

impl Interface {
    /// Declares the interface of `io` for `stage` in `module`.
    ///
    /// The numbering is the signature's order, so a pipeline built from the
    /// same signature matches without a second description of it.
    pub fn build(
        module: &mut Module,
        stage: Stage,
        io: &Io,
        stage_io: &victory_shader::native::StageIo,
    ) -> Interface {
        let mut this = Interface::default();
        // Every console wave is one Vulkan subgroup, so a shader that needs
        // its lane index reads the built-in. `SubgroupLocalInvocationId` is
        // a subgroup built-in, so the module declares the capability that
        // owns it: without `GroupNonUniform`, `spirv-val` refuses the
        // decoration ("Operand 3 of Decorate requires one of these
        // capabilities: Kernel GroupNonUniform SubgroupBallotKHR").
        module.require_subgroup();
        let lane = module.builtin(BuiltIn::SubgroupLocalInvocationId, module.u32_ty);
        // A `uint` Input needs `Flat` in a *fragment* entry point even when it
        // is a built-in ("... with Input interfaces with integer or float type
        // must have a Flat decoration"), and must NOT have it in a vertex one
        // ("Flat decorated variable must not be used in vertex execution model
        // as an Input"). The two rules are exact opposites, so the decoration
        // is stage-conditional rather than unconditional.
        if stage == Stage::Pixel {
            module.builder().decorate(lane.id, Decoration::Flat, &[]);
        }
        this.subgroup_lane_id = Some(Row {
            location: None,
            builtin: Some(BuiltIn::SubgroupLocalInvocationId),
            variable: lane,
            components: 1,
        });
        // Two further `OpVariable`s of the same built-in used to be declared
        // here; they are gone because an entry point may name a built-in
        // once ("OpEntryPoint contains duplicate input variables with
        // SubgroupLocalInvocationId builtin").
        if stage == Stage::Pixel {
            this.declare_fragment_inputs(module, io);
        }
        if stage == Stage::Vertex {
            this.declare_vertex_inputs(module, io);
        }
        if stage == Stage::Mesh {
            this.declare_mesh_inputs(module);
        }
        if stage == Stage::Compute {
            this.declare_compute_inputs(module, io);
        }
        this.declare_outputs(module, stage, io, stage_io);
        this
    }

    /// Mesh inputs: `gl_LocalInvocationIndex` (`u32`) and `gl_WorkGroupID` (`uvec3`).
    fn declare_mesh_inputs(&mut self, module: &mut Module) {
        let local_idx = module.builtin(BuiltIn::LocalInvocationIndex, module.u32_ty);
        self.builtins.insert(
            BuiltIn::LocalInvocationIndex,
            Row {
                location: None,
                builtin: Some(BuiltIn::LocalInvocationIndex),
                variable: local_idx,
                components: 1,
            },
        );
        let u32_ty = module.u32_ty;
        let uvec3 = module.builder().vector(u32_ty, 3);
        let wg_id = module.builtin(BuiltIn::WorkgroupId, uvec3);
        self.builtins.insert(
            BuiltIn::WorkgroupId,
            Row {
                location: None,
                builtin: Some(BuiltIn::WorkgroupId),
                variable: wg_id,
                components: 3,
            },
        );
        if module.mesh_compute() {
            // The compute form flattens the workgroup id into the slot it writes.
            let num = module.builtin(BuiltIn::NumWorkgroups, uvec3);
            self.builtins.insert(
                BuiltIn::NumWorkgroups,
                Row {
                    location: None,
                    builtin: Some(BuiltIn::NumWorkgroups),
                    variable: num,
                    components: 3,
                },
            );
        }
    }

    /// Compute inputs: `gl_LocalInvocationID` and `gl_WorkGroupID` (`uvec3`),
    /// each declared only when the program reads a register it seeds
    /// (`emitter::compute_inputs`).
    fn declare_compute_inputs(&mut self, module: &mut Module, io: &Io) {
        use victory_shader::io::Input;
        let wants = |pick: fn(&Input) -> bool| io.inputs.iter().any(|(_, i)| pick(i));
        let u32_ty = module.u32_ty;
        let uvec3 = module.builder().vector(u32_ty, 3);
        for (builtin, wanted) in [
            (BuiltIn::LocalInvocationId, wants(|i| matches!(i, Input::ThreadIdInGroup(_)))),
            (BuiltIn::WorkgroupId, wants(|i| matches!(i, Input::GroupId(_)))),
        ] {
            if !wanted {
                continue;
            }
            let variable = module.builtin(builtin, uvec3);
            let row = Row {
                location: None,
                builtin: Some(builtin),
                variable,
                components: 3,
            };
            self.builtins.insert(builtin, row);
        }
        // Also declare `LocalInvocationIndex` so wave64 compute shaders can
        // reconstruct 0..63 lane IDs (`LocalInvocationIndex & 63`) on 32-lane hosts.
        let local_idx = module.builtin(BuiltIn::LocalInvocationIndex, u32_ty);
        self.builtins.insert(
            BuiltIn::LocalInvocationIndex,
            Row {
                location: None,
                builtin: Some(BuiltIn::LocalInvocationIndex),
                variable: local_idx,
                components: 1,
            },
        );
    }

    /// Pixel inputs: `gl_FragCoord` and each interpolated attribute.
    ///
    /// The location is the *attribute's* number, not the order it appears in
    /// this shader: a vertex shader writes its interpolated outputs at the
    /// same `Location`, and Vulkan requires the two to match exactly
    /// (`VUID-RuntimeSpirv-OpEntryPoint-08743`: "Any user-defined variables
    /// shared between the OpEntryPoint of two shader stages ... must have all
    /// Location slots and Component words declared in the preceding shader
    /// stage's OpEntryPoint with Output"). Numbering each stage's rows in its
    /// own order made every pixel/vertex pair this title uses disagree the
    /// moment the two shaders used their attributes in a different order,
    /// which is nearly always.
    fn declare_fragment_inputs(&mut self, module: &mut Module, io: &Io) {
        let v4 = module.vec(module.f32_ty, 4);
        let row = module.builtin(BuiltIn::FragCoord, v4);
        self.frag_coord = Some(Row {
            location: None,
            builtin: Some(BuiltIn::FragCoord),
            variable: row,
            components: 4,
        });
        if io
            .inputs
            .iter()
            .any(|(_, i)| matches!(i, victory_shader::io::Input::FrontFace))
        {
            let ff = module.builtin(BuiltIn::FrontFacing, module.bool_ty);
            self.builtins.insert(
                BuiltIn::FrontFacing,
                Row {
                    location: None,
                    builtin: Some(BuiltIn::FrontFacing),
                    variable: ff,
                    components: 1,
                },
            );
        }
        let mut seen: Vec<(u8, u8)> = Vec::new();
        for (_, interp) in &io.interps {
            let attribute = match interp {
                Interp::Interpolated { attribute, .. } | Interp::Vertex { attribute, .. } => {
                    *attribute
                }
            };
            let key = (attribute.row, attribute.channel);
            // One variable per *row*: the second channel of a row is the
            // other half of the same `vec4`, so it does not get a slot of its
            // own (see `attribute_location`).
            if seen.iter().any(|&(row, _)| row == key.0) {
                continue;
            }
            seen.push(key);
            let location = attribute_location(key.0);
            let variable = module.input_at(location, v4);
            crate::psv_rows::flat_input(module, io, variable.id, key.0);
            // `interp.rs` collapses `v_interp_p1`/`v_interp_p2` to a plain load
            // of this `vec4` input so Vulkan's rasteriser interpolates UVs and
            // colours across the primitive. Only integer inputs require `Flat`
            // (`VUID-StandaloneSpirv-Flat-04744`); decorating `vec4` floats as
            // `Flat` kills UV interpolation and mismatches `rect_gs`'s outputs.
            self.pixel_inputs.insert(
                key,
                Row {
                    location: Some(location),
                    builtin: None,
                    variable,
                    components: 4,
                },
            );
        }
    }

    /// Vertex inputs: fetched attribute rows (one `vec4` `Input` per row),
    /// `gl_VertexIndex` (`v0`), and `gl_InstanceIndex` (`v3`).
    ///
    /// `Pipeline::graphics` takes the declared locations from
    /// [`Self::attribute_locations`] with the bound vertex view's stride so the
    /// pipeline and shader interfaces agree (`VUID-VkGraphicsPipelineCreateInfo-Input-07904`).
    fn declare_vertex_inputs(&mut self, module: &mut Module, io: &Io) {
        // The attributes the fetch reads, one `vec4` per *row* at
        // `attribute_location(row)`: the console's fetch writes channel `c` of
        // a row into its own VGPR, and a pipeline's attribute description is
        // one location with a component per channel, so a row is one location.
        //
        // Declaring these is only honest when the pipeline says how to fill
        // them, which it does: `Pipeline::graphics` takes the locations from
        // [`Self::attribute_locations`] and the stride from the vertex view the
        // title bound, so `VUID-VkGraphicsPipelineCreateInfo-Input-07904` (an
        // input location nothing describes) cannot come back.
        let v4 = module.vec(module.f32_ty, 4);
        let mut max_channel: std::collections::BTreeMap<u8, u8> = std::collections::BTreeMap::new();
        for input in io.inputs.iter().map(|(_, input)| input) {
            if let victory_shader::io::Input::Attribute { row, channel } = *input {
                let entry = max_channel.entry(row).or_insert(0);
                *entry = (*entry).max(channel.min(3));
            }
        }
        let mut seen: Vec<u8> = Vec::new();
        for input in io.inputs.iter().map(|(_, input)| input) {
            let victory_shader::io::Input::Attribute { row, channel } = *input else {
                continue;
            };
            if seen.contains(&row) {
                continue;
            }
            seen.push(row);
            let location = attribute_location(row);
            let variable = module.input_at(location, v4);
            let components = max_channel.get(&row).map(|c| c + 1).unwrap_or(4);
            let declared = Row {
                location: Some(location),
                builtin: None,
                variable,
                components,
            };
            // Every channel of the row resolves to the same `vec4`; the
            // channel only picks which component the load reads, which is
            // `emitter::registers`' business.
            for c in 0..4u8 {
                self.attributes.insert((row, c), declared);
            }
            let _ = channel;
        }
        for builtin in [BuiltIn::VertexIndex, BuiltIn::InstanceIndex] {
            let variable = module.builtin(builtin, module.u32_ty);
            self.builtins.insert(
                builtin,
                Row {
                    location: None,
                    builtin: Some(builtin),
                    variable,
                    components: 1,
                },
            );
        }
    }

    /// Outputs: the position, the depth, colour targets and parameters.
    fn declare_outputs(
        &mut self,
        module: &mut Module,
        stage: Stage,
        io: &Io,
        stage_io: &victory_shader::native::StageIo,
    ) {
        let vs_outputs: &[victory_shader::native::VsOutput] = match stage_io {
            victory_shader::native::StageIo::Vs { outputs, .. } => outputs,
            victory_shader::native::StageIo::Ms(ms) => &ms.outputs,
            _ => &[],
        };
        let v4 = module.vec(module.f32_ty, 4);
        let (max_v, max_p) = module.mesh_limits();
        if stage == Stage::Vertex {
            let row = module.builtin(BuiltIn::Position, v4);
            self.position = Some(Row {
                location: None,
                builtin: Some(BuiltIn::Position),
                variable: row,
                components: 4,
            });
        } else if stage == Stage::Mesh {
            let row = module.mesh_vertices(max_v);
            self.position = Some(Row {
                location: None,
                builtin: Some(BuiltIn::Position),
                variable: row,
                components: 4,
            });
        }
        let mut seen: Vec<Target> = Vec::new();
        for export in &io.exports {
            if seen.contains(&export.target) {
                continue;
            }
            seen.push(export.target);
            let Some(key) = key_of(&export.target) else {
                continue;
            };
            if self.outputs.contains_key(&key) {
                // Already declared (e.g. packed FP16 neighbour): avoid duplicate Location (VUID-08722).
                continue;
            }
            if matches!(key, Key::Position(_)) {
                continue;
            }
            if key == Key::Depth {
                let row = module.builtin(BuiltIn::FragDepth, module.f32_ty);
                self.frag_depth = Some(Row {
                    location: None,
                    builtin: Some(BuiltIn::FragDepth),
                    variable: row,
                    components: 1,
                });
                continue;
            }
            if key == Key::Primitive {
                if stage == Stage::Mesh {
                    let variable = module.mesh_primitives(max_p);
                    self.outputs.insert(
                        key,
                        Row {
                            location: None,
                            builtin: Some(BuiltIn::PrimitiveTriangleIndicesEXT),
                            variable,
                            components: 3,
                        },
                    );
                }
                continue;
            }
            let location = match key {
                Key::Color(n) => u32::from(n),
                // An interpolated attribute: the same slot the pixel shader's
                // Input of that attribute declares (see
                // `declare_fragment_inputs`), so the pair matches.
                Key::Param { row } => attribute_location(row),
                _ => {
                    let l = self.next;
                    self.next += 1;
                    l
                }
            };
            let ty = match key {
                Key::Color(n) => crate::psv_rows::color_type(module, io, n, v4),
                _ => v4,
            };
            let variable = if stage == Stage::Mesh {
                module.mesh_output_at(location, max_v, ty)
            } else {
                module.output_at(location, ty)
            };
            if let (Key::Param { row }, Target::Param { .. }) = (key, export.target) {
                if !module.mesh_compute() {
                    crate::psv_rows::flat_output(module, io, variable.id, row);
                } else if crate::psv_rows::constant_output(io, row) {
                    // The pull vertex shader decorates these `Flat` itself.
                    self.mesh_flat.push(location);
                }
            }
            // Smooth interpolation by default: matches `declare_fragment_inputs`
            // and `rect_gs`'s `vec4` outputs without `Flat`.
            self.outputs.insert(
                key,
                Row {
                    location: Some(location),
                    builtin: None,
                    variable,
                    components: 4,
                },
            );
            // Packed FP16 (`pack2: true`) carries a second 16-bit row in the
            // high half of each dword; declare its own Location (`row + 1`) so
            // the rasterizer interpolates unpacked `f32` values cleanly.
            if let Key::Param { row } = key
                && vs_outputs.iter().any(|o| o.row == row && o.pack2)
            {
                let hi_key = Key::Param {
                    row: row.saturating_add(1),
                };
                if !self.outputs.contains_key(&hi_key)
                    && !io.exports.iter().any(|e| key_of(&e.target) == Some(hi_key))
                {
                    let hi_loc = attribute_location(row.saturating_add(1));
                    let hi_var = if stage == Stage::Mesh {
                        module.mesh_output_at(hi_loc, max_v, v4)
                    } else {
                        module.output_at(hi_loc, v4)
                    };
                    self.outputs.insert(
                        hi_key,
                        Row {
                            location: Some(hi_loc),
                            builtin: None,
                            variable: hi_var,
                            components: 4,
                        },
                    );
                }
            }
        }
    }

    /// The vertex `Input` attribute `(row, channel)` arrives in, or `None`
    /// for an attribute the shader does not fetch.
    ///
    /// A console vertex shader's attributes are fetched signature rows, so
    /// this is the only place they can become a Vulkan vertex input. Keyed by
    /// channel as well as row because the console's fetch writes channel `c`
    /// of a row into its own VGPR, and the pipeline's attribute description
    /// maps one location per `(row, channel)`. The load is a `vec4` per row
    /// with the channel taken as a component, so a row costs one location and
    /// its channels are the components of it.
    pub fn attribute(&self, row: u8, channel: u8) -> Option<&Row> {
        self.attributes.get(&(row, channel))
    }

    /// Every vertex attribute location this interface declared, for the
    /// pipeline's `VkVertexInputAttributeDescription`s.
    pub fn attribute_locations(&self) -> Vec<(u32, u8)> {
        let mut all: Vec<(u32, u8)> = self
            .attributes
            .values()
            .filter_map(|row| row.location.map(|at| (at, row.components)))
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Every `Location` an output row of this interface declares, sorted.
    /// Locations the pull vertex shader must decorate `Flat`.
    pub fn mesh_flat_locations(&self) -> &[u32] {
        &self.mesh_flat
    }

    pub fn output_locations(&self) -> Vec<u32> {
        let mut all: Vec<u32> = self
            .outputs
            .values()
            .filter_map(|row| row.location)
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// The row an export of `target` writes.
    pub fn output(&self, target: &Target) -> Option<&Row> {
        let key = key_of(target)?;
        // `gl_Position` is declared once for the vertex stage and is not one
        // of the numbered outputs, so it is not in `outputs` -- and an export
        // that resolved to nothing was dropped by `Emitter::export`, which
        // left every vertex shader writing no position at all. A primitive
        // whose vertices have no clip position rasterises nothing, and the
        // frame is the clear colour.
        if matches!(key, Key::Position(_)) {
            return self.position.as_ref();
        }
        self.outputs.get(&key)
    }

    /// The interpolated input of a pixel shader.
    ///
    /// Looked up by *row*: a row's two channels are two components of one
    /// `vec4` input, and the declaration keeps one variable per row (see
    /// `declare_fragment_inputs`). Keying the lookup by `(row, channel)` too
    /// meant only the channel that happened to appear first in the signature
    /// resolved, and every other one refused the whole shader with "an
    /// interpolation of an input the signature lacks".
    pub fn interpolated(&self, row: u8, _channel: u8) -> Option<&Row> {
        // By row alone. The declaration keeps one variable per row, and
        // `pixel_inputs` is keyed by the `(row, channel)` of each
        // interpolation the tracer named -- so a row whose *first* named
        // channel was `1` stored `(row, 1)` and a lookup of `(row, 0)` found
        // nothing, refusing the whole shader with "an interpolation of an
        // input the signature lacks".
        self.pixel_inputs
            .iter()
            .find(|((at, _), _)| *at == row)
            .map(|(_, found)| found)
    }

    /// A built-in by which one.
    pub fn builtin(&self, builtin: BuiltIn) -> Option<&Row> {
        self.builtins.get(&builtin)
    }
}

/// The key an export target maps to, `None` for one with no host output.
fn key_of(target: &Target) -> Option<Key> {
    match target {
        Target::Color(n) => Some(Key::Color(*n)),
        Target::Depth => Some(Key::Depth),
        Target::Position(n) => Some(Key::Position(*n)),
        Target::Param { row, .. } | Target::PrimitiveParam { row, .. } => {
            Some(Key::Param { row: *row })
        }
        Target::Primitive => Some(Key::Primitive),
        Target::Null | Target::Unread => None,
    }
}

/// Whether a stage writes colour.
pub fn writes_color(stage: HwStage) -> bool {
    stage == HwStage::Ps
}

/// The `Location` an interpolated attribute takes, in both stages.
///
/// One function rather than two orderings: a vertex shader's `Output` and a
/// pixel shader's `Input` must name the same slot for the same attribute
/// (`VUID-RuntimeSpirv-OpEntryPoint-08743`), and the only way to guarantee
/// that is for both to derive it from the attribute's console number instead
/// of from the order each shader happens to use it in.
///
/// A *row* is the unit, not a channel: a console interpolator is a `vec4`
/// and its two channels are two components of it, so numbering `(row,
/// channel)` separately gave the two channels of one row the same slot and
/// `spirv-val` refused the module ("Entry-point has conflicting input
/// location assignment at location 3, component 0"). A row is one location.
fn attribute_location(row: u8) -> u32 {
    // Above the colour targets, because the two share one namespace: a
    // fragment stage writes colours at 0-7 (D3D's eight render targets) and a
    // vertex stage writes its interpolators out, so an interpolator at row 0
    // and colour target 0 were the same `Location` and `spirv-val` refused
    // the module — "Entry-point has conflicting output location assignment at
    // location 0, component 0" — for every pipeline that exported both.
    PARAM_BASE + u32::from(row)
}

/// The first `Location` an interpolated attribute takes: after the eight
/// colour targets a fragment stage can write.
const PARAM_BASE: u32 = 8;
