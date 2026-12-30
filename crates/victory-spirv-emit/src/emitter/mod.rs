//! IR to SPIR-V, one machine instruction at a time.
//!
//! A register dword is a SPIR-V function variable of type `i32`, and SCC one
//! of type `bool`. A read is `OpLoad` and a write `OpStore`. That model is
//! exactly the IR's: a register is a place whose content changes, so the
//! emitter never has to reproduce the IR's SSA form (phis, block order,
//! dominance) in SPIR-V's, which is where a translator of this kind goes
//! wrong. A load after a store sees the stored value because the function
//! variable is one location; a phi becomes a store on each incoming edge.
//!
//! Float values exist only between two instructions: an `f32` register holds
//! a bit pattern, so an `f32` operation bitcasts its operands in and its
//! result out. That keeps one type for every dword, as the hardware has.
//!
//! Lane masks stay booleans: a block's guard is a bool tested before a
//! vector instruction's effects, and a branch on a lane mask is a branch on
//! that bool. EXEC is never read as data.
//!
//! An instruction the emitter does not name is [`Error::Unsupported`]: a
//! shader either translates or says which instruction stopped it, so a gap
//! can never render wrongly in silence.

mod bitops;
mod class_const;
mod compare_mask;
pub(crate) mod inline_auto;
pub(crate) mod inline_budget;
pub(crate) mod inline_expand;
pub(crate) mod inline_loops;
pub(crate) mod typed_pin;
pub(crate) mod typed_once;
pub(crate) mod typed_unswitch;
mod body;
pub(crate) mod call_free;
mod emit_census;
pub(crate) mod private_dead;
pub(crate) mod prologue_stats;

/// Prints and clears this thread's `VICTORY_EMIT_CENSUS` tally (nothing when it is off).
pub(crate) fn census_flush() {
    if emit_census::enabled() {
        emit_census::flush();
    }
}
mod frag_probe;
mod buffer_access;
mod gather;
mod gather_level;
mod dref_share;
mod pcf;
mod pcf_share;
mod point_snap;
mod image_query_cse;
mod image_query_nested;
mod inloop_lca;
mod image_cs_grad;
mod atomic_fold;
mod buffer_atomic;
mod built_stride;
mod texbuf;
mod typed_format;
mod typed_format_branch;
mod typed_format_branch_conv;
mod typed_format_branch_st;
mod typed_format_conv;
mod typed_format_fns;
mod typed_format_outline;
mod bvh;
mod bvh_node;
mod bvh_load;
#[cfg(test)]
mod bvh_random_tests;
pub(crate) mod bvh_triangle;
mod cfg_dom;
mod cfg_graph;
pub mod barrier_flow;
mod barrier_shared;
mod lds_stack;
pub(crate) mod barrier_uniform;
mod barrier_no_skip;
mod cfg_norm;
mod code_table;
mod compare;
mod compute_inputs;
mod d16;
mod devmem_mark;
mod tex_mark;
mod diag;
mod double;
mod dpp;
mod export;
mod export_int;
pub mod finite;
pub mod finite_flow;
mod finite_flow_int;
pub(crate) mod finite_flow_spv;
mod flat;
mod flow;
mod guard;
mod bool_select_opt;
pub(crate) mod guard_coalesce;
mod pure_dce_blood;
mod guard_dyn_emit;
mod guard_dyn_match;
pub(crate) mod guard_dyn_coalesce;
mod guard_dyn_coalesce_blood;
mod guard_row_share;
pub(crate) mod guard_range_coalesce;
mod guard_range_coalesce_blood;
pub(crate) mod guard_coalesce_v2;
mod guard_coalesce_v2_calls;
mod guard_coalesce_v2_calls_info;
mod guard_coalesce_v2_pages;
pub(crate) mod guard_slim_v3;
mod guard_slim_v3_dom;
mod guard_slim_v3_dom_facts;
mod guard_slim_v3_gfp;
mod guard_slim_v3_nonneg;
pub(crate) mod ptr_guard_hoist;
mod ptr_guard_hoist_blood;
mod ptr_guard_hoist_cfg;
mod lca_hoist_blood;
mod spirv_v7_common_blood;
mod spirv_v7_tables_blood;
mod guard_range_facts;
mod guard_range_share;
mod guard_spv;
pub(crate) mod guard_view_opt;
#[cfg(test)]
mod tests_guard_coalesce;
#[cfg(test)]
mod tests_guard_view_opt;
#[cfg(test)]
mod tests_bitcast_opt;
#[cfg(test)]
mod tests_scalar_opt;
#[cfg(test)]
mod tests_bloat_opt;
#[cfg(test)]
mod tests_bloat_opt2;
#[cfg(test)]
mod tests_bool_select_opt;
mod const_branches;
mod dead_branches;
pub(crate) mod dead_calls;
#[cfg(test)]
mod tests_const_branches;
#[cfg(test)]
mod tests_dead_calls;
pub(crate) mod gvn;
pub(crate) mod compute_opt;
mod compute_opt_calls;
mod compute_opt_dce;
mod compute_opt_fold;
mod compute_opt_lca;
mod compute_opt_ssa;
pub(crate) mod mem2reg;
mod mem2reg_cfg;
pub(crate) mod mem2reg_late;
#[cfg(test)]
mod tests_mem2reg;
#[cfg(test)]
mod tests_mem2reg_late;
#[cfg(test)]
mod tests_compute_opt;
#[cfg(test)]
mod tests_compute_opt_calls;
pub(crate) mod reg_opt;
pub(crate) mod fn_mem_opt;
mod fn_mem_opt_dse;
#[cfg(test)]
mod tests_fn_mem_opt;
pub(crate) mod bitcast_opt;
pub(crate) mod bitcast_opt_blood;
pub(crate) mod branch_fuse;
pub(crate) mod img_desc_cse;
#[cfg(test)]
mod tests_branch_fuse;
mod cast_join;
pub(crate) mod cfg_simplify;
pub(crate) mod const_fold_late;
pub(crate) mod late_gvn;
pub(crate) mod late_fold;
mod late_fold_parts;
pub(crate) mod legacy_mul_finite;
#[cfg(test)]
mod tests_legacy_mul_finite;
pub(crate) mod sass_slim;
pub(crate) mod compute_slim;
mod compute_slim_fold;
pub(crate) mod uncalled;
mod hoist_gate;
mod hoist_gate_blood;
pub(crate) mod lca_hoist;
#[cfg(test)]
mod tests_lca_hoist;
mod lca_load_guard;
pub(crate) mod lca_load_hoist;
pub(crate) mod lca_load_hoist_blood;
pub(crate) mod lca_load_hoist_gate;
#[cfg(test)]
mod tests_lca_load_hoist;
pub(crate) mod mesh_opt;
pub(crate) mod mesh_opt_blood;
mod mesh_opt_blood_ops;
#[cfg(test)]
mod tests_mesh_opt;
pub(crate) mod mesh_opt_v2;
pub(crate) mod cull_mesh_slim;
mod cull_mesh_slim_fold;
mod cull_mesh_slim_mem;
pub(crate) mod compute_slim_v2;
pub(crate) mod pbr_slim;
pub(crate) mod rt_shadow_slim;
pub(crate) mod rt_resolve_slim;
pub(crate) mod shadowmask_loop_opt;
pub(crate) mod rt_gi_slim;
pub(crate) mod rtgi_loop_slim;
pub(crate) mod scattering_slim;
pub(crate) mod volumetrics_v2;
pub(crate) mod tiled_taa_slim;
pub(crate) mod tiled_dof_slim;
pub(crate) mod pixel_4k_slim;
pub(crate) mod pixel_pbr_v2;
pub(crate) mod tail_slim;
pub(crate) mod mesh_gbuf_4k_slim;
pub(crate) mod bvh_skin_slim;
pub(crate) mod skinning_slim;
pub(crate) mod probes_slim;
pub(crate) mod hair_sim_slim;
pub(crate) mod hair_v2;
pub(crate) mod screenprobes_slim;
pub(crate) mod reg_sink_mesh;
mod reg_sink_mesh_live;
mod reg_sink_mesh_meta;
mod reg_sink_mesh_plan;
pub(crate) mod reg_sink_compute;
mod reg_sink_compute_live;
mod reg_sink_compute_remat;
mod reg_sink_compute_sink;
#[cfg(test)]
mod tests_pixel_4k_slim;
#[cfg(test)]
mod tests_mesh_opt_v2;
pub(crate) mod private_promote;
pub(crate) mod resolve_hoist;
mod resolve_hoist_post;
pub(crate) mod sampler_hoist;
pub(crate) mod switch;
mod bounds_unswitch;
mod known_range;
mod movrel_own;
mod movrel_range;
#[cfg(test)]
mod movrel_range_tests;
mod zero_redirect;
mod resolve_batch;
mod resolve_batch_flat;
mod resolve_batch_order;
mod read_load_cse;
pub(crate) mod psb_load_hoist;
mod root_load_cse;
pub(crate) mod scalar_opt;
pub(crate) mod flag_pack;
#[cfg(test)]
mod tests_flag_pack;
mod reg_opt_cfg;
mod reg_opt_blood;
mod reg_opt_meta;
pub(crate) mod licm;
mod licm_budget;
mod licm_cluster;
mod licm_dedup;
mod licm_pressure;
mod licm_pressure_blood;
pub(crate) mod licm_cost;
pub(crate) mod post_licm;
mod licm_vars;
#[cfg(test)]
mod tests_licm;
#[cfg(test)]
mod tests_licm_regs;
#[cfg(test)]
mod tests_licm_dedup;
#[cfg(test)]
mod tests_licm_cluster;
#[cfg(test)]
mod tests_licm_sites;
#[cfg(test)]
mod tests_inline_loops;
#[cfg(test)]
mod tests_reg_opt;
#[cfg(test)]
mod tests_typed_unswitch;
#[cfg(test)]
mod tests_gvn;
mod half;
mod half_packed;
mod heap_chain;
pub mod heap_image;
mod immediate;
pub(crate) mod mesh_alloc;
mod mesh_defer;
pub mod mesh_compute;
pub mod mesh_cull;
pub mod mesh_probe;
pub mod loop_count;
mod mesh_probe_seeds;
mod mesh_probe_sites;
mod image_dim;
mod image_atomic;
mod image_atomic64;
mod image_ext;
mod image_lod;
mod sampled_array;
mod image_load;
mod image_sample;
mod pick_reuse;
mod quad_swizzle;
#[cfg(test)]
mod tests_quad_swizzle;
mod sampler_pick;
mod image_store;
mod interp;
pub(crate) mod interlock;
pub(crate) mod interlock_tight;
mod exact_regions;
mod lane_native;
mod lane_ops;
mod spill_lanes;
mod lane_rendezvous;
mod lane_exact;
mod lane_first;
pub(crate) mod lane_flow;
pub(crate) mod wave_branches;
#[cfg(test)] pub(crate) use lane_exact::exact_wanted as lane_exact_wanted;
pub(crate) use exact_regions::exact_structure;
pub(crate) use lane_exact::retrying as lane_exact_retrying;
pub(crate) use lds_no_skip::{falling_back as lds_falling_back, refuse as lds_refuse};
mod lane_xchg;
pub(crate) mod lane_batch;
pub(crate) mod lane_auto;
pub(crate) mod lane_ff1_reuse;
mod lane_uniform;
pub(crate) mod wave_barrier_opt;
pub(crate) mod wave_split_slim;
mod wave_split_slim_ir;
pub(crate) mod wave_split_v3;
mod wave_split_v3_ir;
mod wave_split_v3_pat;
mod wave_split_v3_live;
mod wave_split_v3_match;
mod wave_split_v3_reduce;
mod wave_split_v3_fuse;
pub(crate) mod ftz_slim;
mod wave_reduce;
mod wave_butterfly;
mod wave_butterfly_sym;
#[cfg(test)]
mod tests_wave_butterfly;
mod wave_scan;
mod unset_words;
mod wave_small;
pub mod whole_wave;
pub mod quad_kill;
#[cfg(test)]
mod tests_quad_kill;
pub mod split_hazard;
mod split_uniform;
mod scalar_uniform;
mod lane_free;
mod readfirst_mov;
pub mod scalar_census;
mod legacy;
pub mod legacy_facts;
mod lanes;
mod load_bounds;
mod load_bounds_emit;
mod table_reach;
mod merged_slot;
#[cfg(test)]
mod tests_merged_slot;
mod untagged;
#[cfg(test)]
mod tests_untagged;
mod smem_bounds;
mod smem_rows;
mod lds;
mod lds_access;
mod lds_size;
mod counted_views;
mod tsharp_index;
pub(crate) mod tsharp_reads;
mod tsharp;
#[cfg(test)]
mod tests_tsharp;
#[cfg(test)]
mod tests_tsharp_index;
#[cfg(test)]
mod tests_counted_views;
mod lds_barrier;
mod lds_no_skip;
mod lane_reload;
mod lane_agree;
mod loop_budget;
mod scalar_alias;
mod lds_rmw;
mod machine;
mod lane_bits;
mod literal_mask;
mod mask_halves;
mod mask_words;
mod masks;
mod memory;
mod addr_cache;
mod memory_guard;
mod memory_guard_fns;
mod resolve_write;
#[cfg(test)]
mod tests_resolve_write;
mod names;
mod operands;
mod pixel_inputs;
mod ptr_check;
mod sparse_direct;
mod typed_zero_st;
mod typed_zero_st_masks;
pub(crate) mod ptr_regs;
mod ptr_dir;
mod ptr_flat;
mod ptr_pagedir;
mod soffset_range;
mod view_bounds;
mod wide_loads;
mod view_direct;
mod legacy_one_side;
mod title_addr;
mod ptr_reach;
#[cfg(test)]
mod tests_pagedir;
#[cfg(test)]
mod tests_view_bounds;
#[cfg(test)]
mod tests_view_direct;
#[cfg(test)]
mod tests_title_addr;
mod register_address;
mod registers;
mod root_param;
mod mem_ptr;
mod relative;
mod root_constants;
mod scalar;
mod scalar_scc;
mod sdwa;
pub(crate) mod structure;
mod trans;
mod rcp_round;
mod rt_ops;
mod round16;
mod mad64;
mod mad_unfused;
mod subdword;
mod typed;
pub mod udiv;
mod valu_more;
mod vector;
mod wave;

pub(crate) use body::{static_name, unsupported};

#[cfg(test)]
mod blocks_probe;
#[cfg(test)]
mod sim;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_alu;
#[cfg(test)]
mod tests_cfg;
#[cfg(test)]
mod tests_loopexit;
#[cfg(test)]
pub(crate) mod tests_guard;
#[cfg(test)]
mod tests_half;
#[cfg(test)]
mod tests_heap;
#[cfg(test)]
mod tests_heap_image;
#[cfg(test)]
mod tests_image_sample;
#[cfg(test)]
mod tests_compare_mask;
#[cfg(test)]
mod tests_gather;
#[cfg(test)]
mod tests_image_lowering;
#[cfg(test)]
mod tests_image_ops;
#[cfg(test)]
mod tests_image_atomic64;
#[cfg(test)]
mod tests_sampler_state;
#[cfg(test)]
mod tests_image_dims;
#[cfg(test)]
mod tests_sampled_array;
#[cfg(test)]
mod tests_lane;
#[cfg(test)]
mod tests_pack2;
#[cfg(test)]
mod tests_pack2_channels;
#[cfg(test)]
mod tests_split_hazard;
#[cfg(test)]
mod tests_lane_rendezvous;
#[cfg(test)]
mod tests_lane_xchg;
#[cfg(test)]
mod tests_wave_reduce;
#[cfg(test)]
mod tests_wave_scan;
#[cfg(test)]
mod tests_mesh_alloc;
#[cfg(test)]
mod tests_mesh_alloc_machine;
#[cfg(test)]
mod tests_mesh_prim;
#[cfg(test)]
mod tests_distances;
#[cfg(test)]
mod tests_mesh_probe;
#[cfg(test)]
mod tests_diff_scc;
#[cfg(test)]
mod tests_tiled_vs;
#[cfg(test)]
mod tests_udiv;
#[cfg(test)]
mod tests_audit_writes;
#[cfg(test)]
mod tests_audit_mem;
#[cfg(test)]
mod tests_lds;
#[cfg(test)]
mod tests_lds_exact;
#[cfg(test)]
mod tests_guard_regs;
#[cfg(test)]
mod tests_barrier_flow;
#[cfg(test)]
mod tests_barrier_shared;
#[cfg(test)]
mod tests_lds_stack;
#[cfg(test)]
mod tests_barrier_closed;
#[cfg(test)]
mod tests_barrier_no_skip;
#[cfg(test)]
mod tests_lds_barrier;
#[cfg(test)]
mod tests_lds_loops;
#[cfg(test)]
mod tests_lds_first;
#[cfg(test)]
mod tests_lds_guard;
#[cfg(test)]
mod tests_lds_holes;
#[cfg(test)]
mod tests_lds_reload;
#[cfg(test)]
mod tests_lds_read_first;
#[cfg(test)]
mod tests_lds_no_skip;
#[cfg(test)]
mod tests_lds_tables;
#[cfg(test)]
mod tests_compute;
#[cfg(test)]
mod tests_diff;
#[cfg(test)]
mod tests_diff2;
#[cfg(test)]
mod tests_diff3;
#[cfg(test)]
mod tests_mad_round;
#[cfg(test)]
mod tests_diff4;
#[cfg(test)]
mod tests_mad64;
#[cfg(test)]
mod tests_global_atomic;
#[cfg(test)]
mod tests_global_mem;
#[cfg(test)]
mod tests_diff5;
#[cfg(test)]
mod tests_diff6;
#[cfg(test)]
mod tests_diff7;
#[cfg(test)]
mod tests_diff7_pk;
#[cfg(test)]
mod tests_diff8;
#[cfg(test)]
mod tests_diff8_lane;
#[cfg(test)]
mod tests_diff9_fold;
#[cfg(test)]
mod tests_diff10_exec;
#[cfg(test)]
mod tests_finite_flow;
#[cfg(test)]
mod tests_legacy_lift;
#[cfg(test)]
mod tests_legacy_facts;
#[cfg(test)]
mod tests_legacy_one_side;
#[cfg(test)]
mod tests_diff11_vodka;
#[cfg(test)]
mod tests_float_controls;
#[cfg(test)]
mod tests_spv_features;
#[cfg(test)]
mod tests_export_compr;
#[cfg(test)]
mod tests_export_depth;
#[cfg(test)]
mod tests_depth_mode;
#[cfg(test)]
mod tests_ps_sim;
#[cfg(test)]
mod tests_interp_f16;
#[cfg(test)]
mod tests_interlock;
#[cfg(test)]
mod tests_interlock_tight;
#[cfg(test)]
mod tests_pixel;

#[cfg(test)]
mod tests_psv;
#[cfg(test)]
mod tests_interp_f16_sim;
#[cfg(test)]
mod tests_ref;
pub(crate) mod tests_ptr;
#[cfg(test)]
mod tests_texbuf;
#[cfg(test)]
mod tests_water_reject;
#[cfg(test)]
mod tests_typed_format;
#[cfg(test)]
mod tests_typed_once;
#[cfg(test)]
mod tests_sparse;
#[cfg(test)]
mod tests_register;
#[cfg(test)]
mod tests_valu;
#[cfg(test)]
mod tests_trig_fract;

use victory_spirv::det::HashMap;

use victory_shader::binding::UserData;
use victory_shader::gfx10::Fields;
use victory_shader::io::Io;
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::native::NativeProgram;
use victory_shader::resource::Resources;
use victory_shader::structure::Structured;
use victory_spirv::builder::{Builder, Function};
use victory_spirv::enums::{Decoration, StorageClass};

/// How many sampled images set 1 declares: the number
/// `victory_vulkan::pipeline::SAMPLED_COUNT` gives the layout, because an
/// array shorter than the layout's would index past its own type.
pub(crate) const SAMPLED_COUNT: u32 = 262_144;
/// Flag bit stamped into `s[rsrc + 6]` for `*_UINT` image views.
/// Must match `victory_vulkan::pipeline::UINT_IMAGE_BIT`.
pub(crate) const UINT_IMAGE_BIT: u32 = 1 << 31;
/// Must match `victory_vulkan::pipeline::DEPTH_IMAGE_BIT`.
pub(crate) const DEPTH_IMAGE_BIT: u32 = 1 << 27;
pub(crate) use image_dim::{IMAGE_DIM_MASK, ImageDim, ImageOp};
use victory_spirv::module::Id;

use crate::Error;
use crate::interface::Interface;
use crate::module::{Module, Stage};


/// Set 1 combined-image-sampler array types/variable for one `(dim, scalar)` alias.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SampledBinding {
    pub image: Id,
    pub sampled: Id,
    pub block: Id,
}

impl SampledBinding {
    const NONE: Self = Self {
        image: Id(0),
        sampled: Id(0),
        block: Id(0),
    };
}

/// Set 2 storage-image array types/variable for one `(dim, scalar)` alias.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StorageBinding {
    pub image: Id,
    pub block: Id,
}

impl StorageBinding {
    const NONE: Self = Self {
        image: Id(0),
        block: Id(0),
    };
}

/// The types every register and instruction uses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Types {
    pub i32_: Id,
    pub u32_: Id,
    pub f32_: Id,
    pub bool_: Id,
    /// `struct { u32, u32 }`, the result of the extended multiplies.
    pub u32_pair: Id,
    /// `vecN<f32>`, for an output built from several channels.
    pub f32_2: Id,
    pub f32_3: Id,
    pub f32_4: Id,
    pub u32_4: Id,
    /// `u32[]`, the memory a buffer address points at: a runtime array of
    /// dwords, explicitly laid out because the physical storage class
    /// requires it.
    pub u32_array: Id,
    /// Set 1 combined-image-sampler aliases (`2D`, `3D`, `1D` x float/uint).
    pub sampled_2d: SampledBinding,
    pub sampled_2d_uint: SampledBinding,
    pub sampled_3d: SampledBinding,
    pub sampled_3d_uint: SampledBinding,
    pub sampled_1d: SampledBinding,
    pub sampled_1d_uint: SampledBinding,
    /// Set 2 storage-image aliases (`2D`, `3D`, `1D` x float/uint).
    pub storage_2d: StorageBinding,
    pub storage_2d_uint: StorageBinding,
    pub storage_3d: StorageBinding,
    pub storage_3d_uint: StorageBinding,
    pub storage_1d: StorageBinding,
    pub storage_1d_uint: StorageBinding,
    /// Arrayed / multisampled aliases, `[ext_index * 2 + uint]` (`ImageDim::ext_slot`).
    pub ext_sampled: [SampledBinding; 8],
    pub ext_storage: [StorageBinding; 8],
    /// Set 1 binding 1 (`VICTORY_SAMPLER_STATE`): the sampler array variable
    /// and `OpTypeSampler`; `Id(0)` when the shader declares none.
    pub sampler_array: Id,
    pub sampler_ty: Id,
}

impl Types {
    pub(crate) fn sampled_binding(&self, dim: ImageDim, uint: bool) -> SampledBinding {
        match (dim, uint) {
            (ImageDim::OneD, false) => self.sampled_1d,
            (ImageDim::OneD, true) => self.sampled_1d_uint,
            (ImageDim::TwoD, false) => self.sampled_2d,
            (ImageDim::TwoD, true) => self.sampled_2d_uint,
            (ImageDim::ThreeD, false) => self.sampled_3d,
            (ImageDim::ThreeD, true) => self.sampled_3d_uint,
            _ => self.ext_sampled[dim.ext_slot(uint)],
        }
    }

    pub(crate) fn storage_binding(&self, dim: ImageDim, uint: bool) -> StorageBinding {
        match (dim, uint) {
            (ImageDim::OneD, false) => self.storage_1d,
            (ImageDim::OneD, true) => self.storage_1d_uint,
            (ImageDim::TwoD, false) => self.storage_2d,
            (ImageDim::TwoD, true) => self.storage_2d_uint,
            (ImageDim::ThreeD, false) => self.storage_3d,
            (ImageDim::ThreeD, true) => self.storage_3d_uint,
            _ => self.ext_storage[dim.ext_slot(uint)],
        }
    }
}

/// A shader's translation in progress.
pub(crate) struct Emitter<'a> {
    pub(crate) program: &'a NativeProgram,
    /// The walks replaced by ray queries (`rt_ops`), their variables once used,
    /// and the t max of the walk being lowered.
    pub(crate) cut: Option<std::sync::Arc<victory_shader::rt_sites::cut::Cut>>,
    pub(crate) cut_state: Option<crate::rt_steps::State>,
    pub(crate) cut_tmax: Option<f32>,
    pub(crate) non_uniform_declared: bool,
    pub(crate) ir: &'a Program,
    pub(crate) st: &'a Structured,
    pub(crate) io: &'a Io,
    pub(crate) res: &'a Resources,
    pub(crate) types: Types,
    /// The function variable of each register dword and of SCC.
    pub(crate) vars: HashMap<Reg, Id>,
    /// The register each value was written to, so a read finds its variable.
    pub(crate) regs: HashMap<Value, Reg>,
    /// The label of each block.
    pub(crate) labels: Vec<Id>,
    /// Where the shader's instructions go.
    pub(crate) block: Id,
    pub(crate) interface: Interface,
    pub(crate) user_data: Vec<UserData>,
    pub(crate) samplers: Vec<[u32; 4]>,
    /// Constants the program moves into SGPRs, for literal S# (`sampler_pick`).
    pub(crate) literals: std::cell::OnceCell<std::collections::HashMap<victory_shader::ir::Value, u32>>,
    /// `(canonical S#, compare)` -> its specialization constant (`sampler_pick`).
    pub(crate) sampler_specs: std::collections::HashMap<([u32; 4], bool), Id>,
    /// Heap form under sampler state: the sampler heap slot of the unconverted (Set 1) sample being emitted.
    pub(crate) heap_leftover_sampler: Option<Id>,
    pub(crate) root_cbvs: Vec<u8>,
    pub(crate) root_srvs: Vec<u8>,
    /// The SPIR-V boolean each of structurisation's diagrams denotes.
    pub(crate) diagrams: lanes::Diagrams,
    /// Bool-variable loads of this block (`VICTORY_EXEC_SSA`): one `OpLoad` per variable and block.
    pub(crate) bool_loads: HashMap<Id, Id>,
    /// The `GLSL.std.450` set, for the instructions core SPIR-V lacks.
    pub(crate) glsl_set: Id,
    /// The first instruction the emitter could not translate.
    pub gap: Option<Error>,
    /// The machine offset of the instruction being emitted (split hazards name it).
    pub(crate) hazard_at: usize,
    /// Wave-uniform IR values, computed at the first split hazard ([`split_uniform`]).
    pub(crate) split_uniform: std::cell::OnceCell<split_uniform::Uniform>,
    /// Scalar loads whose T# fields the program reads as numbers (`tsharp.rs`).
    pub(crate) tsharp: std::cell::OnceCell<tsharp::Plan>,
    /// Whether the instruction just written terminated the function
    /// (`s_endpgm`): the block's own exit must not be written then.
    returned: bool,
    /// Where in the function body a variable made after the first block
    /// belongs: right after the ones the entry block declared.
    decls_at: Option<usize>,
    /// Structured CFG plan (loops, selections, trampolines, synthetic merges,
    /// and dominance-respecting emit order).
    pub(crate) cfg: structure::Structured,
    /// Per-lane trip counter variable (`i32`) for each structured loop header.
    pub(crate) loop_steps: HashMap<usize, Id>,
    /// By loop header: the per-lane count of structured back edges taken, across all
    /// loops of its kind (one kind unless `loop_budget`): the
    /// bound a nest of loops answers to (each loop's own counter restarts on
    /// every entry, so a nest of depth k otherwise runs limit^k).
    pub(crate) loop_total: HashMap<usize, Id>,
    /// Multi-exit loop dispatch variables (`i32`), one per normalized multi-exit loop.
    pub(crate) exit_vars: Vec<Id>,
    /// Currently emitting normalized CFG node index (used by `flow::exit`).
    pub(crate) current_node: usize,
    /// Reserved SPIR-V labels for normalized and synthetic structured CFG blocks.
    pub(crate) node_labels: Vec<Id>,
    pub(crate) loop_body_labels: HashMap<usize, Id>,
    pub(crate) loop_continue_labels: HashMap<usize, Id>,
    pub(crate) trampoline_labels: Vec<Id>,
    pub(crate) synthetic_merge_labels: Vec<Id>,
    pub(crate) edge_shim_labels: Vec<Id>,
    /// The per-lane state machine, when the program's CFG is not something
    /// SPIR-V can nest.
    machine: Option<machine::Machine>,
    /// Whether to emit the state machine rather than nested control flow.
    pub(crate) use_machine: bool,
    /// Nested emission over the extended loop normalization
    /// ([`super::emitter::cfg_norm::NormCfg::build_with`]): the driver's retry.
    pub(crate) norm_level: u8,
    /// The module declares `DenormFlushToZero 32` (`crate::float_controls`):
    /// the driver flushes `f32` denormals as the console's mode does.
    pub(crate) flush32: bool,
    /// A compute program whose implicit-LOD samples use the linear derivative group (`spv_features`).
    pub(crate) compute_derivs: bool,
    /// The round mode of 16-bit results before each instruction, for a program that writes `MODE`
    /// (`round16.rs`).
    pub(crate) round16: Option<Vec<Vec<Option<u8>>>>,
    pub(crate) quantized: std::cell::OnceCell<std::collections::HashSet<Value>>,
    /// The instruction being emitted, as the tracer named it: a memory
    /// access's address is looked up by this.
    pub(crate) site: victory_shader::resource::Site,
    /// The block holding the root parameters' addresses.
    pub(crate) parameters: Option<Id>,
    /// The workgroup's shared memory, made when an LDS access needs it.
    pub(crate) shared: Option<Id>,
    /// The constant byte address of the LDS access being emitted, when its address has no VGPR part.
    pub(crate) lds_known: Option<u32>,
    /// The program's own code as a constant array (and its length in dwords),
    /// made when an access reads the constant table the compiler appends to it.
    pub(crate) code_table: Option<code_table::CodeTable>,
    /// `VICTORY_FRAGMENT_PROBE`'s kept registers (`frag_probe`), made on first use.
    pub(crate) frag_probe: Option<Id>,
    /// Whether the module declares `Float16` (native packed half arithmetic).
    pub(crate) float16: bool,
    /// Whether the module declares `Float64` (a double was used).
    pub(crate) float64: bool,
    /// Whether the module declares `ImageQuery` (`image_get_resinfo` was used).
    pub(crate) image_query_cap: bool,
    /// The gather the next `emit_sample_call` makes in place of a sample ([`gather`]).
    pub(crate) pending_gather: Option<gather::Gather>,
    /// The one-texel rule of the next sample's literal point S# ([`point_snap`]).
    pub(crate) pending_snap: Option<point_snap::Snap>,
    /// A two-armed shadow lookup whose arms share one compare-and-blend tail ([`pcf_share`]).
    pub(crate) pcf_split: Option<pcf_share::Split>,
    /// Set 2 as `R32ui` storage images per dimension, for `image_atomic_*` ([`image_atomic`]).
    pub(crate) atomic_bindings: [StorageBinding; 7],
    /// Set 2 as `Coherent` 2D float and uint images, for 64-bit `image_atomic_umax` ([`image_atomic64`]).
    pub(crate) atomic64_bindings: [StorageBinding; 2],
    /// The host GPU's wave width (`VICTORY_HOST_WAVE`, default 32).
    pub(crate) host_lanes: u32,
    /// The lane's index within its wave, loaded once.
    #[allow(dead_code)] pub(crate) subgroup_lane: Option<Id>,
    /// Per-instruction lane guards ([`guard`]).
    pub(crate) guards: guard::Guards,
    /// Lifted unsigned divides ([`udiv`]).
    pub(crate) udiv: udiv::Plan,
    /// Dedicated function variables snapshotting SSA `Value`s referenced as
    /// dynamic address offsets (`Address::dynamic`) or register-address dwords
    /// (`Address::register`), so an in-place clobber such as
    /// `s_load_dwordx4 s[0:3], s[heap], s0` cannot corrupt later table lookups.
    pub(crate) addr_terms: victory_spirv::det::HashSet<Value>,
    pub(crate) addr_vars: HashMap<Value, Id>,
    /// The `VICTORY_PTR_CHECK` guard, when the switch is on ([`ptr_check`]).
    /// `None` everywhere else: an unset switch emits no instruction at all.
    pub(crate) ptr_check: Option<ptr_check::PtrCheck>,
    pub(crate) guard_regs: Option<ptr_regs::GuardRegs>,
    /// `VICTORY_PTR_PAGEDIR`: the `Private` copy of the header's page-directory word ([`ptr_pagedir`]).
    pub(crate) pagedir: Option<Id>,
    /// `VICTORY_SPARSE_DIRECT`: the `Private` copy of the window base header word (`+24`).
    pub(crate) sparse_base: Option<Id>,
    /// `VICTORY_TITLE_ADDR`: the `Private` variable holding the title table's address ([`title_addr`]).
    pub(crate) title_table: Option<Id>,
    /// `main`-only SSA copy of [`Self::sparse_base`], dominating `main` (`None` inside helpers).
    pub(crate) sparse_base_ssa: Option<Id>,
    /// `main`-only SSA copy of `sparse_base + SPARSE_WINDOW_BYTES` for select-form clamping.
    pub(crate) sparse_pad_ssa: Option<Id>,
    /// Lazy SPIR-V helper functions emitted after `main` ([`memory_guard::HelperFns`]).
    pub(crate) helpers: memory_guard::HelperFns,
    /// Per-SPIR-V-block cache of root parameter loads and resolved descriptor-table
    /// addresses/strides ([`memory_guard::BlockAddrCache`]).
    pub(crate) addr_cache: memory_guard::BlockAddrCache,
    /// `VICTORY_VIEW_DIRECT`: the bounded base of the memory access being emitted ([`view_direct`]).
    pub(crate) view_bound: Option<view_direct::ViewBound>,
    /// `VICTORY_LOAD_BOUNDS`: whether loads are range-checked, and its per-block cache ([`load_bounds`]).
    pub(crate) bounds: load_bounds::BoundsCache,
    /// Mesh-shader output limits `(max_vertices, max_primitives)`.
    pub(crate) mesh_limits: (u32, u32),
    /// The compute form of a mesh program: addresses and slot, made in the entry block ([`mesh_compute`]).
    pub(crate) mesh_out: Option<mesh_compute::MeshOut>,
    /// Workgroup `[u32; 5]` sync/alloc scratch for `Stage::Mesh` state machine.
    pub(crate) mesh_sync: Option<Id>,
    /// Where a structured mesh shader allocates its outputs ([`mesh_alloc`]).
    pub(crate) mesh_alloc: Option<mesh_alloc::MeshAlloc>,
    /// Exports waiting for the alloc point; the dwords one performed there reads.
    pub(crate) mesh_deferred: Vec<mesh_defer::Deferred>,
    /// `naninit`: lane 0's readfirstlane results, published at the alloc point.
    pub(crate) mesh_probe_firsts: Option<Id>,
    /// `naninit`: the readfirstlane sites watched (`mesh_probe_sites`).
    pub(crate) mesh_probe_sites: Vec<mesh_probe_sites::SiteVars>,
    /// `VICTORY_MESH_PROBE=count|naninit`: the entry values compared across host subgroups.
    pub(crate) mesh_probe_seeds: Vec<Id>,
    pub(crate) export_snapshot: Option<[Option<Id>; 4]>,
    /// Workgroup `[u32; 2]` sync scratch for `Stage::Compute` split-wave LDS
    /// barriers in state-machine mode (`[0]=any_alive`, `[1]=any_unblocked`).
    pub(crate) compute_sync: Option<Id>,
    /// Split-wave Workgroup LDS barrier insertion plan ([`lds_barrier`]).
    pub(crate) lds_plan: lds_barrier::SplitWaveLdsPlan,
    /// P1 `SPV_EXT_descriptor_heap` chain when `VICTORY_DESC_HEAP=1`.
    #[allow(dead_code)] pub(crate) desc_heap: Option<heap_chain::HeapChain>,
    /// `VICTORY_DESC_HEAP=1`: the accesses read through the heap by index.
    pub(crate) heap_plan: heap_image::HeapPlan,
    pub(crate) heap_img: Option<heap_image::HeapImg>,
    /// Buffer descriptors control flow chooses between table slots.
    pub(crate) merged_slots: merged_slot::MergedSlots,
    /// Lane masks read as data ([`mask_words`]).
    pub(crate) mask_words: mask_words::MaskWords,
    /// Mask writes whose word is not the lane's bit ([`lane_bits`]).
    lane_bits: lane_bits::LaneBits,
    /// SGPR values that are a constant dword ([`literal_mask`]).
    literal_words: victory_spirv::det::HashMap<victory_shader::ir::Value, u32>,
    /// Intra-block SSA register cache ([`registers::SsaCache`]).
    pub(crate) ssa_cache: registers::SsaCache,
    /// What is known of each float value (`finite`).
    pub(crate) facts: finite::Facts,
    /// Id ranges `[lo, hi)` allocated by each SMEM load's guarded read (`gvn` numbers the
    /// calls in them under `VICTORY_GVN_SMEM=1`).
    pub(crate) smem_ids: Vec<(u32, u32)>,
    /// How many base-level comparison samples the program holds, once one asked (`dref_share`).
    dref_sites: Option<usize>,
    /// Scalar values known modulo a power of two, once a load asked (`smem_rows`).
    pub(crate) row_phases: Option<smem_rows::Phases>,
    /// Dedicated function-scope spill variables for `(vgpr, lane)` when a
    /// shader spills uniform SGPRs into VGPR lanes via `v_writelane_b32` and
    /// restores them via `v_readlane_b32` ([`spill_lanes`]: lanes `>= host_lanes`
    /// of a split wave64, every constant lane under `VICTORY_SPILL_LANES=1`).
    pub(crate) hi_lane_keys: victory_spirv::det::HashSet<(u8, u32)>,
    pub(crate) hi_lane_spills: HashMap<(u8, u32), Id>,
    /// `v_readlane_b32` across the two host subgroups ([`lane_xchg`]).
    pub(crate) lane_xchg: lane_xchg::LaneXchg,
    /// Whole-wave reductions as one group operation ([`wave_reduce`]).
    pub(crate) wave_reduce: wave_reduce::WaveReduce,
    /// Whole-wave exclusive prefix sums as one group operation ([`wave_scan`], opt-in).
    pub(crate) wave_scan: wave_scan::WaveScan,
    /// `Atom::WaveNone` of each block, once its branch made it ([`whole_wave`]).
    pub(crate) wave_none: HashMap<usize, Id>,
    /// `Atom::QuadLive` of each kill ([`quad_kill`]).
    pub(crate) quad_live: HashMap<Value, Id>,
    /// Constant-shape cross-lane reads as their own subgroup operation ([`lane_native`]).
    pub(crate) lane_native_on: bool,
    /// Lane reads into SGPRs run outside their lane guard ([`scalar_uniform`]).
    pub(crate) sgpr_uniform: bool,
    /// Shadow variables of the lane-free chains: the lane-independent word of a value, written in
    /// every invocation whatever its EXEC bit ([`lane_free`]).
    pub(crate) pure_shadow: HashMap<Value, Id>,
    /// The instruction being emitted is part of a lane-free chain: operands read the shadows.
    pub(crate) raw_mode: bool,
    /// Registers that start as 0 (`unset_words`): the vector ones a lane-free chain writes, so the old word a
    /// chain instruction selects away in a masked lane is never an undefined read, and unset scalars.
    pub(crate) starts_zero: std::collections::HashSet<Reg>,
    /// Whether `GroupNonUniformQuad` was declared.
    pub(crate) quad_cap: bool,
    /// Quad broadcasts of `ds_swizzle_b32` in pixel programs ([`quad_swizzle`], opt-in).
    pub(crate) quad_swizzle: quad_swizzle::QuadSwizzle,
}

impl<'a> Emitter<'a> {
    /// How the outlined guard and load helpers (`guarded_load_*`, `guarded_store_*`, `ptr_check_*`,
    /// `resolve_*`) are declared. Default (`VICTORY_GUARD_INLINE` unset or `mesh`): `Inline` in mesh
    /// programs, `DontInline` elsewhere; `0`: `DontInline` everywhere (the old form); `1`: `Inline`
    /// everywhere. Keyed in both shader caches.
    /// Unset is `auto` (`mesh` = the old default above): compute modules up to `VICTORY_GUARD_INLINE_MAX_KIB` (256) are
    /// rewritten to `Inline` once emitted ([`inline_auto`]).
    /// The NVIDIA driver answers a `DontInline` helper call in a mesh program differently per host
    /// subgroup (wrong for subgroups 1-3 of a 128-thread workgroup: `rp-seed1`, fixed `rp-seed2`).
    pub(crate) fn helper_control(&self) -> u32 {
        use victory_spirv::enums::function_control::{DONT_INLINE, INLINE};
        match std::env::var("VICTORY_GUARD_INLINE").as_deref() {
            Ok("0") => DONT_INLINE,
            _ if self.sparse_direct() => INLINE,
            Ok("1") => INLINE,
            _ if self.stage() == Stage::Mesh => INLINE,
            _ => DONT_INLINE,
        }
    }

    /// A translation of `program`, whose earlier stages already ran.
    pub(crate) fn new(
        program: &'a NativeProgram,
        ir: &'a Program,
        st: &'a Structured,
        io: &'a Io,
        res: &'a Resources,
    ) -> Emitter<'a> {
        let mut regs = HashMap::default();
        for (reg, value) in &ir.inputs {
            regs.insert(*value, *reg);
        }
        for block in &ir.blocks {
            for phi in &block.phis {
                regs.insert(phi.value, phi.reg);
                for arg in &phi.args {
                    regs.entry(*arg).or_insert(phi.reg);
                }
            }
            for inst in &block.insts {
                for (reg, value) in &inst.writes {
                    regs.insert(*value, *reg);
                }
                // A register a block *reads* needs its variable too: every
                // `OpVariable` in a function must be among its first
                // instructions, so none may be created lazily mid-block
                // (`spirv-val`: "all OpVariable instructions in a function
                // must be the first instructions in the first block").
                for (reg, value) in &inst.reads {
                    regs.entry(*value).or_insert(*reg);
                }
            }
        }
        let host_lanes = wave::host_lanes();
        let lds_plan = lds_barrier::SplitWaveLdsPlan::analyze(program, ir, st, host_lanes);
        let lane_xchg = lane_xchg::LaneXchg::analyze(program, ir, st, host_lanes);
        let split = ir.wave64 && host_lanes < wave::CONSOLE_WAVE;
        let exact_uniform = (split && lane_xchg.exact).then_some(lane_xchg.uniform.as_slice());
        let wave_reduce = wave_reduce::WaveReduce::plan(ir, split && !wave_small::one_subgroup(program, host_lanes), exact_uniform);
        let wave_scan = wave_scan::WaveScan::plan(ir, exact_uniform.filter(|_| host_lanes == 32));
        Emitter {
            program,
            ir,
            st,
            io,
            res,
            types: Types {
                i32_: Id(0),
                u32_: Id(0),
                f32_: Id(0),
                bool_: Id(0),
                u32_pair: Id(0),
                f32_2: Id(0),
                f32_3: Id(0),
                f32_4: Id(0),
                u32_4: Id(0),
                u32_array: Id(0),
                sampled_2d: SampledBinding::NONE,
                sampler_array: Id(0),
                sampler_ty: Id(0),
                sampled_2d_uint: SampledBinding::NONE,
                sampled_3d: SampledBinding::NONE,
                sampled_3d_uint: SampledBinding::NONE,
                sampled_1d: SampledBinding::NONE,
                sampled_1d_uint: SampledBinding::NONE,
                storage_2d: StorageBinding::NONE,
                storage_2d_uint: StorageBinding::NONE,
                storage_3d: StorageBinding::NONE,
                storage_3d_uint: StorageBinding::NONE,
                storage_1d: StorageBinding::NONE,
                storage_1d_uint: StorageBinding::NONE,
                ext_sampled: [SampledBinding::NONE; 8],
                ext_storage: [StorageBinding::NONE; 8],
            },
            cut: cut_of(program),
            cut_state: None,
            cut_tmax: None,
            non_uniform_declared: false,
            vars: HashMap::default(),
            regs,
            labels: Vec::new(),
            block: Id(0),
            interface: Interface::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            literals: std::cell::OnceCell::new(),
            sampler_specs: std::collections::HashMap::new(),
            heap_leftover_sampler: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            diagrams: lanes::Diagrams::default(),
            bool_loads: HashMap::default(),
            glsl_set: Id(0),
            gap: None,
            hazard_at: 0,
            split_uniform: std::cell::OnceCell::new(),
            tsharp: std::cell::OnceCell::new(),
            returned: false,
            decls_at: None,
            cfg: structure::Structured::default(),
            loop_steps: HashMap::default(),
            loop_total: HashMap::default(),
            exit_vars: Vec::new(),
            current_node: 0,
            node_labels: Vec::new(),
            loop_body_labels: HashMap::default(),
            loop_continue_labels: HashMap::default(),
            trampoline_labels: Vec::new(),
            synthetic_merge_labels: Vec::new(),
            edge_shim_labels: Vec::new(),
            machine: None,
            use_machine: false,
            norm_level: 0,
            flush32: false,
            compute_derivs: false,
            round16: round16::plan(ir),
            quantized: std::cell::OnceCell::new(),
            site: (0, 0),
            parameters: None,
            shared: None,
            lds_known: None,
            code_table: None,
            frag_probe: None,
            float16: false,
            float64: false,
            image_query_cap: false,
            pending_gather: None,
            pending_snap: None,
            pcf_split: None,
            atomic_bindings: [StorageBinding::NONE; 7],
            atomic64_bindings: [StorageBinding::NONE; 2],
            host_lanes,
            subgroup_lane: None,
            guards: guard::Guards::new(st),
            udiv: udiv::Plan::build(ir, st),
            addr_terms: Self::collect_addr_terms(res),
            addr_vars: HashMap::default(),
            ptr_check: None,
            guard_regs: None,
            pagedir: None,
            sparse_base: None,
            title_table: None,
            sparse_base_ssa: None,
            sparse_pad_ssa: None,
            helpers: memory_guard::HelperFns::default(),
            addr_cache: memory_guard::BlockAddrCache::default(),
            view_bound: None,
            bounds: load_bounds::BoundsCache::new(),
            mesh_limits: (256, 256),
            mesh_out: None,
            mesh_sync: None,
            mesh_alloc: None,
            mesh_deferred: Vec::new(),
            mesh_probe_firsts: None,
            mesh_probe_sites: Vec::new(),
            mesh_probe_seeds: Vec::new(),
            export_snapshot: None,
            compute_sync: None,
            lds_plan,
            desc_heap: None,
            heap_plan: if heap_image::enabled_for(program.stage) {
                heap_image::HeapPlan::build(program, ir, res)
            } else {
                heap_image::HeapPlan::default()
            },
            heap_img: None,
            merged_slots: merged_slot::MergedSlots::collect(ir, res),
            mask_words: Default::default(),
            lane_bits: lane_bits::LaneBits::plan(ir, st, &literal_mask::constant_words(ir)),
            literal_words: literal_mask::constant_words(ir),
            ssa_cache: registers::SsaCache::new(),
            facts: finite::Facts::analyze(ir),
            smem_ids: Vec::new(),
            dref_sites: None,
            row_phases: None,
            hi_lane_keys: spill_lanes::collect(ir, host_lanes),
            hi_lane_spills: HashMap::default(),
            lane_xchg,
            wave_reduce,
            wave_scan,
            wave_none: HashMap::default(),
            quad_live: HashMap::default(),
            lane_native_on: lane_native::enabled(),
            sgpr_uniform: scalar_uniform::enabled(),
            pure_shadow: HashMap::default(),
            raw_mode: false,
            starts_zero: unset_words::starts_zero(program, ir, host_lanes),
            quad_cap: false,
            quad_swizzle: quad_swizzle::QuadSwizzle::plan(program.stage, st),
        }
    }

    fn init_hi_lane_spills(&mut self, b: &mut Builder) {
        if self.hi_lane_keys.is_empty() {
            return;
        }
        let mut sorted: Vec<(u8, u32)> = self.hi_lane_keys.iter().copied().collect();
        sorted.sort_unstable();
        let i32_ = self.types.i32_;
        let zero = b.constant_i32(0);
        for key in sorted {
            let var = self.new_variable(b, i32_);
            b.store(var, zero);
            self.hi_lane_spills.insert(key, var);
        }
    }

    /// Whether this program's console wave is wider than one host wave.
    ///
    /// True for a wave64 program on a host of 32-lane waves: the console's one
    /// wave is then two host subgroups, so a cross-lane instruction whose reach
    /// is the whole console wave has no host form ([`wave`]). A wave32 program
    /// is never split: one host wave of 32 lanes carries all of it.
    pub(crate) fn split_wave(&self) -> bool {
        self.ir.wave64 && self.host_lanes < wave::CONSOLE_WAVE
    }

    /// The stage's module model.
    pub(crate) fn stage(&self) -> Stage {
        match self.program.stage {
            victory_shader::native::HwStage::Ps => Stage::Pixel,
            victory_shader::native::HwStage::Cs => Stage::Compute,
            victory_shader::native::HwStage::Ms | victory_shader::native::HwStage::Gs => Stage::Mesh,
            _ => Stage::Vertex,
        }
    }

    /// Declares the emitter's types, interface and parameter block in
    /// `module`, the one its function will be written into.
    ///
    /// This must be *the* module: declaring a second one gave the emitter a
    /// second id space, and both start at 1 with the same type ids, so the
    /// interface variables took the ids the written module then gave the
    /// function, its entry label and its register variables. Two variables
    /// shared one id -- `%33` was an output variable in the emitter's module
    /// and a register dword in the written one -- which `spirv-val` reports
    /// as an `OpStore` whose pointer's type is not its object's, and as an
    /// `OpAccessChain` whose result and base storage classes differ.
    pub(crate) fn declare(&mut self, module: &mut Module) {
        let stage = self.stage();
        let u32_ty = module.u32_ty;
        let pair = module.builder().struct_of(&[u32_ty, u32_ty]);
        // The array a buffer pointer designates, made and laid out once: the
        // physical storage class requires an explicit `ArrayStride` (scalar
        // block layout is off), and decorating the cached type at every
        // access is "decorated with ArrayStride multiple times".
        let u32_array = module.builder().runtime_array(u32_ty);
        // Scan MIMG instructions once so 3D, 1D, and uint-aliased descriptor
        // arrays are declared lazily only when the shader actually uses them.
        let (mut load_2d, mut store_2d) = (false, false);
        let (mut samp_3d, mut load_3d, mut store_3d) = (false, false, false);
        let mut ext_want_sampled = [[false; 2]; 4];
        let mut ext_want_storage = [[false; 2]; 4];
        let (mut samp_1d, mut load_1d, mut store_1d) = (false, false, false);
        let mut want_samplers = false;
        for blk in &self.ir.blocks {
            for i in &blk.insts {
                if matches!(i.fields, Fields::Buffer { .. }) && texbuf::wants(stage, i.name()) {
                    store_2d = true;
                }
                let Fields::Image { dim, .. } = i.fields else {
                    continue;
                };
                // A heap-converted access still declares its alias: the `OpTypeImage` the
                // heap array is made of comes from it (dropping the Set 1 variable is the
                // pipeline-layout step of docs/design/descheap.md).
                let name = i.name();
                if bvh::is_node_test(name) {
                    continue;
                }
                want_samplers |= sampler_pick::sampler_state_on() && self.heap_plan.is_empty()
                    && (name.starts_with("image_sample") || name.starts_with("image_gather4"));
                let img_dim = ImageDim::from_gfx10(dim).legacy();
                let op = if name.starts_with("image_store") {
                    ImageOp::Store
                } else if name.starts_with("image_load") {
                    ImageOp::Load
                } else if name == "image_get_resinfo" {
                    ImageOp::Query
                } else {
                    ImageOp::Sample
                };
                // The arrayed / multisampled alias, when this access has one;
                // the plain alias below stays declared as the fallback for a
                // descriptor still tagged 2D.
                if let Some(k) = ImageDim::for_op(dim, op).ext_index() {
                    match op {
                        ImageOp::Store => ext_want_storage[k] = [true; 2],
                        ImageOp::Load => ext_want_sampled[k] = [true; 2],
                        _ => ext_want_sampled[k][0] = true,
                    }
                }
                // A plain 2D sample may meet a 2D-array view (`image_ext::with_sample_alias`).
                if op == ImageOp::Sample
                    && ImageDim::for_op(dim, op) == ImageDim::TwoD
                    && image_ext::array_as_2d()
                    && let Some(k) = ImageDim::TwoDArray.ext_index()
                {
                    ext_want_sampled[k][0] = true;
                }
                // `VICTORY_SAMPLED_ARRAYS`: whatever reads a view tagged 2D reads its array twin.
                if op != ImageOp::Store
                    && let Some(k) = sampled_array::alias(img_dim).ext_index()
                {
                    ext_want_sampled[k][0] = true;
                    ext_want_sampled[k][1] |= op == ImageOp::Load;
                }
                if name.starts_with("image_store") {
                    match img_dim {
                        ImageDim::OneD => store_1d = true,
                        ImageDim::TwoD => store_2d = true,
                        ImageDim::ThreeD => store_3d = true,
                        _ => {}
                    }
                } else if name.starts_with("image_load") {
                    match img_dim {
                        ImageDim::OneD => {
                            samp_1d = true;
                            load_1d = true;
                        }
                        ImageDim::TwoD => load_2d = true,
                        ImageDim::ThreeD => {
                            samp_3d = true;
                            load_3d = true;
                        }
                        _ => {}
                    }
                } else {
                    match img_dim {
                        ImageDim::OneD => samp_1d = true,
                        ImageDim::TwoD => {}
                        ImageDim::ThreeD => samp_3d = true,
                        _ => {}
                    }
                }
            }
        }
        // `tsharp.rs` queries the sampled alias of the dimension that takes each T#.
        for &(_, dim) in self.tsharp_plan() {
            match ImageDim::for_op(dim, ImageOp::Query) {
                ImageDim::OneD => samp_1d = true,
                ImageDim::ThreeD => samp_3d = true,
                d => {
                    if let Some(k) = sampled_array::alias(d).ext_index() {
                        ext_want_sampled[k][0] = true;
                    }
                }
            }
        }
        let (sampler_array, sampler_ty) = if want_samplers {
            module.sampler_array(victory_shader::sampler_state::SAMPLER_COUNT)
        } else {
            (Id(0), Id(0))
        };
        let make_sampled = |module: &mut Module, dim: victory_spirv::enums::Dim, uint: bool| {
            let block = match (dim, uint) {
                (victory_spirv::enums::Dim::OneD, false) => module.sampled_images_1d(SAMPLED_COUNT).id,
                (victory_spirv::enums::Dim::OneD, true) => {
                    module.sampled_images_1d_uint(SAMPLED_COUNT).id
                }
                (victory_spirv::enums::Dim::ThreeD, false) => {
                    module.sampled_images_3d(SAMPLED_COUNT).id
                }
                (victory_spirv::enums::Dim::ThreeD, true) => {
                    module.sampled_images_3d_uint(SAMPLED_COUNT).id
                }
                (_, false) => module.sampled_images(SAMPLED_COUNT).id,
                (_, true) => module.sampled_images_uint(SAMPLED_COUNT).id,
            };
            let scalar = if uint { module.u32_ty } else { module.f32_ty };
            let image = module.builder().image(victory_spirv::builder::ImageType {
                sampled: scalar,
                dim,
                depth: 0,
                arrayed: false,
                multisampled: false,
                sampled_kind: 1,
                format: 0,
            });
            let sampled = module.builder().sampled_image_type(image);
            SampledBinding {
                image,
                sampled,
                block,
            }
        };
        let make_storage = |module: &mut Module, dim: victory_spirv::enums::Dim, uint: bool| {
            let block = match (dim, uint) {
                (victory_spirv::enums::Dim::OneD, false) => module.storage_images_1d(SAMPLED_COUNT).id,
                (victory_spirv::enums::Dim::OneD, true) => {
                    module.storage_images_1d_uint(SAMPLED_COUNT).id
                }
                (victory_spirv::enums::Dim::ThreeD, false) => {
                    module.storage_images_3d(SAMPLED_COUNT).id
                }
                (victory_spirv::enums::Dim::ThreeD, true) => {
                    module.storage_images_3d_uint(SAMPLED_COUNT).id
                }
                (_, false) => module.storage_images(SAMPLED_COUNT).id,
                (_, true) => module.storage_images_uint(SAMPLED_COUNT).id,
            };
            let scalar = if uint { module.u32_ty } else { module.f32_ty };
            let image = module.builder().image(victory_spirv::builder::ImageType {
                sampled: scalar,
                dim,
                depth: 0,
                arrayed: false,
                multisampled: false,
                sampled_kind: 2,
                format: 0,
            });
            StorageBinding { image, block }
        };
        use victory_spirv::enums::Dim;
        // Set 1: 2D float sampled images are always declared; 3D/1D and uint
        // aliases are declared lazily only when referenced by this shader.
        let sampled_2d = make_sampled(module, Dim::TwoD, false);
        let sampled_2d_uint = if load_2d {
            make_sampled(module, Dim::TwoD, true)
        } else {
            SampledBinding::NONE
        };
        let sampled_3d = if samp_3d {
            make_sampled(module, Dim::ThreeD, false)
        } else {
            SampledBinding::NONE
        };
        let sampled_3d_uint = if load_3d {
            make_sampled(module, Dim::ThreeD, true)
        } else {
            SampledBinding::NONE
        };
        let sampled_1d = if samp_1d {
            make_sampled(module, Dim::OneD, false)
        } else {
            SampledBinding::NONE
        };
        let sampled_1d_uint = if load_1d {
            make_sampled(module, Dim::OneD, true)
        } else {
            SampledBinding::NONE
        };
        let can_store = matches!(
            stage,
            crate::module::Stage::Compute | crate::module::Stage::Pixel
        );
        let storage_2d = if can_store {
            make_storage(module, Dim::TwoD, false)
        } else {
            StorageBinding::NONE
        };
        let storage_2d_uint = if can_store && store_2d {
            make_storage(module, Dim::TwoD, true)
        } else {
            StorageBinding::NONE
        };
        let (storage_3d, storage_3d_uint) = if can_store && store_3d {
            (
                make_storage(module, Dim::ThreeD, false),
                make_storage(module, Dim::ThreeD, true),
            )
        } else {
            (StorageBinding::NONE, StorageBinding::NONE)
        };
        let (storage_1d, storage_1d_uint) = if can_store && store_1d {
            (
                make_storage(module, Dim::OneD, false),
                make_storage(module, Dim::OneD, true),
            )
        } else {
            (StorageBinding::NONE, StorageBinding::NONE)
        };
        let mut ext_sampled = [SampledBinding::NONE; 8];
        let mut ext_storage = [StorageBinding::NONE; 8];
        for dim in ImageDim::EXTENDED {
            let k = dim.ext_index().unwrap_or(0);
            let shape = dim.shape();
            for uint in [false, true] {
                let slot = dim.ext_slot(uint);
                if ext_want_sampled[k][usize::from(uint)] {
                    let b = module.image_alias(shape, uint, false, SAMPLED_COUNT).id;
                    let scalar = if uint { module.u32_ty } else { module.f32_ty };
                    let image = module.builder().image(victory_spirv::builder::ImageType {
                        sampled: scalar,
                        dim: shape.dim,
                        depth: 0,
                        arrayed: shape.arrayed,
                        multisampled: shape.multisampled,
                        sampled_kind: 1,
                        format: 0,
                    });
                    let sampled = module.builder().sampled_image_type(image);
                    ext_sampled[slot] = SampledBinding {
                        image,
                        sampled,
                        block: b,
                    };
                }
                if can_store && ext_want_storage[k][usize::from(uint)] {
                    let b = module.image_alias(shape, uint, true, SAMPLED_COUNT).id;
                    let scalar = if uint { module.u32_ty } else { module.f32_ty };
                    let image = module.builder().image(victory_spirv::builder::ImageType {
                        sampled: scalar,
                        dim: shape.dim,
                        depth: 0,
                        arrayed: shape.arrayed,
                        multisampled: shape.multisampled,
                        sampled_kind: 2,
                        format: 0,
                    });
                    ext_storage[slot] = StorageBinding { image, block: b };
                }
            }
        }
        if stage == crate::module::Stage::Compute {
            module.builder().require_version(0x0001_0500);
        }
        module
            .builder()
            .decorate(u32_array, Decoration::ArrayStride, &[4]);
        let u32_4 = module.builder().vector(u32_ty, 4);
        self.types = Types {
            i32_: module.i32_ty,
            u32_: module.u32_ty,
            f32_: module.f32_ty,
            bool_: module.bool_ty,
            // `OpUMulExtended`'s result is a struct of the two halves.
            u32_pair: pair,
            f32_2: module.vec(module.f32_ty, 2),
            f32_3: module.vec(module.f32_ty, 3),
            f32_4: module.vec(module.f32_ty, 4),
            u32_4,
            u32_array,
            sampled_2d,
            sampled_2d_uint,
            sampled_3d,
            sampled_3d_uint,
            sampled_1d,
            sampled_1d_uint,
            storage_2d,
            storage_2d_uint,
            storage_3d,
            storage_3d_uint,
            storage_1d,
            storage_1d_uint,
            ext_sampled,
            ext_storage,
            sampler_array,
            sampler_ty,
        };
        self.declare_atomics(module);
        self.declare_atomics64(module);
        self.interface = Interface::build(module, stage, self.io, &self.program.io);
        quad_kill::declare(module, &mut self.interface, self.st);
        // One block dword per root parameter: the value *is* the address of
        // what the parameter describes, which is what makes a console
        // shader's root signature one host descriptor.
        let slots = self.program.layout.len();
        if let Ok(slots) = u32::try_from(slots)
            && slots > 0
        {
            self.parameters = Some(module.parameters(slots).id);
        }
        self.glsl_set = module.glsl();
        self.mesh_limits = module.mesh_limits();
        if self.stage() == Stage::Mesh {
            let u32_ty = module.u32_ty;
            let arr = module.builder().array(u32_ty, 5);
            self.mesh_sync = Some(module.global(arr, StorageClass::Workgroup).id);
            if mesh_probe::counting() {
                let firsts = module.builder().array(u32_ty, (2 * mesh_probe_sites::SITES + mesh_probe_seeds::SEEDS) as u32);
                self.mesh_probe_firsts = Some(module.global(firsts, StorageClass::Workgroup).id);
            }
            let uses_lds = self.ir.blocks.iter().any(|blk| {
                blk.insts
                    .iter()
                    .any(|i| matches!(i.fields, victory_shader::gfx10::Fields::Ds { .. }))
            });
            if uses_lds {
                let lds_arr = module.builder().array(u32_ty, lds_size::lds_dwords_for(self.program));
                self.shared = Some(module.global(lds_arr, StorageClass::Workgroup).id);
            }
        }
        let has_s_barrier = self
            .ir
            .blocks
            .iter()
            .any(|blk| blk.insts.iter().any(|i| i.name() == "s_barrier"));
        if self.stage() == Stage::Compute
            && self.use_machine
            && (self.lds_plan.needs_machine_sync || has_s_barrier)
        {
            let u32_ty = module.u32_ty;
            let arr = module.builder().array(u32_ty, 2);
            self.compute_sync = Some(module.global(arr, StorageClass::Workgroup).id);
        }
        self.lane_xchg.declare(module);
        if self.split_wave() && self.use_machine {
            self.wave_reduce.restrict_to_block0();
        }
        self.settle_wave_scans();
        if !self.wave_reduce.is_empty() || !self.wave_scan.is_empty() || self.has_folded_atomics() {
            module.builder().capability(victory_spirv::ops::Capability::GroupNonUniformArithmetic);
        }
        if !self.heap_plan.is_empty() {
            let img = heap_image::HeapImg::declare(module.builder(), &self.heap_plan, self.types.u32_array);
            self.samplers.clone_from(&self.heap_plan.immediate);
            self.heap_img = Some(img);
        }
        self.declare_ptr_check(module);
        self.declare_guard_regs(module);
        self.declare_pagedir(module);
        self.declare_sparse_base(module);
        self.declare_title_table(module);
    }

    /// Writes the whole shader into `function`.
    pub(crate) fn run(&mut self, b: &mut Builder, function: Function) {
        self.block = function.entry.label;
        self.function_variables(b);
        self.say_unwritten_conditions();
        // Later `OpVariable`s go here: after the ones just declared, before
        // any body. This is set *before* the vertex seed below, because a
        // register first named there (`v0`, and the registers an attribute is
        // fetched into) is declared at this point too -- setting it after the
        // seed appended those variables after the seed's own instructions,
        // which `spirv-val` refuses and which is why six vertex modules in a
        // run never became pipelines.
        self.decls_at = Some(b.function_len());
        prologue_stats::begin(b);
        self.init_addr_vars(b);
        self.init_hi_lane_spills(b);
        self.plan_mask_words();
        self.init_mask_words(b);
        self.init_lane_rendezvous(b);
        self.init_exact_banks(b);
        prologue_stats::mark(b, "lanes");
        // A vertex shader's fetched attributes arrive as `vec4` `Input`s, one
        // per row, and the console's fetch put channel `c` of a row in its own
        // VGPR. Loading them here -- in the entry block, before any body -- is
        // what makes them values at all: nothing else in this emitter reads
        // `Input::Attribute`, so without this every attribute was an
        // uninitialised register, which is a zero clip position and no
        // rasterised fragment.
        if self.stage() == Stage::Vertex {
            self.dump_position_program();
            self.load_attributes(b);
        } else if self.stage() == Stage::Mesh {
            self.load_mesh_inputs(b);
        } else if self.stage() == Stage::Compute {
            self.load_compute_inputs(b);
        } else if self.stage() == Stage::Pixel {
            self.load_fragment_inputs(b);
        }
        prologue_stats::mark(b, "inputs");
        self.seed_exec(b);
        prologue_stats::mark(b, "exec");
        self.load_root_constants(b);
        prologue_stats::mark(b, "rootc");
        self.init_guard_regs(b);
        prologue_stats::mark(b, "guard");
        self.init_pagedir(b);
        prologue_stats::mark(b, "pagedir");
        self.init_sparse_base(b);
        prologue_stats::mark(b, "sparse");
        self.init_title_table(b);
        let entry_inputs = self.ir.inputs.clone();
        self.capture_addr_terms(b, &entry_inputs);
        self.flush_and_clear_ssa(b);
        prologue_stats::mark(b, "addr");
        // Every block's id is needed before any body is written (a branch
        // refers forward), but a function's blocks must appear in order with
        // each label immediately followed by its own body. So the ids are
        // reserved here and the labels written as each body starts; writing
        // all the labels first (what this used to do) put every label after
        // the preceding body, which `spirv-val` reports as a block that does
        // not end with a branch.
        //
        // The first block is the entry block `Builder::function` already
        // labelled, so it reuses that label: reserving one for it too left
        // an empty, unterminated block right after `OpFunction`.
        // A function's first block may not be a branch target ("first block
        // of function is targeted by block <n>"), and the console's entry
        // block is one whenever the program loops back to its start. So the
        // first block only branches to block 0's own label, which every
        // edge can then target.
        self.labels = (0..self.ir.blocks.len())
            .map(|_| b.reserve_label().label)
            .collect();
        if self.use_machine {
            // The machine's head: the entry block branches into the loop and
            // the shader's blocks are dispatched from it.
            let machine = self.machine_head(b);
            self.machine = Some(machine);
            for i in 0..self.ir.blocks.len() {
                let label = self.labels[i];
                b.label(label);
                self.block = label;
                self.returned = false;
                self.diagrams.clear();
                self.bool_loads.clear();
                self.clear_ssa();
                self.block_body(b, i);
            }
            self.machine_tail(b, machine);
        } else {
            if self.stage() == Stage::Mesh {
                self.plan_mesh_alloc(b);
                self.mesh_probe_plan_sites(b);
            }
            let mut t = crate::phases::Phases::new("run");
            let held = lds_no_skip::held_blocks(self, self.norm_level);
            self.cfg = structure::Structured::of_with(&self.ir.blocks, &self.st.exits, self.norm_level, &held);
            t.tick("structure::of_with");
            self.emit_structured(b);
            t.tick("emit_structured");
        }
        // The last block's terminator is already written; a return after it
        // is unreachable but keeps a module valid when a block's exit was a
        // branch into a label that no block owns.
        b.end_function(function);
        self.sparse_base_ssa = None;
        self.sparse_pad_ssa = None;
        prologue_stats::flush(b, &format!("{:?}", self.stage()));
        self.emit_helper_functions(b);
    }

    /// Loads every fetched vertex attribute into the register the IR gave it.
    ///
    /// One load per row (`vec4`), then the channel's component bitcast to a
    /// dword and stored in the register the fetch wrote: the console's fetch
    /// shader is not emulated, because the pipeline's vertex input is the same
    /// fetch done by the hardware.
    fn load_attributes(&mut self, b: &mut Builder) {
        let inputs: Vec<(Value, victory_shader::io::Input)> = self.io.inputs.clone();
        {
            // Per shader, not once per process: the first vertex shader a run
            // translates has no attributes at all, and logging only it was how
            // the earlier conclusion went wrong.
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
                let rows: Vec<_> = inputs
                    .iter()
                    .filter_map(|(v, i)| match i {
                        victory_shader::io::Input::Attribute { row, channel } => {
                            Some((*row, *channel, self.reg_of(*v)))
                        }
                        _ => None,
                    })
                    .collect();
                let stage = self.stage();
                let reading = rows.len();
                tracing::warn!(
                    ?stage,
                    reading,
                    rows = ?rows,
                    "the attribute rows a vertex shader fetches"
                );
            }
        }
        // `v0` is the vertex index and `v3` is the hardware instance ID on RDNA2
        // (`SPI_SHADER_PGM_RSRC1_VS.VGPR_COMP_CNT = 3`). Both are seeded before
        // fetched vertex attributes below so any explicit attribute mapped to
        // `v0..v3` safely overwrites the system-value seed.
        if self.stage() == Stage::Vertex {
            for (builtin, reg) in [
                (victory_spirv::enums::BuiltIn::VertexIndex, Reg::V(0)),
                (victory_spirv::enums::BuiltIn::InstanceIndex, Reg::V(3)),
            ] {
                if let Some(row) = self.interface.builtin(builtin).copied() {
                    let index = b.load(self.types.u32_, row.variable.id);
                    let bits = b.bitcast(self.types.i32_, index);
                    self.store_i32(b, reg, bits);
                }
            }
        }
        for (value, input) in inputs {
            let victory_shader::io::Input::Attribute { row, channel } = input else {
                continue;
            };
            let Some(reg) = self.reg_of(value) else {
                continue;
            };
            let Some(row) = self.interface.attribute(row, channel).copied() else {
                continue;
            };
            let whole = b.load(self.types.f32_4, row.variable.id);
            let at = u32::from(channel.min(3));
            let component = b.composite_extract(self.types.f32_, whole, at);
            let bits = b.bitcast(self.types.i32_, component);
            self.store_i32(b, reg, bits);
        }
    }

    /// Seeds a mesh shader's system registers (`v0` = `LocalInvocationIndex`,
    /// `v5` = `WorkgroupId.x * threads`, `s3` = `threads | ((LocalInvocationIndex >> 6) << 24)`).
    fn load_mesh_inputs(&mut self, b: &mut Builder) {
        let threads = match &self.program.io {
            victory_shader::native::StageIo::Ms(ms) => ms.threads.clamp(1, 255),
            _ => 64,
        };
        let local_idx = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()
            .map(|row| b.load(self.types.u32_, row.variable.id));
        if let Some(idx) = local_idx {
            let bits = b.bitcast(self.types.i32_, idx);
            self.store_i32(b, Reg::V(0), bits);
        }
        if let Some(row) = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::WorkgroupId)
            .copied()
        {
            let uvec3 = b.vector(self.types.u32_, 3);
            let wg = b.load(uvec3, row.variable.id);
            let wg_x = b.composite_extract(self.types.u32_, wg, 0);
            // RDNA2 mesh shaders receive `WorkgroupId.x * threads` in `v5`
            // (e.g. `s_lshr_b32 s19, s0, 7` recovers `WorkgroupId.x` for `threads=128`).
            let stride = b.constant_u32(threads);
            let scaled = b.imul(self.types.u32_, wg_x, stride);
            let bits = b.bitcast(self.types.i32_, scaled);
            self.store_i32(b, Reg::V(5), bits);
        }
        // Seed `s3` (`MergedWaveInfo`): thread count in `[7:0]` and
        // `wave_id_in_tg = (LocalInvocationIndex >> 6) & 0xf` in `[27:24]`.
        let base_info = b.constant_u32(threads);
        let info_u32 = if let Some(idx) = local_idx {
            let six = b.constant_u32(6);
            let mask4 = b.constant_u32(0xf);
            let sh24 = b.constant_u32(24);
            let wave_id = b.shift_right_logical(self.types.u32_, idx, six);
            let wave_id = b.bitwise_and(self.types.u32_, wave_id, mask4);
            let wave_bits = b.shift_left(self.types.u32_, wave_id, sh24);
            b.bitwise_or(self.types.u32_, base_info, wave_bits)
        } else {
            base_info
        };
        let info = b.bitcast(self.types.i32_, info_u32);
        self.store_i32(b, Reg::S(3), info);
        if self.mesh_compute() {
            self.mesh_out_setup(b);
        }
    }

    /// A function variable per register dword, made once.
    fn function_variables(&mut self, b: &mut Builder) {
        let mut regs: Vec<Reg> = self.regs.values().copied().collect();
        regs.sort_unstable();
        regs.dedup();
        for reg in regs {
            let ty = match reg {
                Reg::Scc => self.types.bool_,
                _ => self.types.i32_,
            };
            let zero = self.start_word(b, reg);
            let var = self.new_variable_init(b, ty, zero);
            self.vars.insert(reg, var);
        }
    }

    /// A function-scope variable, declared in the entry block.
    ///
    /// SPIR-V requires every `OpVariable` of a function to be among the
    /// first instructions of its first block. The registers known when the
    /// function starts are declared there as the body begins; a register
    /// first named by `var_of` later (an operand the IR did not list among
    /// the block's reads) is inserted at the same point rather than
    /// appended where it was asked for, which is what `spirv-val` reports
    /// as "all OpVariable instructions in a function must be the first
    /// instructions in the first block".
    fn new_variable(&mut self, b: &mut Builder, ty: Id) -> Id {
        self.new_variable_init(b, ty, None)
    }

    /// [`Self::new_variable`] starting as `init` when given.
    pub(crate) fn new_variable_init(&mut self, b: &mut Builder, ty: Id, init: Option<Id>) -> Id {
        let ptr = b.pointer(StorageClass::Function, ty);
        let id = b.id();
        // `VICTORY_ZERO_REGS=1`: a register starts as zero, never as whatever the
        // GPU register held (a read before any store is otherwise undefined).
        let init = init.or_else(|| match zero_regs() {
            true if ty == self.types.i32_ => Some(b.constant_i32(0)),
            true if ty == self.types.bool_ => Some(b.constant_bool(false)),
            _ => None,
        });
        match (self.decls_at, init) {
            (Some(at), Some(init)) => {
                let words = b.variable_words_init(ptr, id, StorageClass::Function, init);
                b.insert_function_words(at, &words);
            }
            (Some(at), None) => {
                let words = b.variable_words(ptr, id, StorageClass::Function);
                b.insert_function_words(at, &words);
            }
            (None, Some(init)) => {
                b.declare_variable_init(self.block, ptr, id, init);
            }
            (None, None) => {
                b.declare_variable(self.block, ptr, id);
            }
        }
        id
    }
}
#[cfg(test)]
mod archdiff;

/// Whether register variables start at zero (`VICTORY_ZERO_REGS=1`, off by
/// default): a read of a register no path stored is then 0, as `archdiff`'s
/// simulator assumes, instead of the GPU register's leftover.
pub(crate) fn zero_regs() -> bool {
    std::env::var_os("VICTORY_ZERO_REGS").is_some_and(|v| v == "1")
}
#[cfg(test)]
mod tests_nan_minmax;

/// The walks of `program` this translation replaces.
fn cut_of(program: &NativeProgram) -> Option<std::sync::Arc<victory_shader::rt_sites::cut::Cut>> {
    #[cfg(test)]
    if let Some(cut) = TEST_CUT.with(|c| c.borrow().clone()) {
        return Some(cut);
    }
    program.ray_query_cut()
}

// A test's cut, for a program made of one walk of a title program (`archdiff`).
#[cfg(test)]
thread_local! {
    pub(crate) static TEST_CUT: std::cell::RefCell<Option<std::sync::Arc<victory_shader::rt_sites::cut::Cut>>> =
        const { std::cell::RefCell::new(None) };
}
