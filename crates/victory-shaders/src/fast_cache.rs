//! Zero-copy (`rkyv`) + `zstd` compressed cache codec and on-disk SPIR-V cache.
//!
//! Stores translated SPIR-V modules and their vertex-interface metadata in
//! `<cache>/spirv-<translator>/<hash>.zst` using atomic temp-file renames, so every boot
//! after the first loads translated shaders in microseconds with zero launch
//! penalty. Bypassed for the debug probes (`VICTORY_FRAGMENT_TEST[_ONLY]`,
//! `VICTORY_VERTEX_TEST`, `VICTORY_SLICE_STAMP`) and `VICTORY_SPIRV_CACHE=0`; every other
//! translation switch (`PROBE_VARS`) keys the folder by its value (`-p<hash>`).

use std::path::PathBuf;
use std::sync::OnceLock;

use rkyv::{Archive, Deserialize, Serialize};

#[path = "stage_cache.rs"]
pub mod stage_cache;

/// The translator build (`build.rs`: a hash of the translator crates' sources).
pub const TRANSLATOR_HASH: &str = env!("VICTORY_TRANSLATOR_HASH");
/// Full 32-hex `xxh3_128` hash of core translator sources (excluding registered post-emit passes).
pub const CORE_TRANSLATOR_HASH: &str = env!("VICTORY_CORE_TRANSLATOR_HASH");
/// The folder whose sources [`TRANSLATOR_HASH`] was taken from (`scripts/warmd` refuses another checkout's).
pub const TRANSLATOR_FROM: &str = env!("VICTORY_TRANSLATOR_FROM");

/// Debug probes that make one-off modules (painted colours, stamps): the cache is bypassed
/// while any is set, so a probe run never fills the disk with modules nobody reuses.
const DEBUG_PROBES: &[&str] = &[
    "VICTORY_FRAGMENT_TEST",
    "VICTORY_FRAGMENT_TEST_ONLY",
    "VICTORY_FRAGMENT_PROBE",
    "VICTORY_VERTEX_TEST",
    "VICTORY_VERTEX_TEST_ONLY",
    "VICTORY_SLICE_STAMP",
];

/// Env vars that alter emitted SPIR-V. Their values key the cache folder (`-p<hash>`).
///
/// A set one used to bypass the cache entirely, which made every A/B side with a translation
/// switch re-translate the whole world at first bind (live A/B 2026-12-10: 12.5 s from bind
/// to compile start, ~370 computes never compiled in 100 s): the side's own warm could not
/// serve its run. Keyed folders keep the old guarantee (a module made under one setting is
/// never served under another) and let a warmed side be served.
///
/// `VICTORY_PTR_CHECK` is one of them because it changes every guarded module
/// and the entry is keyed by the shader's hash alone -- the hash of the
/// *container*, not of the emitter's output. Without this, a checked run either
/// loaded an unchecked module (the guard silently absent, and the run's
/// `pointer_refused` a zero that means nothing) or, worse, saved a guarded
/// module under a hash a plain run then loaded: that run publishes no table
/// address, so slot 62 holds whatever the title put there and the guard
/// dereferences it -- a title word used as a pointer, which is the shape of the
/// `0x1813f?_00xxxxxx` faults this switch exists to explain.
/// The switches that key a cached module in the fast cache.
pub fn key_vars() -> &'static [&'static str] {
    PROBE_VARS
}

const PROBE_VARS: &[&str] = &[
    "VICTORY_FLOAT_CONTROLS", // `float_mode`: `0` declares no denormal execution mode
    "VICTORY_SPV_FEATURES",   // `spv_features`: `0` declares none of the reconvergence / quad / derivative modes
    "VICTORY_MAX_RECONV",
    "VICTORY_QUAD_CONTROL",
    "VICTORY_COMPUTE_DERIV",
    // `emitter::image_ext::array_as_2d`: a 2D sample of a 2D-array view.
    "VICTORY_ARRAY_AS_2D",
    // `emitter::sampled_array`: Set 1 holds array twins of the plain 2D views (the runtime reads it too).
    "VICTORY_SAMPLED_ARRAYS",
    "VICTORY_FRAGMENT_TEST",
    "VICTORY_FRAGMENT_TEST_ONLY",
    "VICTORY_FRAGMENT_PROBE",
    "VICTORY_VERTEX_TEST",
    "VICTORY_VERTEX_TEST_ONLY",
    "VICTORY_SLICE_STAMP",
    "VICTORY_SHADER_LOOP_LIMIT",
    // What `emit::loop_limit` reads; the one above is read by nothing (a limit got the cached 65,535 bound).
    "VICTORY_LOOP_LIMIT",
    "VICTORY_PTR_CHECK",
    "VICTORY_LIFT_UDIV",
    "VICTORY_LANE_XCHG",
    "VICTORY_LANE_EXACT",
    "VICTORY_LANE_EXACT_LOOPS",
    // `0`: LDS barriers only at blocks post-dominating the entry (`emitter/lds_barrier.rs`).
    "VICTORY_LDS_BARRIER_UNIFORM",
    "VICTORY_LDS_TILE_LOOP", // Synchronize split-wave tile production and reuse in uniform loops.
    "VICTORY_LANE_EXACT_WAVES",
    // Default on, `0` off: the exact plan enters a region skipped by a far jump too (`victory_shader::structure::far_skip`).
    "VICTORY_LANE_EXACT_FAR",
    "VICTORY_CLASS_CONST",
    "VICTORY_READFIRST_PURE",
    "VICTORY_READFIRST_WIDE", // default on, `0`|`chains`: lane reads of loop-uniform words make no exchange (`victory_shader::lane_free_wide`).
    "VICTORY_FOLD_INT",
    "VICTORY_WAVE_REDUCE",
    "VICTORY_WAVE_BUTTERFLY",
    "VICTORY_WAVE_SCAN",
    // `0`: constant-shape cross-lane reads keep the generic shuffle (`emitter/lane_native.rs`).
    "VICTORY_LANE_NATIVE",
    // `0`: an SGPR lane read stays guarded (`scalar_uniform.rs`); per-lane skips of whole-wave regions (`whole_wave.rs`).
    "VICTORY_SGPR_UNIFORM", "VICTORY_WHOLE_WAVE_SKIP", "VICTORY_WAVE_BRANCHES",
    // `0`: `v_mov vN, sK` + `v_readfirstlane` is a shuffle again (`emitter/readfirst_mov.rs`); `1`: loop-limit hit counter (`emitter/loop_count.rs`).
    "VICTORY_READFIRST_MOV", "VICTORY_LOOP_LIMIT_COUNT",
    // `1`: the exact plan keeps the mask skips of regions with no exchange (`emitter/exact_regions.rs`).
    "VICTORY_EXACT_REGIONS",
    // `0`: every exact exchange keeps its trailing barrier (`emitter/lane_exact.rs`, two banks).
    "VICTORY_XCHG_BANKS",
    // `0`: a wave64 mask count at a uniform point is made at the mask's writes (`emitter/bcnt_site.rs`).
    "VICTORY_BCNT_SITE",
    // `1`: an `image_sample*` picks its Vulkan sampler from its S# (`sampler_pick`).
    "VICTORY_SAMPLER_STATE",
    // `0`: sampler heap descriptors are read from root table 0, not from the heap (`victory_shader::emit::sampler_heap`).
    "VICTORY_SAMPLER_HEAP",
    // `1`: an alpha-killed pixel runs on while its quad has a live one; `all`: to the export (`emitter/quad_kill.rs`).
    "VICTORY_QUAD_KILL",
    // `1`: a pixel program's position w is clip w, not its reciprocal (`emitter/pixel_inputs.rs`).
    "VICTORY_POS_W",
    // `0`: `image_gather4*` is the old sample (`gather`); a guarded compare / carry-out keeps stale mask bits (`guard`).
    // `0`: `v_med3_f32` with a NaN operand is the plain median, not `v_min3_f32` (`trans.rs`).
    // `0`: `v_interp_p2_f16` writes a full f32 instead of a half in op_sel[3]'s half (`interp.rs`).
    "VICTORY_INTERP_F16",
    // `0`: `v_interp_p2_f16` with `op_sel[3] == 0` clears `VDST[31:16]` instead of keeping it (`interp.rs`).
    "VICTORY_INTERP_F16_KEEP",
    // `0`: `v_interp_mov_f32` of an `fp16` row writes a full f32 instead of its half (`interp.rs`).
    "VICTORY_INTERP_MOV_F16",
    "VICTORY_GATHER", "VICTORY_INFNAN_PRESERVE", "VICTORY_GATHER_LEVEL", "VICTORY_CS_SAMPLE_GRAD", "VICTORY_A16_BIAS", "VICTORY_CUBE_FACE_COORD", "VICTORY_SAMPLE_C_PCF", "VICTORY_SHARP_ALU", "VICTORY_POINT_SNAP", "VICTORY_POINT_SNAP_SKIP_OWN", "VICTORY_IMAGE_QUERY_CSE", "VICTORY_HW_PCF", "VICTORY_PCF_SHARED_TAIL", "VICTORY_FOLD_CONST_BRANCHES", "VICTORY_COMPARE_MASK",
    // `0`: a primitive-ordered pixel program (DB_SHADER_CONTROL bit 16) is not wrapped in the fragment shader interlock
    // (`emitter/interlock.rs`); the device bit itself is the `-il` folder suffix (`form_suffix`).
    "VICTORY_INTERLOCK",
    "VICTORY_NAN_MINMAX",
    "VICTORY_CMP_MASK_ZERO", "VICTORY_CARRY_MASK_ZERO",
    // `0`: image atomics, `image_get_lod` take the old sample path (`image_atomic`, `image_lod`).
    "VICTORY_IMAGE_ATOMIC",
    // `0`: the 64-bit `image_atomic_umax` of pixel programs (glass prepass) is skipped, not run under the interlock (`image_atomic64`).
    "VICTORY_IMAGE_ATOMIC64",
    // `1`: its critical section is the atomics alone, unordered, not the whole program (`interlock_tight`).
    "VICTORY_ATOMIC64_TIGHT",
    "VICTORY_IMAGE_LOD",
    // `1`: byte offsets keep the 64 MiB fence under the pointer guard (`offsets_unclamped`).
    "VICTORY_OFFSET_CLAMP",
    "VICTORY_PTR_COUNT",
    // Buffer-form UAV access to a texture becomes an image access (`emitter/texbuf.rs`).
    "VICTORY_UAV_TEX_BUFFER",
    // `1`: MUBUF typed accesses convert by the stamped format code (`emitter/typed_format.rs`).
    "VICTORY_TYPED_FORMAT",
    "VICTORY_TYPED_STORE_NARROW",
    // `1`: an XYZW typed store into an `R8_UINT` view encodes X only (`emitter/typed_format/r8_store.rs`).
    "VICTORY_TYPED_STORE_R8",
    "VICTORY_TYPED_LOAD_R8",
    // `1`: typed loads and stores dispatch once on the format kind, arms joined by `OpPhi` (`emitter/typed_format_branch.rs`).
    "VICTORY_TYPED_BRANCH",
    // `1`: `R11G11B10_FLOAT` typed-store subnormals round to nearest even (`emitter/typed_format_conv.rs`).
    "VICTORY_UF_SUBNORM_RTNE",
    // `0`: a typed access keeps its converting body at the site instead of one helper call (`emitter/typed_format_outline.rs`).
    "VICTORY_TYPED_OUTLINE",
    "VICTORY_TYPED_ALIGN_CALLEE",
    "VICTORY_TYPED_HOIST",
    // `1`: a loop- or program-constant typed view's format is decoded once, not per load (`emitter/typed_once.rs`).
    "VICTORY_TYPED_ONCE",
    "VICTORY_TYPED_ZERO_ST",
    "VICTORY_TYPED_UNSWITCH",
    "VICTORY_TYPED_UNSWITCH_MAX",
    "VICTORY_TYPED_UNSWITCH_CODES",
    "VICTORY_TYPED_UNSWITCH_MIN",
    // `0`: a giant compute module copies the typed converting bodies into its loops again (`emitter/typed_pin.rs`).
    "VICTORY_TYPED_COLD_PIN",
    "VICTORY_TYPED_COLD_PIN_MIN_KINSTR",
    "VICTORY_BARRIER_STRUCTURED",
    "VICTORY_LIFT_LEGACY_MUL",
    "VICTORY_LIFT_LEGACY_POS",
    "VICTORY_LIFT_LEGACY_WIDE",
    "VICTORY_LEGACY_ASSUME_FINITE",
    "VICTORY_LEGACY_MUL_FACTS",
    "VICTORY_LEGACY_MUL_OPT",
    "VICTORY_LEGACY_MUL_FINITE",
    "VICTORY_FINITE_FLOW",
    "VICTORY_PTR_FORM",
    "VICTORY_GUARD_TABLE_REGS",
    "VICTORY_DESC_HEAP",
    "VICTORY_DESC_HEAP_GFX",
    "VICTORY_MESH_PROBE",
    "VICTORY_MESH_CULL",
    "VICTORY_ZERO_REGS",
    "VICTORY_SPLIT_STRICT",
    "VICTORY_GUARD_INLINE",
    "VICTORY_GUARD_INLINE_MAX_KIB",
    "VICTORY_GUARD_INLINE_GFX_MAX_KIB",
    "VICTORY_GUARD_INLINE_LOOPS",
    "VICTORY_GUARD_INLINE_ABOVE_LOOPS",
    "VICTORY_NORM_ONCE_L1",
    "VICTORY_GUARD_SPLIT_SEARCH",
    "VICTORY_GUARD_DIR",
    "VICTORY_ELEMS_DIV",
    "VICTORY_CHEAP_BOUNDS",
    "VICTORY_WIDE_LOADS",
    "VICTORY_WIDE_STRUCTS",
    "VICTORY_SAT_FORMS",
    "VICTORY_GUARD_FLAT",
    "VICTORY_VK_MEMORY_MODEL",
    "VICTORY_BOUNDS_UNSWITCH",
    "VICTORY_BOUNDS_UNSWITCH_MIN_PCT",
    "VICTORY_LATE_DCE",
    // `1`: uncalled helpers dropped and range algebra folded in the finished module (`emitter/late_fold.rs`).
    "VICTORY_LATE_FOLD",
    // `1`: spellings the NVIDIA compiler expands badly, written another way (`emitter/sass_slim.rs`).
    "VICTORY_SASS_SLIM",
    // `1`: post-emit compute/mesh slimming (const dedup, root_load_cse, nonneg SMax, const/id/not/copy fold, extended GVN).
    "VICTORY_COMPUTE_SLIM",
    "VICTORY_KNOWN_RANGE",
    "VICTORY_MOVREL_NARROW",
    "VICTORY_ATOMIC_FOLD",
    "VICTORY_ZERO_REDIRECT",
    "VICTORY_ZERO_REDIRECT_MIN",
    "VICTORY_READ_LOAD_CSE",
    "VICTORY_PSB_LOAD_HOIST",
    "VICTORY_ROOT_LOAD_CSE",
    "VICTORY_GUARD_ROW_SHARE",
    "VICTORY_GUARD_RANGE_COALESCE",
    "VICTORY_PTR_GUARD_HOIST",
    "VICTORY_GUARD_COALESCE_V2",
    "VICTORY_GUARD_SLIM_V3",
    "VICTORY_SAMPLER_PICK_REUSE",
    "VICTORY_QUAD_SWIZZLE",
    "VICTORY_RESOLVE_BATCH",
    "VICTORY_RESOLVE_REDIRECT",
    "VICTORY_REACH_SPLIT",
    "VICTORY_REACH_FUSE",
    "VICTORY_GUARD_INLINE_BUDGET",
    "VICTORY_GUARD_INLINE_GFX_BUDGET",
    "VICTORY_DEVMEM_BITMAP",
    "VICTORY_TEX_FEEDBACK",
    "VICTORY_LDS_EXACT",
    "VICTORY_GVN_ROOT",
    "VICTORY_SPIRV_MEM2REG",
    "VICTORY_GVN_FORMAT",
    "VICTORY_GVN_SMEM",
    "VICTORY_BARRIER_SCALAR_CMP",
    "VICTORY_BARRIER_UNIFORM_VALU",
    "VICTORY_BARRIER_NO_SKIP",
    "VICTORY_LDS_NO_SKIP",
    "VICTORY_LDS_READ_FIRST",
    "VICTORY_UNSET_SGPR",
    "VICTORY_SDWA_SOURCES",
    "VICTORY_LDS_LOOP_BARRIERS",
    "VICTORY_LDS_TABLES",
    "VICTORY_WAVE_REDUCE_SMALL",
    // `1`: an `s_barrier` behind a uniform branch inside a divergent arm goes to the state machine (`emitter/barrier_flow.rs`).
    "VICTORY_BARRIER_CLOSED",
    "VICTORY_GVN_LATE",
    "VICTORY_ROTATED_LOOPS",
    "VICTORY_RESOLVE_LICM",
    "VICTORY_RESOLVE_WRITE",
    "VICTORY_LICM_SMEM", "VICTORY_LICM_REGS", "VICTORY_LICM_DEDUP", "VICTORY_LICM_LITERALS", "VICTORY_LICM_MIN_SITES", "VICTORY_LICM_VARS", "VICTORY_DEAD_CALLS", "VICTORY_EXEC_SSA",
    "VICTORY_PRIVATE_DEAD", "VICTORY_DEAD_BRANCHES_ALL", "VICTORY_DEAD_SUBGROUP", "VICTORY_LANE_FF1_REUSE", "VICTORY_LANE_BATCH", "VICTORY_LANE_UNIFORM", "VICTORY_WAVE_BARRIER_OPT", "VICTORY_WAVE_SPLIT_SLIM", "VICTORY_WAVE_SPLIT_V3", "VICTORY_FTZ_SLIM", "VICTORY_IMAGE_QUERY_NESTED", "VICTORY_INLOOP_RESOLVE_LCA", "VICTORY_FLAG_PACK", "VICTORY_ROOT_NONWRITABLE",
    "VICTORY_SAMPLER_HOIST", "VICTORY_CONST_FOLD_LATE", "VICTORY_PRIVATE_PROMOTE", "VICTORY_LATE_GVN", "VICTORY_LCA_HOIST", "VICTORY_LCA_LOAD_HOIST", "VICTORY_BRANCH_FUSE", "VICTORY_IMG_DESC_CSE", "VICTORY_CFG_SIMPLIFY",
    "VICTORY_FRAG_DEPTH_EXPORT",
    // `0`: a depth-writing pixel program gets no `DepthLess`/`DepthGreater` from `CONSERVATIVE_Z_EXPORT` (`victory_shader::depth_mode`).
    "VICTORY_CONSERVATIVE_DEPTH",
    "VICTORY_SPARSE_DIRECT",
    // `1`: buffer loads range-checked against their descriptor (`emitter/load_bounds.rs`); default on since 2026-12-13 (=0 off; +1-3 % SPIR-V).
    "VICTORY_LOAD_BOUNDS",
    // `0`: an `offen`-only access through a structured view (stamped stride > a dword) is bounded by its byte length too (`emitter/load_bounds.rs`).
    "VICTORY_BOUNDS_STRUCT_OFFEN",
    // `zero`/`vsharp`: an untagged table slot reads 0 / its raw V# instead of the table own bytes (`emitter/untagged.rs`).
    "VICTORY_UNTAGGED",
    // `0`: `s_buffer_load_*` through a table view reads past its byte length; `exact`: zero per dword (`emitter/smem_bounds.rs`).
    "VICTORY_SMEM_BOUNDS",
    "VICTORY_SMEM_WHOLE", "VICTORY_SMEM_ROWS",
    // `1`: `spirv-opt -O` over compute modules >= `VICTORY_SPIRV_OPT_MIN_KIB` (`victory_spirv_emit::opt`).
    "VICTORY_SPIRV_OPT",
    "VICTORY_SPIRV_OPT_MIN_KIB",
    // Translator switches that only the old `victory-gpu` `shader_cache` keyed: it went with the
    // host D3D12 path (9a27ef70) and these keyed nothing since, so a side setting one was served
    // the plain module and shared the plain warm (`key_audit_tests` now fails on such a gap).
    // Keyed here only while set, so the plain folder and its warm stay as they are.
    "VICTORY_ADDRESS_PHI",
    "VICTORY_REGISTER_ADDRESS",
    "VICTORY_BRANCH_UNDEFINED",
    "VICTORY_BVH_NODE_TEST",
    "VICTORY_BVH_LOAD4",
    "VICTORY_BVH_NO_HIT",
    "VICTORY_BVH_RAY_QUERY",
    "VICTORY_RAYTRACING",
    "VICTORY_F16",
    "VICTORY_GROUP_SYNC",
    "VICTORY_MACHINE_BUDGET",
    "VICTORY_MESH_BUDGET",
    "VICTORY_MESH_FALLBACK",
    "VICTORY_NESTED_ONLY",
    "VICTORY_RAW_VIEWS",
    "VICTORY_SHADER_OPT",
    "VICTORY_VIEW_HEAP_LIMIT",
    // `1`: every constant-lane SGPR spill slot is a function variable (`emitter/spill_lanes.rs`).
    "VICTORY_SPILL_LANES",
    "VICTORY_SPILL_MOVREL",
    // `1`: the pointer guard admits through the page directory (`emitter/ptr_pagedir.rs`).
    "VICTORY_PTR_PAGEDIR",
    // Read by the translator (`victory_shader::emit`, `driver.rs`, `machine.rs`, `flow.rs`,
    // `bvh_node.rs`) and change what it emits, but were not keyed: a process with one set wrote
    // its modules into the plain folder, and every later run and warm loaded them.
    "VICTORY_EARLY_DEPTH",
    // `victory translate`'s `set_view_heap_limit` / `set_host_rdna` come from these.
    "VICTORY_VIEW_LIMIT",
    "VICTORY_HOST_RDNA",
    "VICTORY_SAMPLED_MARKS",
    // The node test is the miss unless one of the builder switches binds the BVH builder
    // (`victory_shader::bvh_miss`); `probe_suffix` keys the answer, not these values.
    "VICTORY_BVH_MISS",
    "VICTORY_BVH_BUILDER",
    "VICTORY_BINARY_SHADERS",
    // `psv`: colour exports numbered by the PSV0 targets, not CB_SHADER_MASK (`io::targets`).
    "VICTORY_MRT_RULE",
    // `0`: ds_swizzle/ds_bpermute read inactive source lanes as they are, not 0 (`lds.rs`).
    "VICTORY_SWIZZLE_EXEC",
    // `0`: built root descriptors step by the access size (`built_stride.rs`).
    "VICTORY_BUILT_STRIDE",
    // `0`: `v_cndmask_b32` on a constant SGPR mask tests the word, not the lane's bit (`literal_mask.rs`).
    "VICTORY_LITERAL_MASK",
    "VICTORY_MASK_LANE_BITS",
    "VICTORY_MASK_HALVES",
    "VICTORY_UNSET_VGPR",
    "VICTORY_MASK_LANE_BITS_QUAD",
    "VICTORY_SAVEEXEC_EXEC",
    "VICTORY_WRITELANE_NO_EXEC",
    "VICTORY_STALE_LANES",
    // `0`: V# dword 2 / T# words 1..=5 from a table slot are memory's, not count / shape (`counted_views.rs`, `tsharp.rs`).
    "VICTORY_COUNTED_VIEWS", "VICTORY_TSHARP_FIELDS",
    // `1`: proven `s_buffer_load_dwordx8` constants (f32, table index) are not rewritten as T#s (`tsharp_reads.rs`).
    "VICTORY_TSHARP_CONSTANTS",
    // `0`: no per-program GFX10 code replacements (`victory_shader::code_patch`); `all`: also the opt-in ones.
    "VICTORY_CODE_PATCH",
    // Default on, `0` off: water's temporal resolve takes no radiance of invalid rays (`code_patch/water_reject.rs`).
    "VICTORY_WATER_REJECT",
    // An output of another aspect than 16:9 writes a width into the TAA resolve (`code_patch/taa_width.rs`; keyed by
    // that width: a 16:9 run's key does not move). `VICTORY_TAA_WIDTH=0`: the title's.
    "VICTORY_OUTPUT", "VICTORY_TAA_WIDTH",
    // `1`: the 4x3 depth pyramid reads all 12 texels of a tile (`code_patch/pyramid_4x3.rs`).
    "VICTORY_PYRAMID_4X3",
    // `0`: v_rcp_f32 is the plain division even where a rounding reads it (`rcp_round.rs`).
    "VICTORY_RCP_ROUND",
    // `0`: v_mad_f32/madak/madmk/mad_legacy are fused (`Fma`), not product rounded then add (`emitter/mad_unfused.rs`).
    "VICTORY_MAD_UNFUSED",
    // `0`: v_cvt_rpi_i32_f32 rounds half to even, not `floor(x + 0.5)` (`emitter/trans.rs`).
    "VICTORY_CVT_RPI",
    // `0`: a `pack2` output's second row is `row + 1`, not the one `PSV0` leaves unnamed (`victory_shader::pack2`).
    "VICTORY_PACK2_PSV_ROW",
    // `0`: the high halves of a `pack2` row go to its second row, not to a private `Location`.
    "VICTORY_PACK2_CHANNELS",
    // `0`: 16-bit results always round to nearest even, whatever `MODE` the program set (`emitter/round16.rs`).
    "VICTORY_MODE_ROUND",
    // `1`: a load through a table view past its stamped byte length reads 0 (`emitter/memory_guard.rs`).
    "VICTORY_VIEW_BOUNDED_LOADS",
    // `1`: accesses through a stamped view or a root parameter check one inline bound, no guard call (`emitter/view_direct.rs`).
    "VICTORY_VIEW_DIRECT",
    // `1`: stamped title addresses are translated through the host page table (`emitter/title_addr.rs`).
    "VICTORY_TITLE_ADDR",
    "VICTORY_SOFFSET_RANGE",
    // `0`: a load through a root-parameter table resolves it by loaded address, not by slot (`emitter/load_bounds.rs`).
    "VICTORY_BOUNDS_ROOT",
    // `1`: a by-slot descriptor resolve checks its table slot against the table's reach, one hoistable call per slot (`emitter/table_reach.rs`).
    "VICTORY_TABLE_REACH",
    // `1`: opt-in compute SPIR-V optimizations (`emitter/compute_opt.rs`).
    "VICTORY_COMPUTE_OPT",
    // `1`: guarded `_root` resolves of sibling arms hoisted onto their dominator (`emitter/compute_opt.rs`).
    "VICTORY_RESOLVE_SPECULATE",
    // `1`: buffer guard / range-check coalescing (`emitter/guard_coalesce.rs`).
    "VICTORY_GUARD_COALESCE",
    // `1`: hoist duplicate `ptr_check_root_reach`, reuse flattened resolve ops across groups, and clean up post-batch (`emitter/resolve_hoist.rs`).
    "VICTORY_RESOLVE_HOIST",
    // `1`: mesh_sync forwarding, uncapped LCA hoist, non-speculative pure LICM, and branch sinking (`emitter/mesh_opt.rs`).
    "VICTORY_MESH_OPT",
    // `1`: nonneg SMax/UMin fold, read-only SB/PSB/AC/UMulExtended GVN+LCA, and mark-and-sweep DCE (`emitter/mesh_opt_v2.rs`).
    "VICTORY_MESH_OPT_V2",
    // `1`: const dedup/fold, nonneg SMax/UMin, scalar Function-var fwd+DSE, scoped SB/PSB GVN, zero-redir PSB hoist (`emitter/cull_mesh_slim.rs`).
    "VICTORY_CULL_MESH_SLIM",
    // `1`: late private_promote, u64 cmp narrowing, Select(c,v,0) canon, same-block align mask & UMulExtended.lo reuse, FP nonneg/half cleanups, live-gated loop-body invariant preheader hoist (`emitter/compute_slim_v2.rs`).
    "VICTORY_COMPUTE_SLIM_V2",
    // `1`: PBR/ScreenProbes/TAA exact algebraic folds, sign-bit finiteness, NR legacy-mul, FAbs drop, and pressure-gated GVN (`emitter/pbr_slim.rs`).
    "VICTORY_PBR_SLIM",
    // `1`: shadowmask/BVH-skinning exact bperm/med3/nonneg-SMax/fclamp folds, same-block ballot/broadcastFirst CSE, Function-local fwd/DSE, and local pure GVN (`emitter/rt_shadow_slim.rs`).
    "VICTORY_RT_SHADOW_SLIM",
    // `1`: shadowmask struct-OpPhi SROA, const-composite folding, PSB vector load narrowing, cross-block Function-var DSE+fwd, and exact boolean factoring (`emitter/shadowmask_loop_opt.rs`).
    "VICTORY_SHADOWMASK_LOOP_OPT",
    // `1`: ray-query & GI pass: hit-diamond collapse, single-arm diamond fusion, mutation-checked OpRayQueryGet* CSE, cap-break merge, IMul/UMul pairing, shared LogicalAnd tail factoring, and RT-aware pure DCE (`emitter/rt_gi_slim.rs`).
    "VICTORY_RT_GI_SLIM",
    // `1`: RTGI/lighting hot-loop pass: exact algebraic folds, pressure-gated loop-invariant hoisting, dominator-tree GVN + OpAccessChain/ConvertUToPtr CSE, and sound read-only PSB load CSE (`emitter/rtgi_loop_slim.rs`).
    "VICTORY_RTGI_LOOP_SLIM",
    // `1`: scattering/transmittance compute pass: exact algebraic folds + Function-local fwd/DSE, same-condition diamond fusion, both-arms hoisting, OpImageQuery* OpPhi reuse, GVN + UC descriptor/PSB load CSE, and pressure-gated LICM (`emitter/scattering_slim.rs`).
    "VICTORY_SCATTERING_SLIM",
    // `1`: Compute+Pixel tiled lighting & TAA pass: wave64-on-wave32 barrier batching/reuse, wave-base folding, cross-block Function-var DSE+fwd, read-only call/image CSE, and NoContraction-safe FP folds (`emitter/tiled_taa_slim.rs`).
    "VICTORY_TILED_TAA_SLIM",
    // `1`: 4K Pixel shader pass: cross-block Function-var liveness DSE+fwd, interproc read-only call/desc/image/load CSE, nonneg SMax/UMin/Select/Extract/Bitcast folds, and NoContraction-safe FP/legacy_mul folds (`emitter/pixel_4k_slim.rs`).
    "VICTORY_PIXEL_4K_SLIM",
    // `1`: interproc nonneg SMax/UMin, sel-sub-smax reuse, bitcast collapse, nested Select/FAbs/guard-range folds, and sibling LCA hoist (`emitter/mesh_gbuf_4k_slim.rs`).
    "VICTORY_MESH_GBUF_4K_SLIM",
    // `1`: BVH skinning bit-cascade collapse, duplicate waterfall descriptor-resolve hoisting/unwrap, typed_st ncomp gating, SMax-Select pushdown/CSE, and Function-local fwd/DSE (`emitter/bvh_skin_slim.rs`).
    "VICTORY_BVH_SKIN_SLIM",
    // `1`: skinning compute pass: cross-block Function-var fwd/DSE, R8/R16_UINT typed_st fast-path & typed_enc OpSwitch, bitcast-aware waterfall hoisting, cascade collapse, exact FP/SMax/GVN (`emitter/skinning_slim.rs`).
    "VICTORY_SKINNING_SLIM",
    // `1`: smh_sim hair physics monotone bool mask-tree factoring, exact NaN-preserving clamp collapse, PackHalf2x16 pair merge, exact FLT_MIN test elimination, scalar Function-var fwd/diamond-phi/liveness-DSE, dominated unsigned bounds & LICM, and pure GVN (`emitter/hair_sim_slim.rs`).
    "VICTORY_HAIR_SIM_SLIM",
    // `1`: ScreenProbes raybin/gather/resolve loop unswitching, descriptor/invariant hoisting, exact FP/int/select folds, immutable UC/NW-SB/PSB load CSE, and pure GVN (`emitter/screenprobes_slim.rs`).
    "VICTORY_SCREENPROBES_SLIM",
    // `1`: indirect_light_probes compute pass (`emitter/probes_slim.rs`).
    "VICTORY_PROBES_SLIM",
    // `1`: scattering/volumetrics Round 2 compute pass (`emitter/volumetrics_v2.rs`).
    "VICTORY_VOLUMETRICS_V2",
    // `1`: smh_sim hair physics & HairIB Round 2 compute pass (`emitter/hair_v2.rs`).
    "VICTORY_HAIR_V2",
    // `1`: CS_RaytracingResolve, FinalGather, ShadowMask & TAA2 compute pass (`emitter/rt_resolve_slim.rs`).
    "VICTORY_RT_RESOLVE_SLIM",
    // `1`: 4K Pixel/PBR Round 2 pass (`emitter/pixel_pbr_v2.rs`).
    "VICTORY_PIXEL_PBR_V2",
    // `1`: lightweight Compute/Pixel/Mesh tail slimming pass (`emitter/tail_slim.rs`).
    "VICTORY_TAIL_SLIM",
    // `1`: tiled lighting & DoF compute slimming pass (`emitter/tiled_dof_slim.rs`).
    "VICTORY_TILED_DOF_SLIM",
    // `1`: enable Vulkan ray-query + position-fetch reflections (`0f82c700`).
    "VICTORY_RT_REFLECTIONS_V2",
    // `0`: disable `VK_KHR_ray_tracing_position_fetch` cuts in `rt_sites/cut/listed.rs`.
    "VICTORY_RAY_QUERY_POSITION_FETCH",
    // `1`: pressure-driven sinking and split-range rematerialization for Mesh shaders (`emitter/reg_sink_mesh.rs`).
    "VICTORY_REG_SINK_MESH",
    // `1`: compute register-pressure sinking, constant composite folding, and pure rematerialization (`emitter/reg_sink_compute.rs`).
    "VICTORY_REG_SINK_COMPUTE",
];

/// Cached SPIR-V module + interface metadata needed to build a Vulkan pipeline.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct CachedSpirv {
    pub spirv: Vec<u8>,
    pub vertex_inputs: Vec<(u32, u8)>,
    pub vertex_outputs: Vec<u32>,
    /// `Translation::mesh_pull`: the compute form of a mesh program (empty otherwise).
    pub mesh_pull: Vec<u32>,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
}

/// Serializes `value` with `rkyv` and compresses with `zstd` (level 3).
pub fn encode_zstd<T>(value: &T) -> Result<Vec<u8>, String>
where
    T: for<'a> Serialize<
        rkyv::api::high::HighSerializer<
            rkyv::util::AlignedVec,
            rkyv::ser::allocator::ArenaHandle<'a>,
            rkyv::rancor::Error,
        >,
    >,
{
    let raw =
        rkyv::to_bytes::<rkyv::rancor::Error>(value).map_err(|e| format!("rkyv serialize: {e}"))?;
    zstd::encode_all(raw.as_slice(), 3).map_err(|e| format!("zstd encode: {e}"))
}

/// Decompresses `zstd` bytes and validates + deserializes `T` via `rkyv`.
pub fn decode_zstd<T>(compressed: &[u8]) -> Result<T, String>
where
    T: Archive,
    T::Archived: for<'a> rkyv::bytecheck::CheckBytes<rkyv::api::high::HighValidator<'a, rkyv::rancor::Error>>
        + Deserialize<T, rkyv::api::high::HighDeserializer<rkyv::rancor::Error>>,
{
    let raw = zstd::decode_all(compressed).map_err(|e| format!("zstd decode: {e}"))?;
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(raw.len());
    aligned.extend_from_slice(&raw);
    drop(raw);
    rkyv::from_bytes::<T, rkyv::rancor::Error>(&aligned)
        .map_err(|e| format!("rkyv deserialize: {e}"))
}

/// Subdirectory name under `<cache>/` for the SPIR-V cache.
///
/// Hosts whose waves are narrower than the console's 64 lanes (e.g. 32 on
/// NVIDIA) get their own `-w<lanes>` folder so stale 64-lane translations are
/// never served to a 32-lane device.
fn spirv_cache_subdir(base_hash: &str, host_max_wave: u32, probes: &str) -> String {
    let wave = if host_max_wave > 0 && host_max_wave < 64 {
        format!("-w{host_max_wave}")
    } else {
        String::new()
    };
    format!("spirv-{base_hash}{wave}{}{probes}", form_suffix())
}

/// Modules of another form (mesh as compute, f16 in f32) never meet a plain run's. These are
/// also forced by the device (no mesh shaders, no shaderFloat16), not only by env, so they are
/// named here rather than through `PROBE_VARS`.
fn form_suffix() -> String {
    let mut s = String::new();
    if victory_shader::emit::mesh_fallback() {
        s.push_str("-mf");
    }
    if victory_shader::emit::f16_f32() {
        s.push_str("-f16");
    }
    s.push_str(&victory_shader::float_mode::key_suffix()); // the device's float controls
    s.push_str(&victory_shader::spv_features::key_suffix()); // maximal reconvergence, quad control, compute derivatives
    s.push_str(victory_shader::interlock::key_suffix()); // POPS programs made with the fragment shader interlock
    s
}

pub(crate) fn form_suffix_pub() -> String {
    form_suffix()
}

/// `-p<16 hex>` naming the set translation switches (`PROBE_VARS`, name and value), or ""
/// when none is set: a plain run keeps its folder, each distinct setting gets its own.
pub(crate) fn probe_suffix(get: impl Fn(&str) -> Option<String>) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut any = false;
    for k in PROBE_VARS {
        // The BVH switches key the node test's answer, not their values (`bvh_miss::key_value`).
        let Some(v) = victory_shader::bvh_miss::key_value(k, &get).filter(|v| !v.is_empty()) else {
            continue;
        };
        any = true;
        for b in k.bytes().chain(*b"=").chain(v.bytes()).chain([0]) {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    if any { format!("-p{h:016x}") } else { String::new() }
}

fn env_probe_suffix() -> String {
    let scoped = scoped_probe().is_some();
    probe_suffix(|k| if scoped && SCOPED_VARS.contains(&k) { None } else { std::env::var(k).ok() })
}

/// The fragment probes `VICTORY_FRAGMENT_TEST_ONLY` confines to the programs it names.
const SCOPED_VARS: &[&str] = &["VICTORY_FRAGMENT_TEST", "VICTORY_FRAGMENT_TEST_ONLY", "VICTORY_FRAGMENT_PROBE"];

/// The programs a fragment probe is confined to, when `VICTORY_FRAGMENT_TEST_ONLY` names some
/// and no unscoped probe is set: only those bypass the cache, every other program is served
/// from (and saved to) the plain folder, so a probe run loads the world at its warm speed
/// instead of retranslating every program at first bind.
fn scoped_probe() -> Option<&'static [String]> {
    static LIST: OnceLock<Option<Vec<String>>> = OnceLock::new();
    LIST.get_or_init(|| {
        let set = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let list: Vec<String> = set("VICTORY_FRAGMENT_TEST_ONLY")?
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        let unscoped = DEBUG_PROBES.iter().any(|k| !SCOPED_VARS.contains(k) && set(k).is_some());
        (!list.is_empty() && !unscoped).then_some(list)
    })
    .as_deref()
}

/// Whether `hash` is a program a scoped probe changes, so the cache must not serve or keep it.
fn probed(hash: &str) -> bool {
    scoped_probe().is_some_and(|l| l.iter().any(|h| hash.starts_with(h.as_str())))
}

pub(crate) fn probed_hash(hash: &str) -> bool {
    probed(hash)
}

pub(crate) fn unscoped_probe_active() -> bool {
    scoped_probe().is_none()
        && DEBUG_PROBES.iter().any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
}

/// The cache folder under the settings `get` answers (`variant_cache`: an in-run A/B reads another setting's).
pub(crate) fn dir_under(get: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if std::env::var_os("VICTORY_SPIRV_CACHE").is_some_and(|v| v == "0") || DEBUG_PROBES.iter().any(|k| get(k).is_some_and(|v| !v.is_empty())) {
        return None;
    }
    let probes = probe_suffix(|k| get(k));
    if let Some(custom) = std::env::var_os("VICTORY_SPIRV_CACHE_DIR").filter(|c| !c.is_empty()) {
        let custom = PathBuf::from(custom);
        return Some(if probes.is_empty() { custom } else { custom.join(probes.trim_start_matches('-')) });
    }
    let cfg = victory_core::Config::load().ok()?;
    let sub = spirv_cache_subdir(TRANSLATOR_HASH, victory_shader::emit::host_max_wave(), &probes);
    cfg.cache_subdir(&sub).ok()
}

/// Resolves the on-disk SPIR-V cache directory, or `None` when disabled/probed.
pub fn spirv_cache_dir() -> Option<PathBuf> {
    enum Base {
        Disabled,
        Custom(PathBuf),
        Config(victory_core::Config),
    }
    static BASE: OnceLock<Base> = OnceLock::new();
    let base = BASE.get_or_init(|| {
        if std::env::var_os("VICTORY_SPIRV_CACHE").is_some_and(|v| v == "0") {
            return Base::Disabled;
        }
        if scoped_probe().is_none()
            && DEBUG_PROBES
                .iter()
                .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
        {
            return Base::Disabled;
        }
        if let Some(custom) = std::env::var_os("VICTORY_SPIRV_CACHE_DIR")
            && !custom.is_empty()
        {
            let probes = env_probe_suffix();
            let dir = if probes.is_empty() {
                PathBuf::from(custom)
            } else {
                PathBuf::from(custom).join(probes.trim_start_matches('-'))
            };
            let _ = std::fs::create_dir_all(&dir);
            return Base::Custom(dir);
        }
        match victory_core::Config::load() {
            Ok(cfg) => Base::Config(cfg),
            Err(_) => Base::Disabled,
        }
    });
    match base {
        Base::Disabled => None,
        Base::Custom(dir) => Some(dir.clone()),
        Base::Config(cfg) => {
            // One folder per translator build (`build.rs`) and host wave width:
            // a 64-lane module must not be served to a 32-lane device.
            let sub = spirv_cache_subdir(
                env!("VICTORY_TRANSLATOR_HASH"),
                victory_shader::emit::host_max_wave(),
                &env_probe_suffix(),
            );
            let dir = cfg.cache_subdir(&sub).ok()?;
            let _ = std::fs::create_dir_all(&dir);
            static PRUNE: std::sync::Once = std::sync::Once::new();
            PRUNE.call_once(|| {
                // Once per process: which folder this run's modules come from (`victory-soak --tax`).
                tracing::info!(dir = %dir.display(), "the SPIR-V cache of this translator build");
                crate::cache_prune::spawn(cfg.cache_dir.clone(), env!("VICTORY_TRANSLATOR_HASH"));
            });
            Some(dir)
        }
    }
}

fn entry_path(dir: &std::path::Path, hash: &str) -> PathBuf {
    let prefix = hash.get(..2).unwrap_or("00");
    dir.join(prefix).join(format!("{hash}.zst"))
}

pub(crate) fn entry_path_in(dir: &std::path::Path, hash: &str) -> PathBuf {
    entry_path(dir, hash)
}

/// Fast existence check for a cached SPIR-V entry (checks `shaders.pack` via
/// O(log N) binary search, then `<prefix>/<hash>.zst` via `exists()`).
pub fn is_cached(hash: &str) -> bool {
    let Some(dir) = spirv_cache_dir() else {
        return false;
    };
    crate::packfile::contains(&dir, hash) || entry_path(&dir, hash).exists()
}

/// The size of the entry file of `hash`; 0 without one.
pub fn entry_bytes(hash: &str) -> u64 {
    spirv_cache_dir().and_then(|dir| std::fs::metadata(entry_path(&dir, hash)).ok()).map_or(0, |m| m.len())
}

/// Loads a cached SPIR-V entry by hex `hash`, if present and valid.
/// Checks the O8 single `mmap` packfile (`shaders.pack`) first, falling back
/// to per-file `<prefix>/<hash>.zst`.
pub fn load_spirv(hash: &str) -> Option<CachedSpirv> {
    if probed(hash) {
        return None;
    }
    load_in(&spirv_cache_dir()?, hash)
}

/// [`load_spirv`] from a named folder.
pub(crate) fn load_in(dir: &std::path::Path, hash: &str) -> Option<CachedSpirv> {
    if let Some(bytes) = crate::packfile::load_bytes(dir, hash)
        && let Ok(entry) = decode_zstd(&bytes)
    {
        return Some(entry);
    }
    let bytes = {
        use std::io::Read as _;
        let mut file = std::fs::File::open(entry_path(dir, hash)).ok()?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).ok()?;
        victory_core::pagecache::drop_file_later(file, bytes.len() as u64);
        bytes
    };
    decode_zstd(&bytes).ok()
}

/// Saves a translated SPIR-V entry atomically (`tmp` + rename).
pub fn save_spirv(hash: &str, entry: &CachedSpirv) {
    if probed(hash) {
        return;
    }
    let Some(dir) = spirv_cache_dir() else {
        return;
    };
    save_in(&dir, hash, entry);
}

pub(crate) fn save_in(dir: &std::path::Path, hash: &str, entry: &CachedSpirv) {
    let path = entry_path(dir, hash);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let Ok(bytes) = encode_zstd(entry) else {
        return;
    };
    let tmp = path.with_extension(format!("zst.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

pub(crate) fn cached_from_translation(t: victory_spirv_emit::Translation) -> CachedSpirv {
    CachedSpirv {
        spirv: t.spirv,
        vertex_inputs: t.vertex_inputs,
        vertex_outputs: t.vertex_outputs,
        mesh_pull: t.mesh_pull,
        root_cbvs: t.root_cbvs,
        root_srvs: t.root_srvs,
    }
}

pub(crate) fn maybe_dump_spirv(hash: &str, spirv: &[u8]) {
    if let Some(dir) = std::env::var_os("VICTORY_TRANSLATION_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(format!("{hash}.spv")), spirv);
    }
}

/// The hash of every translation in this translator's cache, sorted (what
/// `victory precompile` makes pipeline parts from). Empty when the cache is
/// off or not there yet.
pub fn cached_hashes() -> Vec<String> {
    let Some(dir) = spirv_cache_dir() else {
        return Vec::new();
    };
    let mut hashes: Vec<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|prefix| prefix.file_type().is_ok_and(|t| t.is_dir()))
        .flat_map(|prefix| {
            std::fs::read_dir(prefix.path())
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
        })
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()?
                .strip_suffix(".zst")
                .map(str::to_owned)
        })
        .collect();
    hashes.sort_unstable();
    hashes
}

/// The execution model of `spirv`'s first entry point (`OpEntryPoint`): 0
/// vertex, 3 geometry, 4 fragment, 5 compute. `None` when it has none.
pub fn execution_model(spirv: &[u8]) -> Option<u32> {
    const OP_ENTRY_POINT: u32 = 15;
    let words: Vec<u32> = spirv
        .as_chunks::<4>().0.iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut at = 5; // the header
    while let Some(&first) = words.get(at) {
        let (count, opcode) = ((first >> 16) as usize, first & 0xffff);
        if opcode == OP_ENTRY_POINT {
            return words.get(at + 1).copied();
        }
        if count == 0 {
            return None;
        }
        at += count;
    }
    None
}

/// Runs one translation with its program named; a panic inside it becomes
/// `Error::Panicked("<message>")` (a refusal) instead of killing the calling
/// worker thread, which left warms and compile lanes waiting on a dead worker
/// (b25: a 5 h hang). `VICTORY_TRANSLATE_PANIC=1` lets the panic through (old).
pub fn translate_guarded<T>(
    program: &str,
    f: impl FnOnce() -> Result<T, victory_spirv_emit::Error>,
) -> Result<T, victory_spirv_emit::Error> {
    let run = || victory_shader::emit::with_program(program, f);
    if std::env::var_os("VICTORY_TRANSLATE_PANIC").is_some_and(|v| v != "0") {
        return run();
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic".to_owned());
            tracing::warn!(program, %msg, "translator panic: the shader is refused");
            Err(victory_spirv_emit::Error::Panicked(msg))
        }
    }
}

/// Returns `(entry, cache_hit)` for `container`: loads from `fast_cache` (using the two-stage
/// `stage_cache` when enabled) if present, otherwise translates and saves.
pub fn translate_or_cached(
    hash: &str,
    container: &[u8],
) -> Result<(CachedSpirv, bool), victory_spirv_emit::Error> {
    if let Some(res) = stage_cache::translate_or_cached_staged(hash, container) {
        return res;
    }
    if let Some(hit) = load_spirv(hash) {
        return Ok((hit, true));
    }
    let began = std::time::Instant::now();
    let result = translate_guarded(&hash[..hash.len().min(16)], || victory_spirv_emit::translate(container));
    tracing::info!(hash, translate_ms = began.elapsed().as_secs_f64() * 1e3,
        spirv_bytes = result.as_ref().map_or(0, |t| t.spirv.len()), ok = result.is_ok(), "shader translation time");
    let entry = cached_from_translation(result?);
    maybe_dump_spirv(hash, &entry.spirv);
    save_spirv(hash, &entry);
    Ok((entry, false))
}

/// Precompiles one raw shader container into `fast_cache` (used by `victory precompile`).
pub fn precompile_container(container: &[u8]) -> Result<bool, String> {
    let (_, hit) = precompile_container_entry(container)?;
    Ok(hit)
}

/// Precompiles one raw shader container into `fast_cache`, returning `(entry_path, cache_hit)`.
///
/// Used by both `victory precompile` and `cargo xtask shaders` so both warm the
/// exact `<cache>/spirv-<translator>/<prefix>/<hash>.zst` store the runtime reads.
pub fn precompile_container_entry(container: &[u8]) -> Result<(Option<PathBuf>, bool), String> {
    let hash = victory_core::hash::hash(container).to_hex()[..16].to_owned();
    let (_, hit) = translate_or_cached(&hash, container).map_err(|e| {
        // The registered path for a packed container, so this is where most
        // refusals are counted -- and the one place that still holds the
        // container, so the refusal can be filed under the title's name for
        // the effect as well as under the instruction (`gaps::effect`).
        let why = e.to_string();
        crate::gaps::effect(crate::names::effect_of(container), &why);
        why
    })?;
    let path = stage_cache::final_dir_for_container(container)
        .or_else(spirv_cache_dir)
        .map(|dir| entry_path(&dir, &hash));
    Ok((path, hit))
}

#[cfg(test)]
mod panic_tests {
    use super::*;

    #[test]
    fn a_panicking_translation_is_a_refusal_not_a_dead_thread() {
        let r: Result<(), _> = translate_guarded("abc", || panic!("index out of bounds: the len is 39 but the index is 58"));
        let why = r.unwrap_err().to_string();
        assert!(why.starts_with("translator panic: index out of bounds"), "{why}");
        assert_eq!(translate_guarded("abd", || Ok(7)).unwrap(), 7, "the thread goes on");
    }

    #[test]
    fn the_program_name_is_cleared_after_a_panic() {
        let _ = translate_guarded::<()>("deadbeef", || panic!("x"));
        assert_eq!(victory_shader::emit::program(), "");
    }
}

#[cfg(test)]
#[path = "fast_cache_keys_tests.rs"]
mod keys_tests;

#[cfg(test)]
#[path = "tests_stage_cache.rs"]
mod tests_stage_cache;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_cached_spirv_rkyv_zstd() {
        let orig = CachedSpirv {
            spirv: vec![0x03, 0x02, 0x23, 0x07, 0, 0, 1, 0],
            vertex_inputs: vec![(0, 4), (1, 4), (2, 2)],
            vertex_outputs: vec![0, 1, 2, 3],
            mesh_pull: Vec::new(),
            root_cbvs: vec![0],
            root_srvs: vec![],
        };
        let bytes = encode_zstd(&orig).expect("encode");
        let got: CachedSpirv = decode_zstd(&bytes).expect("decode");
        assert_eq!(got, orig);
    }

    #[test]
    fn the_entry_point_names_the_stage() {
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        // Header, OpCapability Shader (2 words), OpEntryPoint Fragment %1 "m".
        let fragment =
            words(&[0x0723_0203, 0x10000, 0, 2, 0, 0x0002_0011, 1, 0x0004_000f, 4, 1, 0x6d]);
        assert_eq!(execution_model(&fragment), Some(4));
        assert_eq!(
            execution_model(&words(&[0x0723_0203, 0x10000, 0, 2, 0, 0x0002_0011, 1])),
            None
        );
        // A zero word count ends the walk rather than looping.
        assert_eq!(
            execution_model(&words(&[0x0723_0203, 0x10000, 0, 2, 0, 0])),
            None
        );
    }

    #[test]
    fn spirv_cache_subdir_isolates_narrow_host_waves() {
        assert_eq!(spirv_cache_subdir("abcd", 0, ""), "spirv-abcd");
        assert_eq!(spirv_cache_subdir("abcd", 64, ""), "spirv-abcd");
        assert_eq!(spirv_cache_subdir("abcd", 32, ""), "spirv-abcd-w32");
        assert_eq!(spirv_cache_subdir("abcd", 32, "-p1"), "spirv-abcd-w32-p1");
    }

    #[test]
    fn translation_switches_key_the_folder_instead_of_disabling_it() {
        let none = probe_suffix(|_| None);
        assert_eq!(none, "", "a plain run keeps its folder");
        let empty = probe_suffix(|_| Some(String::new()));
        assert_eq!(empty, "", "an empty value counts as unset");
        let lds = probe_suffix(|k| (k == "VICTORY_LDS_EXACT").then(|| "1".into()));
        let lds0 = probe_suffix(|k| (k == "VICTORY_LDS_EXACT").then(|| "0".into()));
        let gvn = probe_suffix(|k| (k == "VICTORY_GVN_ROOT").then(|| "1".into()));
        let both = probe_suffix(|k| {
            matches!(k, "VICTORY_LDS_EXACT" | "VICTORY_GVN_ROOT").then(|| "1".into())
        });
        for s in [&lds, &lds0, &gvn, &both] {
            assert!(s.starts_with("-p") && s.len() == 18, "{s}");
        }
        let all = [&lds, &lds0, &gvn, &both];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b, "distinct settings must not share a folder");
            }
        }
        assert_eq!(lds, probe_suffix(|k| (k == "VICTORY_LDS_EXACT").then(|| "1".into())));
    }
}
