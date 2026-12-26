//! `archdiff`: run every shader of the title's archive twice, once as native
//! GFX10 on the reference semantics (`victory-isa-ref`) and once as the
//! translated SPIR-V on the CPU simulator, over the same seeded inputs and the
//! same fake memory, and compare what each leaves behind.
//!
//! Test-only (the simulator is). `ARCHDIFF_FILTER=<name substring>` and
//! `ARCHDIFF_LIMIT=<n>` select programs; see `tests.rs`.

pub(super) mod archive;
mod float_env;
mod tests_float_mode;
mod tests_vodka_semantics;
mod fake;
mod fake_flat;
mod knobs;
mod mesh;
mod native;
mod native_atomic;
mod native_bvh;
mod native_carry;
mod native_lds;
mod native_mem;
mod native_typed;
mod native_cube;
mod native_src;
mod native_wave;
mod native_dpp;
mod native_exec;
mod native_half;
mod wg;
mod wg_images;
mod wg_ab;
mod tests_wg;
mod tests_ped_hex;
mod tests_smh_mask;
mod tests_wg_fold;
#[cfg(test)]
mod tests_wg_fold_subgroup;
mod tests_cost;
mod tests_xchg_census;
mod tests_rfl;
#[cfg(test)]
mod tests_view_census;
mod tests_view_sweep;
mod tests_rotate;
mod tests_machine_why;
mod tests_mesh_compute;
mod tests_sweep;
mod tests_reference;
mod tests_ref_cover;
mod tests_ref_cover_cmp;
mod tests_ref_modifiers;
mod tests_ref_more;
mod tests_hazard;
mod tests_ray_bins;
mod tests_ray_chain;
mod tests_exact_cost;
mod tests_exact_ab;
mod tests_wave_split;
mod tests_xchg_banks;
mod tests_cfg_ab;
pub(super) mod tests_switch_ab;
mod tests_legacy_census;
mod tests_spill;
mod tests_swizzle;
mod tests_surfaces;
mod tests_wedge;
mod tests_texbuf_archive;
mod tests_vodka;
mod tests_gather_sweep;
mod tests_lane_native;
mod tests_vodka_table;
mod dump_table;
mod tests_hang_ab;
mod tests_rt_cut;
mod tests_rt_loops;
mod tests_rt_header;
#[cfg(test)]
mod tests_rt_instance;
mod tests_heat_haze;
mod tests_hair_blur;
mod tests_hair_shadow;
mod tests_heat_haze_exec;
#[cfg(test)]
mod desc_census;
#[cfg(test)]
mod tests_desc_reuse;
mod tests_first_lane_loop;
mod tests_sgpr_uniform;
mod tests_wave_branches;
mod tests_mbcnt;
mod tests_lane_groups;
mod tests_wave_scan;
mod tests_hair_tiles;
mod tests_whole_wave;
mod tests_exact_waves;
mod undef_census;
mod scalar_census_archive;
mod whole_wave_census;
mod whole_wave_ab;
mod pixel_digest;
mod quad_kill_census;
mod tests_carry_mask;
mod mask_write_census;
mod lane_bits_census;
mod tsharp_census;
mod tsharp_excluded;
mod tests_tsharp_archdiff;
mod wave_info;
mod report;
mod run;
mod capture;
mod capture_poison;
mod capture_slots;
mod capture_ps;
mod capture_spirv;
mod capture_wg;
mod capture_skin;
mod capture_cs;
mod kept_pages;
mod capture_ref;
mod capture_ref_explain;
mod capture_gbuf;
mod capture_draws;
mod capture_order;
mod capture_skin_cs;
mod capture_miss;
mod capture_cull;
mod pagedir_proof;
mod census;
mod census_pack2;
mod census_pack2_modules;
mod census_pack2_reads;
mod tests;
mod spill_table;
mod tests_bvh_builder;
mod tests_exec_words;
mod tests_lane_auto;
mod tests_literal_mask;
mod tests_atomic;
mod tests_typed;
mod tests_int_target;
mod tests_bounds;
#[cfg(test)]
mod tests_structured_offen;
mod tests_bounded;
mod tests_cascade_oob;
mod smem_bounds_census;
mod view_accesses;
mod tests_tile_groups;
mod tests_material_masks;
mod pictures;
mod tests_code_patch;
mod tests_pyramid;
mod tests_lightatlas;
#[cfg(test)]
mod tests_mask_words;
#[cfg(test)]
mod tests_lightatlas_pre;
mod tests_readfirst_mov;
mod tests_movrel;
mod tests_switch_census;
mod tests_sampler_heap;
mod tests_untagged_probe;
mod tl_dump;
mod tl_image;
mod tl_oracle;
mod cs_oracle;
mod cs_views;
