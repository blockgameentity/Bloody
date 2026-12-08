//! SPIR-V compute shader generators for P5(b) GPU texture detile (1, 2, 4, 8,
//! and 16-byte elements, contiguous or scattered 64 KiB page tables) and P9
//! GPU retile (8 and 16-byte BC blocks).

use victory_formats::block_view::BlockView;
use victory_spirv::builder::{Builder, ImageType};
use victory_spirv::enums::{BuiltIn, Decoration, Dim, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

/// Builds the SPIR-V compute shader that detiles `elem_bytes` (`1`, `2`, `4`,
/// `8`, or `16`) elements from BDA `src_addr` (or a scattered 64 KiB page
/// table when `flags & 2 != 0`) into storage image `(0, 0)`.
pub(super) fn detile_spirv_bytes(elem_bytes: u32) -> Vec<u8> {
    build_tile_shader(elem_bytes, false)
}

/// Builds the SPIR-V compute shader that detiles 8-byte (`R32G32`) or 16-byte
/// (`R32G32B32A32`) BC blocks from BDA `src_addr` into storage image `(0, 0)`.
#[allow(dead_code)]
pub(crate) fn detile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view.block_bytes(), false)
}

/// P9: Builds the inverse SPIR-V compute shader that retiles 8-byte (`R32G32`)
/// or 16-byte (`R32G32B32A32`) BC blocks from storage image `(0, 0)` back into
/// console-tiled BDA `src_addr` (destination) for GPU->CPU texture readback.
#[allow(dead_code)]
pub(crate) fn retile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view.block_bytes(), true)
}

fn build_tile_shader(elem_bytes: u32, retile: bool) -> Vec<u8> {
    assert!(
        matches!(elem_bytes, 1 | 2 | 4 | 8 | 16),
        "unsupported detile element size {elem_bytes}"
    );
    assert!(
        !retile || elem_bytes >= 4,
        "retile shader requires >= 4-byte elements"
    );
    let mut b = Builder::new();
    b.require_version(0x0001_0500);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    if retile {
        b.capability(Capability::StorageImageReadWithoutFormat);
    } else {
        b.capability(Capability::StorageImageWriteWithoutFormat);
    }
    b.memory_model(
        AddressingModel::PhysicalStorageBuffer64,
        MemoryModel::Glsl450,
    );

    let void_ = b.void();
    let bool_ = b.bool();
    let u32_ = b.int(32, false);
    let u64_ = b.int(64, false);
    let uvec2 = b.vector(u32_, 2);
    let uvec3 = b.vector(u32_, 3);
    let uvec4 = b.vector(u32_, 4);

    // Push constant struct: [u64; 2] + [u32; 14] (matches PushParams, 72 bytes).
    let pc_fields = [
        u64_, u64_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_, u32_,
        u32_,
    ];
    let pc_struct = b.struct_of(&pc_fields);
    b.decorate(pc_struct, Decoration::Block, &[]);
    let mut off = 0u32;
    for (i, &ty) in pc_fields.iter().enumerate() {
        b.member_decorate(pc_struct, i as u32, Decoration::Offset, &[off]);
        off += if ty == u64_ { 8 } else { 4 };
    }
    let pc_var = b.variable(pc_struct, StorageClass::PushConstant, None);

    // Storage image at set 0, binding 0 (unknown format, u32 texels).
    let img_ty = b.image(ImageType {
        sampled: u32_,
        dim: Dim::TwoD,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled_kind: 2,
        format: 0,
    });
    let img_var = b.variable(img_ty, StorageClass::UniformConstant, None);
    b.decorate(img_var, Decoration::DescriptorSet, &[0]);
    b.decorate(img_var, Decoration::Binding, &[0]);
    if retile {
        b.decorate(img_var, Decoration::NonWritable, &[]);
    } else {
        b.decorate(img_var, Decoration::NonReadable, &[]);
    }

    let gid_var = b.variable(uvec3, StorageClass::Input, None);
    b.decorate(gid_var, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);

    let phys_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let phys_u64_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u64_);

    let fn_info = b.function("main", void_, &[], 0);
    b.execution_mode(fn_info.id, ExecutionMode::LocalSize, &[8, 8, 1]);

    let pc_u64_ptr = b.pointer(StorageClass::PushConstant, u64_);
    let pc_u32_ptr = b.pointer(StorageClass::PushConstant, u32_);
    let load_u64 = |b: &mut Builder, idx: u32| {
        let c = b.constant_u32(idx);
        let p = b.access_chain(pc_u64_ptr, pc_var, &[c]);
        b.load(u64_, p)
    };
    let load_u32 = |b: &mut Builder, idx: u32| {
        let c = b.constant_u32(idx);
        let p = b.access_chain(pc_u32_ptr, pc_var, &[c]);
        b.load(u32_, p)
    };

    let gid = b.load(uvec3, gid_var);
    let gx = b.composite_extract(u32_, gid, 0);
    let gy = b.composite_extract(u32_, gid, 1);

    let width = load_u32(&mut b, 4);
    let height = load_u32(&mut b, 5);
    let in_x = b.ult(bool_, gx, width);
    let in_y = b.ult(bool_, gy, height);
    let in_bounds = b.logical_and(bool_, in_x, in_y);

    let body_blk = b.reserve_label();
    let exit_blk = b.reserve_label();
    b.selection_merge(exit_blk, 0);
    b.branch_conditional(in_bounds, body_blk, exit_blk);

    b.label(body_blk.label);
    let src_addr = load_u64(&mut b, 0);
    let tables_addr = load_u64(&mut b, 1);
    let flags = load_u32(&mut b, 2);
    let pc_elem_bytes = load_u32(&mut b, 3);
    let base_off = load_u32(&mut b, 6);
    let pitch = load_u32(&mut b, 7);
    let bw = load_u32(&mut b, 8);
    let bh = load_u32(&mut b, 9);
    let block_log2 = load_u32(&mut b, 10);
    let tail_x = load_u32(&mut b, 11);
    let tail_y = load_u32(&mut b, 12);
    let pz = load_u32(&mut b, 13);
    let pitch_tiles = load_u32(&mut b, 14);
    let first_offset = load_u32(&mut b, 15);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c4 = b.constant_u32(4);

    // Linear byte offset: base_off + (gy * pitch + gx) * elem_bytes.
    let lin_y = b.imul(u32_, gy, pitch);
    let lin_i = b.iadd(u32_, lin_y, gx);
    let lin_b = b.imul(u32_, lin_i, pc_elem_bytes);
    let lin_off = b.iadd(u32_, base_off, lin_b);

    // Tiled byte offset (exact DetileParams::address formula).
    let tx = b.iadd(u32_, gx, tail_x);
    let ty = b.iadd(u32_, gy, tail_y);
    let tile_y = b.udiv(u32_, ty, bh);
    let tile_x = b.udiv(u32_, tx, bw);
    let row_tiles = b.imul(u32_, tile_y, pitch_tiles);
    let row_off = b.shift_left(u32_, row_tiles, block_log2);
    let col_off = b.shift_left(u32_, tile_x, block_log2);
    let rem_x = b.umod(u32_, tx, bw);
    let rem_y = b.umod(u32_, ty, bh);
    let y_idx = b.iadd(u32_, bw, rem_y);

    // Load px = tables[rem_x], py = tables[bw + rem_y].
    let px_byte = b.imul(u32_, rem_x, c4);
    let py_byte = b.imul(u32_, y_idx, c4);
    let px_u64 = b.uconvert(u64_, px_byte);
    let py_u64 = b.uconvert(u64_, py_byte);
    let px_addr = b.iadd(u64_, tables_addr, px_u64);
    let py_addr = b.iadd(u64_, tables_addr, py_u64);
    let px_ptr = b.convert_u_to_ptr(phys_u32_ptr, px_addr);
    let py_ptr = b.convert_u_to_ptr(phys_u32_ptr, py_addr);
    let px = b.load_aligned(u32_, px_ptr, 4);
    let py = b.load_aligned(u32_, py_ptr, 4);
    let pyz = b.bitwise_or(u32_, py, pz);
    let t0 = b.iadd(u32_, base_off, row_off);
    let t1 = b.iadd(u32_, t0, col_off);
    let t2 = b.iadd(u32_, t1, pyz);
    let tiled_off = b.iadd(u32_, t2, px);

    let is_lin_bit = b.bitwise_and(u32_, flags, c1);
    let is_lin = b.inotequal(bool_, is_lin_bit, c0);
    let byte_off = b.select(u32_, is_lin, lin_off, tiled_off);

    // Resolve element GPU address: contiguous (`src_addr + byte_off`) or
    // scattered 64 KiB physical page table (`flags & 2 != 0`).
    let is_scat_bit = b.bitwise_and(u32_, flags, c2);
    let is_scat = b.inotequal(bool_, is_scat_bit, c0);
    let scat_blk = b.reserve_label();
    let contig_blk = b.reserve_label();
    let addr_merge = b.reserve_label();
    b.selection_merge(addr_merge, 0);
    b.branch_conditional(is_scat, scat_blk, contig_blk);

    b.label(scat_blk.label);
    let rel = b.iadd(u32_, byte_off, first_offset);
    let c16 = b.constant_u32(16);
    let c_page_mask = b.constant_u32(0xFFFF);
    let page_idx = b.shift_right_logical(u32_, rel, c16);
    let in_page = b.bitwise_and(u32_, rel, c_page_mask);
    let page_idx64 = b.uconvert(u64_, page_idx);
    let c3_64 = b.constant_u64(3);
    let pt_off = b.shift_left(u64_, page_idx64, c3_64);
    let pt_addr = b.iadd(u64_, src_addr, pt_off);
    let pt_ptr = b.convert_u_to_ptr(phys_u64_ptr, pt_addr);
    let page_bda = b.load_aligned(u64_, pt_ptr, 8);
    let in_page64 = b.uconvert(u64_, in_page);
    let elem_addr_scat = b.iadd(u64_, page_bda, in_page64);
    b.branch(addr_merge);

    b.label(contig_blk.label);
    let byte_off64 = b.uconvert(u64_, byte_off);
    let elem_addr_contig = b.iadd(u64_, src_addr, byte_off64);
    b.branch(addr_merge);

    b.label(addr_merge.label);
    let elem_addr = b.phi(
        u64_,
        &[(elem_addr_scat, scat_blk), (elem_addr_contig, contig_blk)],
    );

    let coord = b.composite_construct(uvec2, &[gx, gy]);
    let img = b.load(img_ty, img_var);
    if retile {
        let dwords = elem_bytes / 4;
        let texel = b.image_read(
            uvec4,
            img,
            coord,
            victory_spirv::builder::ImageOperands::None,
        );
        for k in 0..dwords {
            let word = b.composite_extract(u32_, texel, k);
            let k_off = b.constant_u64(u64::from(k * 4));
            let w_addr = b.iadd(u64_, elem_addr, k_off);
            let w_ptr = b.convert_u_to_ptr(phys_u32_ptr, w_addr);
            b.store_aligned(w_ptr, word, 4);
        }
    } else if elem_bytes < 4 {
        // 1-byte (`R8_UINT`) or 2-byte (`R16_UINT`) element extracted from its
        // enclosing 4-byte aligned word (safe within page-aligned P3 ranges).
        let c_inv3_64 = b.constant_u64(!3u64);
        let aligned_addr = b.bitwise_and(u64_, elem_addr, c_inv3_64);
        let low_u32 = b.uconvert(u32_, elem_addr);
        let align_mask = b.constant_u32(if elem_bytes == 1 { 3 } else { 2 });
        let byte_in_word = b.bitwise_and(u32_, low_u32, align_mask);
        let c3 = b.constant_u32(3);
        let bit_shift = b.shift_left(u32_, byte_in_word, c3);
        let w_ptr = b.convert_u_to_ptr(phys_u32_ptr, aligned_addr);
        let word = b.load_aligned(u32_, w_ptr, 4);
        let shifted = b.shift_right_logical(u32_, word, bit_shift);
        let val_mask = b.constant_u32(if elem_bytes == 1 { 0xFF } else { 0xFFFF });
        let val = b.bitwise_and(u32_, shifted, val_mask);
        let texel = b.composite_construct(uvec4, &[val, c0, c0, c0]);
        b.image_write(img, coord, texel);
    } else {
        let dwords = elem_bytes / 4;
        let mut words = [c0; 4];
        for k in 0..dwords {
            let k_off = b.constant_u64(u64::from(k * 4));
            let w_addr = b.iadd(u64_, elem_addr, k_off);
            let w_ptr = b.convert_u_to_ptr(phys_u32_ptr, w_addr);
            words[k as usize] = b.load_aligned(u32_, w_ptr, 4);
        }
        let texel = b.composite_construct(uvec4, &words);
        b.image_write(img, coord, texel);
    }
    b.branch(exit_blk);

    b.label(exit_blk.label);
    b.return_void();
    b.end_function(fn_info);

    let globals = b.globals().to_vec();
    b.entry_point(ExecutionModel::GlCompute, fn_info.id, "main", &globals);
    b.finish()
}
