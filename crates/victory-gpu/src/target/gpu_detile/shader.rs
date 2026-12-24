//! SPIR-V compute shader generators for P5(b) GPU texture detile (1, 2, 4, 8,
//! and 16-byte elements, contiguous or scattered 64 KiB page tables) and P9
//! GPU retile (8 and 16-byte BC blocks).
//!
//! A detile shader writes either a storage image ([`detile_spirv_bytes`]) or
//! linear rows of a buffer by device address ([`detile_to_buffer_spirv_bytes`],
//! `victory_vulkan::detile`'s buffer path).

mod address;

use victory_formats::block_view::BlockView;
use victory_spirv::builder::{Builder, ImageType};
use victory_spirv::enums::{BuiltIn, Decoration, Dim, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

use address::{Source, Types};

/// Where the shader's elements go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Detile into storage image `(0, 0)`.
    Image,
    /// Detile into rows of a buffer at a device address.
    Buffer,
    /// P9: from storage image `(0, 0)` back into tiled memory.
    Retile,
}

/// Builds the SPIR-V compute shader that detiles `elem_bytes` (`1`, `2`, `4`,
/// `8`, or `16`) elements from BDA `src_addr` (or a scattered 64 KiB page
/// table when `flags & 2 != 0`) into storage image `(0, 0)`.
pub(super) fn detile_spirv_bytes(elem_bytes: u32) -> Vec<u8> {
    build_tile_shader(elem_bytes, Kind::Image)
}

/// [`detile_spirv_bytes`] writing rows of a buffer instead: push constants add
/// the destination's device address (byte 72) and its row pitch in bytes (80).
/// For 1 and 2-byte elements an invocation builds one whole 32-bit word (no
/// 8/16-bit storage needed), so the dispatch counts words along x.
pub(super) fn detile_to_buffer_spirv_bytes(elem_bytes: u32) -> Vec<u8> {
    build_tile_shader(elem_bytes, Kind::Buffer)
}

/// Builds the SPIR-V compute shader that detiles 8-byte (`R32G32`) or 16-byte
/// (`R32G32B32A32`) BC blocks from BDA `src_addr` into storage image `(0, 0)`.
#[allow(dead_code)]
pub(crate) fn detile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view.block_bytes(), Kind::Image)
}

/// P9: Builds the inverse SPIR-V compute shader that retiles 8-byte (`R32G32`)
/// or 16-byte (`R32G32B32A32`) BC blocks from storage image `(0, 0)` back into
/// console-tiled BDA `src_addr` (destination) for GPU->CPU texture readback.
#[allow(dead_code)]
pub(crate) fn retile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view.block_bytes(), Kind::Retile)
}

fn build_tile_shader(elem_bytes: u32, kind: Kind) -> Vec<u8> {
    assert!(
        matches!(elem_bytes, 1 | 2 | 4 | 8 | 16),
        "unsupported detile element size {elem_bytes}"
    );
    assert!(
        kind != Kind::Retile || elem_bytes >= 4,
        "retile shader requires >= 4-byte elements"
    );
    let mut b = Builder::new();
    b.require_version(0x0001_0500);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    match kind {
        Kind::Retile => b.capability(Capability::StorageImageReadWithoutFormat),
        Kind::Image => b.capability(Capability::StorageImageWriteWithoutFormat),
        Kind::Buffer => {}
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

    // Push constant struct: [u64; 2] + [u32; 14] (matches PushParams, 72 bytes),
    // then for a buffer destination its address and row pitch.
    let mut pc_fields = vec![u64_, u64_];
    pc_fields.extend([u32_; 14]);
    if kind == Kind::Buffer {
        pc_fields.extend([u64_, u32_]);
    }
    let pc_struct = b.struct_of(&pc_fields);
    b.decorate(pc_struct, Decoration::Block, &[]);
    let mut off = 0u32;
    for (i, &ty) in pc_fields.iter().enumerate() {
        b.member_decorate(pc_struct, i as u32, Decoration::Offset, &[off]);
        off += if ty == u64_ { 8 } else { 4 };
    }
    let pc_var = b.variable(pc_struct, StorageClass::PushConstant, None);

    // Storage image at set 0, binding 0 (unknown format, u32 texels).
    let image = (kind != Kind::Buffer).then(|| {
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
        if kind == Kind::Retile {
            b.decorate(img_var, Decoration::NonWritable, &[]);
        } else {
            b.decorate(img_var, Decoration::NonReadable, &[]);
        }
        (img_ty, img_var)
    });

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

    // A buffer destination of narrow elements takes a word per invocation.
    let per_word = if kind == Kind::Buffer && elem_bytes < 4 { 4 / elem_bytes } else { 1 };
    let c_per_word = b.constant_u32(per_word);
    let first_x = if per_word == 1 { gx } else { b.imul(u32_, gx, c_per_word) };

    let width = load_u32(&mut b, 4);
    let height = load_u32(&mut b, 5);
    let in_x = b.ult(bool_, first_x, width);
    let in_y = b.ult(bool_, gy, height);
    let in_bounds = b.logical_and(bool_, in_x, in_y);

    let body_blk = b.reserve_label();
    let exit_blk = b.reserve_label();
    b.selection_merge(exit_blk, 0);
    b.branch_conditional(in_bounds, body_blk, exit_blk);

    b.label(body_blk.label);
    let source = Source {
        src_addr: load_u64(&mut b, 0),
        tables_addr: load_u64(&mut b, 1),
        flags: load_u32(&mut b, 2),
        elem_bytes: load_u32(&mut b, 3),
        base_off: load_u32(&mut b, 6),
        pitch: load_u32(&mut b, 7),
        bw: load_u32(&mut b, 8),
        bh: load_u32(&mut b, 9),
        block_log2: load_u32(&mut b, 10),
        tail_x: load_u32(&mut b, 11),
        tail_y: load_u32(&mut b, 12),
        pz: load_u32(&mut b, 13),
        pitch_tiles: load_u32(&mut b, 14),
        first_offset: load_u32(&mut b, 15),
    };
    let types = Types { bool_, u32_, u64_, phys_u32_ptr, phys_u64_ptr };
    // Where the invocation's output goes in a buffer: row `gy`, word or element `gx`.
    let destination = (kind == Kind::Buffer).then(|| {
        let dst = load_u64(&mut b, 16);
        let row_bytes = load_u32(&mut b, 17);
        let row = b.imul(u32_, gy, row_bytes);
        let step = b.constant_u32(elem_bytes.max(4));
        let column = b.imul(u32_, gx, step);
        let at = b.iadd(u32_, row, column);
        let at = b.uconvert(u64_, at);
        b.iadd(u64_, dst, at)
    });

    let c0 = b.constant_u32(0);
    if per_word > 1 {
        // Gather the word's elements. The last word of a row may reach past
        // `width`: those lanes read the last element again (never copied, and
        // never an address outside the texture).
        let c1 = b.constant_u32(1);
        let last = b.isub(u32_, width, c1);
        let mut word = c0;
        for i in 0..per_word {
            let ci = b.constant_u32(i);
            let x = b.iadd(u32_, first_x, ci);
            let inside = b.ult(bool_, x, width);
            let x = b.select(u32_, inside, x, last);
            let elem_addr = address::element(&mut b, &types, &source, x, gy);
            let val = address::narrow(&mut b, &types, elem_addr, elem_bytes);
            let at = b.constant_u32(i * elem_bytes * 8);
            let val = b.shift_left(u32_, val, at);
            word = b.bitwise_or(u32_, word, val);
        }
        let w_ptr = b.convert_u_to_ptr(phys_u32_ptr, destination.expect("buffer"));
        b.store_aligned(w_ptr, word, 4);
    } else {
        let elem_addr = address::element(&mut b, &types, &source, gx, gy);
        let coord = b.composite_construct(uvec2, &[gx, gy]);
        match kind {
            Kind::Retile => {
                let (img_ty, img_var) = image.expect("image");
                let img = b.load(img_ty, img_var);
                let texel = b.image_read(
                    uvec4,
                    img,
                    coord,
                    victory_spirv::builder::ImageOperands::None,
                );
                for k in 0..elem_bytes / 4 {
                    let word = b.composite_extract(u32_, texel, k);
                    let w_ptr = address::word_ptr(&mut b, &types, elem_addr, k);
                    b.store_aligned(w_ptr, word, 4);
                }
            }
            Kind::Image if elem_bytes < 4 => {
                let val = address::narrow(&mut b, &types, elem_addr, elem_bytes);
                let texel = b.composite_construct(uvec4, &[val, c0, c0, c0]);
                let (img_ty, img_var) = image.expect("image");
                let img = b.load(img_ty, img_var);
                b.image_write(img, coord, texel);
            }
            Kind::Image => {
                let mut words = [c0; 4];
                for k in 0..elem_bytes / 4 {
                    let w_ptr = address::word_ptr(&mut b, &types, elem_addr, k);
                    words[k as usize] = b.load_aligned(u32_, w_ptr, 4);
                }
                let texel = b.composite_construct(uvec4, &words);
                let (img_ty, img_var) = image.expect("image");
                let img = b.load(img_ty, img_var);
                b.image_write(img, coord, texel);
            }
            Kind::Buffer => {
                let dst = destination.expect("buffer");
                for k in 0..elem_bytes / 4 {
                    let from = address::word_ptr(&mut b, &types, elem_addr, k);
                    let word = b.load_aligned(u32_, from, 4);
                    let to = address::word_ptr(&mut b, &types, dst, k);
                    b.store_aligned(to, word, 4);
                }
            }
        }
    }
    b.branch(exit_blk);

    b.label(exit_blk.label);
    b.return_void();
    b.end_function(fn_info);

    let globals = b.globals().to_vec();
    b.entry_point(ExecutionModel::GlCompute, fn_info.id, "main", &globals);
    b.finish()
}
