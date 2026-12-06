//! P5(b) GPU texture detile compute shader (`VICTORY_TEX_GPU_DETILE`).
//!
//! Emits a Vulkan 1.4 SPIR-V compute shader via `victory_spirv::Builder` that
//! reads tiled BC blocks directly from a 64-bit `PhysicalStorageBuffer` device
//! address (title memory imported via P3) using `DetileParams` + pattern tables
//! and writes directly into a `BLOCK_TEXEL_VIEW_COMPATIBLE` storage image
//! (`R32G32_UINT` for 8-byte BC1/BC4 blocks, `R32G32B32A32_UINT` for 16-byte
//! BC2/BC3/BC5/BC6H/BC7 blocks — verified on card by Gate G5).

use std::sync::OnceLock;

use victory_formats::block_view::BlockView;
use victory_formats::texture::DetileParams;
use victory_spirv::builder::{Builder, ImageType};
use victory_spirv::enums::{BuiltIn, Decoration, Dim, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

/// Whether P5(b) GPU detile is enabled (default ON; `VICTORY_TEX_GPU_DETILE=0`
/// opts out). Automatically falls back to CPU detile when a texture is not
/// BC1..BC7, uses an unsupported swizzle, or is not covered by a P3 GPU import.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_TEX_GPU_DETILE").is_some_and(|v| v == "0"))
}

fn spirv_8b() -> &'static [u8] {
    static SPV: OnceLock<Vec<u8>> = OnceLock::new();
    SPV.get_or_init(|| detile_spirv(BlockView::R32G32))
}

fn spirv_16b() -> &'static [u8] {
    static SPV: OnceLock<Vec<u8>> = OnceLock::new();
    SPV.get_or_init(|| detile_spirv(BlockView::R32G32B32A32))
}

/// Attempts to detile every mip (`base..d.mips`) and layer (`0..d.layers`) of
/// `image` directly on the GPU from P3 device memory at `addr`.
///
/// Returns `true` when the GPU compute dispatch was submitted (the caller
/// skips CPU detiling and staging upload); returns `false` when any
/// precondition is not met so the caller falls back cleanly to the CPU path.
pub(crate) fn try_detile_gpu(
    device: &victory_vulkan::device::Device,
    image: &victory_vulkan::image::Image,
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    base: u32,
    mip_shift: u32,
) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static DONE: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);

    if !enabled() {
        return false;
    }
    let d = image.description();
    if !d.block_view_compatible {
        return false;
    }
    let Some(view_format) = victory_vulkan::image::block_view_format(d.format) else {
        return false;
    };
    let Some(texture) = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1)
    else {
        return false;
    };
    let layout = &texture.planes[0].layout;
    let reads = if base > 0 {
        layout.bytes_from(base)
    } else {
        texture.size
    };
    let (src_bda, src_pin) = match crate::resource::device_address_covered(addr, reads) {
        Some(pair) => pair,
        None => {
            // Most placed textures (96.5%) live in WC memory not yet bound as
            // a vertex/SRV buffer; import its backing range on demand (P3 +
            // PROCMAP_QUERY) and re-check full range coverage before dispatch.
            crate::resource::import_at(addr);
            match crate::resource::device_address_covered(addr, reads) {
                Some(pair) => pair,
                None => return false,
            }
        }
    };
    let tables = layout.pattern_tables();
    let s8 = spirv_8b();
    let s16 = spirv_16b();

    let orig_mips = d.mips + mip_shift;
    let mut dispatches = Vec::with_capacity(((orig_mips.saturating_sub(base)) * d.layers) as usize);
    for layer in 0..d.layers {
        for mip in base..orig_mips {
            let Some(p) = layout.detile_params(mip, layer) else {
                return false;
            };
            if p.width == 0 || p.height == 0 {
                continue;
            }
            let table_words: Vec<u32> = if p.linear {
                vec![0, 0]
            } else {
                let bw = p.block_w.max(1) as usize;
                let bh = p.block_h.max(1) as usize;
                if tables[0].len() < bw || tables[1].len() < bh {
                    return false;
                }
                let mut v = Vec::with_capacity(bw + bh);
                v.extend_from_slice(&tables[0][..bw]);
                v.extend_from_slice(&tables[1][..bh]);
                v
            };
            let Ok(tables_bda) =
                victory_vulkan::detile::upload_pattern_table(device, s8, s16, &table_words)
            else {
                return false;
            };
            let push = PushParams::from_detile(src_bda, tables_bda, &p, tables);
            let mut push_bytes = [0u8; victory_vulkan::detile::PUSH_BYTES];
            push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
            dispatches.push(victory_vulkan::detile::DetileDispatch {
                mip: mip - mip_shift,
                layer,
                width_blocks: p.width,
                height_blocks: p.height,
                push_bytes,
            });
        }
    }
    if dispatches.is_empty() {
        return false;
    }
    let keep_alive: Option<Box<dyn Send>> = src_pin.map(|arc| Box::new(arc) as Box<dyn Send>);
    match victory_vulkan::detile::run_detile(
        device,
        image,
        view_format,
        s8,
        s16,
        &dispatches,
        keep_alive,
    ) {
        Ok(()) => {
            let n = DONE.fetch_add(1, Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::info!(
                    textures = n,
                    dispatches = dispatches.len(),
                    format = ?d.format,
                    "P5(b) GPU detile: textures detiled directly on GPU"
                );
            }
            true
        }
        Err(why) => {
            let n = FAILED.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(%why, failed = n, "P5(b) GPU detile failed; falling back to CPU");
            }
            false
        }
    }
}

/// Push-constant payload for one 2D mip/slice detile dispatch (80 bytes, <= 128 B).
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct PushParams {
    pub src_addr: u64,
    pub tables_addr: u64,
    pub flags: u32,      // bit 0: linear
    pub elem_bytes: u32, // 8 or 16
    pub width: u32,      // in BC blocks
    pub height: u32,     // in BC blocks
    pub base_off: u32,   // slice * slice_size + mip_offset
    pub pitch: u32,      // padded width in BC blocks
    pub bw: u32,         // micro-tile width in blocks
    pub bh: u32,         // micro-tile height in blocks
    pub block_log2: u32, // log2(tile bytes)
    pub tail_x: u32,
    pub tail_y: u32,
    pub pz: u32,         // pre-looked-up tables[2][inner]
    pub pitch_tiles: u32, // pitch / bw (precomputed on CPU)
    pub _pad: u32,
}

impl PushParams {
    pub(crate) fn from_detile(
        src_addr: u64,
        tables_addr: u64,
        p: &DetileParams,
        tables: [&[u32]; 3],
    ) -> Self {
        let z = p.first;
        let slice = z / p.slab.max(1);
        let inner = (z % p.slab.max(1)) as usize;
        let base_off = slice
            .wrapping_mul(p.slice_size)
            .wrapping_add(p.mip_offset);
        let pz = tables[2].get(inner).copied().unwrap_or(0);
        let bw = p.block_w.max(1);
        Self {
            src_addr,
            tables_addr,
            flags: u32::from(p.linear),
            elem_bytes: p.element_bytes,
            width: p.width,
            height: p.height,
            base_off,
            pitch: p.pitch,
            bw,
            bh: p.block_h.max(1),
            block_log2: p.block_log2,
            tail_x: p.tail_x,
            tail_y: p.tail_y,
            pz,
            pitch_tiles: p.pitch / bw,
            _pad: 0,
        }
    }
}

/// Builds the SPIR-V compute shader that detiles 8-byte (`R32G32`) or 16-byte
/// (`R32G32B32A32`) BC blocks from BDA `src_addr` into storage image `(0, 0)`.
pub(crate) fn detile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view, false)
}

/// P9: Builds the inverse SPIR-V compute shader that retiles 8-byte (`R32G32`)
/// or 16-byte (`R32G32B32A32`) BC blocks from storage image `(0, 0)` back into
/// console-tiled BDA `src_addr` (destination) for GPU->CPU texture readback.
pub(crate) fn retile_spirv(view: BlockView) -> Vec<u8> {
    build_tile_shader(view, true)
}

fn build_tile_shader(view: BlockView, retile: bool) -> Vec<u8> {
    let dwords = match view {
        BlockView::R32G32 => 2u32,
        BlockView::R32G32B32A32 => 4u32,
    };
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

    // Push constant struct: [u64; 2] + [u32; 16] (matches PushParams, 80 bytes).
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

    // Storage image at set 0, binding 0 (unknown format, write-only u32 texels).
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

    // GlobalInvocationId builtin.
    let gid_var = b.variable(uvec3, StorageClass::Input, None);
    b.decorate(gid_var, Decoration::BuiltIn, &[BuiltIn::GlobalInvocationId as u32]);

    // PhysicalStorageBuffer u32 pointer for reading tiled bytes & tables.
    let phys_u32_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);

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
    let elem_bytes = load_u32(&mut b, 3);
    let base_off = load_u32(&mut b, 6);
    let pitch = load_u32(&mut b, 7);
    let bw = load_u32(&mut b, 8);
    let bh = load_u32(&mut b, 9);
    let block_log2 = load_u32(&mut b, 10);
    let tail_x = load_u32(&mut b, 11);
    let tail_y = load_u32(&mut b, 12);
    let pz = load_u32(&mut b, 13);
    let pitch_tiles = load_u32(&mut b, 14);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c4 = b.constant_u32(4);

    // Linear byte offset: base_off + (gy * pitch + gx) * elem_bytes.
    let lin_y = b.imul(u32_, gy, pitch);
    let lin_i = b.iadd(u32_, lin_y, gx);
    let lin_b = b.imul(u32_, lin_i, elem_bytes);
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
    let byte_off64 = b.uconvert(u64_, byte_off);
    let elem_addr = b.iadd(u64_, src_addr, byte_off64);

    let coord = b.composite_construct(uvec2, &[gx, gy]);
    let img = b.load(img_ty, img_var);
    if retile {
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
    } else {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detile_spirv_8b_and_16b_pass_spirv_val() {
        assert_eq!(
            std::mem::size_of::<PushParams>(),
            victory_vulkan::detile::PUSH_BYTES
        );
        for view in [BlockView::R32G32, BlockView::R32G32B32A32] {
            for (kind, spv) in [("detile", detile_spirv(view)), ("retile", retile_spirv(view))] {
                assert_eq!(spv.len() % 4, 0);
                match victory_spirv_emit::validate::validate(&spv) {
                    victory_spirv_emit::validate::Validity::Valid
                    | victory_spirv_emit::validate::Validity::Unavailable => {}
                    victory_spirv_emit::validate::Validity::Invalid(why) => {
                        panic!("P5(b)/P9 {kind} SPIR-V ({view:?}) failed spirv-val: {why}");
                    }
                }
            }
        }
    }
}
