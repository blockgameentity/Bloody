//! The source side of the tile shaders: where element `(x, y)` lies (the exact
//! `DetileParams::address` formula) and how it is read.

use victory_spirv::Id;
use victory_spirv::builder::Builder;

/// The types the address arithmetic names.
pub(super) struct Types {
    pub bool_: Id,
    pub u32_: Id,
    pub u64_: Id,
    pub phys_u32_ptr: Id,
    pub phys_u64_ptr: Id,
}

/// The loaded push constants of `PushParams`.
pub(super) struct Source {
    pub src_addr: Id,
    pub tables_addr: Id,
    pub flags: Id,
    pub elem_bytes: Id,
    pub base_off: Id,
    pub pitch: Id,
    pub bw: Id,
    pub bh: Id,
    pub block_log2: Id,
    pub tail_x: Id,
    pub tail_y: Id,
    pub pz: Id,
    pub pitch_tiles: Id,
    pub first_offset: Id,
}

/// Emits the device address of element `(x, y)`. Ends in the merge block of the
/// contiguous/scattered choice.
pub(super) fn element(b: &mut Builder, t: &Types, s: &Source, x: Id, y: Id) -> Id {
    let (u32_, u64_) = (t.u32_, t.u64_);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c4 = b.constant_u32(4);

    // Linear byte offset: base_off + (y * pitch + x) * elem_bytes.
    let lin_y = b.imul(u32_, y, s.pitch);
    let lin_i = b.iadd(u32_, lin_y, x);
    let lin_b = b.imul(u32_, lin_i, s.elem_bytes);
    let lin_off = b.iadd(u32_, s.base_off, lin_b);

    // Tiled byte offset.
    let tx = b.iadd(u32_, x, s.tail_x);
    let ty = b.iadd(u32_, y, s.tail_y);
    let tile_y = b.udiv(u32_, ty, s.bh);
    let tile_x = b.udiv(u32_, tx, s.bw);
    let row_tiles = b.imul(u32_, tile_y, s.pitch_tiles);
    let row_off = b.shift_left(u32_, row_tiles, s.block_log2);
    let col_off = b.shift_left(u32_, tile_x, s.block_log2);
    let rem_x = b.umod(u32_, tx, s.bw);
    let rem_y = b.umod(u32_, ty, s.bh);
    let y_idx = b.iadd(u32_, s.bw, rem_y);

    // Load px = tables[rem_x], py = tables[bw + rem_y].
    let px_byte = b.imul(u32_, rem_x, c4);
    let py_byte = b.imul(u32_, y_idx, c4);
    let px_u64 = b.uconvert(u64_, px_byte);
    let py_u64 = b.uconvert(u64_, py_byte);
    let px_addr = b.iadd(u64_, s.tables_addr, px_u64);
    let py_addr = b.iadd(u64_, s.tables_addr, py_u64);
    let px_ptr = b.convert_u_to_ptr(t.phys_u32_ptr, px_addr);
    let py_ptr = b.convert_u_to_ptr(t.phys_u32_ptr, py_addr);
    let px = b.load_aligned(u32_, px_ptr, 4);
    let py = b.load_aligned(u32_, py_ptr, 4);
    let pyz = b.bitwise_or(u32_, py, s.pz);
    let t0 = b.iadd(u32_, s.base_off, row_off);
    let t1 = b.iadd(u32_, t0, col_off);
    let t2 = b.iadd(u32_, t1, pyz);
    let tiled_off = b.iadd(u32_, t2, px);

    let is_lin_bit = b.bitwise_and(u32_, s.flags, c1);
    let is_lin = b.inotequal(t.bool_, is_lin_bit, c0);
    let byte_off = b.select(u32_, is_lin, lin_off, tiled_off);

    // Resolve element GPU address: contiguous (`src_addr + byte_off`) or
    // scattered 64 KiB physical page table (`flags & 2 != 0`).
    let is_scat_bit = b.bitwise_and(u32_, s.flags, c2);
    let is_scat = b.inotequal(t.bool_, is_scat_bit, c0);
    let scat_blk = b.reserve_label();
    let contig_blk = b.reserve_label();
    let addr_merge = b.reserve_label();
    b.selection_merge(addr_merge, 0);
    b.branch_conditional(is_scat, scat_blk, contig_blk);

    b.label(scat_blk.label);
    let rel = b.iadd(u32_, byte_off, s.first_offset);
    let c16 = b.constant_u32(16);
    let c_page_mask = b.constant_u32(0xFFFF);
    let page_idx = b.shift_right_logical(u32_, rel, c16);
    let in_page = b.bitwise_and(u32_, rel, c_page_mask);
    let page_idx64 = b.uconvert(u64_, page_idx);
    let c3_64 = b.constant_u64(3);
    let pt_off = b.shift_left(u64_, page_idx64, c3_64);
    let pt_addr = b.iadd(u64_, s.src_addr, pt_off);
    let pt_ptr = b.convert_u_to_ptr(t.phys_u64_ptr, pt_addr);
    let page_bda = b.load_aligned(u64_, pt_ptr, 8);
    let in_page64 = b.uconvert(u64_, in_page);
    let elem_addr_scat = b.iadd(u64_, page_bda, in_page64);
    b.branch(addr_merge);

    b.label(contig_blk.label);
    let byte_off64 = b.uconvert(u64_, byte_off);
    let elem_addr_contig = b.iadd(u64_, s.src_addr, byte_off64);
    b.branch(addr_merge);

    b.label(addr_merge.label);
    b.phi(
        u64_,
        &[(elem_addr_scat, scat_blk), (elem_addr_contig, contig_blk)],
    )
}

/// A pointer to dword `k` from `address`.
pub(super) fn word_ptr(b: &mut Builder, t: &Types, address: Id, k: u32) -> Id {
    let k_off = b.constant_u64(u64::from(k * 4));
    let at = b.iadd(t.u64_, address, k_off);
    b.convert_u_to_ptr(t.phys_u32_ptr, at)
}

/// The 1 or 2-byte element at `address`, extracted from its enclosing 4-byte
/// aligned word (safe within page-aligned P3 ranges).
pub(super) fn narrow(b: &mut Builder, t: &Types, address: Id, elem_bytes: u32) -> Id {
    let u32_ = t.u32_;
    let c_inv3_64 = b.constant_u64(!3u64);
    let aligned = b.bitwise_and(t.u64_, address, c_inv3_64);
    let low = b.uconvert(u32_, address);
    let align_mask = b.constant_u32(if elem_bytes == 1 { 3 } else { 2 });
    let byte_in_word = b.bitwise_and(u32_, low, align_mask);
    let c3 = b.constant_u32(3);
    let bit_shift = b.shift_left(u32_, byte_in_word, c3);
    let ptr = b.convert_u_to_ptr(t.phys_u32_ptr, aligned);
    let word = b.load_aligned(u32_, ptr, 4);
    let shifted = b.shift_right_logical(u32_, word, bit_shift);
    let val_mask = b.constant_u32(if elem_bytes == 1 { 0xFF } else { 0xFFFF });
    b.bitwise_and(u32_, shifted, val_mask)
}
