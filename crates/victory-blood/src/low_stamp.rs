//! Rust bindings for `blood/kernels/low_stamp.blood`:
//! fused single-call low-arena CBV + placed buffer SRV decode, `Pieces::device`,
//! native LLVM `lock cmpxchg16b` atomic write (`stamp_cas::write_low_slot`),
//! and page-deduped `note_unindexed` (`atomic_fetch_or_u64_seqcst`).

pub const LOW_FL_CONSTANTS: u32 = 1;
pub const LOW_FL_PLACED: u32 = 2;
pub const LOW_FL_SWIZZLED: u32 = 4;
pub const LOW_FL_RECORDING: u32 = 8;
pub const LOW_FL_FREE: u32 = 16;
pub const LOW_FL_CX16: u32 = 32;
pub const LOW_FL_UAV_TRACK: u32 = 64;

/// Compact 24-byte placed buffer shape matching `kernels::LowShape` in `low_stamp.blood`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowShape {
    pub off: u64,
    pub size: u32,
    pub word6: u32,
    /// bit 0 = unordered (UAV), bit 1 = volatile.
    pub flags: u32,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<LowShape>() == 24);

/// Single-pointer argument and output struct matching `kernels::LowStampArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LowStampArgs {
    pub table_addr: u64,
    pub max_slots: u64,
    pub delta: u64,
    pub span_len: u64,
    pub spans_lo: [u64; 8],
    pub spans_hi: [u64; 8],
    pub shape_tags_ptr: u64,
    pub shape_is_buf_ptr: u64,
    pub shape_lean_ptr: u64,
    pub unindexed_ptr: u64,
    pub written_gen_ptr: u64,
    pub written_count_ptr: u64,
    pub tex_keys_ptr: u64,
    pub tex_vol_ptr: u64,
    pub cbv_stride: u32,
    pub flags: u32,
    // Outputs:
    pub done: [u64; 4],
    pub first: u64,
    pub end: u64,
    pub len: u64,
    pub zeros: u64,
    pub bytes: u64,
    pub wrote_events: u64,
    pub wrote_bytes: u64,
    pub wrote_at: u64,
    pub tex_keys_len: u64,
    pub refused_unsealed: u64,
    pub stamped: u32,
    pub written: u32,
    pub left: u32,
    pub foreign: u32,
    pub no_head: u32,
    pub pad: u32,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(offset_of!(LowStampArgs, cbv_stride) == 0xe0);
    assert!(offset_of!(LowStampArgs, flags) == 0xe4);
    assert!(offset_of!(LowStampArgs, no_head) == 0x168);
    assert!(size_of::<LowStampArgs>() == 0x170);
};

unsafe extern "C" {
    fn victory_blood_low_stamp_walk(args: *mut LowStampArgs) -> u32;
    fn victory_blood_low_stamp_walk_fast1(args: *mut LowStampArgs) -> u32;
}

/// Executes the fused Blood low-arena stamp walk.
/// Returns `true` if the table head validated and the walk completed; `false` if `no_head`.
///
/// # Safety
/// All non-null pointers in `args` must be valid, properly aligned, and live for the call:
/// - `table_addr` must cover `max_slots * 32` readable/writable descriptor bytes (8B-aligned).
/// - `unindexed_ptr` must cover `1024` 8B-aligned `AtomicU64` words.
/// - When `shape_tags_ptr != 0`, `shape_tags_ptr` (1024 `u32`), `shape_is_buf_ptr` (16 `u64`),
///   and `shape_lean_ptr` (1024 [`LowShape`]) must be valid.
/// - When `LOW_FL_RECORDING` is set, `written_gen_ptr`/`written_count_ptr` must point to live
///   `AtomicU64`s and `tex_keys_ptr`/`tex_vol_ptr` must cover 16 `u64` / 16 `u32` slots.
#[inline]
pub unsafe fn walk(args: &mut LowStampArgs) -> bool {
    let fast1 = args.span_len == 1
        && args.max_slots <= 64
        && (args.flags & (LOW_FL_SWIZZLED | LOW_FL_RECORDING | LOW_FL_FREE)) == LOW_FL_FREE;
    // SAFETY: caller upholds all pointer and alignment invariants.
    let ok = unsafe {
        if fast1 {
            victory_blood_low_stamp_walk_fast1(args)
        } else {
            victory_blood_low_stamp_walk(args)
        }
    };
    ok == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    const TAG: u32 = 0x4549_5676;
    const SLOT_MARK: u32 = 0x4d54_5376;
    const LO: u64 = 0xf470_0000;
    const HI: u64 = 1 << 32;
    const DELTA: u64 = 0x7b40_0000u64.wrapping_sub(LO);

    fn seal_of(i: u32, g: u32) -> u32 {
        SLOT_MARK ^ i.wrapping_mul(0x9e37_79b1) ^ g.rotate_left(13).wrapping_mul(0x85eb_ca6b)
    }

    #[test]
    fn walks_constant_and_placed_slots_with_cx16_and_unindexed() {
        let mut mem = vec![[0u64; 4]; 10];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        let mut tags = [0u32; 1024];
        let mut is_buf = [0u64; 16];
        let mut shapes = [LowShape::default(); 1024];
        tags[3] = 4;
        is_buf[0] = 1 << 3;
        shapes[3] = LowShape { off: 64, size: 128, word6: 16, flags: 2, pad: 0 }; // volatile SRV

        // Slot 0: constant view (LO, 256)
        // Slot 1: placed SRV shape 3 (LO + 0x2000)
        // Slot 2: zero slot
        // Slot 3: foreign stop
        let p0 = (256u64 << 47) | LO;
        let (w1_0, w2_0) = (p0 as u32, (1u32 << 30) | (p0 >> 32) as u32);
        let p1 = (3u64 << 40) | (LO + 0x2000);
        let (w1_1, w2_1) = (p1 as u32, (2u32 << 30) | (p1 >> 32) as u32);
        unsafe {
            let s0 = base as *mut u32;
            s0.write(TAG); s0.add(1).write(w1_0); s0.add(2).write(w2_0); s0.add(7).write(seal_of(w1_0, w2_0));
            let s1 = (base + 32) as *mut u32;
            s1.write(TAG); s1.add(1).write(w1_1); s1.add(2).write(w2_1); s1.add(7).write(seal_of(w1_1, w2_1));
            let s3 = (base + 96) as *mut u32;
            s3.write(0x3f80_0000);
        }
        let unidx: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        let wgen = AtomicU64::new(0);
        let wcnt = AtomicU64::new(0);
        let mut tkeys = [0u64; 16];
        let mut tvol = [0u32; 16];
        let mut args = LowStampArgs {
            table_addr: base,
            max_slots: 8,
            delta: DELTA,
            span_len: 1,
            spans_lo: [LO, 0, 0, 0, 0, 0, 0, 0],
            spans_hi: [HI, 0, 0, 0, 0, 0, 0, 0],
            shape_tags_ptr: tags.as_ptr() as u64,
            shape_is_buf_ptr: is_buf.as_ptr() as u64,
            shape_lean_ptr: shapes.as_ptr() as u64,
            unindexed_ptr: unidx.as_ptr() as u64,
            written_gen_ptr: &wgen as *const AtomicU64 as u64,
            written_count_ptr: &wcnt as *const AtomicU64 as u64,
            tex_keys_ptr: tkeys.as_mut_ptr() as u64,
            tex_vol_ptr: tvol.as_mut_ptr() as u64,
            cbv_stride: 16,
            flags: LOW_FL_CONSTANTS | LOW_FL_PLACED | LOW_FL_FREE | LOW_FL_RECORDING | LOW_FL_CX16,
            ..Default::default()
        };
        assert!(unsafe { walk(&mut args) });
        assert_eq!((args.stamped, args.written, args.left, args.zeros, args.foreign, args.len), (2, 2, 0, 1, 1, 4));
        assert_eq!(args.done[0], 0b11);
        assert_eq!(args.tex_keys_len, 1);
        assert_eq!((tkeys[0], tvol[0]), (LO + 0x2000, 1 | (3 << 2)));
        unsafe {
            assert_eq!(((base + 12) as *const u32).read(), 256);
            assert_eq!(((base + 16) as *const u64).read(), 0x7b40_0000);
            assert_eq!(((base + 24) as *const u32).read(), 16);
            assert_eq!(((base + 32 + 12) as *const u32).read(), 128);
            assert_eq!(((base + 32 + 16) as *const u64).read(), 0x7b40_0000 + 0x2040);
            assert_eq!(((base + 32 + 24) as *const u32).read(), 16);
        }
        // Second call finds both slots Held (written == 0).
        assert!(unsafe { walk(&mut args) });
        assert_eq!((args.stamped, args.written, args.left), (2, 0, 0));
    }
}
