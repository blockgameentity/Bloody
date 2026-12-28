//! Safe wrapper of `blood/kernels/bcpack_blocks.blood`: turns decoded BCPack symbol records into BC1, BC3, BC4, BC5,
//! BC6H, and BC7 blocks with zero per-call heap allocations.

use std::cell::RefCell;

use victory_formats::bcpack::{Error, Layout, Tables};

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc1(
        lut_q: *const u64, lut_q_len: usize,
        dict_ep: *const u64, dict_ep_len: usize,
        dict_ix: *const u8, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u64, hist_ep_len: usize,
        hist_ix: *mut u8, hist_ix_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc3(
        lut_p: *const u16, lut_p_len: usize,
        lut_q: *const u64, lut_q_len: usize,
        dict_ep: *const u64, dict_ep_len: usize,
        dict_ix: *const u8, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u64, hist_ep_len: usize,
        hist_ix: *mut u8, hist_ix_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc4(
        lut_p: *const u16, lut_p_len: usize,
        dict_ep: *const u16, dict_ep_len: usize,
        dict_ix: *const u8, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u16, hist_ep_len: usize,
        hist_ix: *mut u8, hist_ix_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc5(
        lut_p: *const u16, lut_p_len: usize,
        dict_ep: *const u32, dict_ep_len: usize,
        dict_ix: *const u8, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u32, hist_ep_len: usize,
        hist_ix: *mut u8, hist_ix_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc6(
        lut_w: *const u16, lut_w_len: usize,
        lut_no: *const u32, lut_no_len: usize,
        lut_ne: *const u32, lut_ne_len: usize,
        a2_3: *const u64, a2_3_len: usize,
        dict_ep: *const u16, dict_ep_len: usize,
        dict_ix: *const u16, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u16, hist_ep_len: usize,
        hist_ix: *mut u16, hist_ix_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_blocks_bc7(
        ctrl: *const u16, ctrl_len: usize,
        lut_no: *const u32, lut_no_len: usize,
        lut_ne: *const u32, lut_ne_len: usize,
        a2_2: *const u64, a2_2_len: usize,
        a2_3: *const u64, a2_3_len: usize,
        a3_2: *const u64, a3_2_len: usize,
        a3_3: *const u64, a3_3_len: usize,
        dict_ep: *const u16, dict_ep_len: usize,
        dict_ix: *const u16, dict_ix_len: usize,
        rec: *const u8, rec_len: usize,
        stride: u64,
        out: *mut u8, out_len: usize,
        hist_ep: *mut u16, hist_ep_len: usize,
        hist_ix: *mut u16, hist_ix_len: usize,
    ) -> u32;
}

const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Precomputed lookup tables and reversed/replicated dictionaries for the Blood BCPack block assemblers (~76 KiB).
pub struct BlockTables {
    pub lut_q1: [u64; 256],
    pub lut_q3c: [u64; 256],
    pub lut_p3a: [u16; 64],
    pub lut_p4: [u16; 64],
    pub lut_p5: [u16; 64],
    pub lut_w: [u16; 256],
    pub lut_no: [u32; 256],
    pub lut_ne: [u32; 256],
    pub ctrl7: [u16; 512],
    pub a2_2: [u64; 64],
    pub a2_3: [u64; 64],
    pub a3_2: [u64; 128],
    pub a3_3: [u64; 128],
    pub bc1_ep: [u64; 256],
    pub bc1_ix: [u8; 256 * 16],
    pub bc3_ep: [u64; 256],
    pub bc3_ix: [u8; 256 * 32],
    pub bc4_ep: [u16; 256],
    pub bc4_ix: [u8; 256 * 16],
    pub bc5_ep: [u32; 256],
    pub bc5_ix: [u8; 256 * 32],
    pub bc6_ep: [u16; 256 * 16],
    pub bc6_ix: [u16; 256 * 16],
    pub bc7_ep: [u16; 256 * 24],
    pub bc7_ix: [u16; 256 * 32],
}

fn expand_quads(rank: &[u8; 256]) -> [u64; 256] {
    let mut out = [0u64; 256];
    for (s, dst) in out.iter_mut().enumerate() {
        let v = rank[s];
        let mut b = [0u8; 8];
        b[0] = v & 3;
        b[1] = (v >> 2) & 3;
        b[4] = (v >> 4) & 3;
        b[5] = (v >> 6) & 3;
        *dst = u64::from_le_bytes(b);
    }
    out
}

fn expand_pairs(rank: &[u8; 64]) -> [u16; 64] {
    let mut out = [0u16; 64];
    for (s, dst) in out.iter_mut().enumerate() {
        let v = rank[s];
        *dst = u16::from_le_bytes([v & 7, (v >> 4) & 7]);
    }
    out
}

fn nibble_pair(b: u8, odd_first: bool) -> u32 {
    let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)) as u16, z(half(b >> 1)) as u16);
    let (lo, hi) = if odd_first { (odd, even) } else { (even, odd) };
    u32::from(lo) | (u32::from(hi) << 16)
}

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

impl BlockTables {
    pub fn new(t: &Tables) -> Box<Self> {
        let (r1, r3a, r3c, r4, r5) = t.ranks();
        let mut bt = Box::new(Self {
            lut_q1: expand_quads(r1),
            lut_q3c: expand_quads(r3c),
            lut_p3a: expand_pairs(r3a),
            lut_p4: expand_pairs(r4),
            lut_p5: expand_pairs(r5),
            lut_w: [0; 256],
            lut_no: [0; 256],
            lut_ne: [0; 256],
            ctrl7: *t.ctrl7_table(),
            a2_2: [0; 64],
            a2_3: [0; 64],
            a3_2: [0; 128],
            a3_3: [0; 128],
            bc1_ep: [0; 256],
            bc1_ix: [0; 256 * 16],
            bc3_ep: [0; 256],
            bc3_ix: [0; 256 * 32],
            bc4_ep: [0; 256],
            bc4_ix: [0; 256 * 16],
            bc5_ep: [0; 256],
            bc5_ix: [0; 256 * 32],
            bc6_ep: [0; 256 * 16],
            bc6_ix: [0; 256 * 16],
            bc7_ep: [0; 256 * 24],
            bc7_ix: [0; 256 * 32],
        });
        for b in 0..256usize {
            bt.lut_w[b] = (0..8).fold(0u16, |acc, k| acc | (((b as u16) >> k) & 1) << (2 * k));
            bt.lut_no[b] = nibble_pair(b as u8, true);
            bt.lut_ne[b] = nibble_pair(b as u8, false);
        }
        for p in 0..64usize {
            let a = u32::from(ANCHOR2[p]);
            bt.a2_2[p] = (1u64 << (2 * a + 1)) - 1;
            bt.a2_3[p] = (1u64 << (3 * a + 2)) - 1;
            let (x, y) = (u32::from(ANCHOR3A[p]), u32::from(ANCHOR3B[p]));
            let (hi, lo) = if x > y { (x, y) } else { (y, x) };
            bt.a3_2[2 * p] = (1u64 << (2 * hi + 1)) - 1;
            bt.a3_2[2 * p + 1] = (1u64 << (2 * lo + 1)) - 1;
            bt.a3_3[2 * p] = (1u64 << (3 * hi + 2)) - 1;
            bt.a3_3[2 * p + 1] = (1u64 << (3 * lo + 2)) - 1;
        }
        // Reversed slot index: `dict[d]` lives at slot `255 - d`, so `(i - r) & 255` hits it directly when `r > i`.
        for d in 0..255usize {
            let slot = 255 - d;
            let (ep, ix) = t.plain_dict(1, d);
            bt.bc1_ep[slot] = u64::from_le_bytes(*ep);
            bt.bc1_ix[slot * 16..slot * 16 + 16].copy_from_slice(&ix[..16]);

            let (ep, ix) = t.plain_dict(3, d);
            bt.bc3_ep[slot] = u64::from_le_bytes(*ep);
            bt.bc3_ix[slot * 32..slot * 32 + 32].copy_from_slice(ix);

            let (ep, ix) = t.plain_dict(4, d);
            bt.bc4_ep[slot] = u16::from_le_bytes([ep[0], ep[1]]);
            bt.bc4_ix[slot * 16..slot * 16 + 16].copy_from_slice(&ix[..16]);

            let (ep, ix) = t.plain_dict(5, d);
            bt.bc5_ep[slot] = u32::from_le_bytes([ep[0], ep[1], ep[2], ep[3]]);
            bt.bc5_ix[slot * 32..slot * 32 + 32].copy_from_slice(ix);

            let (ep, mode, ix) = t.bc6_dict(d);
            let ebase = slot * 16;
            for k in 0..4 {
                for c in 0..3 {
                    bt.bc6_ep[ebase + k * 3 + c] = ep[k][c];
                }
            }
            let bits = bc6_index_bits(mode);
            if bits != 0 {
                let sh = 16 - bits;
                let mask = 0xffffu16 << sh;
                for p in 0..16 {
                    bt.bc6_ix[ebase + p] = ((ix[p] as u16) << sh) & mask;
                }
            }

            let (ctrl, rows, bits, ix) = t.bc7_dict(d);
            let subsets = usize::from((ctrl & 0xff) >> 6);
            let ebase = slot * 24;
            for c in 0..8 {
                bt.bc7_ep[ebase + c] = rows[0][c];
                bt.bc7_ep[ebase + 8 + c] = if subsets >= 2 { rows[1][c] } else { rows[0][c] };
                bt.bc7_ep[ebase + 16 + c] = if subsets >= 3 { rows[2][c] } else { rows[0][c] };
            }
            let ibase = slot * 32;
            for set in 0..2 {
                let b = bits[set];
                if b != 0 && b <= 16 {
                    let sh = 16 - b;
                    let mask = 0xffffu16 << sh;
                    for p in 0..16 {
                        bt.bc7_ix[ibase + set * 16 + p] = ((ix[set][p] as u16) << sh) & mask;
                    }
                }
            }
        }
        bt
    }
}

/// Reusable per-thread history scratch (28 KiB max, zero heap allocs per decode).
#[repr(C, align(32))]
pub struct BlockScratch {
    pub ep64: [u64; 256],
    pub ep16: [u16; 256 * 24],
    pub ep32: [u32; 256],
    pub ix8: [u8; 256 * 32],
    pub ix16: [u16; 256 * 32],
}

impl Default for BlockScratch {
    fn default() -> Self {
        Self {
            ep64: [0; 256],
            ep16: [0; 256 * 24],
            ep32: [0; 256],
            ix8: [0; 256 * 32],
            ix16: [0; 256 * 32],
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Box<BlockScratch>> = RefCell::new(Box::new(BlockScratch::default()));
}

/// Calls the Blood block assembler on `records` (`stride` bytes per block) into `dst`.
pub fn unpack_records(
    bc: u8,
    records: &[u8],
    stride: usize,
    dst: &mut [u8],
    bt: &BlockTables,
) -> Result<(), Error> {
    let layout = Layout::of(bc, dst.len())?;
    let need = dst.len() / layout.block;
    if stride < layout.widths.len() * layout.per || records.len() < need * stride {
        return Err(Error("records buffer too short"));
    }
    let status = SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        unpack_records_with_scratch(bc, records, stride, dst, bt, &mut s)
    });
    if status == 0 { Ok(()) } else { Err(Error("invalid block record")) }
}

/// Same as [`unpack_records`], using caller-supplied `scratch`.
pub fn unpack_records_with_scratch(
    bc: u8,
    records: &[u8],
    stride: usize,
    dst: &mut [u8],
    bt: &BlockTables,
    s: &mut BlockScratch,
) -> u32 {
    // SAFETY: live non-overlapping slices with their exact lengths; Blood checks all lengths upfront.
    unsafe {
        match bc {
            1 => victory_blood_bcpack_blocks_bc1(
                bt.lut_q1.as_ptr(), bt.lut_q1.len(),
                bt.bc1_ep.as_ptr(), bt.bc1_ep.len(),
                bt.bc1_ix.as_ptr(), bt.bc1_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep64.as_mut_ptr(), s.ep64.len(),
                s.ix8.as_mut_ptr(), s.ix8.len(),
            ),
            3 => victory_blood_bcpack_blocks_bc3(
                bt.lut_p3a.as_ptr(), bt.lut_p3a.len(),
                bt.lut_q3c.as_ptr(), bt.lut_q3c.len(),
                bt.bc3_ep.as_ptr(), bt.bc3_ep.len(),
                bt.bc3_ix.as_ptr(), bt.bc3_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep64.as_mut_ptr(), s.ep64.len(),
                s.ix8.as_mut_ptr(), s.ix8.len(),
            ),
            4 => victory_blood_bcpack_blocks_bc4(
                bt.lut_p4.as_ptr(), bt.lut_p4.len(),
                bt.bc4_ep.as_ptr(), bt.bc4_ep.len(),
                bt.bc4_ix.as_ptr(), bt.bc4_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep16.as_mut_ptr(), s.ep16.len(),
                s.ix8.as_mut_ptr(), s.ix8.len(),
            ),
            5 => victory_blood_bcpack_blocks_bc5(
                bt.lut_p5.as_ptr(), bt.lut_p5.len(),
                bt.bc5_ep.as_ptr(), bt.bc5_ep.len(),
                bt.bc5_ix.as_ptr(), bt.bc5_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep32.as_mut_ptr(), s.ep32.len(),
                s.ix8.as_mut_ptr(), s.ix8.len(),
            ),
            6 => victory_blood_bcpack_blocks_bc6(
                bt.lut_w.as_ptr(), bt.lut_w.len(),
                bt.lut_no.as_ptr(), bt.lut_no.len(),
                bt.lut_ne.as_ptr(), bt.lut_ne.len(),
                bt.a2_3.as_ptr(), bt.a2_3.len(),
                bt.bc6_ep.as_ptr(), bt.bc6_ep.len(),
                bt.bc6_ix.as_ptr(), bt.bc6_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep16.as_mut_ptr(), s.ep16.len(),
                s.ix16.as_mut_ptr(), s.ix16.len(),
            ),
            7 => victory_blood_bcpack_blocks_bc7(
                bt.ctrl7.as_ptr(), bt.ctrl7.len(),
                bt.lut_no.as_ptr(), bt.lut_no.len(),
                bt.lut_ne.as_ptr(), bt.lut_ne.len(),
                bt.a2_2.as_ptr(), bt.a2_2.len(),
                bt.a2_3.as_ptr(), bt.a2_3.len(),
                bt.a3_2.as_ptr(), bt.a3_2.len(),
                bt.a3_3.as_ptr(), bt.a3_3.len(),
                bt.bc7_ep.as_ptr(), bt.bc7_ep.len(),
                bt.bc7_ix.as_ptr(), bt.bc7_ix.len(),
                records.as_ptr(), records.len(), stride as u64,
                dst.as_mut_ptr(), dst.len(),
                s.ep16.as_mut_ptr(), s.ep16.len(),
                s.ix16.as_mut_ptr(), s.ix16.len(),
            ),
            _ => 2,
        }
    }
}

/// Decodes `src` using Blood rANS lanes (into reusable per-thread scratch) AND Blood block assembly.
pub fn decode_with_blocks(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    lanes: &crate::bcpack::LaneTables,
    bt: &BlockTables,
) -> Result<(), Error> {
    let layout = Layout::of(bc, dst.len())?;
    let stride = 16 * layout.per;
    let rec_len = (dst.len() / layout.block) * stride;
    thread_local! {
        static REC_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    REC_SCRATCH.with(|cell| {
        let mut rec = cell.borrow_mut();
        if rec.len() < rec_len {
            rec.resize(rec_len, 0);
        }
        let slice = &mut rec[..rec_len];
        let res = if !lanes.rows(layout.widths, layout.per, src, slice) {
            Err(Error("the stream ends early or is corrupt"))
        } else {
            unpack_records(bc, slice, stride, dst, bt)
        };
        if rec.capacity() > (1 << 20) {
            rec.truncate(256 << 10);
            rec.shrink_to(256 << 10);
        }
        res
    })
}
