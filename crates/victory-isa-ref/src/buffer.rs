//! Buffer range checking: which dwords of a MUBUF/MTBUF or `s_buffer_load`
//! access the hardware actually reads, and which come back as zero.
//!
//! Written from the RDNA (GFX10) buffer resource rules, not from the
//! translator:
//!
//! - The V# (four dwords): base address in dword 0 and bits 0..16 of dword 1,
//!   `STRIDE` in dword 1 bits 16..30, `SWIZZLE_ENABLE` bit 31 (`CACHE_SWIZZLE`
//!   bit 30), `NUM_RECORDS` in dword 2, and in dword 3 the destination selects
//!   (bits 0..12), `FORMAT` (12..19), `INDEX_STRIDE` (21..23), `ADD_TID_ENABLE`
//!   (bit 23), `OOB_SELECT` (bits 28..30) and `TYPE` (30..32).
//! - The checked offset is `inst_offset + (offen ? vgpr_offset : 0)`: the SGPR
//!   `soffset` takes part in the address but never in the range check (LLVM's
//!   `amdgcn.*.buffer.*` intrinsics document it as "excluded from bounds
//!   checking and swizzling"). The index is `(idxen ? vgpr_index : 0)`, plus
//!   the lane id with `ADD_TID_ENABLE`.
//! - `OOB_SELECT`: 0 structured with offset (out when `index >= NUM_RECORDS`
//!   or the dword reaches past `STRIDE`), 1 structured (out when `index >=
//!   NUM_RECORDS`), 2 disabled (out only when `NUM_RECORDS == 0`), 3 raw
//!   (`NUM_RECORDS` counts bytes: out when the dword's bytes, at `index *
//!   stride + offset`, reach past it).
//! - `buffer_load_dword{,x2,x3,x4}` (and stores) are checked dword by dword;
//!   `*_format_*` accesses and atomics are all or nothing (the whole payload).
//!   A read that is out returns zero (a format read then applies the
//!   destination selects, so a `SEL_1` channel still reads one); a write that is
//!   out writes nothing.
//! - `s_buffer_load_*` checks `offset = imm + soffset` (both count, dword
//!   aligned) against `NUM_RECORDS` in bytes, dword by dword.
//!
//! "Reaches past" is the payload rule: a dword is in range only when all four of
//! its bytes are below the limit. For the byte counts D3D12 views have (whole
//! dwords) it is the same as comparing the dword's first byte.

/// The fields of a buffer resource the range check reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vsharp {
    pub base: u64,
    pub stride: u32,
    pub num_records: u32,
    pub swizzle: bool,
    pub add_tid: bool,
    pub oob_select: u8,
}

impl Vsharp {
    /// The resource as its four dwords hold it.
    pub fn from_words(w: [u32; 4]) -> Vsharp {
        Vsharp {
            base: u64::from(w[0]) | u64::from(w[1] & 0xffff) << 32,
            stride: w[1] >> 16 & 0x3fff,
            num_records: w[2],
            swizzle: w[1] >> 31 != 0,
            add_tid: w[3] >> 23 & 1 != 0,
            oob_select: (w[3] >> 28 & 3) as u8,
        }
    }

    /// Dword 3 with `oob_select` in place of its own field.
    pub fn with_oob(word3: u32, oob_select: u8) -> u32 {
        word3 & !(3 << 28) | u32::from(oob_select & 3) << 28
    }
}

/// One lane's buffer access, as the range check sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// `vgpr_index` when `idxen`, else 0 (the lane id is added for
    /// `ADD_TID_ENABLE` by [`in_range`]).
    pub index: u32,
    /// `inst_offset + vgpr_offset` (when `offen`): never `soffset`.
    pub offset: u32,
    /// The lane id, for `ADD_TID_ENABLE`.
    pub lane: u32,
    /// Dwords moved.
    pub dwords: u8,
    /// Bytes of the payload when it is narrower than a dword (`ubyte`,
    /// `ushort`); 0 for whole dwords.
    pub bytes: u8,
    /// All or nothing: `*_format_*` and atomics.
    pub whole: bool,
}

/// Bit `k` set when dword `k` of `a` is read (or written) through `v`.
pub fn in_range(v: &Vsharp, a: &Access) -> u16 {
    let n = u32::from(a.dwords.max(1));
    let index = u64::from(a.index) + if v.add_tid { u64::from(a.lane) } else { 0 };
    let records = u64::from(v.num_records);
    let end = |k: u32| -> u64 {
        if a.bytes != 0 { u64::from(a.offset) + u64::from(a.bytes) } else { u64::from(a.offset) + 4 * u64::from(k) + 4 }
    };
    let dword_in = |k: u32| -> bool {
        match v.oob_select {
            0 => index < records && end(k) <= u64::from(v.stride),
            1 => index < records,
            2 => records != 0,
            _ => index * u64::from(v.stride) + end(k) <= records,
        }
    };
    let mask_all: u16 = ((1u32 << n) - 1) as u16;
    if a.whole {
        return if dword_in(n - 1) && dword_in(0) { mask_all } else { 0 };
    }
    (0..n).filter(|&k| dword_in(k)).fold(0, |m, k| m | 1 << k)
}

/// Bit `k` set when dword `k` of an `s_buffer_load_*` of `dwords` dwords at
/// byte `offset` (`imm + soffset`) is read through a resource of
/// `num_records` bytes.
pub fn s_buffer_in_range(num_records: u32, offset: u32, dwords: u8) -> u16 {
    let at = u64::from(offset & !3);
    (0..u32::from(dwords)).filter(|&k| at + 4 * u64::from(k) + 4 <= u64::from(num_records)).fold(0, |m, k| m | 1 << k)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(bytes: u32) -> Vsharp {
        Vsharp { base: 0, stride: 0, num_records: bytes, swizzle: false, add_tid: false, oob_select: 3 }
    }

    fn acc(index: u32, offset: u32, dwords: u8) -> Access {
        Access { index, offset, lane: 0, dwords, bytes: 0, whole: false }
    }

    #[test]
    fn words_decode() {
        let v = Vsharp::from_words([0x1000, 0x0010_0002 | 1 << 31, 64, 0x3080_0000]);
        assert_eq!((v.base, v.stride, v.num_records, v.swizzle, v.add_tid, v.oob_select), (0x2_0000_1000, 16, 64, true, true, 3));
        assert_eq!(Vsharp::with_oob(0x0002_4fac, 1), 0x1002_4fac);
    }

    #[test]
    fn raw_is_checked_per_dword_by_payload() {
        let v = raw(16);
        assert_eq!(in_range(&v, &acc(0, 0, 4)), 0b1111);
        assert_eq!(in_range(&v, &acc(0, 8, 4)), 0b0011);
        assert_eq!(in_range(&v, &acc(0, 13, 1)), 0);
        assert_eq!(in_range(&v, &acc(0, 12, 1)), 1);
        assert_eq!(in_range(&v, &acc(0, 16, 1)), 0);
        assert_eq!(in_range(&v, &acc(0, u32::MAX - 1, 2)), 0, "no wrap");
        // All or nothing for a format access.
        assert_eq!(in_range(&v, &Access { whole: true, ..acc(0, 8, 4) }), 0);
        assert_eq!(in_range(&v, &Access { whole: true, ..acc(0, 0, 4) }), 0b1111);
        // Sub-dword payloads.
        assert_eq!(in_range(&v, &Access { bytes: 2, ..acc(0, 14, 1) }), 1);
        assert_eq!(in_range(&v, &Access { bytes: 2, ..acc(0, 15, 1) }), 0);
        // Raw with a stride: the index counts.
        let v = Vsharp { stride: 8, ..raw(16) };
        assert_eq!(in_range(&v, &acc(1, 4, 2)), 0b01);
    }

    #[test]
    fn structured_modes() {
        let v = Vsharp { base: 0, stride: 8, num_records: 3, swizzle: false, add_tid: false, oob_select: 1 };
        assert_eq!(in_range(&v, &acc(2, 100, 4)), 0b1111, "mode 1 ignores the offset");
        assert_eq!(in_range(&v, &acc(3, 0, 1)), 0);
        let v0 = Vsharp { oob_select: 0, ..v };
        assert_eq!(in_range(&v0, &acc(2, 4, 2)), 0b01, "mode 0: past the stride");
        assert_eq!(in_range(&v0, &acc(3, 0, 1)), 0);
        let tid = Vsharp { add_tid: true, ..v };
        assert_eq!(in_range(&tid, &Access { lane: 3, ..acc(0, 0, 1) }), 0);
        assert_eq!(in_range(&tid, &Access { lane: 2, ..acc(0, 0, 1) }), 1);
        let off = Vsharp { oob_select: 2, ..v };
        assert_eq!(in_range(&off, &acc(1000, 1000, 1)), 1);
        assert_eq!(in_range(&Vsharp { num_records: 0, ..off }, &acc(0, 0, 1)), 0);
    }

    #[test]
    fn scalar_buffer_loads() {
        assert_eq!(s_buffer_in_range(256, 248, 4), 0b0011);
        assert_eq!(s_buffer_in_range(256, 250, 1), 1, "dword aligned");
        assert_eq!(s_buffer_in_range(256, 256, 1), 0);
        assert_eq!(s_buffer_in_range(0, 0, 16), 0);
        assert_eq!(s_buffer_in_range(u32::MAX, u32::MAX - 3, 2), 0);
    }
}
