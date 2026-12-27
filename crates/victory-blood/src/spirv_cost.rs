//! Zero-`setjmp`, 100%-safe Blood kernels for:
//! - Single-pass SPIR-V cost/opcode/function/guard classification (`blood/kernels/spirv_cost.blood`).
//! - Branchless pow2 binary search over `shaders.pack` 24-byte index table.

unsafe extern "C" {
    fn victory_blood_spirv_cost_scan(
        words: *const u32,
        words_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_spirv_cost_analyse(
        words: *const u32,
        words_len: usize,
        stamp: u32,
        id_keys: *mut u32,
        id_keys_len: usize,
        id_stamps: *mut u32,
        id_stamps_len: usize,
        id_vals: *mut u32,
        id_vals_len: usize,
        lbl_keys: *mut u32,
        lbl_keys_len: usize,
        lbl_stamps: *mut u32,
        lbl_stamps_len: usize,
        lbl_insts: *mut u32,
        lbl_insts_len: usize,
        lbl_codes: *mut u32,
        lbl_codes_len: usize,
        loop_hdr_inst: *mut u32,
        loop_hdr_inst_len: usize,
        loop_hdr_code: *mut u32,
        loop_hdr_code_len: usize,
        loop_merge_id: *mut u32,
        loop_merge_id_len: usize,
        loop_aux: *mut u32,
        loop_aux_len: usize,
        call_inst: *mut u32,
        call_inst_len: usize,
        call_callee: *mut u32,
        call_callee_len: usize,
        fwd_callee: *mut u32,
        fwd_callee_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u32;

    fn victory_blood_packfile_lookup_u64(
        map_u64: *const u64,
        map_u64_len: usize,
        byte_len: u64,
        count: u64,
        key: u64,
        out_slice: *mut u64,
        out_slice_len: usize,
    ) -> u32;

    fn victory_blood_packfile_lookup_batch_u64(
        map_u64: *const u64,
        map_u64_len: usize,
        byte_len: u64,
        count: u64,
        keys: *const u64,
        keys_len: usize,
        out_offsets: *mut u64,
        out_offsets_len: usize,
        out_lens: *mut u64,
        out_lens_len: usize,
    ) -> u32;
}

/// Summary produced by the single-pass zero-allocation SPIR-V scanner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpirvScanSummary {
    pub bytes: u64,
    pub insts: u64,
    pub functions: u64,
    pub calls: u64,
    pub entry_loops: u64,
    pub entry_labels: u64,
    pub guard_names: u64,
    pub resolve_names: u64,
    pub dont_inline_funcs: u64,
    pub entry_id: u32,
}

/// Exact static cost matching `victory_shaders::spirv_cost::SpirvCost`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawSpirvCost {
    pub bytes: u64,
    pub insts: u64,
    pub functions: u32,
    pub loops: u32,
    pub loop_calls: u32,
    pub loop_dont_inline: u32,
    pub loop_insts: u32,
    pub calls: u32,
    pub dont_inline: u32,
    pub guard: u32,
    pub resolve: u32,
}

/// Outcome of [`analyse_with_scratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalyseStatus {
    Invalid,
    Ok(RawSpirvCost),
    Fallback,
}

/// Reusable thread-local stamped scratch buffers (zero per-call allocation or `memset`).
pub struct SpirvScratch {
    stamp: u32,
    id_keys: Vec<u32>,
    id_stamps: Vec<u32>,
    id_vals: Vec<u32>,
    lbl_keys: Vec<u32>,
    lbl_stamps: Vec<u32>,
    lbl_insts: Vec<u32>,
    lbl_codes: Vec<u32>,
    loop_hdr_inst: Vec<u32>,
    loop_hdr_code: Vec<u32>,
    loop_merge_id: Vec<u32>,
    loop_aux: Vec<u32>,
    call_inst: Vec<u32>,
    call_callee: Vec<u32>,
    fwd_callee: Vec<u32>,
}

impl Default for SpirvScratch {
    fn default() -> Self {
        Self::new(4096, 16384, 1024, 16384, 4096)
    }
}

impl SpirvScratch {
    pub fn new(id_cap: usize, lbl_cap: usize, loop_cap: usize, call_cap: usize, fwd_cap: usize) -> Self {
        let id_cap = id_cap.next_power_of_two().max(16);
        let lbl_cap = lbl_cap.next_power_of_two().max(16);
        Self {
            stamp: 0,
            id_keys: vec![0; id_cap],
            id_stamps: vec![0; id_cap],
            id_vals: vec![0; id_cap],
            lbl_keys: vec![0; lbl_cap],
            lbl_stamps: vec![0; lbl_cap],
            lbl_insts: vec![0; lbl_cap],
            lbl_codes: vec![0; lbl_cap],
            loop_hdr_inst: vec![0; loop_cap],
            loop_hdr_code: vec![0; loop_cap],
            loop_merge_id: vec![0; loop_cap],
            loop_aux: vec![0; loop_cap],
            call_inst: vec![0; call_cap],
            call_callee: vec![0; call_cap],
            fwd_callee: vec![0; fwd_cap],
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.id_stamps.fill(0);
            self.lbl_stamps.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Runs the zero-allocation single-pass SPIR-V classifier in Blood.
#[inline]
pub fn scan(words: &[u32]) -> Option<SpirvScanSummary> {
    let mut out = [0u64; 10];
    // SAFETY: live slices with exact lengths; Blood validates header and instruction bounds.
    let ok = unsafe { victory_blood_spirv_cost_scan(words.as_ptr(), words.len(), out.as_mut_ptr(), out.len()) };
    if ok != 1 {
        return None;
    }
    Some(SpirvScanSummary {
        bytes: out[0],
        insts: out[1],
        functions: out[2],
        calls: out[3],
        entry_loops: out[4],
        entry_labels: out[5],
        guard_names: out[6],
        resolve_names: out[7],
        dont_inline_funcs: out[8],
        entry_id: out[9] as u32,
    })
}

/// Runs the exact single-pass SPIR-V cost analyser in Blood with reusable scratch.
#[inline]
pub fn analyse_with_scratch(words: &[u32], scratch: &mut SpirvScratch) -> AnalyseStatus {
    let stamp = scratch.next_stamp();
    let mut out = [0u64; 11];
    // SAFETY: all pointers are live disjoint slices with matching lengths.
    let rc = unsafe {
        victory_blood_spirv_cost_analyse(
            words.as_ptr(),
            words.len(),
            stamp,
            scratch.id_keys.as_mut_ptr(),
            scratch.id_keys.len(),
            scratch.id_stamps.as_mut_ptr(),
            scratch.id_stamps.len(),
            scratch.id_vals.as_mut_ptr(),
            scratch.id_vals.len(),
            scratch.lbl_keys.as_mut_ptr(),
            scratch.lbl_keys.len(),
            scratch.lbl_stamps.as_mut_ptr(),
            scratch.lbl_stamps.len(),
            scratch.lbl_insts.as_mut_ptr(),
            scratch.lbl_insts.len(),
            scratch.lbl_codes.as_mut_ptr(),
            scratch.lbl_codes.len(),
            scratch.loop_hdr_inst.as_mut_ptr(),
            scratch.loop_hdr_inst.len(),
            scratch.loop_hdr_code.as_mut_ptr(),
            scratch.loop_hdr_code.len(),
            scratch.loop_merge_id.as_mut_ptr(),
            scratch.loop_merge_id.len(),
            scratch.loop_aux.as_mut_ptr(),
            scratch.loop_aux.len(),
            scratch.call_inst.as_mut_ptr(),
            scratch.call_inst.len(),
            scratch.call_callee.as_mut_ptr(),
            scratch.call_callee.len(),
            scratch.fwd_callee.as_mut_ptr(),
            scratch.fwd_callee.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    match rc {
        0 => AnalyseStatus::Invalid,
        1 => AnalyseStatus::Ok(RawSpirvCost {
            bytes: out[0],
            insts: out[1],
            functions: out[2] as u32,
            loops: out[3] as u32,
            loop_calls: out[4] as u32,
            loop_dont_inline: out[5] as u32,
            loop_insts: out[6] as u32,
            calls: out[7] as u32,
            dont_inline: out[8] as u32,
            guard: out[9] as u32,
            resolve: out[10] as u32,
        }),
        _ => AnalyseStatus::Fallback,
    }
}

/// Runs the exact single-pass SPIR-V cost analyser using thread-local scratch buffers.
#[inline]
pub fn analyse(words: &[u32]) -> AnalyseStatus {
    thread_local! {
        static SCRATCH: std::cell::RefCell<SpirvScratch> = std::cell::RefCell::new(SpirvScratch::default());
    }
    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        analyse_with_scratch(words, &mut s)
    })
}

/// Branchless pow2 binary search over `shaders.pack` viewed as `u64` words.
/// Returns `Some((offset, len))` on hit, `None` on miss.
#[inline]
pub fn packfile_lookup_u64(map_u64: &[u64], byte_len: usize, count: usize, key: u64) -> Option<(usize, usize)> {
    let mut out = [0u64; 2];
    // SAFETY: live slices with exact lengths; Blood validates table and payload bounds.
    let hit = unsafe {
        victory_blood_packfile_lookup_u64(
            map_u64.as_ptr(),
            map_u64.len(),
            byte_len as u64,
            count as u64,
            key,
            out.as_mut_ptr(),
            out.len(),
        )
    };
    (hit == 1).then_some((out[0] as usize, out[1] as usize))
}

/// 4-way interleaved branchless pow2 binary search over `shaders.pack` viewed as `u64` words.
/// Writes `(offset, len)` or `(u64::MAX, 0)` for misses.
#[inline]
pub fn packfile_lookup_batch_u64(
    map_u64: &[u64],
    byte_len: usize,
    count: usize,
    keys: &[u64],
    out_offsets: &mut [u64],
    out_lens: &mut [u64],
) -> bool {
    // SAFETY: live slices with exact lengths; Blood validates table and payload bounds.
    unsafe {
        victory_blood_packfile_lookup_batch_u64(
            map_u64.as_ptr(),
            map_u64.len(),
            byte_len as u64,
            count as u64,
            keys.as_ptr(),
            keys.len(),
            out_offsets.as_mut_ptr(),
            out_offsets.len(),
            out_lens.as_mut_ptr(),
            out_lens.len(),
        ) == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_fixture(count: usize) -> (Vec<u8>, Vec<u64>, Vec<u64>) {
        let mut x = 0xdead_beef_1234_5678u64 ^ count as u64;
        let mut hashes = Vec::with_capacity(count);
        for _ in 0..count {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            hashes.push(x);
        }
        hashes.sort_unstable();
        hashes.dedup();
        let count = hashes.len();
        let base = 16 + count * 24;
        let mut buf = vec![0u8; base + count * 32];
        buf[..4].copy_from_slice(b"VSPK");
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        buf[8..12].copy_from_slice(&(count as u32).to_le_bytes());
        for (i, &h) in hashes.iter().enumerate() {
            let at = 16 + i * 24;
            let off = (base + i * 32) as u64;
            buf[at..at + 8].copy_from_slice(&h.to_le_bytes());
            buf[at + 8..at + 16].copy_from_slice(&off.to_le_bytes());
            buf[at + 16..at + 20].copy_from_slice(&32u32.to_le_bytes());
        }
        let u64s: Vec<u64> = buf
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        (buf, u64s, hashes)
    }

    #[test]
    fn packfile_lookup_edge_counts() {
        for count in [0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 255] {
            let (buf, u64s, hashes) = pack_fixture(count);
            let mut keys = hashes.clone();
            keys.push(0);
            keys.push(u64::MAX);
            keys.push(0x1357_9bdf_2468_ace0);
            let mut offs = vec![0u64; keys.len()];
            let mut lens = vec![0u64; keys.len()];
            assert!(packfile_lookup_batch_u64(&u64s, buf.len(), hashes.len(), &keys, &mut offs, &mut lens));
            for (i, &k) in keys.iter().enumerate() {
                let single = packfile_lookup_u64(&u64s, buf.len(), hashes.len(), k);
                if let Some(pos) = hashes.iter().position(|&h| h == k) {
                    let want = ((16 + hashes.len() * 24 + pos * 32) as u64, 32u64);
                    assert_eq!((offs[i], lens[i]), want, "count={count} key={k:#x}");
                    assert_eq!(single, Some((want.0 as usize, want.1 as usize)));
                } else {
                    assert_eq!((offs[i], lens[i]), (u64::MAX, 0), "count={count} miss key={k:#x}");
                    assert_eq!(single, None);
                }
            }
        }
    }

    #[test]
    fn spirv_scan_and_analyse_reject_invalid() {
        assert!(scan(&[]).is_none());
        assert!(scan(&[1, 2, 3, 4, 5]).is_none());
        assert!(scan(&[0x0723_0203, 0, 0, 0, 0, 0x0005_0001]).is_none());
        assert_eq!(analyse(&[1, 2, 3, 4, 5]), AnalyseStatus::Invalid);
        assert_eq!(analyse(&[0x0723_0203, 0, 0, 0, 0, 0x0005_0001]), AnalyseStatus::Invalid);
        let empty = scan(&[0x0723_0203, 0, 0, 0, 0]).unwrap();
        assert_eq!((empty.bytes, empty.insts, empty.functions), (20, 0, 0));
    }
}
