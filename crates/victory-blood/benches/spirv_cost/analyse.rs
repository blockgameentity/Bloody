use victory_blood::spirv_cost::{AnalyseStatus, RawSpirvCost};
use crate::spirv::*;

// --- Matched single-pass stamped-scratch safe Rust exact analyser ---

pub(crate) struct RustScratch {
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

impl Default for RustScratch {
    fn default() -> Self {
        Self {
            stamp: 0,
            id_keys: vec![0; 4096],
            id_stamps: vec![0; 4096],
            id_vals: vec![0; 4096],
            lbl_keys: vec![0; 16384],
            lbl_stamps: vec![0; 16384],
            lbl_insts: vec![0; 16384],
            lbl_codes: vec![0; 16384],
            loop_hdr_inst: vec![0; 1024],
            loop_hdr_code: vec![0; 1024],
            loop_merge_id: vec![0; 1024],
            loop_aux: vec![0; 1024],
            call_inst: vec![0; 16384],
            call_callee: vec![0; 16384],
            fwd_callee: vec![0; 4096],
        }
    }
}

#[inline(never)]
pub(crate) fn safe_rust_spirv_analyse(words: &[u32], s: &mut RustScratch) -> AnalyseStatus {
    let n = words.len();
    if n < 5 || words[0] != MAGIC {
        return AnalyseStatus::Invalid;
    }
    s.stamp = s.stamp.wrapping_add(1);
    if s.stamp == 0 {
        s.id_stamps.fill(0);
        s.lbl_stamps.fill(0);
        s.stamp = 1;
    }
    let stamp = s.stamp;
    let id_mask = s.id_keys.len() - 1;
    let lbl_mask = s.lbl_keys.len() - 1;
    let id_limit = (s.id_keys.len() >> 1) + (s.id_keys.len() >> 2);
    let lbl_limit = (s.lbl_keys.len() >> 1) + (s.lbl_keys.len() >> 2);
    let loop_cap = s.loop_hdr_inst.len();
    let call_cap = s.call_inst.len();
    let fwd_cap = s.fwd_callee.len();

    let (mut insts, mut functions, mut total_calls) = (0u64, 0u64, 0u64);
    let (mut dont_inline, mut guard_calls, mut resolve_calls) = (0u64, 0u64, 0u64);
    let (mut id_count, mut lbl_count, mut loop_count, mut entry_call_count, mut fwd_count) = (0, 0, 0, 0, 0);
    let (mut has_entry, mut entry_id, mut saw_func) = (false, 0u32, false);
    let (mut in_func, mut in_entry) = (0u64, 0u64);
    let (mut inst_idx, mut entry_code, mut block_inst, mut block_code) = (0u32, 0u32, 0u32, 0u32);

    let get_id = |keys: &[u32], stamps: &[u32], vals: &[u32], key: u32| -> u32 {
        let mut slot = ((key.wrapping_mul(HASH_MIX)) >> 16) as usize & id_mask;
        for _ in 0..=id_mask {
            if stamps[slot] != stamp {
                return 0;
            }
            if keys[slot] == key {
                return vals[slot];
            }
            slot = (slot + 1) & id_mask;
        }
        0
    };

    let mut at = 5usize;
    while at < n {
        let word = words[at];
        let wc = (word >> 16) as usize;
        let op = word & 0xffff;
        if wc == 0 || wc > n - at {
            return AnalyseStatus::Invalid;
        }
        if op.wrapping_sub(58) < 188 {
            insts += in_func;
            entry_code = entry_code.wrapping_add(in_entry as u32);
            inst_idx = inst_idx.wrapping_add(1);
            at += wc;
            continue;
        }
        let is_code = rs_is_code(op);
        insts += in_func & is_code;
        if rs_is_special(op) {
            match op {
                OP_FUNCTION => {
                    let fid = if wc > 2 { words[at + 2] } else { 0 };
                    let ctrl = if wc > 3 { words[at + 3] } else { 0 };
                    let di_flag = if ctrl & DONT_INLINE != 0 { FLAG_DONT_INLINE } else { 0 };
                    if id_count >= id_limit {
                        return AnalyseStatus::Fallback;
                    }
                    let mut slot = ((fid.wrapping_mul(HASH_MIX)) >> 16) as usize & id_mask;
                    let mut inserted = false;
                    for _ in 0..=id_mask {
                        if s.id_stamps[slot] != stamp {
                            s.id_stamps[slot] = stamp;
                            s.id_keys[slot] = fid;
                            s.id_vals[slot] = FLAG_SEEN_FUNC | di_flag;
                            inserted = true;
                            break;
                        }
                        if s.id_keys[slot] == fid {
                            let prev = s.id_vals[slot];
                            if prev & FLAG_SEEN_FUNC != 0 {
                                return AnalyseStatus::Fallback;
                            }
                            s.id_vals[slot] = (prev & !0xc) | FLAG_SEEN_FUNC | di_flag;
                            inserted = true;
                            break;
                        }
                        slot = (slot + 1) & id_mask;
                    }
                    if !inserted {
                        return AnalyseStatus::Fallback;
                    }
                    id_count += 1;
                    functions += 1;
                    saw_func = true;
                    in_func = 1;
                    in_entry = u64::from(has_entry && fid == entry_id);
                }
                OP_FUNCTION_END => {
                    in_func = 0;
                    in_entry = 0;
                }
                OP_FUNCTION_CALL if in_func != 0 => {
                    let callee = if wc > 3 { words[at + 3] } else { 0 };
                    total_calls += 1;
                    let flags = get_id(&s.id_keys, &s.id_stamps, &s.id_vals, callee);
                    guard_calls += u64::from(flags & FLAG_GUARD);
                    resolve_calls += u64::from((flags & FLAG_RESOLVE) >> 1);
                    if flags & FLAG_SEEN_FUNC != 0 {
                        dont_inline += u64::from((flags & FLAG_DONT_INLINE) >> 2);
                    } else {
                        if fwd_count >= fwd_cap {
                            return AnalyseStatus::Fallback;
                        }
                        s.fwd_callee[fwd_count] = callee;
                        fwd_count += 1;
                    }
                    if in_entry != 0 {
                        if entry_call_count >= call_cap {
                            return AnalyseStatus::Fallback;
                        }
                        s.call_inst[entry_call_count] = inst_idx;
                        s.call_callee[entry_call_count] = callee;
                        entry_call_count += 1;
                    }
                }
                OP_LABEL if in_entry != 0 => {
                    let lid = if wc > 1 { words[at + 1] } else { 0 };
                    if lbl_count >= lbl_limit {
                        return AnalyseStatus::Fallback;
                    }
                    block_inst = inst_idx;
                    block_code = entry_code;
                    let mut slot = ((lid.wrapping_mul(HASH_MIX)) >> 16) as usize & lbl_mask;
                    let mut ok = false;
                    for _ in 0..=lbl_mask {
                        if s.lbl_stamps[slot] != stamp {
                            s.lbl_stamps[slot] = stamp;
                            s.lbl_keys[slot] = lid;
                            s.lbl_insts[slot] = inst_idx;
                            s.lbl_codes[slot] = entry_code;
                            ok = true;
                            break;
                        }
                        if s.lbl_keys[slot] == lid {
                            s.lbl_insts[slot] = inst_idx;
                            s.lbl_codes[slot] = entry_code;
                            ok = true;
                            break;
                        }
                        slot = (slot + 1) & lbl_mask;
                    }
                    if !ok {
                        return AnalyseStatus::Fallback;
                    }
                    lbl_count += 1;
                }
                OP_LOOP_MERGE if in_entry != 0 => {
                    let mid = if wc > 1 { words[at + 1] } else { 0 };
                    if loop_count >= loop_cap {
                        return AnalyseStatus::Fallback;
                    }
                    s.loop_hdr_inst[loop_count] = block_inst;
                    s.loop_hdr_code[loop_count] = block_code;
                    s.loop_merge_id[loop_count] = mid;
                    loop_count += 1;
                }
                OP_NAME => {
                    if saw_func {
                        return AnalyseStatus::Fallback;
                    }
                    let nid = if wc > 1 { words[at + 1] } else { 0 };
                    let tag = rs_classify_name(words, at + 2, wc);
                    if tag != 0 {
                        if id_count >= id_limit {
                            return AnalyseStatus::Fallback;
                        }
                        let mut slot = ((nid.wrapping_mul(HASH_MIX)) >> 16) as usize & id_mask;
                        for _ in 0..=id_mask {
                            if s.id_stamps[slot] != stamp {
                                s.id_stamps[slot] = stamp;
                                s.id_keys[slot] = nid;
                                s.id_vals[slot] = tag;
                                break;
                            }
                            if s.id_keys[slot] == nid {
                                s.id_vals[slot] = (s.id_vals[slot] & !3) | tag;
                                break;
                            }
                            slot = (slot + 1) & id_mask;
                        }
                        id_count += 1;
                    } else if get_id(&s.id_keys, &s.id_stamps, &s.id_vals, nid) & 3 != 0 {
                        let mut slot = ((nid.wrapping_mul(HASH_MIX)) >> 16) as usize & id_mask;
                        for _ in 0..=id_mask {
                            if s.id_stamps[slot] != stamp {
                                break;
                            }
                            if s.id_keys[slot] == nid {
                                s.id_vals[slot] &= !3;
                                break;
                            }
                            slot = (slot + 1) & id_mask;
                        }
                    }
                }
                OP_ENTRY_POINT if !has_entry => {
                    entry_id = if wc > 2 { words[at + 2] } else { 0 };
                    has_entry = true;
                }
                _ => {}
            }
        }
        entry_code = entry_code.wrapping_add((in_entry & is_code) as u32);
        inst_idx = inst_idx.wrapping_add(1);
        at += wc;
    }

    for &callee in &s.fwd_callee[..fwd_count] {
        let flags = get_id(&s.id_keys, &s.id_stamps, &s.id_vals, callee);
        dont_inline += u64::from((flags & FLAG_DONT_INLINE) >> 2);
    }

    let mut range_count = 0usize;
    for li in 0..loop_count {
        let mid = s.loop_merge_id[li];
        let mut slot = ((mid.wrapping_mul(HASH_MIX)) >> 16) as usize & lbl_mask;
        let mut found = None;
        for _ in 0..=lbl_mask {
            if s.lbl_stamps[slot] != stamp {
                break;
            }
            if s.lbl_keys[slot] == mid {
                found = Some((s.lbl_insts[slot], s.lbl_codes[slot]));
                break;
            }
            slot = (slot + 1) & lbl_mask;
        }
        let h_inst = s.loop_hdr_inst[li];
        if let Some((m_inst, m_code)) = found
            && m_inst > h_inst
        {
            s.loop_hdr_inst[range_count] = h_inst;
            s.loop_hdr_code[range_count] = s.loop_hdr_code[li];
            s.loop_merge_id[range_count] = m_inst;
            s.loop_aux[range_count] = m_code;
            range_count += 1;
        }
    }

    let (mut win_calls, mut win_di, mut win_insts) = (0u32, 0u32, 0u32);
    if range_count > 0 {
        if range_count * 2 > fwd_cap {
            return AnalyseStatus::Fallback;
        }
        for ri in 0..range_count {
            let (h0, m0) = (s.loop_hdr_inst[ri], s.loop_merge_id[ri]);
            for rj in (ri + 1)..range_count {
                let (h1, m1) = (s.loop_hdr_inst[rj], s.loop_merge_id[rj]);
                if (h0 == h1 && m0 == m1)
                    || (h0 < h1 && h1 < m0 && m0 < m1)
                    || (h1 < h0 && h0 < m1 && m1 < m0)
                {
                    return AnalyseStatus::Fallback;
                }
            }
            s.fwd_callee[ri] = 0;
            s.fwd_callee[range_count + ri] = 0;
        }
        for ci in 0..entry_call_count {
            let p = s.call_inst[ci];
            let mut best = None;
            for k in 0..range_count {
                let (h, m) = (s.loop_hdr_inst[k], s.loop_merge_id[k]);
                if h <= p && p < m {
                    let span = m - h;
                    if best.is_none_or(|(_, bs)| span < bs) {
                        best = Some((k, span));
                    }
                }
            }
            if let Some((k, _)) = best {
                s.fwd_callee[k] += 1;
                let flags = get_id(&s.id_keys, &s.id_stamps, &s.id_vals, s.call_callee[ci]);
                s.fwd_callee[range_count + k] += (flags & FLAG_DONT_INLINE) >> 2;
            }
        }
        let mut win_k = 0usize;
        let mut win_span = s.loop_merge_id[0] - s.loop_hdr_inst[0];
        win_calls = s.fwd_callee[0];
        win_di = s.fwd_callee[range_count];
        for k in 1..range_count {
            let nc = s.fwd_callee[k];
            let sp = s.loop_merge_id[k] - s.loop_hdr_inst[k];
            if nc > win_calls || (nc == win_calls && sp < win_span) {
                win_k = k;
                win_calls = nc;
                win_di = s.fwd_callee[range_count + k];
                win_span = sp;
            }
        }
        let (wh, wm) = (s.loop_hdr_inst[win_k], s.loop_merge_id[win_k]);
        let mut owned = s.loop_aux[win_k] - s.loop_hdr_code[win_k];
        for c in 0..range_count {
            if c == win_k {
                continue;
            }
            let (ch, cm) = (s.loop_hdr_inst[c], s.loop_merge_id[c]);
            if wh <= ch && cm <= wm {
                let direct = (0..range_count).all(|mk| {
                    mk == win_k
                        || mk == c
                        || !(wh <= s.loop_hdr_inst[mk]
                            && s.loop_merge_id[mk] <= wm
                            && s.loop_hdr_inst[mk] <= ch
                            && cm <= s.loop_merge_id[mk])
                });
                if direct {
                    owned -= s.loop_aux[c] - s.loop_hdr_code[c];
                }
            }
        }
        win_insts = owned;
    }

    AnalyseStatus::Ok(RawSpirvCost {
        bytes: (n as u64) << 2,
        insts,
        functions: functions as u32,
        loops: range_count as u32,
        loop_calls: win_calls,
        loop_dont_inline: win_di,
        loop_insts: win_insts,
        calls: total_calls as u32,
        dont_inline: dont_inline as u32,
        guard: guard_calls as u32,
        resolve: resolve_calls as u32,
    })
}

