use crate::Rng;

// --- Packfile builders & Rust baselines ---

const PACK_HEADER: usize = 16;
const PACK_ENTRY: usize = 24;

pub(crate) fn make_packfile(count: usize) -> (Vec<u8>, Vec<u64>, Vec<u64>) {
    let mut rng = Rng(0xfeed_face_cafe_babe ^ count as u64);
    let mut hashes = Vec::with_capacity(count);
    for _ in 0..count {
        hashes.push(rng.next());
    }
    hashes.sort_unstable();
    hashes.dedup();
    while hashes.len() < count {
        hashes.push(hashes.last().copied().unwrap_or(0).wrapping_add(1));
    }
    let count = hashes.len();
    let payload_base = PACK_HEADER + count * PACK_ENTRY;
    let payload_len = 64usize;
    let total = payload_base + count * payload_len;
    let mut buf = vec![0u8; total];
    buf[..4].copy_from_slice(b"VSPK");
    buf[4..8].copy_from_slice(&1u32.to_le_bytes());
    buf[8..12].copy_from_slice(&(count as u32).to_le_bytes());
    for (i, &h) in hashes.iter().enumerate() {
        let at = PACK_HEADER + i * PACK_ENTRY;
        let off = (payload_base + i * payload_len) as u64;
        buf[at..at + 8].copy_from_slice(&h.to_le_bytes());
        buf[at + 8..at + 16].copy_from_slice(&off.to_le_bytes());
        buf[at + 16..at + 20].copy_from_slice(&(payload_len as u32).to_le_bytes());
    }
    let mut u64_view = Vec::with_capacity(total / 8);
    for c in buf.chunks_exact(8) {
        u64_view.push(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
    }
    (buf, u64_view, hashes)
}

#[inline(never)]
pub(crate) fn live_pack_get(map: &[u8], count: usize, key: u64) -> Option<(usize, usize)> {
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let at = PACK_HEADER + mid * PACK_ENTRY;
        let h = u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
        match h.cmp(&key) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                let off = u64::from_le_bytes(map[at + 8..at + 16].try_into().unwrap()) as usize;
                let len = u32::from_le_bytes(map[at + 16..at + 20].try_into().unwrap()) as usize;
                return (off <= map.len() && len <= map.len() - off).then_some((off, len));
            }
        }
    }
    None
}

#[inline(never)]
pub(crate) fn safe_rust_pack_bytes(map: &[u8], count: usize, key: u64) -> Option<(usize, usize)> {
    if count == 0 {
        return None;
    }
    let mut lo = 0usize;
    if count > 1 {
        let hi_bit = 63 - (count - 1).leading_zeros();
        let step = 1usize << hi_bit;
        let tail = count - step;
        let t_at = PACK_HEADER + tail * PACK_ENTRY;
        let t_hash = u64::from_le_bytes(map[t_at..t_at + 8].try_into().unwrap());
        lo = if t_hash <= key { tail } else { 0 };
        let mut b = hi_bit;
        while b > 0 {
            b -= 1;
            let mid = lo + (1usize << b);
            let at = PACK_HEADER + mid * PACK_ENTRY;
            let h = u64::from_le_bytes(map[at..at + 8].try_into().unwrap());
            lo = if h <= key { mid } else { lo };
        }
    }
    let at = PACK_HEADER + lo * PACK_ENTRY;
    if u64::from_le_bytes(map[at..at + 8].try_into().unwrap()) != key {
        return None;
    }
    let off = u64::from_le_bytes(map[at + 8..at + 16].try_into().unwrap()) as usize;
    let len = u32::from_le_bytes(map[at + 16..at + 20].try_into().unwrap()) as usize;
    (off <= map.len() && len <= map.len() - off).then_some((off, len))
}

#[inline(never)]
pub(crate) fn safe_rust_pack_u64(map_u64: &[u64], byte_len: usize, count: usize, key: u64) -> Option<(usize, usize)> {
    if count == 0 {
        return None;
    }
    let mut lo = 0usize;
    if count > 1 {
        let hi_bit = 63 - (count - 1).leading_zeros();
        let step = 1usize << hi_bit;
        let tail = count - step;
        let t_hash = map_u64[2 + tail * 3];
        lo = if t_hash <= key { tail } else { 0 };
        let mut b = hi_bit;
        while b > 0 {
            b -= 1;
            let mid = lo + (1usize << b);
            let h = map_u64[2 + mid * 3];
            lo = if h <= key { mid } else { lo };
        }
    }
    let at = 2 + lo * 3;
    if map_u64[at] != key {
        return None;
    }
    let off = map_u64[at + 1] as usize;
    let len = (map_u64[at + 2] & 0xffff_ffff) as usize;
    (off <= byte_len && len <= byte_len - off).then_some((off, len))
}

#[inline(never)]
pub(crate) fn safe_rust_pack_batch_u64(
    map_u64: &[u64],
    byte_len: usize,
    count: usize,
    keys: &[u64],
    out_off: &mut [u64],
    out_len: &mut [u64],
) {
    if count <= 1 {
        for (q, &k) in keys.iter().enumerate() {
            match safe_rust_pack_u64(map_u64, byte_len, count, k) {
                Some((o, l)) => {
                    out_off[q] = o as u64;
                    out_len[q] = l as u64;
                }
                None => {
                    out_off[q] = u64::MAX;
                    out_len[q] = 0;
                }
            }
        }
        return;
    }
    let hi_bit = 63 - (count - 1).leading_zeros();
    let step = 1usize << hi_bit;
    let tail = count - step;
    let t_hash = map_u64[2 + tail * 3];
    let mut q = 0usize;
    while q + 4 <= keys.len() {
        let (k0, k1, k2, k3) = (keys[q], keys[q + 1], keys[q + 2], keys[q + 3]);
        let mut lo0 = if t_hash <= k0 { tail } else { 0 };
        let mut lo1 = if t_hash <= k1 { tail } else { 0 };
        let mut lo2 = if t_hash <= k2 { tail } else { 0 };
        let mut lo3 = if t_hash <= k3 { tail } else { 0 };
        let mut s = step;
        while s > 1 {
            s >>= 1;
            let (m0, m1, m2, m3) = (lo0 + s, lo1 + s, lo2 + s, lo3 + s);
            let (f0, f1, f2, f3) = (2 + m0 * 3, 2 + m1 * 3, 2 + m2 * 3, 2 + m3 * 3);
            if (f0 | f1 | f2 | f3) >= map_u64.len() {
                break;
            }
            let (h0, h1, h2, h3) = (map_u64[f0], map_u64[f1], map_u64[f2], map_u64[f3]);
            lo0 += if h0 <= k0 { s } else { 0 };
            lo1 += if h1 <= k1 { s } else { 0 };
            lo2 += if h2 <= k2 { s } else { 0 };
            lo3 += if h3 <= k3 { s } else { 0 };
        }
        for (i, (lo, k)) in [(lo0, k0), (lo1, k1), (lo2, k2), (lo3, k3)].into_iter().enumerate() {
            let at = 2 + lo * 3;
            let o = map_u64[at + 1];
            let l = map_u64[at + 2] & 0xffff_ffff;
            if map_u64[at] == k && o <= byte_len as u64 && l <= byte_len as u64 - o {
                out_off[q + i] = o;
                out_len[q + i] = l;
            } else {
                out_off[q + i] = u64::MAX;
                out_len[q + i] = 0;
            }
        }
        q += 4;
    }
    while q < keys.len() {
        match safe_rust_pack_u64(map_u64, byte_len, count, keys[q]) {
            Some((o, l)) => {
                out_off[q] = o as u64;
                out_len[q] = l as u64;
            }
            None => {
                out_off[q] = u64::MAX;
                out_len[q] = 0;
            }
        }
        q += 1;
    }
}

