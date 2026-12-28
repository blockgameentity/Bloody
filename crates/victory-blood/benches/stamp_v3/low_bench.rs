#[inline(never)]
#[allow(clippy::too_many_arguments)] // bench mirrors Blood low_walk_rec kernel args
fn low_walk_rec_rust(
    table: &[[u32; 8]],
    lo0: u64,
    hi0: u64,
    delta: u64,
    tags: &[u32; 1024],
    is_buf: &[u64; 16],
    shapes: &[LowShape; 1024],
    unidx: &[AtomicU64; 1024],
    wgen: &AtomicU64,
    wcnt: &AtomicU64,
    tex_keys: &mut [u64; 16],
    tex_vol: &mut [u32; 16],
    cbv_stride: u32,
) -> (u64, u32, u32, u64, usize) {
    const TAG: u32 = 0x4549_5676;
    let mut done = 0u64;
    let mut stamped = 0u32;
    let mut left = 0u32;
    let mut bytes = 0u64;
    let mut tex_len = 0usize;
    let mut last_page = u64::MAX;
    // Head check (matches `low_walk_rec`).
    let mut has_head = false;
    for s in table.iter().take(4) {
        let kind = s[2] >> 30;
        if s[0] == TAG && (kind == 1 || kind == 2) {
            has_head = true;
            break;
        }
    }
    if !has_head {
        return (0, 0, 0, 0, 0);
    }
    for (i, s) in table.iter().enumerate() {
        let w0 = s[0];
        if w0 != TAG {
            if w0 == 0 && s[1] == 0 && s[2] == 0 {
                continue;
            }
            break;
        }
        let w1 = s[1];
        let w2 = s[2];
        let kind = w2 >> 30;
        let mut is_srv = false;
        let mut owner_addr = 0u64;
        let mut owner_id = 0u32;
        let mut volatile = 0u32;
        let (buf, size, word6) = if kind == 1 {
            let payload = (u64::from(w2 & 0x3fff_ffff) << 32) | u64::from(w1);
            let code = (payload >> 47) as u32;
            let sz = if (code >> 14) == 0 { code } else { (code & 0x3fff) << 8 };
            (payload & 0x0000_7fff_ffff_ffff, sz, cbv_stride)
        } else if kind == 2 {
            let payload = (u64::from(w2 & 0x3fff_ffff) << 32) | u64::from(w1);
            let id = (payload >> 40) as u32;
            let addr = payload & 0x0000_00ff_ffff_ffff;
            let sidx = (id & 1023) as usize;
            if addr != 0 && (addr >> 32) == 0 && tags[sidx] == id + 1 && ((is_buf[sidx >> 6] >> (sidx & 63)) & 1) != 0 {
                let sh = &shapes[sidx];
                if (sh.flags & 1) == 0 {
                    is_srv = true;
                    volatile = (sh.flags >> 1) & 1;
                    owner_addr = addr;
                    owner_id = id;
                }
                (addr.wrapping_add(sh.off), sh.size, sh.word6)
            } else {
                left += 1;
                continue;
            }
        } else {
            left += 1;
            continue;
        };
        if size == 0 || buf < lo0 || buf.wrapping_add(u64::from(size)) > hi0 {
            left += 1;
            continue;
        }
        let mut needs_alias = 0u32;
        if is_srv {
            if tex_len >= 16 {
                left += 1;
                continue;
            }
            let wg = wgen.load(Ordering::Acquire);
            let wc = wcnt.load(Ordering::Acquire);
            if (wg & 1) != 0 || wc != 0 {
                needs_alias = 2;
            }
        }
        let dev = buf.wrapping_add(delta);
        let seal = seal_of(w1, w2);
        let want8 = u64::from(w2) | (u64::from(size) << 32);
        let want24 = u64::from(word6) | (u64::from(seal) << 32);
        let sp = s.as_ptr() as *const u64;
        let old24 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(3) as *mut u64).load(Ordering::Acquire) };
        let old8 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(1) as *mut u64).load(Ordering::Acquire) };
        let old16 = unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(2) as *mut u64).load(Ordering::Acquire) };
        let held = old24 == want24
            && old8 == want8
            && old16 == dev
            && unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(1) as *mut u64).load(Ordering::Acquire) } == want8
            && unsafe { std::sync::atomic::AtomicU64::from_ptr(sp.add(3) as *mut u64).load(Ordering::Acquire) } == want24
            && s[0] == TAG && s[1] == w1;
        if !held {
            left += 1;
            continue;
        }
        if is_srv && !tex_keys[..tex_len].contains(&owner_addr) && tex_len < 16 {
            tex_keys[tex_len] = owner_addr;
            tex_vol[tex_len] = volatile | needs_alias | (owner_id << 2);
            tex_len += 1;
        }
        let page = buf >> 12;
        if page != last_page {
            let gr = page % 65521;
            let wi = (gr >> 6) as usize;
            let bit = 1u64 << (gr & 63);
            if (unidx[wi].load(Ordering::Relaxed) & bit) == 0 {
                unidx[wi].fetch_or(bit, Ordering::SeqCst);
            }
            last_page = page;
        }
        done |= 1u64 << i;
        stamped += 1;
        bytes += u64::from(size);
    }
    (done, stamped, left, bytes, tex_len)
}

#[allow(dead_code)] // called by stamp_v3, not stamp_v4
fn bench_low_walk_rec() {
    const TAG: u32 = 0x4549_5676;
    const LO: u64 = 0xf470_0000;
    const HI: u64 = 1u64 << 32;
    const DELTA: u64 = 0x7b40_0000u64.wrapping_sub(LO);
    let n_tables = 512usize;
    let max_slots = 16usize;
    let mut mem = vec![[0u64; 4]; n_tables * max_slots];
    let mut tags = [0u32; 1024];
    let mut is_buf = [0u64; 16];
    let mut shapes = [LowShape::default(); 1024];
    tags[3] = 4;
    is_buf[0] = 1 << 3;
    shapes[3] = LowShape { off: 64, size: 128, word6: 16, flags: 2, pad: 0 };

    for t in 0..n_tables {
        for s in 0..max_slots {
            let slot_p = mem[t * max_slots + s].as_mut_ptr() as *mut u32;
            let (w1, w2) = if s % 4 == 0 {
                let p = (3u64 << 40) | (LO + ((t * 16 + s) as u64) * 0x1000);
                (p as u32, (2u32 << 30) | (p >> 32) as u32)
            } else {
                let p = (256u64 << 47) | (LO + ((t * 16 + s) as u64) * 0x1000);
                (p as u32, (1u32 << 30) | (p >> 32) as u32)
            };
            let dev = if s % 4 == 0 { LO + ((t * 16 + s) as u64) * 0x1000 + 64 + DELTA } else { LO + ((t * 16 + s) as u64) * 0x1000 + DELTA };
            let sz = if s % 4 == 0 { 128 } else { 256 };
            unsafe {
                slot_p.write(TAG);
                slot_p.add(1).write(w1);
                slot_p.add(2).write(w2);
                slot_p.add(3).write(sz);
                slot_p.add(4).write(dev as u32);
                slot_p.add(5).write((dev >> 32) as u32);
                slot_p.add(6).write(16);
                slot_p.add(7).write(seal_of(w1, w2));
            }
        }
    }
    let unidx: Box<[AtomicU64; 1024]> = Box::new(std::array::from_fn(|_| AtomicU64::new(!0u64)));
    let wgen = AtomicU64::new(0);
    let wcnt = AtomicU64::new(0);
    let mut tkeys = [0u64; 16];
    let mut tvol = [0u32; 16];
    let rounds = 7usize;
    let iters = 30usize;
    let mut ns_v2 = vec![0.0f64; rounds];
    let mut ns_v3 = vec![0.0f64; rounds];
    let mut ns_m = vec![0.0f64; rounds];
    let mut allocs = [0u64; 3];

    for r in 0..rounds {
        let a0 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t0 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let mut args = LowStampArgs {
                    table_addr: mem[t * max_slots].as_ptr() as u64,
                    max_slots: max_slots as u64,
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
                assert!(unsafe { victory_blood::low_stamp::walk(&mut args) });
                black_box(args.stamped);
            }
        }
        ns_v2[r] = (cpu_ns() - t0) as f64 / (iters * n_tables) as f64;
        allocs[0] += ALLOC_CALLS.load(Ordering::Relaxed) - a0;

        let a1 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t1 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let mut args = LowStampArgs {
                    table_addr: mem[t * max_slots].as_ptr() as u64,
                    max_slots: max_slots as u64,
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
                assert!(unsafe { low_walk_rec(&mut args) });
                black_box(args.stamped);
            }
        }
        ns_v3[r] = (cpu_ns() - t1) as f64 / (iters * n_tables) as f64;
        allocs[1] += ALLOC_CALLS.load(Ordering::Relaxed) - a1;

        let a2 = ALLOC_CALLS.load(Ordering::Relaxed);
        let t2 = cpu_ns();
        for _iter_i in 0..iters {
            for t in 0..n_tables {
                let ptr = mem[t * max_slots].as_ptr() as *const [u32; 8];
                let slice = unsafe { std::slice::from_raw_parts(ptr, max_slots) };
                let (done, stamped, left, bytes, tex_len) = low_walk_rec_rust(
                    slice, LO, HI, DELTA, &tags, &is_buf, &shapes, &unidx, &wgen, &wcnt,
                    &mut tkeys, &mut tvol, 16,
                );
                black_box((done, stamped, left, bytes, tex_len));
            }
        }
        ns_m[r] = (cpu_ns() - t2) as f64 / (iters * n_tables) as f64;
        allocs[2] += ALLOC_CALLS.load(Ordering::Relaxed) - a2;
    }
    let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (m2, m3, mm) = (med(ns_v2), med(ns_v3), med(ns_m));
    println!(
        "low_walk_rec (16 slots)    v2={m2:6.1}ns  v3={m3:6.1}ns  matched={mm:6.1}ns  | v3/v2={:.2}x  v3/matched={:.2}x  allocs={allocs:?}",
        m2 / m3, mm / m3
    );
}

