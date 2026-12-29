//! Exhaustive parity & edge-case tests for `blood/kernels/vk_replay_v2.blood`.

use victory_blood::vk_replay_v2 as vr2;

const PS_DRAW_INDIRECT: u64 = 0x2;
const PS_VERTEX_INPUT: u64 = 0x4;
const PS_VERTEX_SHADER: u64 = 0x8;
const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_EARLY_FRAG_TESTS: u64 = 0x100;
const PS_LATE_FRAG_TESTS: u64 = 0x200;
const PS_COLOR_OUT: u64 = 0x400;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_COPY: u64 = 0x1_0000_0000;
const PS_RESOLVE: u64 = 0x2_0000_0000;
const PS_BLIT: u64 = 0x4_0000_0000;
const PS_CLEAR: u64 = 0x8_0000_0000;
const PS_INDEX_INPUT: u64 = 0x10_0000_0000;
const PS_VERTEX_ATTR_INPUT: u64 = 0x20_0000_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;
const PS_TASK_SHADER: u64 = 0x8_0000;
const PS_MESH_SHADER: u64 = 0x10_0000;
const PS_TESS_CONTROL: u64 = 0x10;
const PS_TESS_EVAL: u64 = 0x20;
const PS_GEOMETRY_SHADER: u64 = 0x40;
const PS_COND_RENDERING: u64 = 0x4_0000;
const PS_RAY_TRACING: u64 = 0x20_0000;
const PS_FSR_ATTACHMENT: u64 = 0x40_0000;
const PS_TRANSFORM_FEEDBACK: u64 = 0x100_0000;
const PS_AS_BUILD: u64 = 0x200_0000;
const PS_AS_COPY: u64 = 0x1000_0000;

const AC_INDIRECT_CMD_READ: u64 = 0x1;
const AC_INDEX_READ: u64 = 0x2;
const AC_VERTEX_ATTR_READ: u64 = 0x4;
const AC_UNIFORM_READ: u64 = 0x8;
const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_READ: u64 = 0x80;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_DS_READ: u64 = 0x200;
const AC_DS_WRITE: u64 = 0x400;
const AC_TRANSFER_READ: u64 = 0x800;
const AC_TRANSFER_WRITE: u64 = 0x1000;
const AC_MEMORY_READ: u64 = 0x8000;
const AC_MEMORY_WRITE: u64 = 0x1_0000;
const AC_SHADER_SAMPLED_READ: u64 = 0x1_0000_0000;
const AC_SHADER_STORAGE_READ: u64 = 0x2_0000_0000;
const AC_SHADER_STORAGE_WRITE: u64 = 0x4_0000_0000;

const ALL_WRITES: u64 = AC_SHADER_WRITE | AC_SHADER_STORAGE_WRITE | AC_COLOR_WRITE | AC_DS_WRITE | AC_TRANSFER_WRITE | AC_MEMORY_WRITE;
const ALL_READS: u64 = AC_SHADER_READ | AC_SHADER_SAMPLED_READ | AC_SHADER_STORAGE_READ | AC_UNIFORM_READ | AC_INDIRECT_CMD_READ | AC_TRANSFER_READ | AC_MEMORY_READ;

const PRE_RAST_EXP: u64 = PS_VERTEX_SHADER | PS_TESS_CONTROL | PS_TESS_EVAL | PS_GEOMETRY_SHADER | PS_TASK_SHADER | PS_MESH_SHADER;
const TRANSFER_ALL: u64 = PS_ALL_TRANSFER | PS_COPY | PS_RESOLVE | PS_BLIT | PS_CLEAR;
const GRAPHICS_ALL: u64 = PS_DRAW_INDIRECT | PS_VERTEX_INPUT | PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT | PRE_RAST_EXP | PS_PRE_RAST | PS_FRAGMENT_SHADER | PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS | PS_COLOR_OUT | PS_COND_RENDERING | PS_TRANSFORM_FEEDBACK | PS_FSR_ATTACHMENT | PS_ALL_GRAPHICS;
const EVERYTHING: u64 = GRAPHICS_ALL | TRANSFER_ALL | PS_COMPUTE_SHADER | PS_AS_BUILD | PS_AS_COPY | PS_RAY_TRACING | PS_ALL_COMMANDS;

fn ref_sync(sync: u32) -> u64 {
    if sync == 0 { return 0; }
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x8000;
    if sync & 0x1 != 0 || sync & !KNOWN != 0 { return PS_ALL_COMMANDS; }
    let mut o = 0u64;
    if sync & 0x2 != 0 { o |= PS_ALL_GRAPHICS; }
    if sync & 0x4 != 0 { o |= PS_INDEX_INPUT; }
    if sync & 0x8 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST; }
    if sync & 0x10 != 0 { o |= PS_FRAGMENT_SHADER; }
    if sync & 0x20 != 0 { o |= PS_EARLY_FRAG_TESTS | PS_LATE_FRAG_TESTS; }
    if sync & 0x40 != 0 { o |= PS_COLOR_OUT; }
    if sync & 0x80 != 0 { o |= PS_COMPUTE_SHADER; }
    if sync & (0x200 | 0x400 | 0x8000) != 0 { o |= PS_ALL_TRANSFER | PS_COMPUTE_SHADER; }
    if sync & 0x800 != 0 { o |= PS_DRAW_INDIRECT; }
    if sync & 0x1000 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_FRAGMENT_SHADER | PS_COMPUTE_SHADER; }
    if sync & 0x2000 != 0 { o |= PS_VERTEX_ATTR_INPUT | PS_PRE_RAST | PS_COMPUTE_SHADER; }
    o
}

fn ref_access(acc: u32, is_src: bool) -> u64 {
    let generic = if is_src { AC_MEMORY_WRITE } else { AC_MEMORY_READ | AC_MEMORY_WRITE };
    if acc == 0x8000_0000 { return 0; }
    if acc == 0 { return generic; }
    let mut o = 0u64;
    if acc & 0x1 != 0 { o |= AC_VERTEX_ATTR_READ; }
    if acc & 0x2 != 0 { o |= AC_UNIFORM_READ; }
    if acc & 0x4 != 0 { o |= AC_INDEX_READ; }
    if acc & 0x8 != 0 { o |= AC_COLOR_READ | AC_COLOR_WRITE; }
    if acc & 0x10 != 0 { o |= AC_SHADER_READ | AC_SHADER_WRITE; }
    if acc & 0x20 != 0 { o |= AC_DS_WRITE | AC_DS_READ; }
    if acc & 0x40 != 0 { o |= AC_DS_READ; }
    if acc & 0x80 != 0 { o |= AC_SHADER_READ; }
    if acc & 0x100 != 0 { o |= generic; }
    if acc & 0x200 != 0 { o |= AC_INDIRECT_CMD_READ; }
    if acc & (0x400 | 0x1000) != 0 { o |= AC_TRANSFER_WRITE; }
    if acc & (0x800 | 0x2000) != 0 { o |= AC_TRANSFER_READ; }
    if acc & (0x4000 | 0x10000) != 0 { o |= AC_MEMORY_READ; }
    if acc & 0x8000 != 0 { o |= AC_MEMORY_WRITE; }
    if o == 0 { return generic; }
    if is_src { o & ALL_WRITES } else { o }
}

fn ref_exp_stages(s: u64) -> Option<u64> {
    if s & !EVERYTHING != 0 { return None; }
    let mut o = s;
    if s & PS_ALL_COMMANDS != 0 { o |= EVERYTHING; }
    if s & PS_ALL_GRAPHICS != 0 { o |= GRAPHICS_ALL; }
    if s & PS_VERTEX_INPUT != 0 { o |= PS_INDEX_INPUT | PS_VERTEX_ATTR_INPUT; }
    if s & PS_PRE_RAST != 0 { o |= PRE_RAST_EXP; }
    if s & PS_ALL_TRANSFER != 0 { o |= TRANSFER_ALL; }
    Some(o)
}

fn ref_translate(barriers: &[[u32; 4]], flags: u32) -> (u64, bool, u64, u64, u64, u64, bool, [u64; 10]) {
    let drop_cross = flags & 1 != 0;
    let sync_none = flags & 2 != 0;
    let exact_ind = flags & 4 != 0;
    let slim_v2 = flags & 8 != 0;
    let (mut ss, mut ds, mut sa, mut da) = (0u64, 0u64, 0u64, 0u64);
    let mut dropped_any = false;
    let (mut half_reads, mut hs, mut hd, mut ha) = (0u64, 0u64, 0u64, 0u64);
    let (mut any_whole, mut any_half) = (false, false);
    let mut st = [0u64; 10];
    for &[sb, saf, ab, aa] in barriers {
        let s_b = ref_sync(sb);
        let s_a = ref_sync(saf);
        let va_b = ref_access(ab, true);
        let va_a = ref_access(aa, false);
        let read_side = |a: u32| a == 0x8000_0000 || (a != 0 && a & (0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x10000) == 0);
        let is_ask = read_side(ab) && read_side(aa);
        let concrete = sb != 0 && saf != 0 && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS
            && ab != 0 && aa != 0 && ab != 0x8000_0000 && aa != 0x8000_0000
            && (ab | aa) & 0x40 == 0 && va_b == 0 && va_a & ALL_WRITES == 0;
        let droppable = concrete && (drop_cross || (matches!((ref_exp_stages(s_b), ref_exp_stages(s_a)), (Some(eb), Some(ea)) if eb & ea == ea) && ab & aa == aa));
        if droppable {
            dropped_any = true;
            st[0] += 1;
            continue;
        }
        if sync_none {
            let half = (sb == 0) != (saf == 0);
            if half && is_ask && (ab | aa) & 0x40 == 0 && aa & 0x200 == 0
                && s_b != PS_ALL_COMMANDS && s_a != PS_ALL_COMMANDS && va_b == 0 && va_a & ALL_WRITES == 0
            {
                half_reads += 1;
                hs |= s_b;
                hd |= s_a;
                if s_a != 0 { ha |= va_a; }
                continue;
            }
            any_half |= half;
            any_whole |= sb != 0 && saf != 0;
        }
        if is_ask {
            if sb == 0 || saf == 0 { st[4] += 1; }
            else if s_b == PS_ALL_COMMANDS || s_a == PS_ALL_COMMANDS { st[5] += 1; }
            else if ab == 0x8000_0000 || aa == 0x8000_0000 { st[6] += 1; }
            else if (ab | aa) & 0x40 != 0 { st[7] += 1; }
            else if concrete { st[8] += 1; }
        }
        ss |= s_b;
        ds |= s_a;
        if s_b != 0 { sa |= va_b; }
        if s_a != 0 { da |= va_a; }
    }
    if half_reads != 0 {
        if any_whole && !any_half {
            st[2] += half_reads;
            st[3] = u64::from(ss & hs != hs || ds & hd != hd);
        } else if slim_v2 && !any_whole && !any_half {
            st[9] = half_reads;
        } else {
            ss |= hs;
            ds |= hd;
            da |= ha;
            if ss != 0 && ds != 0 { st[4] += half_reads; }
        }
    }
    let (mut kind, mut widened, mut omitted) = (0u64, false, false);
    if ss == 0 || ds == 0 {
        if dropped_any && ss == 0 && ds == 0 { st[1] = 1; }
    } else if ss == PS_ALL_COMMANDS && ds == PS_ALL_COMMANDS {
        kind = 1; sa = ALL_WRITES; da = ALL_READS | ALL_WRITES;
    } else {
        kind = 2;
        let guards = sa != 0 && (ds & (PS_COMPUTE_SHADER | PS_ALL_GRAPHICS | PS_VERTEX_SHADER) != 0 || ss & PS_COMPUTE_SHADER != 0);
        if da & AC_INDIRECT_CMD_READ != 0 || guards {
            let already = da & AC_INDIRECT_CMD_READ != 0 || (ds & PS_DRAW_INDIRECT != 0 && da & AC_MEMORY_READ != 0);
            let without = guards && !already;
            if without && exact_ind { omitted = true; }
            else { ds |= PS_DRAW_INDIRECT; da |= AC_INDIRECT_CMD_READ; widened = without; }
        }
    }
    (kind, widened, ss, ds, sa, da, omitted, st)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn vr2_anchor_and_translate_enhanced_parity() {
    assert_eq!(vr2::anchor(), 0x564b_5245_504c_5932);
    if !vr2::supported() {
        return;
    }
    let syncs = [0u32, 0x1, 0x2, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x800, 0x1000, 0x2000, 0x8000];
    let accs = [0u32, 0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x400, 0x800, 0x8000_0000];
    let mut rng = Rng(0xcafe_babe_1234_5678);
    // Exhaustive flag combos over deterministic edge batches.
    let fixed: &[&[[u32; 4]]] = &[
        &[],
        &[[0x10, 0, 0x80, 0x8000_0000], [0, 0x80, 0x8000_0000, 0x80]],
        &[[0x80, 0, 0x10, 0x8000_0000], [0, 0x10, 0x8000_0000, 0x80]],
        &[[0x80, 0, 0, 0x8000_0000], [0, 0x10, 0x8000_0000, 0x80]],
        &[[0x10, 0, 0x40, 0x8000_0000], [0, 0x80, 0x8000_0000, 0x80]],
        &[[0x10, 0, 0x80, 0x8000_0000], [0, 0x800, 0x8000_0000, 0x200]],
        &[[0x10, 0, 0x80, 0x8000_0000], [0x80, 0x80, 0x10, 0x80]],
    ];
    for batch in fixed {
        for flags in 0..16u32 {
            let got = vr2::translate_enhanced(batch, flags).unwrap();
            let exp = ref_translate(batch, flags);
            assert_eq!(
                (got.kind, got.widened_without_bit, got.src_stage, got.dst_stage, got.src_access, got.dst_access, got.indirect_omitted, got.stats),
                exp,
                "fixed mismatch flags={flags} batch={batch:?}"
            );
        }
    }
    for _ in 0..400 {
        let len = (rng.next() % 24) as usize;
        let batch: Vec<[u32; 4]> = (0..len)
            .map(|_| [
                syncs[(rng.next() as usize) % syncs.len()],
                syncs[(rng.next() as usize) % syncs.len()],
                accs[(rng.next() as usize) % accs.len()],
                accs[(rng.next() as usize) % accs.len()],
            ])
            .collect();
        for flags in [0u32, 1, 2, 3, 7, 10, 11, 15] {
            let got = vr2::translate_enhanced(&batch, flags).unwrap();
            let exp = ref_translate(&batch, flags);
            assert_eq!(
                (got.kind, got.widened_without_bit, got.src_stage, got.dst_stage, got.src_access, got.dst_access, got.indirect_omitted, got.stats),
                exp,
                "fuzz mismatch flags={flags} len={len}"
            );
        }
    }
}

#[test]
fn vr2_reduce_memory_slim_v2_and_dedup_images_mixed_parity() {
    if !vr2::supported() {
        return;
    }
    let mut sc = vr2::ReplayScratch::default();
    // 1. SHADER_READ vs SHADER_SAMPLED_READ merges only with slim_v2 (flag bit 2).
    let ss0 = [PS_COMPUTE_SHADER, PS_ALL_TRANSFER];
    let ds0 = [PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER];
    let sa0 = [AC_SHADER_WRITE, AC_TRANSFER_WRITE];
    let da0 = [AC_SHADER_READ, AC_SHADER_SAMPLED_READ];
    for (flags, exp_len, exp_sr) in [(3u32, 2usize, 0usize), (7u32, 1usize, 1usize)] {
        let (mut ss, mut ds, mut sa, mut da) = (ss0, ds0, sa0, da0);
        let (n, sub, merged, sr) = vr2::reduce_memory(&mut ss, &mut ds, &mut sa, &mut da, 2, flags, &mut sc).unwrap();
        assert_eq!((n, sub, merged, sr), (exp_len, 0, usize::from(exp_len == 1), exp_sr));
        if n == 1 {
            assert_eq!(ss[0], PS_COMPUTE_SHADER | PS_ALL_TRANSFER);
            assert_eq!(da[0], AC_SHADER_READ);
        }
    }
    // 2. Count >= 4 with subsumption + SHADER_READ subset merge.
    let mut ss = [PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_COMPUTE_SHADER, PS_COLOR_OUT];
    let mut ds = [PS_FRAGMENT_SHADER, PS_ALL_GRAPHICS, PS_ALL_GRAPHICS, PS_COLOR_OUT];
    let mut sa = [AC_SHADER_WRITE, AC_TRANSFER_WRITE, AC_SHADER_WRITE, AC_COLOR_WRITE];
    let mut da = [AC_SHADER_READ, AC_SHADER_STORAGE_READ, AC_SHADER_READ, AC_COLOR_READ];
    let (n, sub, merged, sr) = vr2::reduce_memory(&mut ss, &mut ds, &mut sa, &mut da, 4, 7, &mut sc).unwrap();
    assert_eq!(n, 2);
    assert_eq!(sub, 1);
    assert_eq!(merged, 1);
    assert_eq!(sr, 1);

    // 3. Mixed old_layout image dedup keeps distinct old_layouts separate and coalesces/subsumes within each.
    let img = [10u64, 10, 10, 10, 20, 10];
    let k0 = [1u64; 6];
    let k1 = [1u64; 6];
    let k2 = [1u64; 6];
    let lqf = [1u64, 1, 2, 1, 1, 1]; // entry 2 has different old_layout=2!
    let iss = [PS_COMPUTE_SHADER, PS_COMPUTE_SHADER, PS_COMPUTE_SHADER, PS_ALL_COMMANDS, PS_COMPUTE_SHADER, 0];
    let ids = [PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_ALL_COMMANDS, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER];
    let mut isa = [AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE, AC_SHADER_WRITE, AC_MEMORY_WRITE, AC_SHADER_WRITE, 0];
    let mut ida = [AC_SHADER_READ, AC_SHADER_SAMPLED_READ, AC_SHADER_READ, AC_MEMORY_READ | AC_MEMORY_WRITE, AC_SHADER_READ, 0];
    let plain = [1u8; 6];
    let keep = vr2::dedup_images_mixed(&img, &k0, &k1, &k2, &lqf, &iss, &ids, &mut isa, &mut ida, &plain, 6).unwrap();
    // Entry 0 coalesced with 1, then subsumed by 3; entry 5 is exec no-op; entries 2, 3, 4 survive.
    assert_eq!(keep, (1 << 2) | (1 << 3) | (1 << 4));
}

#[test]
fn vr2_fold_push_and_desc_bind_parity() {
    if !vr2::supported() {
        return;
    }
    let mut sc = vr2::ReplayScratch::default();
    let mem_ss = [PS_COMPUTE_SHADER, PS_ALL_TRANSFER, PS_COLOR_OUT, PS_FRAGMENT_SHADER];
    let mem_ds = [PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER, PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER];
    let mem_sa = [AC_SHADER_WRITE, AC_TRANSFER_WRITE, AC_COLOR_WRITE, AC_SHADER_WRITE];
    let mem_da = [AC_SHADER_READ, AC_SHADER_READ, AC_SHADER_SAMPLED_READ, AC_SHADER_READ];
    let im_ss = [0, PS_COMPUTE_SHADER, PS_COLOR_OUT, PS_COMPUTE_SHADER, PS_COMPUTE_SHADER];
    let im_ds = [0, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_FRAGMENT_SHADER, PS_COMPUTE_SHADER];
    let im_sa = [0, AC_SHADER_WRITE, AC_COLOR_WRITE, AC_SHADER_READ, AC_SHADER_WRITE];
    let im_da = [0, AC_SHADER_READ, AC_SHADER_SAMPLED_READ, AC_SHADER_READ, AC_SHADER_READ];
    // 0: plain no-op -> drop; 1: covered by mem[0] -> drop; 2: non-plain -> keep; 3: cross-stage r2r -> drop; 4: plain att -> fold
    let im_flags = [1u8, 1, 0, 1, 3];
    let mut actions = [9u8; 5];
    let res = vr2::fold_images(&mem_ss, &mem_ds, &mem_sa, &mem_da, 4, &im_ss, &im_ds, &im_sa, &im_da, &im_flags, 5, 3, &mut sc, &mut actions).unwrap();
    assert_eq!(actions, [0, 0, 1, 0, 2]);
    assert_eq!((res.att_count, res.non_att_count, res.dropped, res.r2r_dropped), (1, 0, 3, 1));
    assert_eq!(res.att_src_stage, PS_COMPUTE_SHADER);

    // PushCache diff+copy across sizes 4..=256.
    let mut cache = vec![0u8; 256];
    let mut data = vec![0u8; 256];
    for (i, b) in data.iter_mut().enumerate() { *b = (i as u8).wrapping_mul(37).wrapping_add(11); }
    for len in [4usize, 16, 32, 64, 128, 256] {
        assert!(!vr2::push_diff_copy(&mut cache, 0, &data[..len]));
        assert_eq!(&cache[..len], &data[..len]);
        assert!(vr2::push_diff_copy(&mut cache, 0, &data[..len]));
        data[len - 1] ^= 0x5a;
        assert!(!vr2::push_diff_copy(&mut cache, 0, &data[..len]));
        assert_eq!(cache[len - 1], data[len - 1]);
        assert!(vr2::push_diff_copy(&mut cache, 0, &data[..len]));
    }
    // Offset non-zero.
    let mut c2 = [0u8; 256];
    assert!(!vr2::push_diff_copy(&mut c2, 64, &data[..96]));
    assert!(vr2::push_diff_copy(&mut c2, 64, &data[..96]));
    assert_eq!(&c2[64..160], &data[..96]);
    assert!(c2[..64].iter().all(|&b| b == 0) && c2[160..].iter().all(|&b| b == 0));

    // DescBind compare.
    let cs = [11u64, 22, 33, 44, 55, 66, 77, 88];
    let cd = [10u32, 20, 30, 40, 50, 60, 70, 80];
    assert!(vr2::desc_bind_diff(&cs, &cs[..8], &cd, &cd[..8]));
    assert!(vr2::desc_bind_diff(&cs, &cs[..3], &cd, &cd[..1]));
    let mut cs_bad = cs;
    cs_bad[7] = 99;
    assert!(!vr2::desc_bind_diff(&cs, &cs_bad, &cd, &cd[..8]));
    let mut cd_bad = cd;
    cd_bad[5] = 99;
    assert!(!vr2::desc_bind_diff(&cs, &cs[..4], &cd, &cd_bad));
}
