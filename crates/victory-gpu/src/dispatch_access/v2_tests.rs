//! Unit & soundness tests for `VICTORY_BARRIER_DISJOINT_V2=1` (`dispatch_access::prove` + `v2`).

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

use super::prove::{ProofSlot, Proven, prove_program};
use super::{resolve, resolve_proven};
use crate::dispatch_access::Prog;

fn table_param(slot: u8, user_data: u8) -> RootParam {
    RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    }
}

fn heap_param(slot: u8, user_data: u8) -> RootParam {
    RootParam {
        root: RootType::ResourceHeap,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    }
}

fn cs_program(layout: Vec<RootParam>, used: Vec<UsedResource>, code: Vec<u8>) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code,
        float_mode: None,
    }
}

#[test]
fn other_layout_root_is_rejected_by_prove() {
    let p = cs_program(
        vec![RootParam {
            root: RootType::Other(9),
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(prove_program(&p), Proven::Unknown);
}

#[test]
fn can_resolve_gates_on_v2_and_proof_state() {
    let pending_heap = Prog {
        ok: false,
        root_uav: false,
        read_only: false,
        heap_reads: false,
        proof: Some(super::prove::ProofRef(Box::leak(Box::new(ProofSlot::default())))),
    };
    assert!(!pending_heap.can_resolve(true, true), "pending heap program waits");

    let proved_unknown = Prog {
        ok: false,
        root_uav: false,
        read_only: false,
        heap_reads: false,
        proof: Some(super::prove::ProofRef(Box::leak(Box::new(ProofSlot::from_proven(Proven::Unknown))))),
    };
    assert!(!proved_unknown.can_resolve(true, true), "proved unknown stays skipped");

    let proved_exact_w = Prog {
        ok: false,
        root_uav: false,
        read_only: false,
        heap_reads: false,
        proof: Some(super::prove::ProofRef(Box::leak(Box::new(ProofSlot::from_proven(
            Proven::ExactWritesHeapReads { writes: vec![(0, 17)] },
        ))))),
    };
    assert!(proved_exact_w.can_resolve(true, true), "proved exact writes resolves in v2");
    assert!(!proved_exact_w.can_resolve(true, false), "v1 ignores v2 proof");

    let ro_heap_unproved = Prog {
        ok: false,
        root_uav: false,
        read_only: true,
        heap_reads: true,
        proof: None,
    };
    assert!(ro_heap_unproved.can_resolve(true, false), "v1 keeps legacy ro_heap behavior");
    assert!(!ro_heap_unproved.can_resolve(true, true), "v2 never trusts p.used for ro_heap");

    let v1_ok = Prog {
        ok: true,
        root_uav: false,
        read_only: false,
        heap_reads: false,
        proof: None,
    };
    assert!(v1_ok.can_resolve(true, true));
}

#[test]
fn texture_uav_and_texture_srv_both_resolve_with_exact_console_ranges() {
    let tex_w = crate::resource::test_texture_2d(64, 64, 28); // RGBA8 64x64
    let tex_r = crate::resource::test_texture_2d(32, 32, 28); // RGBA8 32x32
    let (w_ptr, w_desc) = crate::resource::texture_memory(tex_w as crate::object::This).unwrap();
    let (r_ptr, r_desc) = crate::resource::texture_memory(tex_r as crate::object::This).unwrap();
    let w_size = crate::resource::texture_layout_size(&w_desc).expect("w layout size");
    let r_size = crate::resource::texture_layout_size(&r_desc).expect("r layout size");

    let mut table = vec![0u8; 32 * 24];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    // Place UAV at wide slot 18 (>= SCAN_VIEWS=16!) and SRV at slot 19!
    let uav_at = base + 18 * 32;
    let srv_at = base + 19 * 32;
    crate::descriptor::test_record(uav_at, crate::descriptor::View::Unordered(tex_w as usize, 0, None));
    crate::descriptor::test_record(srv_at, crate::descriptor::View::Shader(tex_r as usize, None));

    let params = [(0u32, base)];
    let proven = Proven::Exact { reads: vec![(0, 19)], root_reads: vec![], writes: vec![(0, 18)] };
    let access = resolve_proven(&params, &proven, Some(0x8000_0000)).expect("wide tex slots resolve");
    assert!(!access.reads_unknown);
    assert_eq!(&*access.writes, &[(w_ptr as u64, w_size.max(1))]);
    assert!(access.reads.contains(&(r_ptr as u64, r_size.max(1))), "texture SRV must be in reads");
    assert!(access.reads.contains(&(0x8000_0000, 12)), "indirect args must be in reads");

    // Same texture at slot 18 with ExactWritesHeapReads preserves writes and sets reads_unknown=true.
    let heap_rw = Proven::ExactWritesHeapReads { writes: vec![(0, 18)] };
    let access_h = resolve_proven(&params, &heap_rw, Some(0x8000_0000)).expect("heap reads + tex uav resolves");
    assert!(access_h.reads_unknown);
    assert!(access_h.reads.is_empty());
    assert_eq!(&*access_h.writes, &[(w_ptr as u64, w_size.max(1))]);
    let _ = (tex_w, tex_r);
}

#[test]
fn placed_texture_uav_and_srv_resolve_symmetrically() {
    let mut table = vec![0u8; 32 * 4];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    // D3D12 2D RGBA8 64x64 resource desc words.
    let mut res = [0u32; 14];
    res[0] = 3; // TEXTURE2D
    res[4] = 64; // width
    res[6] = 64; // height
    res[7] = (1 << 16) | 1; // mips=1, depth/array=1
    res[8] = 28; // R8G8B8A8_UNORM
    res[9] = 1; // sample_count
    let rdesc = crate::resource::ResourceDesc::from_words(res);
    let expected_len = crate::resource::texture_layout_size(&rdesc).expect("placed tex layout size");

    let mut d_uav = [0u32; 16];
    let tex_addr = 0x5000_0000u64;
    d_uav[10] = tex_addr as u32;
    d_uav[11] = (tex_addr >> 32) as u32;
    let mut d_srv = [0u32; 16];
    let srv_addr = 0x6000_0000u64;
    d_srv[10] = srv_addr as u32;
    d_srv[11] = (srv_addr >> 32) as u32;

    crate::descriptor::test_record(base, crate::descriptor::View::Placed(true, res, d_uav));
    crate::descriptor::test_record(base + 32, crate::descriptor::View::Placed(false, res, d_srv));

    let params = [(0u32, base)];
    let prog = Prog { ok: true, root_uav: false, read_only: false, heap_reads: false, proof: None };
    let access = resolve(&params, prog, None).expect("v1_ok placed texture uav resolves in v2");
    assert!(!access.reads_unknown);
    assert_eq!(&*access.writes, &[(tex_addr, expected_len.max(1))]);
    assert_eq!(&*access.reads, &[(srv_addr, expected_len.max(1))]);
}

#[test]
fn dead_write_slot_bails_and_dead_read_slot_upgrades_to_reads_unknown() {
    let mut table = vec![0u8; 32 * 4];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    // Write a dead view record at slot 0 (VIEW_TAG = "vVIE", bogus id, bogus gen).
    let dead: [u32; 3] = [u32::from_le_bytes(*b"vVIE"), 0x00ff_ffff, 1];
    // SAFETY: `base` is aligned inside `table`.
    unsafe { (base as *mut [u32; 3]).write_unaligned(dead) };
    let params = [(0u32, base)];

    // Dead write slot MUST bail!
    assert!(resolve_proven(&params, &Proven::Exact { reads: vec![], root_reads: vec![], writes: vec![(0, 0)] }, None).is_err());

    // Dead read slot MUST upgrade to reads_unknown=true (sound)!
    let a = resolve_proven(&params, &Proven::ReadOnlyExact { reads: vec![(0, 0)], root_reads: vec![] }, None)
        .expect("dead read slot upgrades soundly");
    assert!(a.reads_unknown);
    assert!(a.writes.is_empty());
}

#[test]
fn real_gta6_shaders_prove_ro_heap_bug_and_wide_table_wins() {
    // Runs on real shaders when present on disk; skips cleanly elsewhere.
    let path = "/home/desu/.cache/victory/cache/native-index/shaders.rpf.containers";
    let Ok(data) = std::fs::read(path) else { return };
    if data.len() < 28 || &data[0..4] != b"VNCC" {
        return;
    }
    let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
    let count = u32_at(24) as usize;
    let body = 28 + count * 20;

    let mut ro_heap_total = 0usize;
    let mut ro_heap_caught_as_unknown = 0usize;
    let mut no_heap_wide_total = 0usize;
    let mut no_heap_wide_proved = 0usize;
    let mut rw_heap_checked = 0usize;
    let mut rw_heap_proved = 0usize;
    let mut rw_heap_exact = 0usize;

    for i in 0..count {
        let e = 28 + i * 20;
        let start = body + u64_at(e + 8) as usize;
        let len = u32_at(e + 16) as usize;
        let Some(bytes) = data.get(start..start + len) else { continue };
        let Ok(c) = victory_shader::Container::parse(bytes) else { continue };
        let Some(part) = c.part(victory_shader::FourCC::DXIL) else { continue };
        let Ok(progs) = victory_shader::native::native_programs(part.data) else { continue };
        let Some(p) = progs.iter().find(|p| p.stage == HwStage::Cs) else { continue };

        let has_heap = p.layout.iter().any(|l| l.root == RootType::ResourceHeap);
        let has_uav = p.used.iter().any(|u| u.kind == ResourceType::Uav);
        let has_wide_uav = p.used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && u.table_offset_dwords / 8 >= 16
        });

        if !has_uav && has_heap {
            ro_heap_total += 1;
            if matches!(prove_program(p), Proven::Unknown) {
                ro_heap_caught_as_unknown += 1;
            }
        } else if !has_heap && has_wide_uav {
            no_heap_wide_total += 1;
            if !matches!(prove_program(p), Proven::Unknown) {
                no_heap_wide_proved += 1;
            }
        } else if has_heap && has_uav && rw_heap_checked < 200 {
            rw_heap_checked += 1;
            match prove_program(p) {
                Proven::Unknown => {}
                Proven::Exact { .. } | Proven::ReadOnlyExact { .. } => {
                    rw_heap_proved += 1;
                    rw_heap_exact += 1;
                }
                _ => rw_heap_proved += 1,
            }
        }
    }
    eprintln!(
        "real_gta6_shaders: ro_heap_caught={ro_heap_caught_as_unknown}/{ro_heap_total} \
         no_heap_wide_proved={no_heap_wide_proved}/{no_heap_wide_total} \
         rw_heap_proved={rw_heap_proved}/{rw_heap_checked} (exact_rw={rw_heap_exact})"
    );
    assert!(ro_heap_caught_as_unknown >= 1, "prove_program must catch undeclared heap writes in ro_heap");
    assert!(no_heap_wide_proved == no_heap_wide_total, "wide non-heap UAV programs must prove cleanly");
    assert!(rw_heap_proved * 2 >= rw_heap_checked, "majority of rw_heap programs must prove exact writes");
    // Keep helper imports used cleanly on all configs.
    let _ = (table_param(0, 0), heap_param(1, 1));
}

#[test]
fn v3_matches_v2_on_exact_textures_and_reuses_memo_and_arcs() {
    let tex_w = crate::resource::test_texture_2d(64, 64, 28);
    let tex_r = crate::resource::test_texture_2d(32, 32, 28);
    let mut table = vec![0u8; 32 * 24];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    let uav_at = base + 18 * 32;
    let srv_at = base + 19 * 32;
    crate::descriptor::test_record(uav_at, crate::descriptor::View::Unordered(tex_w as usize, 0, None));
    crate::descriptor::test_record(srv_at, crate::descriptor::View::Shader(tex_r as usize, None));

    let params = [(0u32, base)];
    let proven = Proven::Exact { reads: vec![(0, 19)], root_reads: vec![], writes: vec![(0, 18)] };

    super::super::v3::clear_memo_for_test();
    let a_v2 = resolve_proven(&params, &proven, Some(0x8000_0000)).expect("v2");
    let a_v3_miss = super::super::v3::resolve_proven_v3(&params, &proven, Some(0x8000_0000)).expect("v3 miss");
    let a_v3_hit = super::super::v3::resolve_proven_v3(&params, &proven, Some(0x8000_0000)).expect("v3 hit");

    assert_eq!(a_v2, a_v3_miss);
    assert_eq!(a_v2, a_v3_hit);
    assert!(std::sync::Arc::ptr_eq(&a_v3_miss.reads, &a_v3_hit.reads), "reads Arc reused on repeat dispatch");
    assert!(std::sync::Arc::ptr_eq(&a_v3_miss.writes, &a_v3_hit.writes), "writes Arc reused on repeat dispatch");

    // Release `tex_w`: `entry_frees` bumps, so V3 MUST detect the dead write slot and bail (never serve stale memo!).
    let _ = crate::resource::test_release(tex_w);
    assert!(super::super::v3::resolve_proven_v3(&params, &proven, Some(0x8000_0000)).is_err(),
        "stale slot memo MUST invalidate on resource release!");

    let _ = tex_r;
}

#[test]
fn v3_dead_read_slot_and_unbound_root_read_upgrade_to_reads_unknown() {
    let mut table = vec![0u8; 32 * 4];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    let dead: [u32; 3] = [u32::from_le_bytes(*b"vVIE"), 0x00ff_ffff, 1];
    // SAFETY: `base` is aligned inside `table`.
    unsafe { (base as *mut [u32; 3]).write_unaligned(dead) };
    let params = [(0u32, base)];

    // Dead write slot MUST bail in V3.
    assert!(super::super::v3::resolve_proven_v3(
        &params,
        &Proven::Exact { reads: vec![], root_reads: vec![], writes: vec![(0, 0)] },
        None,
    ).is_err());

    // Dead read slot upgrades to reads_unknown.
    let a = super::super::v3::resolve_proven_v3(
        &params,
        &Proven::ReadOnlyExact { reads: vec![(0, 0)], root_reads: vec![] },
        None,
    ).expect("dead read upgrades");
    assert!(a.reads_unknown && a.writes.is_empty());

    // Unbound RootType::Descriptor read slot upgrades to reads_unknown.
    let b = super::super::v3::resolve_proven_v3(
        &params,
        &Proven::ReadOnlyExact { reads: vec![], root_reads: vec![7] },
        None,
    ).expect("unbound root read upgrades");
    assert!(b.reads_unknown && b.writes.is_empty());

    // Null RootType::Descriptor (0) reads nothing (pointer guard returns 0).
    let c = super::super::v3::resolve_proven_v3(
        &[(7u32, 0u64)],
        &Proven::ReadOnlyExact { reads: vec![], root_reads: vec![7] },
        None,
    ).expect("null root read is exact empty");
    assert!(!c.reads_unknown && c.reads.is_empty() && c.writes.is_empty());
}

#[test]
fn v3_cpu_overhead_microbench_and_real_shader_coverage() {
    let tex_w = crate::resource::test_texture_2d(64, 64, 28);
    let tex_r = crate::resource::test_texture_2d(32, 32, 28);
    let mut table = vec![0u8; 32 * 24];
    let base = (table.as_mut_ptr() as u64 + 31) & !31;
    crate::descriptor::test_record(base + 0 * 32, crate::descriptor::View::Constant(0x4000_0000, 256));
    crate::descriptor::test_record(base + 1 * 32, crate::descriptor::View::Constant(0x4000_1000, 256));
    crate::descriptor::test_record(base + 2 * 32, crate::descriptor::View::Constant(0x4000_2000, 256));
    crate::descriptor::test_record(base + 18 * 32, crate::descriptor::View::Unordered(tex_w as usize, 0, None));
    crate::descriptor::test_record(base + 19 * 32, crate::descriptor::View::Shader(tex_r as usize, None));

    let params = [(0u32, base)];
    let proven = Proven::Exact {
        reads: vec![(0, 0), (0, 1), (0, 2), (0, 19)],
        root_reads: vec![],
        writes: vec![(0, 18)],
    };
    const ITERS: usize = 20_000;
    let t2 = std::time::Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(resolve_proven(&params, &proven, Some(0x8000_0000)).unwrap());
    }
    let d2 = t2.elapsed();

    super::super::v3::clear_memo_for_test();
    let _ = super::super::v3::resolve_proven_v3(&params, &proven, Some(0x8000_0000)).unwrap();
    let t3 = std::time::Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(super::super::v3::resolve_proven_v3(&params, &proven, Some(0x8000_0000)).unwrap());
    }
    let d3 = t3.elapsed();
    eprintln!(
        "microbench ({ITERS} dispatches, 5 slots): v2={:.1} ns/dispatch  v3={:.1} ns/dispatch  speedup={:.2}x",
        d2.as_nanos() as f64 / ITERS as f64,
        d3.as_nanos() as f64 / ITERS as f64,
        d2.as_nanos() as f64 / d3.as_nanos().max(1) as f64,
    );
    let _ = (tex_w, tex_r);

    // Compare V2 vs V3 proof coverage on real GTA VI compute shaders when present on disk.
    let path = "/home/desu/.cache/victory/cache/native-index/shaders.rpf.containers";
    let Ok(data) = std::fs::read(path) else { return };
    if data.len() < 28 || &data[0..4] != b"VNCC" {
        return;
    }
    let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
    let count = u32_at(24) as usize;
    let body = 28 + count * 20;

    let (mut v2_exact, mut v2_heap_r, mut v2_unk) = (0usize, 0usize, 0usize);
    let (mut v3_exact, mut v3_heap_r, mut v3_unk) = (0usize, 0usize, 0usize);
    let mut sample = 0usize;
    for i in (0..count).step_by(25) {
        let e = 28 + i * 20;
        let start = body + u64_at(e + 8) as usize;
        let len = u32_at(e + 16) as usize;
        let Some(bytes) = data.get(start..start + len) else { continue };
        let Ok(c) = victory_shader::Container::parse(bytes) else { continue };
        let Some(part) = c.part(victory_shader::FourCC::DXIL) else { continue };
        let Ok(progs) = victory_shader::native::native_programs(part.data) else { continue };
        let Some(p) = progs.iter().find(|p| p.stage == HwStage::Cs) else { continue };
        sample += 1;
        match prove_program(p) {
            Proven::Exact { .. } | Proven::ReadOnlyExact { .. } => v2_exact += 1,
            Proven::ExactWritesHeapReads { .. } | Proven::ReadOnlyHeap => v2_heap_r += 1,
            Proven::Unknown => v2_unk += 1,
        }
        match super::prove::prove_program_v3(p) {
            Proven::Exact { .. } | Proven::ReadOnlyExact { .. } => v3_exact += 1,
            Proven::ExactWritesHeapReads { .. } | Proven::ReadOnlyHeap => v3_heap_r += 1,
            Proven::Unknown => v3_unk += 1,
        }
    }
    eprintln!(
        "real_gta6_v2_vs_v3 (sample={sample}): \
         v2 exact={v2_exact} heap_r={v2_heap_r} unk={v2_unk} | \
         v3 exact={v3_exact} heap_r={v3_heap_r} unk={v3_unk}"
    );
    assert!(v3_exact > v2_exact, "V3 must prove strictly more exact programs than V2");
    assert!(v3_unk < v2_unk, "V3 must eliminate false raw_write unknowns");
}
