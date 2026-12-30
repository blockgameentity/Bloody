//! Regression proof for all six `sr_tracing:CS_RaytraceVBuffer*` reflection shaders
//! lowered behind `VICTORY_RT_REFLECTIONS_V2=1` with `VK_KHR_ray_tracing_position_fetch`:
//! every walk must be proven, cut with zero refused walks, and refuse any swapped meaning.
//!
//! `VICTORY_RPF=<shaders.rpf> cargo test --release -p victory-shaders --test rt_tables_draft -- --ignored`

use victory_shader::native::native_programs;
use victory_shader::rt_sites::cut;
use victory_shader::rt_tables::{self, Meaning, Site};
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;

/// `(ours, expected_walks, expected_own_lanes)`.
const EXPECTED: &[(u64, usize, usize)] = &[
    (0x0f82_c700_98f4_c4df, 7, 6),  // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
    (0x3af6_7474_2c91_2c95, 3, 14), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
    (0xdfea_d47c_a98a_2025, 3, 3),  // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared
    (0xfb9c_b39d_ee4f_4d33, 3, 3),  // CS_RaytraceVBuffer_ShaderBinning
    (0x3bcd_4237_acc7_f032, 7, 6),  // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
    (0xe68e_a90f_e4be_3c5b, 7, 6),  // CS_RaytraceVBuffer_ShaderBinning_WithFar
];

fn copy_site(s: &Site) -> Site {
    Site {
        entry: s.entry,
        exit: s.exit,
        test: s.test,
        bottom: s.bottom,
        ray: s.ray,
        view: s.view,
        roots: s.roots,
        flags: s.flags,
        mask: s.mask,
        mask_reg: s.mask_reg,
        tmin: s.tmin,
        outputs: s.outputs,
        loads: s.loads,
        body: s.body.clone(),
        pair: s.pair,
        ends: s.ends,
        limits: s.limits,
    }
}

fn swapped(list: &[(u8, Meaning)], a: usize, b: usize) -> &'static [(u8, Meaning)] {
    let mut out = list.to_vec();
    (out[a].1, out[b].1) = (out[b].1, out[a].1);
    Box::leak(out.into_boxed_slice())
}

fn check_swapped_refused(entry: &rt_tables::Entry, ir: &victory_shader::ir::Program) -> usize {
    let mut tried = 0;
    for (k, site) in entry.sites.iter().enumerate() {
        let candidates = site.body.as_ref().map_or(&[][..], |b| b.candidates);
        for (list, of_body) in [(site.outputs, false), (candidates, true)] {
            for (a, b) in (0..list.len()).flat_map(|a| (a + 1..list.len()).map(move |b| (a, b))) {
                if list[a].1 == list[b].1 {
                    continue;
                }
                let mut s = copy_site(site);
                match (of_body, &mut s.body) {
                    (true, Some(body)) => body.candidates = swapped(list, a, b),
                    _ => s.outputs = swapped(list, a, b),
                }
                let sites: Vec<Site> = entry
                    .sites
                    .iter()
                    .enumerate()
                    .map(|(i, o)| copy_site(if i == k { &s } else { o }))
                    .collect();
                let bad = rt_tables::Entry {
                    ours: entry.ours,
                    theirs: entry.theirs,
                    name: entry.name,
                    sites: Box::leak(sites.into_boxed_slice()),
                };
                assert!(
                    rt_tables::check(&bad, ir).is_err(),
                    "{:016x} ({}) site {k}: accepted with v{} and v{} exchanged",
                    entry.ours,
                    entry.name,
                    list[a].0,
                    list[b].0
                );
                tried += 1;
            }
        }
    }
    tried
}

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn all_reflection_v2_shaders_are_proven_and_cut() {
    let data = std::fs::read(std::env::var("VICTORY_RPF").expect("VICTORY_RPF")).expect("archive");
    let mut seen = 0usize;
    let mut total_swaps = 0usize;
    for src in sources(&data) {
        let Some(bytes) = src.bytes() else { continue };
        let Ok(ours) = u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16) else { continue };
        let Some(&(_, exp_walks, exp_own)) = EXPECTED.iter().find(|e| e.0 == ours) else { continue };
        seen += 1;
        let container = Container::parse(&bytes).expect("container");
        let dxil = container.part(FourCC::DXIL).expect("DXIL part");
        let programs = native_programs(dxil.data).expect("native programs");
        let p = programs.first().expect("one program");
        let ir = victory_shader::ir::build(&p.code, p.wave64, p.vgprs).expect("IR");
        let entry = rt_tables::proven(ours, &ir).unwrap_or_else(|| panic!("{ours:016x} must be proven"));
        assert_eq!(entry.sites.len(), exp_walks, "{ours:016x} walk count");
        for k in 0..entry.sites.len() {
            rt_tables::check_one(entry, k, &ir).unwrap_or_else(|e| panic!("{ours:016x} walk {k}: {e}"));
        }
        rt_tables::check(entry, &ir).unwrap_or_else(|e| panic!("{ours:016x} whole check: {e}"));
        total_swaps += check_swapped_refused(entry, &ir);
        let cut = cut::listed::of_listed(p, ours).unwrap_or_else(|e| panic!("{ours:016x} of_listed: {e}"));
        let want_wired: Vec<usize> = (0..exp_walks).collect();
        assert_eq!(cut.wired, want_wired, "{ours:016x} wired walks");
        assert!(cut.refused.is_empty(), "{ours:016x} refused: {:?}", cut.refused);
        let own_lanes = cut.ops.values().filter(|o| matches!(o, cut::Op::OwnLane { .. })).count();
        assert_eq!(own_lanes, exp_own, "{ours:016x} own_lane count");
        let (klen, kfnv) = cut::key(&p.code);
        assert!(
            cut::listed::REFLECTIONS_V2.contains(&(klen, kfnv, ours)),
            "{ours:016x} key=({klen}, {kfnv:#018x}) missing from REFLECTIONS_V2"
        );
    }
    assert_eq!(seen, EXPECTED.len(), "missing reflection shaders in archive");
    assert_eq!(cut::listed::REFLECTIONS_V2.len(), EXPECTED.len());
    println!("{seen} reflection shaders proven & cut, {total_swaps} swapped meanings refused");
}
