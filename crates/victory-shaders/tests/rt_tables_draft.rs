//! Regression proof for
//! `sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` (`0f82c70098f4c4df`):
//! all seven walks are now proven in `victory_shader::rt_tables` and lowered behind
//! `VICTORY_RT_REFLECTIONS_V2=1` with `VK_KHR_ray_tracing_position_fetch`.
//!
//! `VICTORY_RPF=<shaders.rpf> cargo test --release -p victory-shaders --test rt_tables_draft -- --ignored`

use victory_shader::native::native_programs;
use victory_shader::rt_sites::cut;
use victory_shader::rt_tables;
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;

const OURS: u64 = 0x0f82_c700_98f4_c4df;

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn all_seven_walks_are_proven_and_cut() {
    let data = std::fs::read(std::env::var("VICTORY_RPF").expect("VICTORY_RPF")).expect("archive");
    let bytes = sources(&data)
        .into_iter()
        .filter_map(|s| s.bytes())
        .find(|b| u64::from_str_radix(&victory_shaders::names::hash16(b), 16) == Ok(OURS))
        .expect("the program");
    let container = Container::parse(&bytes).expect("container");
    let dxil = container.part(FourCC::DXIL).expect("DXIL part");
    let programs = native_programs(dxil.data).expect("native programs");
    let p = programs.first().expect("one program");
    let ir = victory_shader::ir::build(&p.code, p.wave64, p.vgprs).expect("IR");
    let entry = rt_tables::proven(OURS, &ir).expect("0f82c70098f4c4df must be proven");
    assert_eq!(entry.sites.len(), 7);
    for k in 0..entry.sites.len() {
        rt_tables::check_one(entry, k, &ir).unwrap_or_else(|e| panic!("walk {k}: {e}"));
    }
    rt_tables::check(entry, &ir).expect("whole program proof");
    let cut = cut::listed::of_listed(p, OURS).expect("of_listed");
    assert_eq!(cut.wired, vec![0, 1, 2, 3, 4, 5, 6]);
    assert!(cut.refused.is_empty(), "refused: {:?}", cut.refused);
    let own_lanes = cut.ops.values().filter(|o| matches!(o, cut::Op::OwnLane { .. })).count();
    assert_eq!(own_lanes, 6, "expected 6 bare descriptor OwnLane ops (one per body 1..6)");
    assert!(!cut::listed::REFLECTIONS_V2.is_empty());
}
