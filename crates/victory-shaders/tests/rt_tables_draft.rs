//! A draft, not a table: the seven walks of
//! `sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` (`0f82c70098f4c4df`),
//! read by hand from the disassembly. Walk 7 passes the per-walk checks; walks 1 to 6 do not,
//! so the program is not listed. See `docs/status/rt-tables-2026-12-22.md` for the rules it
//! would need. In walks 1 to 6 the mask is a placeholder (the walk tests `s52`), and no walk
//! lists its field loads: the check of those is of the whole program, which is never reached.
//!
//! `VICTORY_RPF=<shaders.rpf> cargo nextest run -p victory-shaders --test rt_tables_draft --run-ignored only`

use victory_shader::native::native_programs;
use victory_shader::rt_tables::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};
use victory_shader::rt_tables::{self, Body, Commit, Ends, Entry, Meaning, Site, Tmin};
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;

const OURS: u64 = 0x0f82_c700_98f4_c4df;

#[rustfmt::skip]
static SITES: &[Site] = &[
    Site { entry: 0xb88, exit: 0x1c00, test: 0xdf4, bottom: None, ray: [22, 38, 39, 41, 42, 43, 49], view: 0x5fc, roots: &[0x834],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(30, Meaning::BaryJ), (29, Meaning::BaryI), (37, Meaning::Instance), (32, Meaning::Hit), (31, Meaning::HitKind), (22, Meaning::CommittedTOrEntry), (33, Meaning::Zero)], loads: &[],
        body: Some(Body { c: 0x11bc, j: 0x1a8c, decision: 64, commit: Commit::Eq(u32::MAX), candidates: &[(61, Meaning::BaryJ), (60, Meaning::BaryI), (35, Meaning::Instance), (25, Meaning::Hit), (52, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0x2530, exit: 0x36d0, test: 0x278c, bottom: None, ray: [39, 43, 44, 46, 47, 48, 55], view: 0x604, roots: &[0x2458],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance), (33, Meaning::Hit), (32, Meaning::HitKind), (39, Meaning::CommittedTOrEntry)], loads: &[],
        body: Some(Body { c: 0x2b54, j: 0x355c, decision: 70, commit: Commit::Eq(u32::MAX), candidates: &[(66, Meaning::BaryJ), (65, Meaning::BaryI), (41, Meaning::Instance), (21, Meaning::Hit), (57, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0x3818, exit: 0x47a0, test: 0x3a84, bottom: None, ray: [22, 37, 39, 40, 41, 42, 48], view: 0x5fc, roots: &[0xab8],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(29, Meaning::BaryJ), (28, Meaning::BaryI), (33, Meaning::Instance), (31, Meaning::Hit), (30, Meaning::HitKind), (22, Meaning::CommittedTOrEntry), (32, Meaning::Zero)], loads: &[],
        body: Some(Body { c: 0x3e4c, j: 0x462c, decision: 64, commit: Commit::Eq(u32::MAX), candidates: &[(60, Meaning::BaryJ), (59, Meaning::BaryI), (35, Meaning::Instance), (25, Meaning::Hit), (51, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0x50c8, exit: 0x6160, test: 0x5324, bottom: None, ray: [38, 42, 44, 45, 46, 48, 53], view: 0x604, roots: &[0x4ff4],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance), (33, Meaning::Hit), (32, Meaning::HitKind), (38, Meaning::CommittedTOrEntry)], loads: &[],
        body: Some(Body { c: 0x56ec, j: 0x5fec, decision: 71, commit: Commit::Eq(u32::MAX), candidates: &[(65, Meaning::BaryJ), (64, Meaning::BaryI), (40, Meaning::Instance), (21, Meaning::Hit), (56, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0x62a8, exit: 0x7320, test: 0x6504, bottom: None, ray: [40, 42, 43, 49, 50, 51, 52], view: 0x5fc, roots: &[0x37a8],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance), (33, Meaning::Hit), (32, Meaning::HitKind), (40, Meaning::CommittedTOrEntry)], loads: &[],
        body: Some(Body { c: 0x68cc, j: 0x71ac, decision: 67, commit: Commit::Eq(u32::MAX), candidates: &[(64, Meaning::BaryJ), (63, Meaning::BaryI), (41, Meaning::Instance), (39, Meaning::Hit), (55, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0x79d8, exit: 0x8970, test: 0x7c34, bottom: None, ray: [40, 46, 47, 48, 49, 50, 51], view: 0x5fc, roots: &[0x6238],
        flags: CULL_BACK_FACING_TRIANGLES, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance), (33, Meaning::Hit), (32, Meaning::HitKind), (40, Meaning::CommittedTOrEntry)], loads: &[],
        body: Some(Body { c: 0x7ffc, j: 0x87fc, decision: 67, commit: Commit::Eq(u32::MAX), candidates: &[(63, Meaning::BaryJ), (62, Meaning::BaryI), (41, Meaning::Instance), (38, Meaning::Hit), (54, Meaning::T)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
    Site { entry: 0xa338, exit: 0xaab8, test: 0xa5a4, bottom: None, ray: [12, 31, 33, 39, 30, 32, 38], view: 0xa274, roots: &[0xa2f4],
        flags: FORCE_NON_OPAQUE, mask: 0xff, tmin: Tmin::Const(0.0), outputs: &[(20, Meaning::Hit), (12, Meaning::CommittedTOrEntry), (52, Meaning::Zero)], loads: &[],
        body: Some(Body { c: 0xa938, j: 0xa968, decision: 53, commit: Commit::Ne(0xfe), candidates: &[(49, Meaning::T), (16, Meaning::Hit)], loads: &[] }),
        pair: None, ends: Ends::Proven, limits: &[] },
];

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn only_the_seventh_walk_passes() {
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
    let entry = Entry { ours: OURS, theirs: 0, name: "draft", sites: SITES };
    for k in 0..6 {
        let why = rt_tables::check_one(&entry, k, &ir).expect_err("a waterfall in the body");
        assert!(why.contains("body: a cross-lane operation"), "{why}");
    }
    rt_tables::check_one(&entry, 6, &ir).expect("walk 7");
    assert!(rt_tables::check(&entry, &ir).is_err());
    assert!(rt_tables::proven(OURS, &ir).is_none() && rt_tables::approximate(OURS, &ir).is_none());
}
