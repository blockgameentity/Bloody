use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;

fn build_words(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    build(&code, wave64, 256).unwrap()
}

fn input(p: &Program, reg: Reg) -> Value {
    p.inputs.iter().find(|i| i.0 == reg).expect("input").1
}

#[test]
fn joins_get_phis_only_where_values_differ() {
    let code = [
        0xBF06_0100, // s_cmp_eq_u32 s0, s1
        0xBF85_0001, // s_cbranch_scc1 -> 12
        0xBE82_0380, // s_mov_b32 s2, 0
        0x7E00_0202, // 12: v_mov_b32 v0, s2
        0x7E02_0200, // v_mov_b32 v1, s0
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let p = build_words(&code, wave64);
        let [b0, b1, b2] = &p.blocks[..] else {
            panic!("{:?}", p.blocks)
        };
        assert_eq!(
            b0.exit,
            Exit::Branch {
                taken: 2,
                not_taken: 1
            }
        );
        assert_eq!(b1.exit, Exit::Jump(2));
        assert_eq!(b2.preds, [0, 1]);
        assert_eq!(b0.insts[1].read(Reg::Scc), b0.insts[0].write(Reg::Scc));

        // s2 differs per path; s0, EXEC, v0 and v1 do not.
        let [phi] = &b2.phis[..] else {
            panic!("{:?}", b2.phis)
        };
        assert_eq!(phi.reg, Reg::S(2));
        assert_eq!(
            phi.args,
            [input(&p, Reg::S(2)), b1.insts[0].write(Reg::S(2)).unwrap()]
        );
        let [mov0, mov1, end] = &b2.insts[..] else {
            panic!()
        };
        assert_eq!(mov0.read(Reg::S(2)), Some(phi.value));
        assert_eq!(mov1.read(Reg::S(0)), Some(input(&p, Reg::S(0))));
        // The old v1 is read: lanes outside EXEC keep it.
        assert_eq!(mov1.read(Reg::V(1)), Some(input(&p, Reg::V(1))));
        assert_eq!(mov1.read(Reg::S(EXEC)), Some(input(&p, Reg::S(EXEC))));
        assert_eq!(mov1.read(Reg::S(EXEC + 1)).is_some(), wave64);
        assert_eq!((end.name(), b2.exit), ("s_endpgm", Exit::End));
    }
}

#[test]
fn in_place_scalar_ops_read_their_destination() {
    let p = build_words(
        &[
            0xBE8D_1D94, // s_bitset1_b32 s13, 20
            0xB78E_0010, // s_addk_i32 s14, 0x10
            0xBE8F_0380, // s_mov_b32 s15, 0
            S_ENDPGM,
        ],
        false,
    );
    let [bitset, addk, mov, _] = &p.blocks[0].insts[..] else {
        panic!("{:?}", p.blocks[0].insts)
    };
    assert_eq!(bitset.read(Reg::S(13)), Some(input(&p, Reg::S(13))));
    assert_eq!(addk.read(Reg::S(14)), Some(input(&p, Reg::S(14))));
    assert_eq!(mov.read(Reg::S(15)), None);
}

#[test]
fn loops_carry_values_through_phis() {
    let p = build_words(
        &[
            0xBE80_0380, // s_mov_b32 s0, 0
            0x8000_8100, // 4: s_add_u32 s0, s0, 1
            0xBF07_8400, // s_cmp_lg_u32 s0, 4
            0xBF85_FFFD, // s_cbranch_scc1 -> 4
            S_ENDPGM,
        ],
        true,
    );
    assert!(p.inputs.is_empty(), "{:?}", p.inputs);
    let [b0, b1, b2] = &p.blocks[..] else {
        panic!()
    };
    assert_eq!(b1.preds, [0, 1]);
    assert_eq!(
        b1.exit,
        Exit::Branch {
            taken: 1,
            not_taken: 2
        }
    );
    let [phi] = &b1.phis[..] else {
        panic!("{:?}", b1.phis)
    };
    let add = &b1.insts[0];
    assert_eq!(phi.reg, Reg::S(0));
    assert_eq!(
        phi.args,
        [
            b0.insts[0].write(Reg::S(0)).unwrap(),
            add.write(Reg::S(0)).unwrap()
        ]
    );
    assert_eq!(add.read(Reg::S(0)), Some(phi.value));
    assert_eq!(b1.insts[1].read(Reg::S(0)), add.write(Reg::S(0)));
    assert_eq!(b2.insts[0].name(), "s_endpgm");
}

#[test]
fn drops_scheduling_and_follows_far_jumps() {
    let p = build_words(
        &[
            0xBF80_0000, // s_nop 0
            0xBE88_1F00, // s_getpc_b64 s[8:9]
            0x8008_FF08,
            20,          // s_add_u32 s8, s8, 20  -> 8 + 20 = 28
            0x8209_8009, // s_addc_u32 s9, s9, 0
            0xBE80_2008, // s_setpc_b64 s[8:9]
            0xFFFF_FFFF, // not code
            S_ENDPGM,
        ],
        false,
    );
    let names: Vec<_> = p.blocks[0].insts.iter().map(Inst::name).collect();
    assert_eq!(
        names,
        ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"]
    );
    assert_eq!(p.blocks[0].exit, Exit::Jump(1));
    assert_eq!(p.blocks[1].offset, 28);
    // s_addc_u32 reads the carry s_add_u32 left in SCC.
    let i = &p.blocks[0].insts;
    assert_eq!(i[2].read(Reg::Scc), i[1].write(Reg::Scc));
}

#[test]
fn reports_what_it_cannot_express() {
    let code: Vec<u8> = [0xBE80_2E01_u32, S_ENDPGM] // s_movrels_b32 s0, s1
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert_eq!(
        build(&code, false, 256),
        Err(ShaderError::Unsupported {
            offset: 0,
            what: "s_movrels_b32"
        })
    );
}

#[test]
fn relative_vgpr_access_spans_up_to_the_vgpr_count() {
    let code: Vec<u8> = [
        0x7E04_8501_u32, // v_movreld_b32 v2, v1: v[2 + m0] = v1
        0x7E00_8704,     // v_movrels_b32 v0, v4: v0 = v[4 + m0]
        S_ENDPGM,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let p = build(&code, false, 6).unwrap();
    let [movreld, movrels, _] = &p.blocks[0].insts[..] else {
        panic!()
    };
    let vgprs = |regs: &[(Reg, Value)]| -> Vec<u8> {
        regs.iter()
            .filter_map(|r| match r.0 {
                Reg::V(v) => Some(v),
                _ => None,
            })
            .collect()
    };
    assert_eq!(vgprs(&movreld.writes), [2, 3, 4, 5]);
    // v1 is the source; v2-v5 are read for the lanes and indices not written.
    assert_eq!(vgprs(&movreld.reads), [1, 2, 3, 4, 5]);
    assert!(movreld.read(Reg::S(M0)).is_some());
    assert_eq!(vgprs(&movrels.writes), [0]);
    assert_eq!(vgprs(&movrels.reads), [4, 5, 0]);
    assert_eq!(movrels.read(Reg::V(4)), movreld.write(Reg::V(4)));
    assert!(build(&code, false, 4).is_err(), "v4 is past 4 VGPRs");
}

/// A rotated loop entered at `A` and `B` by one test peeled before it and
/// repeated at its latch (`VICTORY_ROTATED_LOOPS`, default on): one new header holds the
/// test, so nothing is copied; with `=0` node splitting copies `B`.
#[test]
fn rotated_loop_entries_fuse_into_one_header() {
    let words = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBF07_8400, // s_cmp_lg_u32 s0, 4
        0xBF85_0006, // s_cbranch_scc1 A
        0xBF82_0003, // s_branch B
        0x8000_8100, // L: s_add_u32 s0, s0, 1
        0xBF07_8400, // s_cmp_lg_u32 s0, 4
        0xBF85_0002, // s_cbranch_scc1 A (else B)
        0xBF06_8900, // B: s_cmp_eq_u32 s0, 9
        0xBF85_0002, // s_cbranch_scc1 exit
        0x8001_8101, // A: s_add_u32 s1, s1, 1
        0xBF82_FFF9, // s_branch L
        S_ENDPGM,
    ];
    let copies = |p: &Program| {
        let mut offsets: Vec<usize> = p.blocks.iter().map(|b| b.offset).collect();
        offsets.sort_unstable();
        offsets.windows(2).filter(|w| w[0] == w[1]).count()
    };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_ROTATED_LOOPS", "0") };
    let split = build_words(&words, true);
    assert!(copies(&split) > 0, "node splitting copies the second entry");
    unsafe { std::env::remove_var("VICTORY_ROTATED_LOOPS") };
    let fused = build_words(&words, true);
    let shape: Vec<_> = fused.blocks.iter().map(|b| (b.offset, b.exit)).collect();
    // The new header takes the offset of the latch's branch; nothing is copied.
    assert_eq!(copies(&fused), 0, "{shape:#?}");
    assert_eq!(fused.blocks.len(), 7, "{shape:#?}");
    let h = fused
        .blocks
        .iter()
        .find(|b| b.insts.len() == 1 && b.insts[0].name() == "s_cbranch_scc1" && b.preds.len() == 2)
        .unwrap_or_else(|| panic!("no fused header: {shape:#?}"));
    // SSA joins the two testers' SCC at the header, and its branch reads the join.
    let phi = h.phis.iter().find(|f| f.reg == Reg::Scc).expect("an SCC phi");
    assert_eq!(h.insts[0].read(Reg::Scc), Some(phi.value));
    let order = reverse_postorder(&fused.blocks);
    let mut index = vec![usize::MAX; fused.blocks.len()];
    order.iter().enumerate().for_each(|(i, &b)| index[b] = i);
    assert!(irreducible_edge(&fused.blocks, &order, &index).is_none());
}
