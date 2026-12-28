use super::asm::{self, EXEC, VCC};
use crate::gfx10;

fn text(words: &[u32]) -> Vec<String> {
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.extend(0xBF81_0000_u32.to_le_bytes());
    gfx10::decode(&code).expect("decodes").iter().map(|i| i.text(false)).collect()
}

#[test]
fn every_encoding_reads_back_as_written() {
    let mut words = vec![
        asm::v_mov(72, asm::int(1)),
        asm::v_lshlrev(72, asm::v(30), 72),
        asm::v_and(72, 13, 72),
        asm::v_cmp_ne_u32(asm::int(0), 72),
    ];
    words.extend(asm::s_load_x4(108, 72, 0x2c));
    words.extend([asm::s_and_saveexec(112, VCC), asm::s_cbranch_execz(1), asm::s_branch(0)]);
    words.extend([asm::s_mov(113, EXEC), asm::s_mov_b64(112, EXEC), asm::s_and(EXEC, EXEC, VCC)]);
    words.extend(asm::carrier(55, 30, 0x5254_0000));
    let got = text(&words);
    let want = [
        "v_mov_b32 v72, 1",
        "v_lshlrev_b32 v72, v30, v72",
        "v_and_b32 v72, s13, v72",
        "v_cmp_ne_u32 vcc_lo, 0, v72",
        "s_load_dwordx4 ttmp[0:3], s[72:73]",
        "s_and_saveexec_b32 ttmp4, vcc_lo",
        "s_cbranch_execz",
        "s_branch",
        "s_mov_b32 ttmp5, exec_lo",
        "s_mov_b64 ttmp[4:5], exec",
        "s_and_b32 exec_lo, exec_lo, vcc_lo",
        "v_add_nc_u32 v55, lit(0x52540000), v30",
    ];
    for (g, w) in got.iter().zip(want) {
        assert!(g.starts_with(w), "{g} != {w}\n{got:#?}");
    }
}

#[test]
fn a_program_in_no_table_is_left_alone() {
    let code = 0xBF81_0000_u32.to_le_bytes();
    assert_eq!(super::key(&code).0, 4);
    assert!(!crate::rt_sites::CODE_KEYS.contains(&super::key(&code)));
}
