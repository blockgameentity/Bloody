//! `VICTORY_LDS_TABLES` (`lds_no_skip`): a table each lane fills in a loop and its neighbours read, behind a mask
//! skip and with no lane read in the program (`CS_TemporalResolveAlpha` 5c4b1f49, `CS_EntityMaskEdgeFade` 27732375).

use super::tests_lds_no_skip::{skipped, sums};

/// `i = lane; do { lds[i] = i + 1; i += 64 } while (i < 100); v3 = lds[lane ^ 32]`.
const TABLE: [u32; 15] = [
    0x7E02_0300, // v_mov_b32 v1, v0
    0xBE82_047E, // s_mov_b64 s[2:3], exec
    0x3404_0282, // v_lshlrev_b32 v2, 2, v1
    0x4A08_0281, // v_add_nc_u32 v4, 1, v1
    0xD834_0000, 0x0000_0402, // ds_write_b32 v2, v4
    0x4A02_02C0, // v_add_nc_u32 v1, 64, v1
    0x7DA8_02FF, 0x0000_0064, // v_cmpx_gt_u32 100, v1
    0xBF89_FFF8, // s_cbranch_execnz the shift
    0xBEFE_0402, // s_mov_b64 exec, s[2:3]
    0x3A04_00A0, // v_xor_b32 v2, 32, v0
    0x3404_0482, // v_lshlrev_b32 v2, 2, v2
    0xD8D8_0000, 0x0300_0002, // ds_read_b32 v3, v2
];

fn tables(on: bool) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_TABLES", if on { "1" } else { "0" }) };
}

/// `f` under one value of the switch.
pub(super) fn with_tables(v: &str, f: impl FnOnce()) {
    tables(v == "1");
    f();
    tables(true);
}

/// Old: a half reads zeros. New: every lane reads its neighbour's entry, at every number of lanes in EXEC.
fn ordered(body: &[u32]) {
    tables(false);
    let (off, _) = sums(&skipped(64, body, [64, 1, 1]), true, 32);
    assert!((0..64).any(|i| off[i as usize] != (i ^ 32) + 1), "the race this is about: {off:?}");
    tables(true);
    for limit in [0, 1, 32, 40, 64] {
        let p = skipped(limit, body, [64, 1, 1]);
        let (on, notes) = sums(&p, true, 32);
        assert!(notes.is_empty(), "limit {limit}: {notes:?}");
        assert_eq!(on, sums(&p, true, 64).0, "limit {limit}: the console's wave");
    }
}

#[test]
fn a_table_filled_in_a_loop_is_read_after_both_halves_filled_it() {
    ordered(&TABLE);
}

/// The body ends the program itself, and the skip goes to an `s_endpgm` of its own.
#[test]
fn a_skip_to_a_second_end_is_the_waves_too() {
    let mut body = TABLE.to_vec();
    body.push(0xBF81_0000);
    ordered(&body);
}

/// `v3 = lds[lane]; lds[lane] = v3 + 1` behind the skip, a loop in front: nothing is filled first, nothing changes.
#[test]
fn a_body_that_reads_first_keeps_its_module() {
    victory_shader::emit::set_host_max_wave(32);
    let mut body = TABLE[..2].to_vec();
    body.extend([0x3404_0282, 0xD8D8_0000, 0x0300_0002, 0x4A08_0681, 0xD834_0000, 0x0000_0402]);
    body.extend([0x4A02_02C0, 0x7DA8_02FF, 0x0000_0064, 0xBF89_FFF6, 0xBEFE_0402]);
    let p = skipped(64, &body, [64, 1, 1]);
    let mut made = Vec::new();
    for on in [false, true] {
        tables(on);
        made.push(super::tests_lds_no_skip::module(&p, true));
    }
    assert!(made[0] == made[1]);
}
