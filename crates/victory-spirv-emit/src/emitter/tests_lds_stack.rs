//! `lds_stack`: LDS phases behind a skip make no barrier where each lane has slots of its own, and still do where
//! a lane may reach another's.

use victory_spirv::ops::Op;

use super::tests::count;
use super::tests_lds_no_skip::{module, skipped, sums};

/// `v5 = the lane; v1 = 4 * v5`.
const SLOT: [u32; 5] = [0xD765_0005, 0x0001_00C1, 0xD766_0005, 0x0002_0AC1, 0x3402_0A82];
/// `lds[v1] = v0`, `lds[v1] += v0`, `v3 = lds[v1]`.
const WRITE: [u32; 2] = [0xD800_0000 | 0x0D << 18, 0x0000_0001];
const ADD: [u32; 2] = [0xD800_0000, 0x0000_0001];
const READ: [u32; 2] = [0xD800_0000 | 0x36 << 18, 0x0300_0001];
/// `v1 = (v1 + 256) & 0xffc`: the next level.
const LEVEL: [u32; 4] = [0x4A02_02FF, 0x100, 0x3602_02FF, 0xFFC];

/// The barriers with the switch off and on of `if (lane < 40) { v1 = address; lds[v1] = v0; moves; lds[v1] = v0;
/// lds[v1] += v0; v3 = lds[v1] }`. Without any, the sums must be right.
fn barriers(address: &[u32], moves: &[u32]) -> (usize, usize) {
    let body = [address, &WRITE, moves, &WRITE, &ADD, &READ].concat();
    victory_shader::emit::set_host_max_wave(32);
    let p = skipped(40, &body, [64, 1, 1]);
    let made = |on| count(&module(&p, on), Op::ControlBarrier);
    let (off, on) = (made(false), made(true));
    if on == 0 {
        let want: Vec<u32> = (0..64).map(|i| if i < 40 { 2 * i } else { 0 }).collect();
        assert_eq!(sums(&p, true, 32), (want, vec![]));
    }
    (off, on)
}

#[test]
fn a_stack_of_a_lane_s_own_needs_no_barrier() {
    assert_eq!(barriers(&SLOT, &[]), (0, 0));
    assert_eq!(barriers(&SLOT, &LEVEL), (0, 0));
    // Lanes below 20 alone move a level, as a lane that pops does: v_cmp_gt_u32 vcc, 20, v0; s_and_saveexec s[2:3], vcc.
    let some = [&[0x7D88_0094, 0xBE82_246A][..], &LEVEL, &[0xBEFE_0402]].concat();
    assert_eq!(barriers(&SLOT, &some), (0, 0));
    // v_and_or_b32 v1, v0, 0x100, v1
    assert_eq!(barriers(&SLOT, &[0xD771_0001, 0x0405_FE00 | 0x100, 0x100]), (0, 0));
}

#[test]
fn slots_lanes_may_share_keep_their_barriers() {
    // One dword for all; the next lane's slot; half a level on; a mask that folds two lanes together.
    assert!(barriers(&[0x7E02_0280], &[]).1 > 0, "lds[0]");
    assert!(barriers(&SLOT, &[0x4A02_0284]).1 > 0, "v1 += 4");
    assert!(barriers(&SLOT, &[0x4A02_02FF, 0x80]).1 > 0, "v1 += 128");
    assert!(barriers(&SLOT, &[0x3602_02FF, 0xF7C]).1 > 0, "v1 &= 0xf7c");
    // `v1 = 0; if (lane < 20) v1 = 4 * lane`: the lanes left out keep the common 0.
    let left_out = [
        &[0x7E02_0280, 0x7D88_0094, 0xBE82_246A][..], // v_mov v1, 0; v_cmp_gt_u32 vcc, 20, v0; s_and_saveexec s[2:3], vcc
        &SLOT,
        &[0xBEFE_0402], // s_mov_b64 exec, s[2:3]
    ]
    .concat();
    assert!(barriers(&left_out, &[]).1 > 0, "an address some lanes keep from before");
}

/// `ARCHDIFF_LDS_STACK=1`: the archive's programs whose LDS phases lose their barriers by this rule.
#[test]
fn own_slot_census() {
    use rayon::prelude::*;
    let (Some(data), Some(_)) = (super::archdiff::archive::open(), std::env::var_os("ARCHDIFF_LDS_STACK")) else { return };
    let programs = super::archdiff::archive::compute(&data, "", usize::MAX);
    let own: Vec<String> = programs
        .par_iter()
        .filter_map(|e| {
            victory_shader::emit::with_host_max_wave(32, || {
                let p = victory_shader::spill::build(&e.program).ok()?;
                let accesses = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| super::lds_barrier::lds_access(i).is_some());
                let accesses = accesses.count();
                let st = victory_shader::structure::structure(&p).ok()?;
                (accesses > 0 && super::lds_no_skip::own_stacks(&e.program, &p, &st))
                    .then(|| format!("own {} {} accesses {accesses}", e.hash, e.name))
            })
        })
        .collect();
    println!("{}\n{} of {} programs", own.join("\n"), own.len(), programs.len());
}
