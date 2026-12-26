//! `VICTORY_QUAD_KILL` on the simulator: quads of a cutout in which 0 to 4 pixels fail the alpha test,
//! a sample with implicit derivatives and quad reads behind it, and the silence of the killed ones.
//! No device.

use std::collections::BTreeSet;

use victory_shader::ir::Reg;
use victory_shader::native::HwStage;

use super::memory_guard::VIEW_TAG;
use super::sim::{Val, group, mem::Hooks};
use super::tests::validate;
use super::tests_image_sample::{mimg_dim, translate_stage};

/// The table with one tagged image view, and its slot dword.
const TABLE: u64 = 0x7100_0000;
const SLOT_AT: u64 = TABLE + 24;
const IMAGE_SAMPLE: u8 = 0x20;
const IMAGE_STORE: u8 = 0x08;
const NEUTRAL: u32 = 0xBE96_037E; // s_mov_b32 s22, exec_lo

/// Which invocations sampled and stored.
#[derive(Default)]
struct Seen {
    now: usize,
    sampled: BTreeSet<usize>,
    stored: BTreeSet<usize>,
    /// What each stored: v1 of the pixel across, then of the one below.
    texels: std::collections::BTreeMap<usize, [u32; 4]>,
}

impl Hooks for Seen {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 0x400])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let word = |at: u64| match at {
            TABLE => u64::from(VIEW_TAG),
            SLOT_AT => 7,
            _ => 0,
        };
        word(address) | if bytes == 8 { word(address + 4) << 32 } else { 0 }
    }
    fn store(&mut self, _: u64, _: u32, _: u64) {}
    fn lane(&self) -> u32 {
        0
    }
    fn invocation(&mut self, index: usize) {
        self.now = index;
    }
    fn texel_at(&mut self, _: u32, _: u32, _: &[u32]) -> Option<f32> {
        self.sampled.insert(self.now);
        Some(0.5)
    }
    fn image_write(&mut self, _: [u32; 2], texel: [u32; 4]) {
        self.texels.insert(self.now, texel);
        self.stored.insert(self.now);
    }
}

fn switch(value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process, and these tests start no thread.
    unsafe {
        match value {
            Some(v) => std::env::set_var("VICTORY_QUAD_KILL", v),
            None => std::env::set_var("VICTORY_QUAD_KILL", "0"),
        }
    }
}

/// `live = exec; exec = wqm(exec)`, v0 = the lane, v2 = whether bit `v0` of `dies` is set.
fn start(dies: u32) -> Vec<u32> {
    vec![
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xD765_0000,
        193 | 128 << 9, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0x7E06_02FF,
        dies,        // v_mov_b32 v3, dies
        0x2C04_0700, // v_lshrrev_b32 v2, v0, v3
        0x3604_0481, // v_and_b32 v2, 1, v2
    ]
}

/// The alpha test: lanes with v2 != 0 leave the live mask s20.
fn alpha_test(exit: u32) -> Vec<u32> {
    vec![
        NEUTRAL,
        0x7DAA_0480,        // v_cmpx_ne_u32 exec, 0, v2
        0x8A14_7E14,        // s_andn2_b32 s20, s20, exec_lo
        0xBF84_0000 | exit, // s_cbranch_scc0 exit
        0xBE98_0914,        // s_wqm_b32 s24, s20
        0x877E_1816,        // s_and_b32 exec_lo, s22, s24
    ]
}

/// v1 = lane + 10, then v9, v10 = a sample, v7 / v8 = v1 of the pixel across / below.
fn neighbours() -> Vec<u32> {
    let mut w = vec![0x4A02_008A]; // v_add_nc_u32 v1, 10, v0
    w.extend(mimg_dim(1, IMAGE_SAMPLE, 9, 0, 0x3, false, false));
    w.extend([0x7E0E_02FA, 0xFF04_B101]); // v_mov_b32_dpp v7, v1 quad_perm:[1,0,3,2] fi:1
    w.extend([0x7E10_02FA, 0xFF04_4E01]); // v_mov_b32_dpp v8, v1 quad_perm:[2,3,0,1] fi:1
    w
}

/// Exact again: a storage image write and the export; then the exit all kills share.
fn finish() -> Vec<u32> {
    let mut w = vec![0x877E_147E]; // s_and_b32 exec_lo, exec_lo, s20
    w.extend(mimg_dim(1, IMAGE_STORE, 7, 0, 0xF, false, false));
    w.extend([0xF800_180F, 0x0101_0101, 0xBF81_0000]); // exp mrt0 done vm; s_endpgm
    w.extend(exit());
    w
}

fn exit() -> Vec<u32> {
    // s_and_b32 exec, exec, s20; s_mov_b32 exec, s20; exp null done vm (s_endpgm: `translate_stage`)
    vec![0x877E_147E, 0xBEFE_0314, 0xF800_1890, 0]
}

fn cutout(dies: u32) -> Vec<u32> {
    let after = [neighbours(), finish()].concat();
    let skip = 2 + after.len() - exit().len();
    [start(dies), alpha_test(skip as u32), after].concat()
}

struct Ran {
    seen: Seen,
    killed: BTreeSet<usize>,
    /// Per invocation that stored, else 0.
    across: Vec<u32>,
    below: Vec<u32>,
    notes: Vec<String>,
}

fn module(body: &[u32]) -> (Vec<u8>, Vec<(Reg, u32)>) {
    // No guard table in this memory: the guard would refuse the descriptor.
    let (spirv, regs) = super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Ps, body));
    if let Some(e) = validate(&spirv) {
        panic!("spirv-val: {e}");
    }
    (spirv, regs)
}

/// The program on two quads; `helpers`: invocations that are the host's helpers.
fn run(body: &[u32], helpers: &[usize]) -> Ran {
    let spirv = module(body).0;
    if let Ok(f) = std::env::var("QUAD_KILL_DUMP") {
        std::fs::write(f, &spirv).expect("writes");
    }
    let invocations: Vec<_> = (0..8u32)
        .map(|k| {
            let mut b = group::builtins(k, [8, 1, 1], [0; 3], 32);
            b.push((23, Val::Bool(helpers.contains(&(k as usize)))));
            b
        })
        .collect();
    let mut seen = Seen::default();
    let out = group::run_group(&spirv, &invocations, 32, 32, &mut seen);
    let reg = |n: usize| (0..8).map(|k| seen.texels.get(&k).map_or(0, |t| t[n])).collect::<Vec<_>>();
    let (across, below) = (reg(0), reg(1));
    let killed = out.killed.iter().enumerate().filter(|k| *k.1).map(|k| k.0).collect();
    Ran { across, below, seen, killed, notes: out.notes.into_iter().filter(|n| n.contains("not active")).collect() }
}

fn lanes(mask: u32) -> BTreeSet<usize> {
    (0..8).filter(|k| mask >> k & 1 != 0).collect()
}

/// Every way a quad can lose 0 to 4 pixels, beside a whole one.
#[test]
fn a_live_pixel_keeps_its_quad() {
    for dies in 0..16u32 {
        let live = lanes(0xFF & !dies);
        for (value, there) in [
            (None, live.clone()),
            (Some("1"), if dies == 15 { lanes(0xF0) } else { lanes(0xFF) }),
            (Some("all"), lanes(0xFF)),
        ] {
            switch(value);
            let r = run(&cutout(dies), &[]);
            assert_eq!(r.seen.sampled, there, "dies {dies:#x} {value:?}: who samples");
            assert_eq!(r.seen.stored, live, "dies {dies:#x} {value:?}: who stores");
            assert_eq!(r.killed, lanes(dies), "dies {dies:#x} {value:?}: who is discarded");
            if value.is_some() {
                for &l in &live {
                    assert_eq!((r.across[l], r.below[l]), (10 + (l as u32 ^ 1), 10 + (l as u32 ^ 2)), "dies {dies:#x} lane {l}");
                }
                assert!(r.notes.is_empty(), "dies {dies:#x} {value:?}: {:?}", r.notes);
            }
        }
    }
}

/// A helper's own bit is set (the emitter starts it in EXEC); it must not hold a dead quad.
#[test]
fn a_helper_does_not_vote() {
    switch(Some("1"));
    let r = run(&cutout(0b0111), &[3]);
    assert!([0, 1, 2].iter().all(|k| !r.seen.sampled.contains(k)), "{:?}", r.seen.sampled);
    let r = run(&cutout(0b0011), &[3]);
    assert_eq!(r.seen.sampled, lanes(0xFF), "pixel 2 lives: its quad stays, the helper too");
    assert_eq!(r.across[2], 13);
}

/// Two tests one after the other: the second one's quads count the pixels the first left.
#[test]
fn a_second_kill_votes_again() {
    let (tail, one) = ([neighbours(), finish()].concat(), alpha_test(0).len());
    let body = |first: u32, second: u32| {
        let again = vec![0x7E06_02FF, second, 0x2C04_0700, 0x3604_0481];
        let to_exit = 2 + tail.len() - exit().len();
        let skip = to_exit + again.len() + one;
        [start(first), alpha_test(skip as u32), again, alpha_test(to_exit as u32), tail.clone()].concat()
    };
    switch(Some("1"));
    let r = run(&body(0b0011, 0b0100), &[]);
    assert_eq!((r.seen.sampled, r.seen.stored, r.killed), (lanes(0xFF), lanes(0xF8), lanes(0x07)));
    assert_eq!((r.across[3], r.below[3]), (12, 11), "{:?}", r.notes);
    let r = run(&body(0b0011, 0b1100), &[]);
    assert_eq!((r.seen.sampled, r.seen.stored, r.killed), (lanes(0xF0), lanes(0xF0), lanes(0x0F)));
}

fn swaps(spirv: &[u8]) -> usize {
    victory_spirv::parse::parse(spirv).expect("parses").iter().filter(|i| i.op == 366).count()
}

/// A kill inside an arm only some lanes of a quad take: nobody votes there, all go on.
#[test]
fn a_kill_in_an_arm_goes_on() {
    let tail = [neighbours(), finish()].concat();
    // The arm: lanes 2.. (v0 > 1), and in it the test.
    let to_exit = 2 + 1 + tail.len() - exit().len();
    let test = alpha_test(to_exit as u32);
    let body = |dies: u32| {
        let mut w = start(dies);
        w.push(0x7D82_0081); // v_cmp_lt_u32 vcc, 1, v0
        w.push(0xBE9A_3C6A); // s_and_saveexec_b32 s26, vcc_lo
        w.push(0xBF88_0000 | test.len() as u32); // s_cbranch_execz over the arm
        w.extend(&test);
        w.push(0xBEFE_031A); // s_mov_b32 exec_lo, s26
        w.extend(&tail);
        w
    };
    switch(Some("1"));
    assert_eq!(swaps(&module(&body(0)).0), 0);
    let r = run(&body(0b1100), &[]);
    assert_eq!((r.seen.sampled, r.seen.stored, r.killed), (lanes(0xFF), lanes(0xF3), lanes(0x0C)));
    assert_eq!((r.across[0], r.below[0]), (11, 12), "{:?}", r.notes);
}

/// A store before EXEC is exact again: a killed pixel would write, so the program stays as it was.
#[test]
fn a_store_among_the_dead_keeps_the_old_form() {
    let mut after = neighbours();
    after.extend(mimg_dim(1, IMAGE_STORE, 7, 0, 0xF, false, false));
    after.extend(finish());
    let skip = 2 + after.len() - exit().len();
    let body = [start(1), alpha_test(skip as u32), after].concat();
    switch(None);
    let plain = module(&body).0;
    switch(Some("1"));
    assert!(module(&body).0 == plain);
}

/// Unset is `1`, and a program with no kill does not change with the switch on.
#[test]
fn the_switch_off_changes_nothing() {
    switch(None);
    let (unset, plain) = (module(&cutout(5)).0, module(&neighbours()).0);
    switch(Some("0"));
    assert!(module(&cutout(5)).0 == unset);
    assert_eq!(swaps(&unset), 0);
    switch(Some("1"));
    assert!(module(&neighbours()).0 == plain);
    let on = module(&cutout(5)).0;
    assert_eq!(swaps(&on), 2);
    // SAFETY: as in `switch`.
    unsafe { std::env::remove_var("VICTORY_QUAD_KILL") };
    assert!(module(&cutout(5)).0 == on);
}
