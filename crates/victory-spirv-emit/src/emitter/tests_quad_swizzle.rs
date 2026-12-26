//! `VICTORY_QUAD_SWIZZLE` on the simulator: `ds_swizzle_b32` quad broadcasts where a quad is whole, in an arm some of its
//! lanes skip, and behind an alpha test. No device.

use victory_shader::native::HwStage;

use super::sim::{Val, group, mem::Hooks};
use super::tests::validate;
use super::tests_image_sample::{mimg_dim, translate_stage};
use super::memory_guard::VIEW_TAG;

const TABLE: u64 = 0x7100_0000;
const IMAGE_STORE: u8 = 0x08;
/// `OpGroupNonUniform{Ballot,Shuffle,QuadBroadcast}`.
const OPS: [u32; 3] = [339, 345, 365];

#[derive(Default)]
struct Seen {
    now: usize,
    texels: std::collections::BTreeMap<usize, [u32; 4]>,
}

impl Hooks for Seen {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 0x400])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let word = |at: u64| match at {
            TABLE => u64::from(VIEW_TAG),
            at if at == TABLE + 24 => 7,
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
    fn image_write(&mut self, _: [u32; 2], texel: [u32; 4]) {
        self.texels.insert(self.now, texel);
    }
}

fn switch(on: bool) {
    // SAFETY: nextest runs each test in its own process, and these tests start no thread.
    unsafe { std::env::set_var("VICTORY_QUAD_SWIZZLE", if on { "1" } else { "0" }) };
}

/// v0 = the lane, v1 = lane + 10, v7..v10 = 99.
fn start() -> Vec<u32> {
    let mut w = vec![0xBEFE_097E, 0xD765_0000, 193 | 128 << 9, 0x4A02_008A];
    w.extend((7..11u32).flat_map(|v| [0x7E00_02FF | v << 17, 99]));
    w
}

/// v7, v8, v9 = v1 of pixel 0, 1, 2 of the quad, v10 = of pixel 3.
fn swizzles() -> Vec<u32> {
    [(0x8000u32, 7u32), (0x8055, 8), (0x80AA, 9), (0x80FF, 10)].iter().flat_map(|&(p, v)| [0xD8D4_0000 | p, v << 24 | 1]).collect()
}

fn store() -> Vec<u32> {
    mimg_dim(1, IMAGE_STORE, 7, 0, 0xF, false, false).to_vec()
}

fn module(body: &[u32]) -> (Vec<u8>, [usize; 3]) {
    let (spirv, _) = super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Ps, body));
    if let Some(e) = validate(&spirv) {
        panic!("spirv-val: {e}");
    }
    let parsed = victory_spirv::parse::parse(&spirv).expect("parses");
    let counts = OPS.map(|op| parsed.iter().filter(|i| u32::from(i.op) == op).count());
    (spirv, counts)
}

/// What each of eight pixels stored, and the reads of lanes that were not there.
fn run(spirv: &[u8]) -> (Vec<Option<[u32; 4]>>, usize) {
    let invocations: Vec<_> = (0..8u32)
        .map(|k| {
            let mut b = group::builtins(k, [8, 1, 1], [0; 3], 32);
            b.push((23, Val::Bool(false)));
            b
        })
        .collect();
    let mut seen = Seen::default();
    let out = group::run_group(spirv, &invocations, 32, 32, &mut seen);
    let stale = out.notes.iter().filter(|n| n.contains("not active")).count();
    ((0..8).map(|k| seen.texels.get(&k).copied()).collect(), stale)
}

/// Off and on store the same words, which are `want`'s; answers the operation counts of both.
fn both(body: &[u32], want: impl Fn(u32) -> Option<[u32; 4]>) -> [[usize; 3]; 2] {
    [false, true].map(|on| {
        switch(on);
        let (spirv, counts) = module(body);
        let (got, stale) = run(&spirv);
        assert_eq!(got, (0..8).map(&want).collect::<Vec<_>>(), "on {on}");
        assert_eq!(stale, 0, "on {on}: read a lane that is not there");
        counts
    })
}

#[test]
fn a_whole_quad_needs_one_operation_a_read() {
    let body = [start(), swizzles(), store()].concat();
    let counts = both(&body, |l| Some([0, 1, 2, 3].map(|k| (l & !3) + k + 10)));
    assert_eq!(counts[0][2], 0);
    assert_eq!(counts[1], [0, 0, 4]);
}

/// Lanes 1, 2, 3, 5, 6, 7 take the arm: lane 0 and 4 read as 0 there, and keep 99 themselves.
#[test]
fn an_arm_that_parts_the_quad_keeps_the_zero() {
    let mut body = start();
    body.extend([0x3604_0083, 0x7D8A_0480]); // v_and_b32 v2, 3, v0; v_cmp_ne_u32 vcc, 0, v2
    body.push(0xBE9A_3C6A); // s_and_saveexec_b32 s26, vcc_lo
    body.push(0xBF88_0000 | swizzles().len() as u32); // s_cbranch_execz
    body.extend(swizzles());
    body.push(0xBEFE_031A); // s_mov_b32 exec_lo, s26
    body.extend(store());
    let counts = both(&body, |l| {
        let q = (l & !3) + 10;
        Some(if l & 3 == 0 { [99; 4] } else { [0, q + 1, q + 2, q + 3] })
    });
    assert_eq!((counts[1][0], counts[1][1], counts[1][2]), (1, 4, 0), "one ballot, no quad operation");
    assert!(counts[0][0] >= counts[1][0]);
}

/// Behind a kill taken per lane the quad may lack a pixel: no quad operation there.
#[test]
fn behind_a_kill_the_test_stays() {
    let after = [swizzles(), store(), vec![0xF800_180F, 0x0101_0101, 0xBF81_0000]].concat();
    let mut body = vec![0xBE94_037E]; // s_mov_b32 s20, exec_lo
    body.extend(start());
    body.extend([0xBE96_037E, 0x7DA4_0082]); // s_mov_b32 s22, exec_lo; v_cmpx_eq_u32 exec, 2, v0
    body.extend([0x8A14_7E14, 0xBF84_0000 | (after.len() + 2) as u32]); // s_andn2_b32 s20, s20, exec_lo; s_cbranch_scc0
    body.extend([0xBE98_0914, 0x877E_1816]); // s_wqm_b32 s24, s20; s_and_b32 exec_lo, s22, s24
    body.extend(&after);
    body.extend([0x877E_147E, 0xBEFE_0314, 0xF800_1890, 0]);
    switch(true);
    let (spirv, counts) = module(&body);
    assert_eq!(counts[2], 0);
    let (got, stale) = run(&spirv);
    assert_eq!(stale, 0);
    assert_eq!(got[0].map(|t| t[2]), Some(0), "pixel 2 is gone");
    assert_eq!(got[4], Some([14, 15, 16, 17]));
}

/// Compute programs, other patterns and an unset switch are as before.
#[test]
fn the_rest_is_unchanged() {
    // SAFETY: as in `switch`.
    unsafe { std::env::remove_var("VICTORY_QUAD_SWIZZLE") };
    let body = [start(), swizzles(), store()].concat();
    let mixed = [start(), vec![0xD8D4_8039, 7 << 24 | 1], store()].concat();
    let all = || {
        let cs = super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Cs, &body)).0;
        (cs, module(&mixed).0)
    };
    let (unset, ps) = (all(), module(&body).0);
    switch(false);
    assert!(module(&body).0 == ps);
    switch(true);
    assert!(all() == unset);
}
