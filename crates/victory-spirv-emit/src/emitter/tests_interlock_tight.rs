//! `VICTORY_ATOMIC64_TIGHT`: where the small critical section goes (`interlock_tight.rs`).

use victory_shader::interlock::with_supported;
use victory_shader::native::HwStage;

use super::interlock_tight::place;
use super::tests_image_sample::{mimg_dim, translate_stage};

/// `a -> ...` as blocks of a tiny module; an access is an `OpImageRead` through a coherent variable.
#[derive(Clone, Copy)]
enum End {
    To(u32),
    If(u32, u32),
    Return,
    Kill,
}

const READ: bool = true;

/// Labels are 100 + index. Not valid SPIR-V (no merges, no types): only what the pass reads.
fn module(blocks: &[(bool, End)]) -> Vec<u8> {
    let mut m: Vec<u32> = vec![0x0723_0203, 0x0001_0300, 0, 200, 0];
    let mut op = |code: u32, args: &[u32]| {
        m.push((args.len() as u32 + 1) << 16 | code);
        m.extend_from_slice(args);
    };
    op(15, &[4, 10, 0]);
    op(16, &[10, 5366]);
    op(71, &[20, 23]);
    op(54, &[1, 10, 0, 2]);
    for (i, (read, end)) in blocks.iter().enumerate() {
        op(248, &[100 + i as u32]);
        op(128, &[3, 40, 41, 42]);
        if *read {
            op(61, &[4, 30, 20]);
            op(98, &[5, 31, 30, 32]);
        }
        op(128, &[3, 43, 41, 42]);
        match *end {
            End::To(t) => op(249, &[100 + t]),
            End::If(a, b) => op(250, &[41, 100 + a, 100 + b]),
            End::Return => op(253, &[]),
            End::Kill => op(252, &[]),
        }
    }
    op(56, &[]);
    m.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `B`/`E`/`r` (access)/`.` (other work)/`x` (exit), block by block.
fn shape(m: &[u8]) -> Vec<String> {
    let w: Vec<u32> = m.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut out) = (5, vec![]);
    while at < w.len() {
        let c = match w[at] & 0xffff {
            16 => {
                assert_eq!(w[at + 2], 5367, "unordered");
                ' '
            }
            248 => {
                out.push(String::new());
                ' '
            }
            5364 => 'B',
            5365 => 'E',
            98 => 'r',
            128 => '.',
            252 | 253 => 'x',
            _ => ' ',
        };
        if c != ' ' {
            out.last_mut().expect("a block").push(c);
        }
        at += (w[at] >> 16) as usize;
    }
    out
}

fn placed(blocks: &[(bool, End)]) -> Vec<String> {
    shape(&place(&module(blocks)).expect("placed"))
}

#[test]
fn one_block() {
    assert_eq!(placed(&[(READ, End::Return)]), [".BrE.x"]);
}

#[test]
fn a_kill_before_the_atomic_gets_an_empty_pair() {
    let got = placed(&[(false, End::If(1, 2)), (false, End::Kill), (READ, End::Return)]);
    assert_eq!(got, ["..", "..BEx", ".BrE.x"]);
}

/// Two guarded atomics after one another: one section from the first guard to the last join.
#[test]
fn two_guarded_atomics() {
    let got = placed(&[
        (false, End::If(1, 2)),
        (READ, End::To(2)),
        (false, End::If(3, 4)),
        (READ, End::To(4)),
        (false, End::Return),
    ]);
    assert_eq!(got, ["..B", ".r.", "..", ".r.", "E..x"]);
}

/// The atomic in one arm, a kill in the other, a return behind the join: the paths around the atomic meet the
/// ones through it, so the section spans the branch.
#[test]
fn a_kill_inside_ends_the_section() {
    let got = placed(&[
        (false, End::If(1, 2)),
        (READ, End::If(3, 4)),
        (false, End::To(4)),
        (false, End::Kill),
        (false, End::Return),
    ]);
    assert_eq!(got, ["..B", ".r.", "..", "E..x", "E..x"]);
}

#[test]
fn a_loop_is_not_cut() {
    let got = placed(&[
        (false, End::To(1)),
        (false, End::If(2, 3)),
        (READ, End::To(1)),
        (false, End::Return),
    ]);
    assert_eq!(got, ["..B", "..", ".r.", "E..x"]);
}

#[test]
fn nothing_to_guard_is_left_to_the_whole_section() {
    assert!(place(&module(&[(false, End::Return)])).is_none());
}

/// A translated program: valid (`translate_stage` runs `spirv-val`), one pair, the same but for the section.
#[test]
fn a_translated_atomic_has_the_small_section() {
    let [w0, w1] = mimg_dim(1, 0x17, 4, 0, 0x3, false, false);
    let make = |tight: &str| {
        // SAFETY: nextest runs one test per process.
        unsafe { std::env::set_var("VICTORY_ATOMIC64_TIGHT", tight) };
        with_supported(true, || super::tests_ptr::with_ptr_check(false, || translate_stage(HwStage::Ps, &[w0 | 1 << 12, w1]).0))
    };
    let words = |m: &[u8]| -> Vec<Vec<u32>> {
        let w: Vec<u32> = m.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut at, mut out) = (5, vec![]);
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            out.push(w[at..at + n].to_vec());
            at += n;
        }
        out
    };
    let (whole, small) = (words(&make("0")), words(&make("1")));
    let gap = |all: &[Vec<u32>]| {
        let find = |op: u32| all.iter().position(|i| i[0] & 0xffff == op).expect("a mark");
        find(5365) - find(5364)
    };
    assert!(gap(&small) < gap(&whole), "{} < {}", gap(&small), gap(&whole));
    let bare = |all: Vec<Vec<u32>>| -> Vec<Vec<u32>> {
        all.into_iter().filter(|i| !matches!(i[0] & 0xffff, 5364 | 5365) && !matches!(i[..], [_, _, 5366 | 5367])).collect()
    };
    assert_eq!(bare(whole), bare(small));
}
