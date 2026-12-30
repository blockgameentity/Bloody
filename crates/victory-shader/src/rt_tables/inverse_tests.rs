//! [`super::inverse`] on hand-made loops: the walk is the loop from E with a node test of
//! each level, `image_bvh_intersect_ray` with contiguous addresses: the top one's from v20
//! (direction v25, inverse v28), the bottom one's from v60 (direction v65, inverse v68).

use super::inverse::check;
use super::ray_value::before;
use super::types::{Ends, Site, Tmin};
use crate::ir;

const TOP: [u32; 2] = [0xF198_9F01, 0x0000_2814];
const BOTTOM: [u32; 2] = [0xF198_9F01, 0x0000_283C];
const ONE: u32 = 242;
const HALF: u32 = 240;

/// `v_mov_b32 v<d>, <operand>`.
fn mov(d: u32, operand: u32) -> u32 {
    0x7E00_0200 | d << 17 | operand
}

/// `v_mov_b32 v<d>, v<s>`.
fn copy(d: u32, s: u32) -> u32 {
    mov(d, 256 + s)
}

/// `v_rcp_f32 v<d>, v<s>`.
fn rcp(d: u32, s: u32) -> u32 {
    0x7E00_5400 | d << 17 | (256 + s)
}

/// The inverses of both tests from their directions.
fn inverses() -> Vec<u32> {
    (0..3).flat_map(|k| [rcp(28 + k, 25 + k), rcp(68 + k, 65 + k)]).collect()
}

/// The verdict on the loop of `body` entered after `head`.
fn verdict(head: &[u32], body: &[u32]) -> Result<(), String> {
    let mut words = head.to_vec();
    words.push(0xBF82_0000); // s_branch to the next word, so that E starts a block
    let entry = 4 * words.len();
    words.extend(body);
    // s_cbranch_scc1 back to E
    words.push(0xBF85_0000 | u32::from((body.len() as u16 + 1).wrapping_neg()));
    words.push(0xBF81_0000);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).expect("builds");
    let at = |test: [u32; 2]| entry + 4 * body.windows(2).position(|w| w == test).expect("a test");
    let site = Site {
        entry,
        exit: 4 * (words.len() - 1),
        test: at(TOP),
        bottom: Some(at(BOTTOM)),
        ray: [21, 22, 23, 24, 25, 26, 27],
        view: 0,
        roots: &[],
        flags: 0,
        mask: 0xff, mask_reg: None,
        tmin: Tmin::Const(0.0),
        outputs: &[],
        loads: &[],
        body: None,
        pair: None,
        ends: Ends::Proven,
        limits: &[],
    };
    let w: Vec<bool> = p.blocks.iter().map(|b| (entry..site.exit).contains(&b.offset)).collect();
    let e = p.blocks.iter().position(|b| b.offset == entry).expect("E starts a block");
    check(&site, &p, &w, e, &before(&p, &w, e))
}

fn tests() -> Vec<u32> {
    [TOP, BOTTOM].concat()
}

#[test]
fn an_inverse_that_is_not_the_reciprocal_is_refused_at_each_level() {
    verdict(&inverses(), &tests()).unwrap();
    for k in 0..3 {
        for (inverse, direction) in [(28 + k, 25 + k), (68 + k, 65 + k)] {
            // Overwritten; of another component; the direction changed after it.
            for broken in [mov(inverse, ONE), rcp(inverse, 25 + (k + 1) % 3), mov(direction, ONE)] {
                let why = verdict(&inverses(), &[vec![broken], tests()].concat()).unwrap_err();
                assert!(why.contains(&format!("v{inverse} may not be 1 / v{direction}")), "{why}");
            }
        }
    }
    // Never computed.
    assert!(verdict(&[], &tests()).is_err());
}

#[test]
fn a_saved_inverse_restored_with_its_direction_is_kept() {
    let mut head = inverses();
    head.extend([copy(90, 25), copy(91, 28)]);
    // The way round the loop brings another pair than the way in: both are pairs.
    let body = [vec![copy(25, 90), copy(28, 91)], tests(), vec![copy(25, 50), rcp(28, 25)]].concat();
    verdict(&head, &body).unwrap();
    // The break: the way round brings a direction without its inverse.
    let body = [tests(), vec![copy(25, 50)]].concat();
    assert!(verdict(&head, &body).is_err());
}

#[test]
fn a_constant_direction_takes_its_constant_inverse() {
    let mut head = inverses();
    head.extend([mov(25, ONE), mov(28, ONE)]);
    verdict(&head, &tests()).unwrap();
    head.push(mov(28, HALF));
    assert!(verdict(&head, &tests()).is_err());
}

#[test]
fn a_clamped_direction_is_refused_unless_the_test_gets_the_clamped_one() {
    // v_max_f32 v80, v25, v81: the reciprocal of v80 is not that of v25.
    let max = 0x2000_0000 | 80 << 17 | 81 << 9 | (256 + 25);
    let body = [vec![max, rcp(28, 80)], tests()].concat();
    assert!(verdict(&inverses(), &body).is_err());
}

/// `s_and_saveexec_b32 s4, s5` and `s_mov_b32 exec_lo, s4`.
const NARROW: u32 = 0xBE84_3C05;
const RESTORE: u32 = 0xBEFE_0304;
/// `s_cbranch_scc1` over the next word, and `s_nop`: a diamond.
const SKIP: u32 = 0xBF85_0001;
const NOP: u32 = 0xBF80_0000;

/// Directions from s40.. and their inverses by way of the first lane in s50.., all before a
/// diamond, so that the straight code before E shows neither: only the SSA form does.
struct Early {
    direction: Vec<u32>,
    inverse: Vec<u32>,
    /// Between the two.
    between: Vec<u32>,
    /// In the diamond's skipped side.
    side: u32,
    after: Vec<u32>,
}

impl Early {
    fn new() -> Early {
        Early {
            direction: (0..3).flat_map(|k| [mov(25 + k, 40 + k), mov(65 + k, 40 + k)]).collect(),
            inverse: (0..3).flat_map(|k| [rcp_of_scalar(80 + k, 40 + k), first_lane(50 + k, 80 + k)]).collect(),
            between: Vec::new(),
            side: NOP,
            after: Vec::new(),
        }
    }

    fn verdict(&self) -> Result<(), String> {
        let mut head = [&self.direction[..], &self.between, &self.inverse].concat();
        head.extend([SKIP, self.side]);
        head.extend((0..3).flat_map(|k| [mov(28 + k, 50 + k), mov(68 + k, 50 + k)]));
        head.extend(&self.after);
        verdict(&head, &tests())
    }
}

/// `v_rcp_f32 v<d>, s<s>`.
fn rcp_of_scalar(d: u32, s: u32) -> u32 {
    0x7E00_5400 | d << 17 | s
}

#[test]
fn a_direction_set_long_before_the_walk_is_read_off_the_ssa_form() {
    Early::new().verdict().unwrap();
    // (through a narrowed and restored EXEC, and into a walk entered by fewer lanes)
    Early { between: vec![NARROW, NOP, RESTORE], after: vec![NARROW], ..Early::new() }.verdict().unwrap();
}

#[test]
fn the_ssa_way_refuses_what_it_cannot_prove() {
    let refused = |what: &str, early: Early| assert!(early.verdict().is_err(), "{what}");
    // A first lane of a value the lanes need not share: directions and inverses from v90.
    let mut own = Early::new();
    own.direction = (0..3).flat_map(|k| [copy(25 + k, 90 + k), copy(65 + k, 90 + k)]).collect();
    own.inverse = (0..3).flat_map(|k| [rcp(80 + k, 90 + k), first_lane(50 + k, 80 + k)]).collect();
    refused("first lane of a per-lane value", own);
    let mut narrow = Early::new();
    narrow.direction.insert(0, NARROW);
    narrow.direction.push(RESTORE);
    refused("a direction written under a narrower EXEC", narrow);
    let mut unread = Early::new();
    unread.inverse.insert(0, NARROW);
    unread.inverse.push(RESTORE);
    refused("a first lane read under an EXEC that may hold no entering lane", unread);
    // v_rcp_f32 under fewer lanes than read the first of
    let mut partly = Early::new();
    partly.inverse = (0..3)
        .flat_map(|k| [NARROW, rcp_of_scalar(80 + k, 40 + k), RESTORE, first_lane(50 + k, 80 + k)])
        .collect();
    refused("a first lane of a partly written register", partly);
    refused("a direction of two sources", Early { side: mov(25, 43), ..Early::new() });
    // s_mov_b32 s40, s43
    refused("another value in the same register", Early { between: vec![0xBEA8_032B], ..Early::new() });
    let mut looped = Early::new();
    // s_cbranch_scc1 back to the word before
    looped.direction.push(0xBF85_FFFE);
    refused("a definition that can run again", looped);
}

/// `v_readfirstlane_b32 s<d>, v<s>`.
fn first_lane(d: u32, s: u32) -> u32 {
    0x7E00_0500 | d << 17 | (256 + s)
}
