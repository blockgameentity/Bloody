//! `VICTORY_SAMPLER_PICK_REUSE` on hand-made modules: which sampler hashes are shared and where, which never are, and that
//! the module left computes the words of the one before, over random nests of branches and loops.

use victory_shader::sampler_state::{HashOps, KEEP, hash_with};

use super::super::read_load_cse::tests::*;
use super::super::tests::{count, validate};
use super::*;

#[path = "tests_pick_reuse_program.rs"]
mod program;

/// Constants of these tests, above every id of a body.
const CONSTANTS: u32 = 39_000;
/// The guard's header, `ZEROS_AT` (the module has that constant already), eight and twelve as `u64`.
const HEADER: u32 = 39_900;
const TO_ZEROS: u32 = A;
const _: () = assert!(AT == ZEROS_AT as u64);
const EIGHT: u32 = 39_902;
const TWELVE: u32 = 39_903;
/// Three S#s in title memory.
const SHARPS: [u32; 3] = [39_904, 39_905, 39_906];
/// The address of the zeros, made in the first block as `zero_redirect` does.
const ZERO_PAGE: u32 = 39_910;

/// The `u32` constants the hash needs.
fn numbers() -> Vec<u32> {
    let mut n = vec![15, 13, 16, 17, 0x3FFF, 0x7000];
    n.extend(KEEP);
    n.extend([0x9E37_79B1, 0x85EB_CA6B, 0xC2B2_AE35, 0x27D4_EB2F, LAST_MULTIPLIER]);
    n
}

fn number(v: u32) -> u32 {
    CONSTANTS + numbers().iter().position(|&n| n == v).expect("a constant of the hash") as u32
}

fn picking(body: &[Vec<u32>]) -> Vec<u8> {
    let mut globals: Vec<Vec<u32>> =
        numbers().iter().map(|&v| op(Op::Constant, &[U32, number(v), v])).collect();
    let wide = [(HEADER, ZEROS - ZEROS_AT as u64), (EIGHT, 8), (TWELVE, 12)];
    let sharps = SHARPS.iter().zip([0x1000u64, 0x1010, 0x1020]).map(|(&id, at)| (id, at));
    globals.extend(wide.into_iter().chain(sharps).map(|(id, v)| op(Op::Constant, &[U64, id, v as u32, 0])));
    let page = op(Op::IAdd, &[U64, ZERO_PAGE, HEADER, TO_ZEROS]);
    module_with(&Extra { globals, ..Extra::default() }, &[&[page], body].concat())
}

struct Hash {
    next: u32,
    out: Vec<u32>,
}

impl Hash {
    fn add(&mut self, code: Op, a: u32, b: u32) -> u32 {
        self.next += 1;
        self.out.extend(op(code, &[U32, self.next - 1, a, b]));
        self.next - 1
    }
}

impl HashOps<u32> for Hash {
    fn mul(&mut self, a: u32, k: u32) -> u32 {
        self.add(Op::IMul, a, number(k))
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        self.add(Op::BitwiseXor, a, b)
    }
    fn xor_shr(&mut self, a: u32, n: u32) -> u32 {
        let s = self.add(Op::ShiftRightLogical, a, number(n));
        self.add(Op::BitwiseXor, a, s)
    }
}

/// Ids one hash takes at most.
const HASH_IDS: u32 = 32;

/// The hash of `words` from id `at` on, added into result `out` (`out * 3 + hash`).
fn pick(at: u32, words: [u32; 4], out: u32) -> Vec<u32> {
    let mut h = Hash { next: at, out: vec![] };
    let words = std::array::from_fn(|k| h.add(Op::BitwiseAnd, words[k], number(KEEP[k])));
    let hash = hash_with(&mut h, words);
    let hash = h.add(Op::BitwiseAnd, hash, number(0x3FFF));
    let [old, three, new] = [h.next, h.next + 1, h.next + 2];
    assert!(new < at + HASH_IDS);
    h.out.extend(op(Op::Load, &[U32, old, OUT + out]));
    h.out.extend(op(Op::IMul, &[U32, three, old, THREE]));
    h.out.extend(op(Op::IAdd, &[U32, new, three, hash]));
    h.out.extend(keep(out, new));
    h.out
}

/// Ids one S# takes.
const SHARP_IDS: u32 = 16;

/// The four words of the S# at `address`, or zeros unless `cond` (`None`: no guard at all), from id `at` on.
fn sharp(at: u32, address: u32, cond: Option<u32>) -> (Vec<u32>, [u32; 4]) {
    let mut out = Vec::new();
    let base = match cond {
        Some(cond) => {
            out.extend(op(Op::Select, &[U64, at, cond, address, ZERO_PAGE]));
            at
        }
        None => address,
    };
    let words = std::array::from_fn(|k| {
        let id = at + 1 + 3 * k as u32;
        let place = if k == 0 {
            base
        } else {
            out.extend(op(Op::IAdd, &[U64, id, base, [FOUR, EIGHT, TWELVE][k - 1]]));
            id
        };
        out.extend(ptr(id + 1, place));
        out.extend(load(id + 2, id + 1));
        id + 2
    });
    (out, words)
}

/// An S# read and hashed in one go, as a sample does.
fn sample(at: u32, which: usize, cond: Option<u32>, out: u32) -> Vec<u32> {
    let (mut read, words) = sharp(at, SHARPS[which], cond);
    read.extend(pick(at + SHARP_IDS, words, out));
    read
}

/// Products by the last multiplier: the hashes of a module.
fn hashes(m: &[u8]) -> usize {
    let (w, insts) = to_words(m).expect("it parses");
    insts.iter().filter(|&&i| i.op == OP_IMUL && ops_of(&w, i)[2..].contains(&number(LAST_MULTIPLIER))).count()
}

/// Both modules are valid and compute the same.
fn same_results(before: &[u8], after: &[u8]) {
    assert_eq!(validate(before), None);
    assert_eq!(validate(after), None);
    for x in 0..6 {
        assert_eq!(results(before, x).0, results(after, x).0, "x {x}");
    }
}

/// `m`, valid and the same but for its hashes: `from` of them, then `to`.
fn shares(m: &[u8], from: usize, to: usize) -> Vec<u8> {
    let out = run(m, false).expect("hashes are shared");
    same_results(m, &out);
    assert_eq!((hashes(m), hashes(&out)), (from, to));
    out
}

fn stays(m: &[u8]) {
    assert_eq!(validate(m), None);
    assert!(run(m, false).is_none());
}

/// The label of the block that holds the only hash.
fn home(m: &[u8]) -> u32 {
    let (w, insts) = to_words(m).unwrap();
    let at = insts
        .iter()
        .position(|&i| i.op == OP_IMUL && ops_of(&w, i)[2..].contains(&number(LAST_MULTIPLIER)))
        .expect("a hash");
    let label = insts[..at].iter().rev().find(|i| i.op == Op::Label as u32).unwrap();
    ops_of(&w, *label)[0]
}

/// The arms of the dimension test of one sample.
#[test]
fn both_arms_of_a_sample_share_the_hash_above_them() {
    let (read, words) = sharp(100, SHARPS[0], Some(IS_LOW));
    let m = picking(&[
        read, split(IS_ZERO, 50, 51, 52),
        label(50), pick(200, words, 0), branch(52),
        label(51), pick(300, words, 1), branch(52),
        label(52),
    ]);
    assert_eq!(home(&shares(&m, 2, 1)), ENTRY);
}

#[test]
fn a_hash_answers_a_later_equal_one() {
    let m = picking(&[sample(100, 0, Some(IS_LOW), 0), sample(200, 0, Some(IS_LOW), 1)]);
    let out = shares(&m, 2, 1);
    assert_eq!(count(&m, Op::Load) - count(&out, Op::Load), 4, "the second S# is not read");
}

/// Two samples behind conditions one after another: the S# is read once, before the first.
#[test]
fn samples_one_after_another_share_the_read_too() {
    let body = |second, guard| {
        picking(&[
            split(IS_ZERO, 50, 51, 51),
            label(50), sample(100, 0, guard, 0), branch(51),
            label(51), split(IS_LOW, 52, 53, 53),
            label(52), sample(200, second, guard, 1), branch(53),
            label(53),
        ])
    };
    let m = body(0, Some(IS_LOW));
    let out = shares(&m, 2, 1);
    assert_eq!(home(&out), ENTRY);
    assert_eq!(count(&m, Op::Load) - count(&out, Op::Load), 4);
    // Another S#, and a read nothing guards where it would move to.
    stays(&body(1, Some(IS_LOW)));
    stays(&body(0, None));
}

/// One condition refuses what the other admits.
#[test]
fn different_guards_are_different_samplers() {
    stays(&picking(&[sample(100, 0, Some(IS_LOW), 0), sample(200, 0, Some(IS_ZERO), 1)]));
}

/// A third way that takes neither sample would hash for nothing.
#[test]
fn exclusive_arms_with_a_way_past_them_stay() {
    let (read, words) = sharp(100, SHARPS[0], Some(IS_LOW));
    let m = picking(&[
        read, split(IS_ZERO, 50, 51, 55),
        label(50), pick(200, words, 0), branch(55),
        label(51), split(IS_LOW, 52, 53, 53),
        label(52), pick(300, words, 1), branch(53),
        label(53), branch(55),
        label(55),
    ]);
    stays(&m);
}

/// The S# a branch chose: one hash below the join, none above it.
#[test]
fn a_chosen_sampler_is_hashed_once_below_the_join() {
    let ((a, wa), (b, wb)) = (sharp(100, SHARPS[0], Some(IS_LOW)), sharp(120, SHARPS[1], Some(IS_LOW)));
    let mut phis = Vec::new();
    for k in 0..4 {
        phis.extend(op(Op::Phi, &[U32, 140 + k, wa[k as usize], 50, wb[k as usize], 51]));
    }
    let words = [140, 141, 142, 143];
    let m = picking(&[
        split(IS_ZERO, 50, 51, 52),
        label(50), a, pick(400, wa, 2), branch(52),
        label(51), b, pick(450, wb, 2), branch(52),
        label(52), phis, split(IS_LOW, 53, 54, 55),
        label(53), pick(200, words, 0), branch(55),
        label(54), pick(300, words, 1), branch(55),
        label(55),
    ]);
    shares(&m, 4, 3);
}

/// A word changed between two samples makes another sampler.
#[test]
fn a_changed_word_is_another_sampler() {
    let (read, words) = sharp(100, SHARPS[0], Some(IS_LOW));
    let changed = [words[0], 150, words[2], words[3]];
    let m = picking(&[
        read, pick(200, words, 0), op(Op::BitwiseXor, &[U32, 150, words[1], ONE]), pick(300, changed, 1),
        pick(350, words, 2),
    ]);
    shares(&m, 3, 2);
}

/// Title memory written between two reads of an S#, or a program that asks for fresh memory: two samplers. The same
/// words are still one.
#[test]
fn words_that_may_be_rewritten_are_read_and_hashed_again() {
    let twice = |between: Vec<u32>| picking(&[sample(100, 0, Some(IS_LOW), 0), between, sample(200, 0, Some(IS_LOW), 1)]);
    let store = [ptr(90, SHARPS[2]), op(Op::Store, &[90, ONE, 2, 4])].concat();
    stays(&twice(store.clone()));
    assert!(run(&twice(vec![]), true).is_none());
    assert!(run(&twice(vec![]), false).is_some());
    // A barrier alone writes nothing.
    shares(&twice(op(Op::MemoryBarrier, &[ONE, SEMANTICS])), 2, 1);
    let (read, words) = sharp(100, SHARPS[0], Some(IS_LOW));
    let m = picking(&[read, pick(200, words, 0), store, pick(300, words, 1)]);
    let out = run(&m, false).expect("one S#, two samples");
    assert_eq!((validate(&out), hashes(&out)), (None, 1));
}

/// A loop of three trips around `body`, whose counter is id 42.
fn looped(body: Vec<u32>) -> Vec<Vec<u32>> {
    vec![
        branch(50),
        label(50), op(Op::Phi, &[U32, 42, ZERO, ENTRY, 43, 52]), op(Op::LoopMerge, &[53, 52, 0]), branch(51),
        label(51), body, branch(52),
        label(52), op(Op::IAdd, &[U32, 43, 42, ONE]), op(Op::ULessThan, &[BOOL, 73, 43, THREE]),
        op(Op::BranchConditional, &[73, 50, 53]),
        label(53),
    ]
}

/// The register cap of the other hoists decides whether a hash leaves its loop.
#[test]
fn a_hash_leaves_a_loop_only_under_the_register_cap() {
    // SAFETY: nextest runs each test in a process of its own.
    let cap = |v: &str| unsafe { std::env::set_var("VICTORY_LICM_REGS", v) };
    let m = picking(&looped(sample(100, 0, Some(IS_LOW), 0)));
    cap("96");
    let out = shares(&m, 1, 1);
    assert_eq!(home(&out), ENTRY);
    assert!(results(&out, 0).1.len() < results(&m, 0).1.len());
    cap("off");
    assert_eq!(home(&shares(&m, 1, 1)), ENTRY);
    cap("1");
    // The loop reads two dwords from outside already: the place of the zeros and the guard's condition.
    stays(&m);
}

#[test]
fn a_sampler_of_the_trip_stays_in_its_loop() {
    let far = [
        op(Op::UConvert, &[U64, 90, 42]), op(Op::IMul, &[U64, 91, 90, FOUR]), op(Op::IAdd, &[U64, 92, 91, SHARPS[0]]),
    ];
    let (read, words) = sharp(100, 92, Some(IS_LOW));
    let m = picking(&looped([far.concat(), read, pick(200, words, 0), pick(300, words, 1)].concat()));
    let out = shares(&m, 2, 1);
    assert_eq!(home(&out), 51);
}

#[test]
fn the_switch_is_off_unless_it_is_1() {
    let m = picking(&[sample(100, 0, Some(IS_LOW), 0), sample(200, 0, Some(IS_LOW), 1)]);
    let applied = |value: Option<&str>| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe {
            match value {
                Some(v) => std::env::set_var("VICTORY_SAMPLER_PICK_REUSE", v),
                None => std::env::remove_var("VICTORY_SAMPLER_PICK_REUSE"),
            }
        }
        let mut out = m.clone();
        apply(&mut out, false);
        out
    };
    for off in [None, Some("0"), Some("")] {
        assert_eq!(applied(off), m, "{off:?}");
    }
    assert_eq!(hashes(&applied(Some("1"))), 1);
}

/// Random nests of samples, branches and counted loops.
struct Nest {
    seed: u64,
    id: u32,
    block: u32,
    out: Vec<Vec<u32>>,
}

impl Nest {
    fn pick(&mut self, n: u64) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed % n
    }
    fn ids(&mut self, n: u32) -> u32 {
        self.id += n;
        self.id - n
    }
    fn start(&mut self, block: u32) {
        self.block = block;
        self.out.push(label(block));
    }
    fn nest(&mut self, depth: u32) {
        for _ in 0..1 + self.pick(3) {
            match self.pick(4) {
                0 | 1 if depth > 0 => {
                    let yes = self.ids(3);
                    let (no, merge) = (yes + 1, yes + 2);
                    let cond = [IS_ZERO, IS_LOW][self.pick(2) as usize];
                    self.out.push(split(cond, yes, no, merge));
                    for arm in [yes, no] {
                        self.start(arm);
                        self.nest(depth - 1);
                        self.out.push(branch(merge));
                    }
                    self.start(merge);
                }
                2 if depth > 0 => {
                    let head = self.ids(7);
                    let [body, next, merge, i, more, again] = std::array::from_fn(|k| head + 1 + k as u32);
                    self.out.push(branch(head));
                    let before = self.block;
                    self.start(head);
                    self.out.push(op(Op::Phi, &[U32, i, ZERO, before, more, next]));
                    self.out.push(op(Op::LoopMerge, &[merge, next, 0]));
                    self.out.push(branch(body));
                    self.start(body);
                    self.nest(depth - 1);
                    self.out.push(branch(next));
                    self.start(next);
                    self.out.push(op(Op::IAdd, &[U32, more, i, ONE]));
                    self.out.push(op(Op::ULessThan, &[BOOL, again, more, TWO]));
                    self.out.push(op(Op::BranchConditional, &[again, head, merge]));
                    self.start(merge);
                }
                _ => {
                    let at = self.ids(SHARP_IDS + HASH_IDS);
                    let which = self.pick(3) as usize;
                    let cond = [Some(IS_LOW), Some(IS_LOW), Some(IS_ZERO), None][self.pick(4) as usize];
                    let out = self.pick(u64::from(OUTS)) as u32;
                    self.out.push(sample(at, which, cond, out));
                }
            }
        }
    }
}

#[test]
fn random_nests_compute_the_same_with_fewer_hashes() {
    let (mut changed, mut before, mut after) = (0, 0, 0);
    for seed in 1..=60u64 {
        let mut n = Nest { seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, id: FREE, block: ENTRY, out: vec![] };
        n.nest(3);
        assert!(n.id < CONSTANTS, "seed {seed} takes {} ids", n.id);
        let m = picking(&n.out);
        let Some(out) = run(&m, false) else {
            assert_eq!(validate(&m), None, "seed {seed}");
            continue;
        };
        same_results(&m, &out);
        assert!(hashes(&out) <= hashes(&m), "seed {seed}");
        assert_eq!(run(&m, false).as_ref(), Some(&out), "seed {seed}: one program, one module");
        (changed, before, after) = (changed + 1, before + hashes(&m), after + hashes(&out));
    }
    assert!(changed >= 30 && after * 3 < before * 2, "{changed} of 60 nests changed, {before} -> {after} hashes");
}
