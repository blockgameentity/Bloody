//! `guard_coalesce::pure_dce` of `victory-spirv-emit`: the live code (copied below), the same walk as the Blood
//! kernel in safe Rust, and Blood. `cargo bench -p victory-blood --bench spirv_dce [-- <SPIR-V cache folder>]`.
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

use victory_blood::spirv_dce::CLASSES;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_NAME: u32 = Op::Name as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;

#[derive(Clone, Copy)]
struct Inst {
    op: u32,
    at: usize,
    len: usize,
}

fn to_words(bytes: &[u8]) -> Option<(Vec<u32>, Vec<Inst>)> {
    if bytes.len() < 24 || bytes.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut insts = Vec::with_capacity(w.len() / 4);
    let mut at = 5usize;
    while at < w.len() {
        let len = (w[at] >> 16) as usize;
        if len == 0 || at + len > w.len() {
            return None;
        }
        insts.push(Inst { op: w[at] & 0xffff, at, len });
        at += len;
    }
    Some((w, insts))
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn ops_of<'a>(w: &'a [u32], i: Inst) -> &'a [u32] {
    &w[i.at + 1..i.at + i.len]
}

fn def_id(w: &[u32], i: Inst) -> Option<u32> {
    let idx = defined_id_index(i.op as u16)??;
    w.get(i.at + 1 + idx).copied()
}

fn pure_dce_op(op: u32) -> bool {
    // Includes SampledImage (86), Image (100), ImageQuerySizeLod (103),
    // ImageQuerySize (104), and ImageQueryLevels (106).
    matches!(op, 65..=67 | 77..=84 | 86 | 100 | 103 | 104 | 106 | 109..=124 | 126..=205)
}

fn pure_dce(bytes: &[u8]) -> Option<Vec<u8>> {
    pure_dce_with(bytes, |_, _| false)
}

fn pure_dce_with(bytes: &[u8], more: impl Fn(u32, &[u32]) -> bool) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut def_at = vec![usize::MAX; bound];
    let mut uses = vec![0u32; bound];
    let mut decorated = vec![false; bound];
    let mut glsl_id = 0u32;
    let ext_import = Op::ExtInstImport as u32;
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == ext_import
            && o.len() == 5
            && o[1] == u32::from_le_bytes(*b"GLSL")
            && o[2] == u32::from_le_bytes(*b".std")
            && o[3] == u32::from_le_bytes(*b".450")
            && o[4] == 0
        {
            glsl_id = o[0];
        } else if matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING) {
            if let Some(&id) = o.first()
                && (id as usize) < bound
            {
                decorated[id as usize] = true;
            }
        }
    }
    let is_dead_cand = |i: Inst| -> bool {
        if pure_dce_op(i.op) || more(i.op, ops_of(&w, i)) {
            return true;
        }
        if i.op == OP_EXT_INST && glsl_id != 0 {
            let o = ops_of(&w, i);
            // Exclude Modf (35) and Frexp (51), which write through a pointer operand.
            return o.len() >= 4 && o[2] == glsl_id && o[3] != 35 && o[3] != 51;
        }
        false
    };
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        for j in k + 1..end {
            let i = insts[j];
            if let Some(d) = def_id(&w, i)
                && (d as usize) < bound
            {
                def_at[d as usize] = j;
            }
            for u in operand_uses(&w, i) {
                if (u as usize) < bound {
                    uses[u as usize] = uses[u as usize].saturating_add(1);
                }
            }
        }
        k = end + 1;
    }
    let mut dead = vec![false; insts.len()];
    let mut work = VecDeque::new();
    let mut k = 0;
    while k < insts.len() {
        if insts[k].op != OP_FUNCTION {
            k += 1;
            continue;
        }
        let end = (k..insts.len()).find(|&j| insts[j].op == OP_FUNCTION_END)?;
        for j in k + 1..end {
            let i = insts[j];
            if is_dead_cand(i)
                && let Some(d) = def_id(&w, i)
                && (d as usize) < bound
                && uses[d as usize] == 0
                && !decorated[d as usize]
            {
                work.push_back(j);
            }
        }
        k = end + 1;
    }
    let mut changed = false;
    while let Some(j) = work.pop_front() {
        if dead[j] {
            continue;
        }
        dead[j] = true;
        changed = true;
        for u in operand_uses(&w, insts[j]) {
            let uu = u as usize;
            if uu < bound && uses[uu] > 0 {
                uses[uu] -= 1;
                if uses[uu] == 0 && !decorated[uu] {
                    let dj = def_at[uu];
                    if dj != usize::MAX && !dead[dj] && is_dead_cand(insts[dj]) {
                        work.push_back(dj);
                    }
                }
            }
        }
    }
    if !changed {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for (j, &i) in insts.iter().enumerate() {
        if !dead[j] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some(to_bytes(&out))
}

fn operand_uses(w: &[u32], i: Inst) -> Vec<u32> {
    let o = ops_of(w, i);
    match i.op {
        OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_BRANCH | OP_NAME | OP_DECORATE
        | OP_DECORATE_ID | OP_DECORATE_STRING => Vec::new(),
        OP_SWITCH | OP_BRANCH_CONDITIONAL => o.first().copied().into_iter().collect(),
        OP_PHI => o.get(2..).map_or(Vec::new(), |s| s.chunks_exact(2).map(|p| p[0]).collect()),
        OP_COMPOSITE_EXTRACT => o.get(2).copied().into_iter().collect(),
        OP_LOAD => o.get(2).copied().into_iter().collect(),
        OP_STORE => o.iter().take(2).copied().collect(),
        OP_EXT_INST => o.get(4..).unwrap_or(&[]).to_vec(),
        OP_FUNCTION_CALL => o.get(3..).unwrap_or(&[]).to_vec(),
        OP_VARIABLE => o.get(3..).unwrap_or(&[]).to_vec(),
        _ => match defined_id_index(i.op as u16) {
            Some(Some(1)) => o.get(2..).unwrap_or(&[]).to_vec(),
            // Instructions without a result ID (OpReturnValue, OpImageWrite, OpAtomic*,
            // mesh outputs, etc.) may read any operand: keep them all conservatively alive.
            _ => o.to_vec(),
        },
    }
}

const STRIDE2: u32 = 0x1_0000;
const DEF0: u32 = 0x2_0000;
const DEF1: u32 = 0x4_0000;
const CAND: u32 = 0x8_0000;
const FUNCTION: u32 = 0x10_0000;
const END: u32 = 0x20_0000;
const NAMES: u32 = 0x40_0000;
const EXT: u32 = 0x80_0000;
const IMPORT: u32 = 0x100_0000;
const UNUSED_MASK: u64 = 0x8000_0000_ffff_ffff;
const UNUSED: u64 = 1 << 63;

/// What the walk has to know of each opcode (`operand_uses`, `def_id`, `pure_dce_op` as a table).
fn classes() -> Box<[u32; CLASSES]> {
    let all = 255u32 << 8;
    let class = |op: u32| {
        let def = defined_id_index(op as u16).flatten();
        let uses = match op {
            OP_LABEL | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_BRANCH | OP_NAME | OP_DECORATE | OP_DECORATE_ID
            | OP_DECORATE_STRING => 0,
            OP_SWITCH | OP_BRANCH_CONDITIONAL => 1 << 8,
            OP_PHI => STRIDE2 | all | 2,
            OP_COMPOSITE_EXTRACT | OP_LOAD => 1 << 8 | 2,
            OP_STORE => 2 << 8,
            OP_EXT_INST => all | 4,
            OP_FUNCTION_CALL | OP_VARIABLE => all | 3,
            _ if def == Some(1) => all | 2,
            _ => all,
        };
        let flag = |on: bool, bit: u32| if on { bit } else { 0 };
        uses | flag(def == Some(0), DEF0)
            | flag(def == Some(1), DEF1)
            | flag(pure_dce_op(op), CAND)
            | flag(op == OP_FUNCTION, FUNCTION)
            | flag(op == OP_FUNCTION_END, END)
            | flag(matches!(op, OP_NAME | OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING), NAMES)
            | flag(op == OP_EXT_INST, EXT)
            | flag(op == Op::ExtInstImport as u32, IMPORT)
    };
    let last = class(CLASSES as u32 - 1);
    assert!((CLASSES as u32..=0xffff).all(|op| class(op) == last), "an opcode past the table has a class");
    let table: Vec<u32> = (0..CLASSES as u32).map(class).collect();
    table.try_into().unwrap()
}

/// The Blood kernel statement for statement: indices and bounds tests, no slices.
#[inline(always)]
fn rust_index(w: &[u32], classes: &[u32; CLASSES], state: &mut [u64], queue: &mut [u32]) -> Option<usize> {
    let (n, bound) = (w.len(), state.len());
    if n >= 1 << 30 || queue.len() < bound {
        return None;
    }
    let queue = &mut queue[..bound];
    let (mut glsl, mut inside, mut begun, mut at) = (0u32, false, false, 5usize);
    while at < n {
        let head = w[at];
        let len = (head >> 16) as usize;
        let next = at + len;
        if len == 0 || next > n {
            return None;
        }
        let c = classes[((head & 0xffff) as usize).min(CLASSES - 1)];
        if inside {
            if c & (END | NAMES | IMPORT) != 0 {
                if c & END == 0 {
                    return None;
                }
                inside = false;
            } else {
                if c & (DEF0 | DEF1) != 0 {
                    let d_at = if c & DEF1 != 0 { at + 2 } else { at + 1 };
                    if d_at >= next || d_at >= n {
                        return None;
                    }
                    let d = w[d_at] as usize;
                    if d < bound {
                        let s = state[d];
                        if s >> 32 != 0 {
                            return None;
                        }
                        let mut cand = c & CAND != 0;
                        if c & EXT != 0 && len >= 5 && at + 4 < n {
                            let which = w[at + 4];
                            cand = glsl != 0 && w[at + 3] == glsl && which != 35 && which != 51;
                        }
                        let high = if cand { at as u64 | 0x8000_0000 } else { at as u64 };
                        state[d] = s | high << 32;
                    }
                }
                let mut i = at + 1 + (c & 0xff) as usize;
                let most = (c >> 8 & 0xff) as usize;
                let end = if most != 255 && i + most < next { i + most } else { next };
                if c & STRIDE2 == 0 {
                    while i < end && i < n {
                        let u = w[i] as usize;
                        if u < bound {
                            state[u] += 1;
                        }
                        i += 1;
                    }
                } else {
                    while i + 1 < end && i < n {
                        let u = w[i] as usize;
                        if u < bound {
                            state[u] += 1;
                        }
                        i += 2;
                    }
                }
            }
        } else if c & FUNCTION != 0 {
            (inside, begun) = (true, true);
        } else if c & NAMES != 0 {
            if len >= 2 && at + 1 < n {
                let u = w[at + 1] as usize;
                if u < bound {
                    state[u] |= 1 << 31;
                }
            }
        } else if c & IMPORT != 0 {
            if begun {
                return None;
            }
            if let [_, id, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0] = w[at..next] {
                glsl = id;
            }
        }
        at = next;
    }
    if inside {
        return None;
    }
    let mut tail = 0;
    for v in state.chunks(4) {
        if v.iter().fold(false, |any, s| any | (s & UNUSED_MASK == UNUSED)) {
            for s in v {
                if s & UNUSED_MASK == UNUSED && tail < bound {
                    queue[tail] = (s >> 32) as u32 & 0x7fff_ffff;
                    tail += 1;
                }
            }
        }
    }
    let mut q = 0;
    while q < tail && q < bound {
        let dead = queue[q] as usize;
        q += 1;
        if dead < n {
            let head = w[dead];
            let c = classes[((head & 0xffff) as usize).min(CLASSES - 1)];
            let next = dead + (head >> 16) as usize;
            let mut i = dead + 1 + (c & 0xff) as usize;
            let most = (c >> 8 & 0xff) as usize;
            let end = if most != 255 && i + most < next { i + most } else { next };
            while i < end && i < n {
                let u = w[i] as usize;
                if u < bound {
                    let s = state[u] - 1;
                    state[u] = s;
                    if s & UNUSED_MASK == UNUSED && tail < bound {
                        queue[tail] = (s >> 32) as u32 & 0x7fff_ffff;
                        tail += 1;
                    }
                }
                i += 1;
            }
        }
    }
    Some(tail)
}

/// [`rust_index`] built for what the Blood library is built for.
fn index_v3(w: &[u32], classes: &[u32; CLASSES], state: &mut [u64], queue: &mut [u32]) -> Option<usize> {
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt,fma,movbe")]
    fn v3(w: &[u32], classes: &[u32; CLASSES], state: &mut [u64], queue: &mut [u32]) -> Option<usize> {
        rust_index(w, classes, state, queue)
    }
    // SAFETY: `main` asked for the features.
    unsafe { v3(w, classes, state, queue) }
}

/// The module without the instructions at `dead`: runs between them are copied whole.
fn without(bytes: &[u8], dead: &[u32]) -> Vec<u8> {
    let mut bits = vec![0u64; bytes.len() / 256 + 1];
    let mut gone = 0;
    for &at in dead {
        bits[at as usize / 64] |= 1 << (at % 64);
        gone += len_at(bytes, at as usize);
    }
    let mut out = Vec::with_capacity(bytes.len() - 4 * gone);
    let mut from = 0;
    for (k, &b) in bits.iter().enumerate() {
        let mut b = b;
        while b != 0 {
            let at = 64 * k + b.trailing_zeros() as usize;
            b &= b - 1;
            if at > from {
                out.extend_from_slice(&bytes[4 * from..4 * at]);
            }
            from = at + len_at(bytes, at);
        }
    }
    out.extend_from_slice(&bytes[4 * from..]);
    out
}

fn len_at(bytes: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([bytes[4 * at + 2], bytes[4 * at + 3]]))
}

type Mark = fn(&[u32], &[u32; CLASSES], &mut [u64], &mut [u32]) -> Option<usize>;

fn dce(bytes: &[u8], classes: &[u32; CLASSES], mark: Mark) -> Option<Vec<u8>> {
    // SAFETY: every bit pattern is a `u32`.
    let (head, w, tail) = unsafe { bytes.align_to::<u32>() };
    assert!(head.is_empty() && tail.is_empty() && w.len() > 5);
    let bound = (w[3] as usize).max(1) + 1;
    let (mut state, mut queue) = (vec![0u64; bound], vec![0u32; bound]);
    let n = mark(w, classes, &mut state, &mut queue).expect("odd module");
    (n > 0).then(|| without(bytes, &queue[..n]))
}

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Loads, arithmetic, selects, extracts and stores, one function; about `words` long. One value in `drop` is unused.
fn synthetic(words: usize, drop: u64) -> Vec<u8> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
    let mut put = |op: u32, o: &[u32]| {
        w.push((o.len() as u32 + 1) << 16 | op);
        w.extend_from_slice(o);
        w.len()
    };
    put(Op::ExtInstImport as u32, &[1, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0]);
    put(OP_DECORATE, &[9, 0]);
    put(OP_FUNCTION, &[2, 3, 0, 4]);
    put(OP_LABEL, &[5]);
    let (mut id, mut x) = (16u32, 0x9e37_79b9_7f4a_7c15u64);
    loop {
        let r = next(&mut x);
        let old = |k: u32| if id < 48 { 10 } else { id - 1 - (r >> (8 * k)) as u32 % 24 };
        let n = match r >> 58 {
            0..=9 => put(OP_LOAD, &[6, id, old(0), 2, 4]),
            10..=15 => put(OP_COMPOSITE_EXTRACT, &[6, id, old(1), (r & 3) as u32]),
            16..=22 => put(Op::Select as u32, &[6, id, old(0), old(1), old(2)]),
            23..=27 => put(OP_EXT_INST, &[6, id, 1, 37, old(0), old(1)]),
            28..=33 => put(Op::AccessChain as u32, &[7, id, old(0), old(1), old(2)]),
            34..=37 if r % drop != 0 => put(OP_STORE, &[old(0), old(1), 2, 4]),
            _ => put(Op::IAdd as u32, &[6, id, old(0), old(1)]),
        };
        id += 1;
        if n >= words {
            break;
        }
    }
    put(Op::Return as u32, &[]);
    put(OP_FUNCTION_END, &[]);
    w[3] = id;
    to_bytes(&w)
}

/// `bytes` with one store in `every` cut out: what fed it is dead, as after a pass that drops results.
fn thinned(bytes: &[u8], every: u64) -> Vec<u8> {
    let (w, insts) = to_words(bytes).unwrap();
    let mut x = 0x9e37_79b9_7f4a_7c15;
    let dead: Vec<u32> = insts
        .iter()
        .filter(|i| matches!(i.op, OP_STORE | 99) && next(&mut x) % every == 0)
        .map(|i| i.at as u32)
        .collect();
    drop(w);
    without(bytes, &dead)
}

fn best(mut t: Vec<f64>) -> (f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[0], t[t.len() / 2])
}

/// The SPIR-V at the front of a cached translation: what follows the last function is the archive's.
fn module_of(mut b: Vec<u8>) -> Option<Vec<u8>> {
    let word = |at: usize| b.get(4 * at..4 * at + 4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let (mut at, mut end) = (5, 0);
    while let Some(head) = word(at).filter(|h| h >> 16 != 0) {
        at += (head >> 16) as usize;
        if head == 1 << 16 | OP_FUNCTION_END {
            end = at;
        }
    }
    let good = word(0) == Some(0x0723_0203) && end > 0;
    b.truncate(4 * end);
    good.then_some(b)
}

fn main() {
    let classes = classes();
    let mut cases = Vec::new();
    for k in [10, 50, 150] {
        cases.push((format!("synthetic {k}k"), synthetic(k * 1000, 4)));
    }
    assert!(victory_blood::root_scan::supported());
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
    let paths: Vec<_> = args
        .iter()
        .flat_map(|f| std::fs::read_dir(f).into_iter().flatten())
        .flat_map(|sub| std::fs::read_dir(sub.unwrap().path()).into_iter().flatten())
        .map(|f| f.unwrap().path())
        .filter(|f| f.extension().is_some_and(|e| e == "zst"))
        .collect();
    let read = |f: &std::path::PathBuf| {
        module_of(zstd::decode_all(std::fs::File::open(f).ok()?).ok()?)
    };
    if args.iter().any(|a| a == "check") {
        let same: usize = paths
            .par_iter()
            .filter_map(read)
            .map(|b| {
                for m in [b.clone(), thinned(&b, 3), thinned(&b, 1)] {
                    let live = pure_dce(&m);
                    assert!(live == dce(&m, &classes, index_v3) && live == dce(&m, &classes, victory_blood::spirv_dce::mark));
                }
                1
            })
            .sum();
        println!("{same} of {} modules, each three ways: the same words from all", paths.len());
        return;
    }
    let files: Vec<_> = paths.iter().step_by(8).filter_map(read).collect();
    for k in [10usize, 50, 150] {
        if let Some(b) = files.iter().min_by_key(|b| (b.len() / 4).abs_diff(k * 1000)) {
            cases.push((format!("cache {}k as is", b.len() / 4000), b.clone()));
            cases.push((format!("cache {}k thinned", b.len() / 4000), thinned(b, 3)));
        }
    }
    println!("us, fastest (median), taking turns | mark = the kernel alone, no allocation");
    println!(
        "{:<20} {:>6} {:>17} {:>16} {:>16} {:>7} {:>7} | {:>16} {:>16} {:>7}",
        "case", "dead", "live Rust", "safe Rust", "Blood", "v live", "paired", "mark Rust", "mark Blood", "paired"
    );
    let marks: [Mark; 2] = [index_v3, victory_blood::spirv_dce::mark];
    for (name, bytes) in &cases {
        let live = pure_dce(bytes);
        for m in marks {
            assert!(live == dce(bytes, &classes, m), "{name}");
        }
        let (w, _) = to_words(bytes).unwrap();
        let bound = w[3] as usize + 1;
        let (mut state, mut queue) = (vec![0u64; bound], vec![0u32; bound]);
        let dead = index_v3(&w, &classes, &mut state, &mut queue).unwrap();
        let mut t: [Vec<f64>; 5] = Default::default();
        let start = Instant::now();
        let mut round = 0;
        while round < 25 || (round < 401 && start.elapsed().as_secs_f32() < 3.0) {
            round += 1;
            for step in 0..5 {
                let which = if round % 2 == 0 { step } else { 4 - step };
                state.fill(0);
                let begun = Instant::now();
                match which {
                    0 => drop(black_box(pure_dce(black_box(bytes)))),
                    1 | 2 => drop(black_box(dce(black_box(bytes), &classes, marks[which - 1]))),
                    _ => drop(black_box(marks[which - 3](black_box(&w), &classes, &mut state, &mut queue))),
                }
                t[which].push(begun.elapsed().as_nanos() as f64 / 1000.0);
            }
        }
        let paired = |a: usize, b: usize| best(t[a].iter().zip(&t[b]).map(|(a, b)| a / b).collect()).1;
        let (whole, kernel) = (paired(1, 2), paired(3, 4));
        let s = t.map(best);
        let cell = |s: (f64, f64)| format!("{:.1} ({:.1})", s.0, s.1);
        println!(
            "{name:<20} {dead:>6} {:>17} {:>16} {:>16} {:>6.2}x {:>6.2}x | {:>16} {:>16} {:>6.2}x",
            cell(s[0]), cell(s[1]), cell(s[2]), s[0].1 / s[2].1, whole, cell(s[3]), cell(s[4]), kernel
        );
    }
}
