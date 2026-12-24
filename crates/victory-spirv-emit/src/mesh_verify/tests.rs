//! The verifier must fail on the hazards it names. Each module is assembled by
//! hand, so the test does not depend on the emitter being right.

use super::verify;

const NAME_MAIN: [u32; 2] = [0x6e69_616d, 0];
const MAX: u32 = 8;

/// A word-level assembler for one `main` of a mesh module.
struct Asm {
    w: Vec<u32>,
    next: u32,
    /// Instructions of the function body (after the prelude).
    body: Vec<u32>,
}

fn ins(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// Handles to the module's shared ids.
struct Ids {
    u32_ty: u32,
    bool_ty: u32,
    idx: u32,
    out: u32,
    counter: u32,
    c0: u32,
    c1: u32,
    c8: u32,
    c1000: u32,
    c100: u32,
}

impl Asm {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }
    fn b(&mut self, op: u32, operands: &[u32]) {
        ins(&mut self.body, op, operands);
    }
    fn label(&mut self, l: u32) {
        self.b(248, &[l]);
    }
    /// `r = op ty a b`.
    fn val(&mut self, op: u32, ty: u32, args: &[u32]) -> u32 {
        let r = self.id();
        let mut o = vec![ty, r];
        o.extend_from_slice(args);
        self.b(op, &o);
        r
    }
}

/// Builds a module whose `main` is `f`'s body; returns its bytes.
fn module(f: impl FnOnce(&mut Asm, &Ids)) -> Vec<u8> {
    let mut a = Asm { w: vec![], next: 100, body: vec![] };
    let (void, u32_ty, bool_ty, fnty) = (1, 2, 3, 4);
    let (ptr_in, ptr_out, ptr_fn, arr, ptr_arr) = (5, 6, 7, 8, 9);
    let (idx, out, main) = (10, 11, 12);
    let (c0, c1, c8, c1000, c100) = (13, 14, 15, 16, 17);
    let mut pre = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
    ins(&mut pre, 17, &[5283]);
    let mut e = vec![5365, main];
    e.extend(NAME_MAIN);
    e.push(idx);
    ins(&mut pre, 15, &e);
    ins(&mut pre, 71, &[idx, 11, 29]);
    ins(&mut pre, 19, &[void]);
    ins(&mut pre, 21, &[u32_ty, 32, 0]);
    ins(&mut pre, 20, &[bool_ty]);
    ins(&mut pre, 33, &[fnty, void]);
    ins(&mut pre, 32, &[ptr_in, 1, u32_ty]);
    ins(&mut pre, 32, &[ptr_out, 3, u32_ty]);
    ins(&mut pre, 32, &[ptr_fn, 7, u32_ty]);
    for (id, v) in [(c0, 0), (c1, 1), (c8, 8), (c1000, 1000), (c100, 100)] {
        ins(&mut pre, 43, &[u32_ty, id, v]);
    }
    ins(&mut pre, 28, &[arr, u32_ty, c8]);
    ins(&mut pre, 32, &[ptr_arr, 3, arr]);
    ins(&mut pre, 59, &[ptr_in, idx, 1]);
    ins(&mut pre, 59, &[ptr_arr, out, 3]);
    ins(&mut pre, 54, &[void, main, 0, fnty]);
    let counter = 18;
    let ids = Ids { u32_ty, bool_ty, idx, out, counter, c0, c1, c8, c1000, c100 };
    f(&mut a, &ids);
    let mut all = pre;
    a.w = std::mem::take(&mut a.body);
    all.extend(a.w);
    ins(&mut all, 56, &[]);
    all[3] = a.next + 1;
    all.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn rules(bytes: &[u8]) -> Vec<&'static str> {
    verify(bytes, MAX, MAX).violations.iter().map(|v| v.rule).collect()
}

/// `store out[idx] = 1` guarded by `idx < 8`, then falls into `next`.
fn guarded_store(a: &mut Asm, i: &Ids, next: u32) {
    let li = a.val(61, i.u32_ty, &[i.idx]);
    let ok = a.val(176, i.bool_ty, &[li, i.c8]);
    let (w, m) = (a.id(), a.id());
    a.b(247, &[m, 0]);
    a.b(250, &[ok, w, m]);
    a.label(w);
    let p = a.val(65, 6, &[i.out, li]);
    a.b(62, &[p, i.c1]);
    a.b(249, &[m]);
    a.label(m);
    a.b(249, &[next]);
}

fn good(a: &mut Asm, i: &Ids) {
    let tail = a.id();
    let entry = a.id();
    a.label(entry);
    a.b(5295, &[i.c8, i.c8]);
    guarded_store(a, i, tail);
    a.label(tail);
    a.b(253, &[]);
}

#[test]
fn a_uniform_alloc_before_guarded_stores_passes() {
    let v = verify(&module(good), MAX, MAX);
    assert_eq!(v.violations, vec![], "{v:?}");
}

#[test]
fn alloc_after_a_store_is_caught() {
    let bytes = module(|a, i| {
        let entry = a.id();
        let alloc = a.id();
        a.label(entry);
        let tail = a.id();
        guarded_store(a, i, alloc);
        a.label(alloc);
        a.b(5295, &[i.c8, i.c8]);
        a.b(249, &[tail]);
        a.label(tail);
        a.b(253, &[]);
    });
    assert!(rules(&bytes).contains(&"alloc_store_before"), "{:?}", rules(&bytes));
}

#[test]
fn alloc_under_a_lane_branch_is_divergent_and_skippable() {
    let bytes = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        let li = a.val(61, i.u32_ty, &[i.idx]);
        let lane0 = a.val(170, i.bool_ty, &[li, i.c0]);
        let (then, end) = (a.id(), a.id());
        a.b(247, &[end, 0]);
        a.b(250, &[lane0, then, end]);
        a.label(then);
        a.b(5295, &[i.c8, i.c8]);
        a.b(249, &[end]);
        a.label(end);
        a.b(253, &[]);
    });
    let r = rules(&bytes);
    assert!(r.contains(&"alloc_divergent"), "{r:?}");
    assert!(r.contains(&"alloc_skipped"), "{r:?}");
}

#[test]
fn alloc_operand_from_a_lane_value_is_caught() {
    let bytes = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        let li = a.val(61, i.u32_ty, &[i.idx]);
        a.b(5295, &[li, i.c8]);
        a.b(253, &[]);
    });
    assert!(rules(&bytes).contains(&"alloc_operand_lane_dependent"));
}

#[test]
fn counts_past_the_declared_maximum_are_caught() {
    let bytes = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        a.b(5295, &[i.c1000, i.c8]);
        a.b(253, &[]);
    });
    assert!(rules(&bytes).contains(&"count_unclamped"));
}

#[test]
fn an_unguarded_output_store_is_caught() {
    let bytes = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        a.b(5295, &[i.c8, i.c8]);
        let li = a.val(61, i.u32_ty, &[i.idx]);
        let p = a.val(65, 6, &[i.out, li]);
        a.b(62, &[p, i.c1]);
        a.b(253, &[]);
    });
    assert!(rules(&bytes).contains(&"store_unguarded"));
}

/// The good module with `out` as the primitive indices and one guarded store of `(v, v, v)`.
fn constant_primitive(v: impl Fn(&Ids) -> u32) -> Vec<&'static str> {
    let mut out = 0;
    let bytes = module(|a, i| {
        out = i.out;
        let (entry, w, end) = (a.id(), a.id(), a.id());
        a.label(entry);
        a.b(5295, &[i.c8, i.c8]);
        let li = a.val(61, i.u32_ty, &[i.idx]);
        let ok = a.val(176, i.bool_ty, &[li, i.c8]);
        a.b(247, &[end, 0]);
        a.b(250, &[ok, w, end]);
        a.label(w);
        let c = v(i);
        let tri = a.val(80, i.u32_ty, &[c, c, c]);
        let p = a.val(65, 6, &[i.out, li]);
        a.b(62, &[p, tri]);
        a.b(249, &[end]);
        a.label(end);
        a.b(253, &[]);
    });
    // `OpDecorate out BuiltIn PrimitiveTriangleIndicesEXT`, before the first type.
    let mut w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 5;
    while w[at] & 0xffff != 19 {
        at += (w[at] >> 16) as usize;
    }
    w.splice(at..at, [(4 << 16) | 71, out, 11, 5296]);
    rules(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn the_constant_primitive_index_zero_needs_no_clamp_and_any_other_does() {
    assert_eq!(constant_primitive(|i| i.c0), Vec::<&str>::new());
    assert_eq!(constant_primitive(|i| i.c1), ["prim_index_unclamped"]);
    assert_eq!(constant_primitive(|i| i.c8), ["prim_index_unclamped"]);
}

#[test]
fn a_barrier_in_a_lane_branch_is_caught_and_a_uniform_one_is_not() {
    let divergent = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        a.b(5295, &[i.c8, i.c8]);
        let li = a.val(61, i.u32_ty, &[i.idx]);
        let lane0 = a.val(170, i.bool_ty, &[li, i.c0]);
        let (then, end) = (a.id(), a.id());
        a.b(247, &[end, 0]);
        a.b(250, &[lane0, then, end]);
        a.label(then);
        a.b(224, &[i.c1, i.c1, i.c0]);
        a.b(249, &[end]);
        a.label(end);
        a.b(253, &[]);
    });
    assert!(rules(&divergent).contains(&"barrier_divergent"));
    let uniform = module(|a, i| {
        let entry = a.id();
        a.label(entry);
        a.b(224, &[i.c1, i.c1, i.c0]);
        a.b(5295, &[i.c8, i.c8]);
        a.b(253, &[]);
    });
    assert_eq!(rules(&uniform), Vec::<&str>::new());
}

/// A loop whose exit tests a lane value never ends; the emitter's counter
/// (`n += 1; n > bound` zeroed outside) is what bounds it.
#[test]
fn loops_need_the_counter_bound() {
    let looped = |bounded: bool| {
        module(move |a, i| {
            let (entry, head, body, cont, merge) = (a.id(), a.id(), a.id(), a.id(), a.id());
            a.label(entry);
            a.b(5295, &[i.c8, i.c8]);
            a.b(62, &[i.counter, i.c0]);
            a.b(249, &[head]);
            a.label(head);
            a.b(246, &[merge, cont, 0]);
            a.b(249, &[body]);
            a.label(body);
            let cond = if bounded {
                let n = a.val(61, i.u32_ty, &[i.counter]);
                let n1 = a.val(128, i.u32_ty, &[n, i.c1]);
                a.b(62, &[i.counter, n1]);
                a.val(172, i.bool_ty, &[n1, i.c100])
            } else {
                let li = a.val(61, i.u32_ty, &[i.idx]);
                a.val(172, i.bool_ty, &[li, i.c1000])
            };
            a.b(250, &[cond, merge, cont]);
            a.label(cont);
            a.b(249, &[head]);
            a.label(merge);
            a.b(253, &[]);
        })
    };
    // The counter variable lives in the function.
    let patch = |mut b: Vec<u8>| {
        // Declare `counter` (id 18) as a Function variable at the first label.
        let words: Vec<u32> = b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut out = words[..5].to_vec();
        let mut at = 5;
        let mut done = false;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            out.extend_from_slice(&words[at..at + n]);
            if !done && words[at] & 0xffff == 248 {
                ins(&mut out, 59, &[7, 18, 7]);
                done = true;
            }
            at += n;
        }
        out[3] += 1;
        b = out.iter().flat_map(|w| w.to_le_bytes()).collect();
        b
    };
    let ok = patch(looped(true));
    let bad = patch(looped(false));
    assert_eq!(rules(&ok), Vec::<&str>::new(), "{:?}", verify(&ok, MAX, MAX));
    assert!(rules(&bad).contains(&"loop_unbounded"));
}

/// The same counter as a phi: bounded only when the back edge carries this
/// trip's sum and the count starts at 0.
#[test]
fn a_phi_counter_bounds_a_loop_only_when_every_trip_counts() {
    #[derive(Clone, Copy, PartialEq)]
    enum Shape {
        Direct,
        ThroughJoin,
        JoinKeepsOld,
        StartsHigh,
        NoStep,
    }
    let looped = |shape: Shape| {
        module(move |a, i| {
            let (entry, head, body, cont, merge) = (a.id(), a.id(), a.id(), a.id(), a.id());
            let (then, latch, n, n1, joined) = (a.id(), a.id(), a.id(), a.id(), a.id());
            let start = if shape == Shape::StartsHigh { i.c1000 } else { i.c0 };
            let step = if shape == Shape::NoStep { i.c0 } else { i.c1 };
            let back = if matches!(shape, Shape::ThroughJoin | Shape::JoinKeepsOld) { joined } else { n1 };
            let other = if shape == Shape::JoinKeepsOld { n } else { n1 };
            a.label(entry);
            a.b(5295, &[i.c8, i.c8]);
            a.b(249, &[head]);
            a.label(head);
            a.b(245, &[i.u32_ty, n, start, entry, back, cont]);
            a.b(246, &[merge, cont, 0]);
            a.b(249, &[body]);
            a.label(body);
            a.b(128, &[i.u32_ty, n1, n, step]);
            let out = a.val(172, i.bool_ty, &[n1, i.c100]);
            a.b(250, &[out, merge, latch]);
            a.label(latch);
            let li = a.val(61, i.u32_ty, &[i.idx]);
            let lane = a.val(172, i.bool_ty, &[li, i.c1000]);
            a.b(247, &[cont, 0]);
            a.b(250, &[lane, then, cont]);
            a.label(then);
            a.b(249, &[cont]);
            a.label(cont);
            a.b(245, &[i.u32_ty, joined, n1, latch, other, then]);
            a.b(249, &[head]);
            a.label(merge);
            a.b(253, &[]);
        })
    };
    for shape in [Shape::Direct, Shape::ThroughJoin] {
        assert_eq!(rules(&looped(shape)), Vec::<&str>::new());
    }
    for shape in [Shape::JoinKeepsOld, Shape::StartsHigh, Shape::NoStep] {
        assert!(rules(&looped(shape)).contains(&"loop_unbounded"));
    }
}

/// The title's mesh programs as translated now. A sample by default (every
/// 40th, and every `Fire` program: `MS_VS_TransformFire` and friends are the
/// ones the structured loop-exit retry took off the state machine);
/// `MESH_VERIFY_ALL=1` runs all ~9.3k (`victory-shaders/examples/mesh_check.rs`
/// does the same in release). Skips without the archive.
#[test]
fn archive_mesh_programs_keep_the_contract() {
    use rayon::prelude::*;
    use victory_game::sgd5;
    use victory_shader::native::{HwStage, StageIo, native_programs};
    use victory_shader::{Container, FourCC};

    let path = std::env::var("ARCHDIFF_ARCHIVE")
        .unwrap_or_else(|_| "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf".to_owned());
    let Ok(data) = std::fs::read(path) else { return };
    let all = std::env::var_os("MESH_VERIFY_ALL").is_some();
    let records: Vec<_> = sgd5::records(&data).collect();
    let bad: Vec<String> = records
        .par_iter()
        .enumerate()
        .filter_map(|(n, r)| {
            let name = r.name?;
            if !(all || n % 40 == 0 || name.contains("Fire")) {
                return None;
            }
            let bytes = r.unpack()?;
            let c = Container::parse(&bytes).ok()?;
            let ms = native_programs(c.part(FourCC::DXIL)?.data)
                .ok()?
                .into_iter()
                .find(|p| p.stage == HwStage::Ms)?;
            let StageIo::Ms(io) = &ms.io else { return None };
            let t = crate::driver::translate_program(&ms).ok()?;
            let v = verify(&t.spirv, io.max_vertices, io.max_primitives);
            (!v.violations.is_empty()).then(|| format!("{name}: {:?}", v.violations))
        })
        .collect();
    assert!(bad.is_empty(), "{} violating programs:\n{}", bad.len(), bad.join("\n"));
}
