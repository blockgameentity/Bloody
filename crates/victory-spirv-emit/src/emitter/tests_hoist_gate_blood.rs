//! Bit-exact parity tests for `hoist_gate_blood` (`VICTORY_BLOOD_SPIRV_OPT`) against the
//! original Rust `cfg_dom::Intervals::build_slow` and `hoist_gate::Gate::new_slow`.

use std::collections::{HashMap, VecDeque};

use super::*;
use crate::emitter::cfg_dom::Intervals;
use crate::emitter::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_SWITCH, find_functions, ops_of, to_words,
};
use crate::emitter::hoist_gate::{Gate, Widths};

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn load_cached_spv(name: &str) -> Option<Vec<u8>> {
    let p = format!("/tmp/spv_probe/{name}.spv");
    std::fs::read(p).ok()
}

#[test]
fn cfg_dom_intervals_matches_rust_on_random_graphs() {
    if !enabled() {
        return;
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for round in 0..1000 {
        let n = 1 + (next(&mut seed) % 120) as usize;
        let mut succs = vec![Vec::new(); n];
        #[allow(clippy::needless_range_loop)] for u in 0..n {
            for _ in 0..(next(&mut seed) % 3) {
                if round % 4 != 0 || next(&mut seed) % 2 == 0 {
                    succs[u].push((next(&mut seed) % n as u64) as usize);
                }
            }
        }
        let mut reach = vec![false; n];
        let mut q = VecDeque::new();
        reach[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reach[v] {
                    reach[v] = true;
                    q.push_back(v);
                }
            }
        }
        let mut preds = vec![Vec::new(); n];
        for (u, ss) in succs.iter().enumerate() {
            if !reach[u] {
                continue;
            }
            for &v in ss {
                if reach[v] {
                    preds[v].push(u);
                }
            }
        }
        let (iv_b, ch_b, idom_b) = Intervals::build(&reach, &preds);
        let (iv_r, ch_r, idom_r) = Intervals::build_slow(&reach, &preds);
        assert_eq!(idom_b, idom_r, "idom mismatch round {round} n {n}");
        assert_eq!(ch_b, ch_r, "children mismatch round {round} n {n}");
        for h in 0..n {
            for u in 0..n {
                assert_eq!(
                    iv_b.contains(h, u),
                    iv_r.contains(h, u),
                    "contains mismatch round {round} h {h} u {u}"
                );
            }
        }
    }
}

#[test]
fn gate_and_cfg_dom_match_rust_on_cached_gta6_modules() {
    if !enabled() {
        return;
    }
    for name in ["50k", "150k", "344k", "1309k"] {
        let Some(bytes) = load_cached_spv(name) else {
            continue;
        };
        let (w, insts) = to_words(&bytes).expect("words");
        let fns = find_functions(&insts);
        let &(fs, fe) = fns.iter().max_by_key(|&&(a, b)| b - a).expect("fn");
        let widths = Widths::of(&w, &insts);
        let mut blk_slices: Vec<(u32, Vec<&[u32]>)> = Vec::new();
        let mut bi = fs;
        while bi < fe {
            if insts[bi].op == OP_LABEL {
                let lbl = ops_of(&w, insts[bi])[0];
                let mut bj = bi + 1;
                while bj < fe && insts[bj].op != OP_LABEL {
                    bj += 1;
                }
                let v: Vec<&[u32]> = insts[bi + 1..bj]
                    .iter()
                    .map(|i| &w[i.at..i.at + i.len])
                    .collect();
                blk_slices.push((lbl, v));
                bi = bj;
            } else {
                bi += 1;
            }
        }
        let n = blk_slices.len();
        let lbl_to_bi: HashMap<u32, usize> =
            blk_slices.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
        let mut preds = vec![Vec::new(); n];
        let mut succs = vec![Vec::new(); n];
        for (k, (_, body)) in blk_slices.iter().enumerate() {
            let Some(term) = body.last() else { continue };
            let op = term[0] & 0xffff;
            let o = &term[1..];
            let mut add = |to: u32| {
                if let Some(&t) = lbl_to_bi.get(&to) {
                    succs[k].push(t);
                    preds[t].push(k);
                }
            };
            match op {
                OP_BRANCH if !o.is_empty() => add(o[0]),
                OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                    add(o[1]);
                    add(o[2]);
                }
                OP_SWITCH if o.len() >= 2 => {
                    add(o[1]);
                    for pair in o[2..].as_chunks::<2>().0.iter() {
                        add(pair[1]);
                    }
                }
                _ => {}
            }
        }
        let mut reach = vec![false; n];
        let mut q = VecDeque::new();
        reach[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reach[v] {
                    reach[v] = true;
                    q.push_back(v);
                }
            }
        }
        let (iv_b, _, idom_b) = Intervals::build(&reach, &preds);
        let (iv_r, _, idom_r) = Intervals::build_slow(&reach, &preds);
        assert_eq!(idom_b, idom_r, "{name} idom parity");
        let step = (n / 32).max(1);
        for h in (0..n).step_by(step) {
            for u in (0..n).step_by(step) {
                assert_eq!(iv_b.contains(h, u), iv_r.contains(h, u), "{name} dom parity");
            }
        }
        let views: Vec<(u32, _)> = blk_slices
            .iter()
            .map(|(l, v)| (*l, v.iter().copied()))
            .collect();
        let gb = Gate::new(&widths, &views, preds.clone(), None);
        let gr = Gate::new_slow(&widths, &views, preds, None);
        assert_eq!(gb.cap(), gr.cap(), "{name} gate cap parity");
        assert!(gb.top_eq(&gr), "{name} gate top/end parity");
    }
}
