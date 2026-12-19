//! `VICTORY_EMIT_CENSUS=1` (diagnostic, no effect on the module): how many SPIR-V instructions each
//! native instruction name emitted before the post-passes (gvn, licm, mem2reg, ...), printed once
//! per translation as `emit-census name count insts` lines on stderr, biggest first.
//! Labels, merges and debug lines are not counted (the `tax` rule).

use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    static TALLY: RefCell<HashMap<&'static str, (u64, u64)>> = RefCell::new(HashMap::new());
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMIT_CENSUS").is_some_and(|v| v != "0"))
}

/// Adds the instructions in `words` (a slice of function-body words) to `name`'s row.
pub(super) fn record(name: &'static str, words: &[u32]) {
    let (mut at, mut insts) = (0usize, 0u64);
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        if wc == 0 {
            break;
        }
        // OpLoopMerge, OpSelectionMerge, OpLabel, OpLine, OpNoLine.
        if !matches!(words[at] & 0xffff, 246 | 247 | 248 | 8 | 317) {
            insts += 1;
        }
        at += wc;
    }
    TALLY.with(|t| {
        let mut t = t.borrow_mut();
        let row = t.entry(name).or_default();
        row.0 += 1;
        row.1 += insts;
    });
}

/// Prints and clears this thread's tally.
pub(super) fn flush() {
    TALLY.with(|t| {
        let mut rows: Vec<_> = t.borrow_mut().drain().collect();
        eprintln!("emit-census ---");
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
        for (name, (count, insts)) in rows {
            eprintln!("emit-census {name} {count} {insts}");
        }
    });
}
