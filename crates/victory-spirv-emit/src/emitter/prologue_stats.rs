//! `VICTORY_PROLOGUE_STATS=1` (diagnostic, no effect on the module): what a translation executes in
//! `main`'s entry block before the console program's own first instruction, split by origin.
//!
//! One `prologue|<program>|<stage>|<origin>=<insts>/<loads>/<global loads> ...` line per translation on
//! stderr. Origins, in emission order: `lanes` (address/mask/rendezvous setup), `inputs` (stage inputs:
//! attributes, mesh/compute/fragment builtins), `exec` (exec seed), `rootc` (root constants),
//! `guard` (the pointer guard's table snapshot), `pagedir`, `sparse`, `addr` (address terms). Each
//! cell is SPIR-V instructions / `OpLoad`s / loads through a `PhysicalStorageBuffer` pointer
//! (the dependent global loads). Labels, merges and `OpVariable`s are not counted (the `tax` rule).
//! Cells are measured when the stage ends, so a later insertion (`OpVariable`s at the top) does not
//! shift them. `body` is the rest of `main` as emitted, `vars` its `OpVariable`s.

use std::cell::RefCell;

use victory_spirv::builder::Builder;
use victory_spirv::module::Section;

thread_local! {
    #[allow(clippy::type_complexity)] static MARKS: RefCell<Vec<(&'static str, (u64, u64, u64))>> = const { RefCell::new(Vec::new()) };
    static FROM: RefCell<usize> = const { RefCell::new(0) };
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PROLOGUE_STATS").is_some_and(|v| v != "0"))
}

/// (instructions, `OpLoad`s, loads whose pointer is a `PhysicalStorageBuffer` conversion) in `words`.
pub(crate) fn count(words: &[u32]) -> (u64, u64, u64) {
    let (mut at, mut insts, mut loads, mut global) = (0usize, 0u64, 0u64, 0u64);
    // Result ids made by OpConvertUToPtr / OpAccessChain / OpBitcast over one: a pointer into
    // device memory, however it was derived.
    let mut device: std::collections::HashSet<u32> = std::collections::HashSet::new();
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        if wc == 0 || at + wc > words.len() {
            break;
        }
        let op = words[at] & 0xffff;
        match op {
            // OpLabel, OpSelectionMerge, OpLoopMerge, OpLine, OpNoLine, OpVariable
            248 | 247 | 246 | 8 | 317 | 59 => {}
            _ => insts += 1,
        }
        match op {
            // OpConvertUToPtr: result id is word 2.
            120 if wc >= 4 => {
                device.insert(words[at + 2]);
            }
            // OpAccessChain / OpInBoundsAccessChain / OpBitcast: derived from a device pointer.
            65 | 66 | 124 if wc >= 4 && device.contains(&words[at + 3]) => {
                device.insert(words[at + 2]);
            }
            // OpLoad: type, id, pointer.
            61 if wc >= 4 => {
                loads += 1;
                if device.contains(&words[at + 3]) {
                    global += 1;
                }
            }
            _ => {}
        }
        at += wc;
    }
    (insts, loads, global)
}

/// Starts a translation's account at the current end of `main`'s body.
pub(super) fn begin(b: &Builder) {
    if enabled() {
        MARKS.with(|m| m.borrow_mut().clear());
        FROM.with(|f| *f.borrow_mut() = b.function_len());
    }
}

/// Closes the stage `origin`: everything emitted since the previous mark.
pub(super) fn mark(b: &Builder, origin: &'static str) {
    if !enabled() {
        return;
    }
    let now = b.function_len();
    let from = FROM.with(|f| std::mem::replace(&mut *f.borrow_mut(), now));
    let words = b.module.section(Section::Function);
    let cell = count(&words[from.min(now)..now]);
    MARKS.with(|m| m.borrow_mut().push((origin, cell)));
}

/// Prints the line for the translation that just finished its entry block.
pub(super) fn flush(b: &Builder, stage: &str) {
    if !enabled() {
        return;
    }
    let words = b.module.section(Section::Function);
    let mut vars = 0u64;
    let mut at = 0usize;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        if wc == 0 {
            break;
        }
        vars += u64::from(words[at] & 0xffff == 59);
        at += wc;
    }
    let total = count(words);
    let mut line = format!("prologue|{}|{stage}|", victory_shader::emit::program());
    let mut head = (0u64, 0u64, 0u64);
    MARKS.with(|m| {
        for (origin, c) in m.borrow().iter() {
            line.push_str(&format!("{origin}={}/{}/{} ", c.0, c.1, c.2));
            head = (head.0 + c.0, head.1 + c.1, head.2 + c.2);
        }
    });
    line.push_str(&format!(
        "head={}/{}/{} total={}/{}/{} vars={vars}",
        head.0, head.1, head.2, total.0, total.1, total.2
    ));
    eprintln!("{line}");
}
