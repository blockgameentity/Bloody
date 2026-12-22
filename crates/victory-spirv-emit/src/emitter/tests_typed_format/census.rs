//! Static cost of one typed MUBUF access (`cargo nextest run -p victory-spirv-emit typed_access_census --run-ignored all
//! --no-capture`): instructions, blocks and conditional branches of the entry function and of the module, typed
//! format on against off, per access shape. A census, not a check (`#[ignore]`).
use victory_spirv::parse::parse;

use super::super::tests::compute_module_with;
use super::super::{load_bounds, tests_ptr, typed_format, view_direct};
use super::{MARK, layout, load_op, program, store_op};

const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_LABEL: u32 = 248;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_FUNCTION_CALL: u32 = 57;

/// `(entry instructions, entry blocks, entry conditional branches, entry calls, module instructions)`.
fn shape(m: &[u8]) -> (usize, usize, usize, usize, usize) {
    let ins = parse(m).expect("parses");
    let entry = ins.iter().find(|i| i.op == OP_ENTRY_POINT).map(|i| i.operands()[1]).expect("entry");
    let (mut inside, mut n, mut blocks, mut cond, mut calls) = (false, 0, 0, 0, 0);
    for i in &ins {
        match i.op {
            OP_FUNCTION => inside = i.operands()[1] == entry,
            OP_FUNCTION_END => inside = false,
            _ if inside => {
                n += 1;
                blocks += usize::from(i.op == OP_LABEL);
                cond += usize::from(i.op == OP_BRANCH_CONDITIONAL);
                calls += usize::from(i.op == OP_FUNCTION_CALL);
            }
            _ => {}
        }
    }
    (n, blocks, cond, calls, ins.len())
}

fn module(access: u32, on: bool) -> Vec<u8> {
    typed_format::force(Some(on));
    load_bounds::force(Some(true));
    view_direct::force(Some(true));
    let m = tests_ptr::with_guard(true, false, || compute_module_with(&program([MARK; 4], access), 8, layout()));
    view_direct::force(None);
    load_bounds::force(None);
    typed_format::force(None);
    m
}

#[test]
#[ignore = "a census: prints, asserts nothing"]
fn typed_access_census() {
    for (what, op) in (1..=4).map(|n| (format!("load  x{n}"), load_op(n))).chain((1..=4).map(|n| (format!("store x{n}"), store_op(n)))) {
        let (off, on) = (shape(&module(op, false)), shape(&module(op, true)));
        println!(
            "census {what}: entry insts {} -> {} (+{}), blocks {} -> {}, cond branches {} -> {}, calls {} -> {}, module insts {} -> {}",
            off.0, on.0, on.0 as i64 - off.0 as i64, off.1, on.1, off.2, on.2, off.3, on.3, off.4, on.4
        );
    }
}

#[test]
fn aligning_in_the_callee_shrinks_each_site() {
    for op in [load_op(1), load_op(4), store_op(1), store_op(4)] {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_TYPED_ALIGN_CALLEE", "0") };
        let old = shape(&module(op, true));
        unsafe { std::env::set_var("VICTORY_TYPED_ALIGN_CALLEE", "1") };
        let new = shape(&module(op, true));
        assert!(new.0 < old.0, "{old:?} -> {new:?}");
        assert_eq!((new.1, new.2, new.3), (old.1, old.2, old.3), "same control flow");
    }
}
