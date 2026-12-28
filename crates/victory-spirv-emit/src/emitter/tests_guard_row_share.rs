//! `VICTORY_GUARD_ROW_SHARE`: a module with shared rows stores what the one without stores, and reads nothing the guard
//! would refuse; and what the pass makes of a run's cached modules.

use victory_shader::guard_flat::{AT, PAGES, ZEROS_AT, ZEROS_BYTES};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, ROOT, TABLE, layout};
use super::super::{ptr_regs, sim};
use super::*;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, value) };
}

/// The module of `code` before the pass.
fn module(code: &[u32]) -> Vec<u8> {
    set("VICTORY_GUARD_FLAT", "1");
    set("VICTORY_GUARD_ROW_SHARE", "0");
    set("VICTORY_GUARD_RANGE_COALESCE", "0");
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = || with_guard(true, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    ptr_regs::tests::forced(build)
}

/// `s7 = root[1]; s[8:11] = table[(s7 & 3) << 5]; v[4:7] = view[offset]`, stored to the root buffer.
fn indexed(offset: u32) -> Vec<u32> {
    let mut code = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF400_01C1, 0xFA00_0004, // s_load_dword s7, s[2:3], 0x4
        0xBF8C_C07F,
        0x8707_8307, // s_and_b32 s7, s7, 3
        0x8F07_8507, // s_lshl_b32 s7, s7, 5
        0xF408_0202, 0x0E00_0000, // s_load_dwordx4 s[8:11], s[4:5], s7
        0xBF8C_C07F,
        0x7E00_0280 | (0x80 + offset), // v_mov_b32 v0, offset
        0xE038_1000, 0x8002_0400, // buffer_load_dwordx4 v[4:7], v0, s[8:11], 0 offen
        0xBF8C_0000,
        0x7E10_0202, 0x7E12_0203, // v[8:9] = s[2:3]
    ];
    for k in 0..4 {
        code.extend([0xDC70_8000 | (4 * k), 0x007D_0008 | (4 + k) << 8]);
    }
    code.push(0xBF81_0000);
    code
}

/// What `m` stores with the view in slot `slot` of the table; fails on a load from anywhere it may not read.
fn stored(m: &[u8], len: u32, tag: bool, view_at: u64, slot: u64) -> Vec<(u64, u64)> {
    let mut mem = Mem::new(len, tag, true, view_at);
    mem.set(ROOT + 4, 4, slot);
    let at = TABLE + 32 * slot;
    mem.set(TABLE, 4, 0);
    mem.set(at, 4, if tag { 0x4549_5676 } else { 0 });
    mem.set(at + 12, 4, u64::from(len));
    mem.set(at + 16, 8, view_at);
    sim::run_hooked(m, &[], &mut mem);
    let within = |a: u64, base: u64, bytes: u64| (base..base + bytes).contains(&a);
    if std::env::var_os("ROW_SHARE_TRACE").is_some() {
        println!("len {len} tag {tag} at {view_at:#x} slot {slot}: {:x?} {:x?}", mem.loads, mem.stores);
    }
    for &a in &mem.loads {
        let ours = within(a, HEADER, 64) || within(a, HEADER + AT as u64, 4 * PAGES as u64);
        let zeros = within(a, HEADER + ZEROS_AT as u64, ZEROS_BYTES as u64);
        assert!(ours || zeros || within(a, TABLE, 0x1000) || within(a, DATA, 32) || within(a, ROOT, 32), "{a:#x}");
    }
    mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).collect()
}

fn ops(m: &[u8]) -> usize {
    let (_, insts) = to_words(m).unwrap();
    insts.iter().skip_while(|i| i.op != OP_FUNCTION).count()
}

/// Selects between an address and the zeros.
fn guards(m: &[u8]) -> usize {
    let (w, insts) = to_words(m).unwrap();
    let u64_ty = scan_meta(&w, &insts).u64_ty;
    insts.iter().filter(|i| i.op == OP_SELECT && ops_of(&w, **i)[0] == u64_ty).count()
}

#[test]
fn the_rows_of_a_descriptor_share_one_guarded_address() {
    for offset in [0, 4, 16, 28, 48] {
        let old = module(&indexed(offset));
        let new = run(&old).expect("a descriptor has two rows");
        assert_eq!(validate(&new), None);
        assert!(ops(&new) < ops(&old) && guards(&new) < guards(&old), "{} {}", ops(&old), ops(&new));
        assert_eq!(count(&new, Op::Load), count(&old, Op::Load));
        assert_eq!(run(&old).as_deref(), Some(&*new), "one module, one result");
        let mut kept = 0;
        for slot in 0..4 {
            for len in [0, 4, 16, 20, 32, 48, 64] {
                for (tag, at) in [(true, DATA), (true, DATA + 16), (false, DATA), (true, 0x7900_0000), (true, 0)] {
                    let a = stored(&old, len, tag, at, slot);
                    assert_eq!(a, stored(&new, len, tag, at, slot), "len {len} tag {tag} at {at:#x} slot {slot}");
                    kept += a.iter().filter(|s| s.1 != 0).count();
                }
            }
        }
        if let Some(dir) = std::env::var_os("ROW_SHARE_DUMP") {
            std::fs::write(std::path::Path::new(&dir).join(format!("t{offset}.spv")), &old).unwrap();
        }
        // Past 16 the load leaves the import and is refused whole.
        assert!(kept > 0 || offset > 16, "nothing but zeros was loaded");
    }
}

#[test]
fn on_unless_disabled() {
    let old = module(&indexed(0));
    for (value, on) in [("0", false), ("", true), ("1", true)] {
        set("VICTORY_GUARD_ROW_SHARE", value);
        let mut m = old.clone();
        apply(&mut m);
        assert_eq!(m != old, on, "{value:?}");
    }
    unsafe { std::env::remove_var("VICTORY_GUARD_ROW_SHARE") };
}

/// `ROW_SHARE_SPV=<dir>`: before and after of every `.spv` in it, validated.
#[test]
#[ignore = "reads modules named by the environment"]
fn over_cached_modules() {
    let dir = std::env::var("ROW_SHARE_SPV").expect("ROW_SHARE_SPV");
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).collect();
    files.retain(|f| f.extension().is_some_and(|e| e == "spv"));
    files.sort();
    let mut sum = [0; 4];
    println!("module ops guards address-ops(and ucvt iadd select)");
    for f in files {
        let old = std::fs::read(&f).unwrap();
        let new = run(&old).unwrap_or_else(|| old.clone());
        assert_eq!(validate(&new), None, "{f:?}");
        if let Some(dir) = std::env::var_os("ROW_SHARE_DUMP") {
            std::fs::write(std::path::Path::new(&dir).join(f.file_name().unwrap()), &new).unwrap();
        }
        // The sweep alone is not this pass's doing.
        let old = super::super::guard_coalesce::pure_dce(&old).unwrap_or(old);
        let address = |m: &[u8]| [Op::BitwiseAnd, Op::UConvert, Op::IAdd, Op::Select].map(|o| count(m, o));
        let row = [ops(&old), ops(&new), guards(&old), guards(&new)];
        for (s, r) in sum.iter_mut().zip(row) {
            *s += r;
        }
        println!("{} {} -> {}  {} -> {}  {:?} -> {:?}", f.file_stem().unwrap().to_string_lossy(), row[0], row[1], row[2], row[3], address(&old), address(&new));
    }
    println!("sum {sum:?}");
}
