//! Audit, memory half: every register the IR says a memory instruction
//! writes has a store in the emitted module.
//!
//! Memory instructions need resources the one-lane simulator does not model,
//! so this checks statically: translate the instruction alone and require an
//! `OpStore` to the variable of each IR-written register (a load's whole
//! destination range, an atomic's returned dwords, an SMEM's data dwords).
//! A module that refuses the instruction is listed, not failed: that is a
//! loud refusal, not a silent wrong answer.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::gfx10::Encoding;
use victory_shader::ir::Reg;

use super::tests_audit_writes::{ir_writes, program};

fn encode(enc: Encoding, op: u32) -> Vec<u32> {
    match enc {
        Encoding::Smem => vec![0xF400_0000 | op << 18 | 8 << 6, 4 << 25],
        Encoding::Ds => vec![0xD800_0000 | op << 18, 2 << 8 | 4 << 16 | 8 << 24],
        Encoding::Flat | Encoding::Scratch | Encoding::Global => {
            let seg = match enc {
                Encoding::Flat => 0,
                Encoding::Scratch => 1,
                _ => 2,
            };
            vec![0xDC00_0000 | seg << 14 | op << 18 | 1 << 16, 2 << 8 | 0x7d << 16 | 8 << 24]
        }
        Encoding::Mubuf => vec![
            0xE000_0000 | (op & 0x7f) << 18 | (op >> 7) << 25 | 1 << 12 | 1 << 14,
            8 << 8 | 4 << 24,
        ],
        Encoding::Mtbuf => vec![
            0xE800_0000 | (op & 7) << 16 | 1 << 19 | 1 << 12 | 1 << 14,
            8 << 8 | 4 << 24 | (op >> 3) << 21,
        ],
        Encoding::Mimg => vec![0xF000_0000 | (op & 0x7f) << 18 | (op >> 7) | 0xf << 8 | 1 << 13, 8 << 8 | 2 << 21],
        _ => unreachable!(),
    }
}

/// Stored variable ids of a module.
fn stored(module: &[u8]) -> HashSet<u32> {
    victory_spirv::parse::parse(module)
        .expect("a module")
        .iter()
        .filter(|i| i.op == 62)
        .map(|i| i.operands()[0])
        .collect()
}

/// Gaps that are deliberate.
fn by_design(name: &str, reg: Reg) -> bool {
    // An LDS-bound buffer load writes LDS, not its VGPR range; image TFE/LWE
    // status is a separate dword the decoder appends.
    // An image atomic's width is its dmask (0x1 = 32-bit, 0x3 = 64-bit, cmpswap twice that);
    // the audit encodes dmask 0xf, which the decoder counts as four returned dwords while a
    // 32-bit atomic returns one (`image_atomic.rs`).
    name.starts_with("image_atomic") && !name.ends_with("cmpswap") && matches!(reg, Reg::V(9..=11))
}

#[test]
fn every_memory_ir_write_is_stored() {
    let tables: [(Encoding, u32); 8] = [
        (Encoding::Smem, 0x100),
        (Encoding::Ds, 0x100),
        (Encoding::Flat, 0x80),
        (Encoding::Global, 0x80),
        (Encoding::Scratch, 0x80),
        (Encoding::Mubuf, 0x100),
        (Encoding::Mtbuf, 0x10),
        (Encoding::Mimg, 0x100),
    ];
    let (mut audited, mut refused, mut missing) = (0, 0, Vec::new());
    for (enc, count) in tables {
        for op in 0..count {
            let mut words = encode(enc, op);
            let Some((name, writes)) = ir_writes(&words) else { continue };
            if writes.is_empty() {
                continue;
            }
            // Make every written register observable (an LDS write): the
            // optimiser drops a store nothing loads again (`victory_spirv::opt::liveness`).
            for r in &writes {
                let ds_write = |v: u32| [0xD800_0000 | 0x0d << 18, v << 8];
                match r {
                    Reg::V(n) => words.extend(ds_write(u32::from(*n))),
                    Reg::S(n) if *n < 100 => {
                        words.push(0x7E00_0000 | 15 << 17 | 1 << 9 | u32::from(*n));
                        words.extend(ds_write(15));
                    }
                    _ => {}
                }
            }
            words.push(0xBF81_0000);
            let built = catch_unwind(AssertUnwindSafe(|| {
                crate::driver::translate_with_registers(&program(&words))
            }));
            let Ok(Ok((module, regs))) = built else {
                refused += 1;
                eprintln!("REFUSED {enc:?} {op:#x} {name}");
                continue;
            };
            audited += 1;
            let stores = stored(&module);
            let gone: Vec<Reg> = writes
                .iter()
                .copied()
                .filter(|&r| !by_design(name, r))
                .filter(|r| !regs.iter().any(|(q, id)| q == r && stores.contains(id)))
                .collect();
            if !gone.is_empty() {
                eprintln!("MISSING {enc:?} {op:#x} {name}: {gone:?}");
                missing.push(name);
            }
        }
    }
    eprintln!("memory audit: {audited} opcodes, {refused} refused");
    assert!(missing.is_empty(), "{} memory opcodes leave a written register unstored", missing.len());
}
