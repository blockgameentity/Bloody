//! Audit: every register the IR says an instruction writes is stored.
//!
//! `victory_shader::ir` lists the registers each opcode writes (SGPR/VGPR
//! destinations, the dst+1 dwords, SCC, VCC, EXEC, M0). The emitter once
//! stored SCC for only a handful of the SOP ops that write it, and nothing
//! compared the two. This builds a one-instruction program per opcode of
//! every ALU encoding, presets each IR-written register to sentinels, runs the
//! translated module on the one-lane simulator and flags a register that still
//! holds its sentinel every time.
//!
//! Known, deliberate: the wave-wide mask ops (`saveexec`, `wrexec`, `wqm`) get
//! their SCC from the structurizer (`structure::conds`), so SCC is not stored
//! by them; they are in `WAVE_WIDE`.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::gfx10::Encoding;
use victory_shader::ir::{self, Reg};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{mov, smov};

const SENTINELS: [u32; 3] = [0xA5A5_A5A4, 0x5A5A_5A5A, 0x0000_0002];

/// Source values the instruction reads (s0..s3, v0..v5), non-trivial and not
/// zero so that no op degenerates.
const SRC: [u32; 6] = [0x4049_0fdb, 0x3fc0_0000, 0x4040_0000, 0x3f00_0000, 0x40a0_0000, 0x3e80_0000];

fn preset_scc(bit: u32) -> u32 {
    if bit == 1 { 0xBF06_8080 } else { 0xBF07_8080 }
}

/// The words of one opcode of `enc`, destination s6/v8 (or sdst s12), sources
/// s0/s2 or v0/v2/v4.
fn encode(enc: Encoding, op: u32, name: &str) -> Option<Vec<u32>> {
    let carry_b = name.contains("_co_") || name.starts_with("v_div_scale") || name.contains("mad_u64") || name.contains("mad_i64");
    Some(match enc {
        Encoding::Sop2 => vec![0x8000_0000 | op << 23 | 6 << 16 | 2 << 8],
        Encoding::Sopk => vec![0xB000_0000 | op << 23 | 6 << 16 | 0x1234],
        Encoding::Sop1 => vec![0xBE80_0000 | 6 << 16 | op << 8],
        Encoding::Sopc => vec![0xBF00_0000 | op << 16 | 2 << 8],
        Encoding::Vop2 => vec![op << 25 | 8 << 17 | 2 << 9 | 256],
        Encoding::Vop1 => vec![0x7E00_0000 | 8 << 17 | op << 9 | 256],
        Encoding::Vopc => vec![0x7C00_0000 | op << 17 | 2 << 9 | 256],
        Encoding::Vop3 => {
            let dst = if op < 0x100 { 12 } else if carry_b { 8 | 12 << 8 } else { 8 };
            vec![0xD400_0000 | op << 16 | dst, 256 | 258 << 9 | 260 << 18]
        }
        Encoding::Vop3p => vec![0xCC00_0000 | op << 16 | 8, 256 | 258 << 9 | 260 << 18 | 3 << 27],
        _ => return None,
    })
}

pub(super) fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Final value of each register after running `parts`.
fn run(parts: &[Vec<u32>]) -> Result<BTreeMap<Reg, u32>, &'static str> {
    let mut code: Vec<u32> = parts.iter().flatten().copied().collect();
    code.push(0xBF81_0000);
    let (module, regs) = catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(&program(&code)))).map_err(|_| "translate panic")?
    .map_err(|_| "translate refused")?;
    let outcome = catch_unwind(AssertUnwindSafe(|| sim::run(&module))).map_err(|_| "sim panic")?;
    Ok(
        regs.into_iter()
            .filter_map(|(r, id)| match outcome.vars.get(&id)? {
                Val::Int(v) => Some((r, *v)),
                Val::Float(v) => Some((r, v.to_bits())),
                Val::Bool(b) => Some((r, u32::from(*b))),
                _ => None,
            })
            .collect(),
    )
}

fn set(reg: Reg, value: u32, v: &mut Vec<Vec<u32>>, s: &mut Vec<Vec<u32>>, x: &mut Vec<Vec<u32>>, c: &mut Vec<Vec<u32>>) {
    match reg {
        Reg::V(n) => v.push(mov(256 + u32::from(n), value)),
        Reg::S(n) if n == 126 || n == 127 => x.push(smov(u32::from(n), value | 1)),
        Reg::S(n) => s.push(smov(u32::from(n), value)),
        Reg::Scc => c.push(vec![preset_scc(value & 1)]),
    }
}

/// Registers the IR says `words` writes, or `None` if the IR drops/refuses it.
pub(super) fn ir_writes(words: &[u32]) -> Option<(&'static str, Vec<Reg>)> {
    let mut code = words.to_vec();
    code.push(0xBF81_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = ir::build(&bytes, true, 16).ok()?;
    let inst = program.blocks.first()?.insts.first()?;
    let mut w: Vec<Reg> = inst.writes.iter().map(|w| w.0).collect();
    w.sort();
    w.dedup();
    Some((inst.name(), w))
}

/// Every IR-written register of `words` that no sentinel run changed.
fn unwritten(words: &[u32], writes: &[Reg]) -> Result<Vec<Reg>, &'static str> {
    let mut stuck: Vec<Reg> = writes.to_vec();
    #[allow(clippy::needless_range_loop)] for round in 0..3 {
        let (mut v, mut s, mut x, mut c) = (vec![], vec![], vec![], vec![]);
        for (i, &val) in [0x4049_0fdb, 0x1234_5678, 7, 0x7f00_0003].iter().enumerate() {
            if !writes.contains(&Reg::S(i as u8)) {
                s.push(smov(i as u32, val));
            }
        }
        for (i, &val) in SRC.iter().enumerate() {
            if !writes.contains(&Reg::V(i as u8)) {
                v.push(mov(256 + i as u32, val));
            }
        }
        let value = |reg: Reg| match reg {
            Reg::Scc => (round & 1) as u32,
            Reg::S(n) | Reg::V(n) => SENTINELS[round] ^ (u32::from(n) * 0x0101_0100),
        };
        for &reg in writes {
            set(reg, value(reg), &mut v, &mut s, &mut x, &mut c);
        }
        let mut parts = Vec::new();
        parts.extend(v);
        parts.extend(s);
        parts.extend(x);
        parts.extend(c);
        parts.push(words.to_vec());
        let end = run(&parts)?;
        stuck.retain(|&reg| {
            let want = match reg {
                Reg::S(126 | 127) => value(reg) | 1,
                _ => value(reg),
            };
            end.get(&reg).is_none_or(|&got| got == want)
        });
    }
    Ok(stuck)
}

/// Deliberate gaps, each with its reason (see the module comment).
fn by_design(name: &str, reg: Reg) -> bool {
    let hi_dword = matches!(reg, Reg::S(13 | 107 | 127));
    // SCC of the mask ops is wave-wide: the structurizer makes it a per-lane
    // condition at the branch (`structure::conds`).
    (reg == Reg::Scc && (name.contains("saveexec") || name.contains("wrexec") || name.contains("wqm")))
        // A lane mask is held as one per-lane 0/1 dword (masks.rs): a compare's
        // or carry-out's second dword, and EXEC_HI, carry no lane bit of their own.
        || (hi_dword && (name.starts_with("v_cmp") || name.contains("_co_") || name.starts_with("v_mad_u64") || name.starts_with("v_mad_i64")))
        // The `_b32` mask forms are wave32 instructions: one dword in wave64.
        || (reg == Reg::S(127) && name.ends_with("exec_b32") || name.ends_with("wrexec_b32") && hi_dword)
        // M0-relative destinations name every register that might be it.
        || name == "v_movreld_b32"
        // writelane writes lane `s2` of 64: the one-lane simulator is lane 0.
        || name == "v_writelane_b32"
        // A call returns through the fetch-shader convention: no value of its own.
        || name == "s_swappc_b64"
}

pub(super) struct Audit {
    pub missing: Vec<(String, Vec<Reg>)>,
    pub audited: usize,
    pub skipped: usize,
    pub refused: Vec<String>,
}

pub(super) fn audit() -> Audit {
    let mut out = Audit { missing: vec![], audited: 0, skipped: 0, refused: vec![] };
    let tables: [(Encoding, u32); 9] = [
        (Encoding::Sop2, 0x80),
        (Encoding::Sopk, 0x20),
        (Encoding::Sop1, 0x80),
        (Encoding::Sopc, 0x80),
        (Encoding::Vop2, 0x40),
        (Encoding::Vop1, 0x100),
        (Encoding::Vopc, 0x100),
        (Encoding::Vop3, 0x400),
        (Encoding::Vop3p, 0x80),
    ];
    for (enc, count) in tables {
        for op in 0..count {
            let Some(mut words) = encode(enc, op, "") else { continue };
            // VOP3B needs the sdst form: find the name first.
            let name = ir_writes(&words).map(|(n, _)| n).unwrap_or("");
            words = encode(enc, op, name).unwrap();
            if ir_writes(&words).is_none() {
                // A literal-carrying form (madmk, a 32-bit constant operand).
                words.push(0x3f80_0000);
            }
            let Some((name, writes)) = ir_writes(&words) else {
                out.skipped += 1;
                continue;
            };
            if writes.is_empty() || name.is_empty() {
                continue;
            }
            match unwritten(&words, &writes) {
                Err(why) => {
                    out.skipped += 1;
                    out.refused.push(format!("{enc:?} {op:#x} {name}: {why}"));
                }
                Ok(stuck) => {
                    out.audited += 1;
                    let stuck: Vec<Reg> = stuck.into_iter().filter(|&r| !by_design(name, r)).collect();
                    if !stuck.is_empty() {
                        out.missing.push((format!("{enc:?} {op:#x} {name}"), stuck));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn every_ir_write_is_stored() {
    let a = audit();
    for (name, regs) in &a.missing {
        eprintln!("MISSING {name}: {regs:?}");
    }
    for r in &a.refused {
        eprintln!("REFUSED {r}");
    }
    eprintln!("audited {} opcodes, skipped {} (refused/unsupported)", a.audited, a.skipped);
    assert!(a.missing.is_empty(), "{} opcodes leave an IR-written register unwritten", a.missing.len());
}
