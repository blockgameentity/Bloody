//! One walk of a shadow program cut out as a program of its own, and the
//! registers a run of it has to be given at E (`tests_rt_sim.rs`).

use std::collections::HashMap;
use std::sync::Arc;

use victory_shader::gfx10::{self, Fields, Instruction, Operand};
use victory_shader::ir::Reg;
use victory_shader::native::{NativeProgram, RootType};
use victory_shader::rt_sites::cut::{Cut, Flags, Op, Ray, Word};
use victory_shader::rt_sites::{Meaning, SHADOW32};

use crate::emitter::TEST_CUT;

/// Loads further past X than this are another walk's business.
const POST: usize = 0x200;
const S_ENDPGM: u32 = 0xbf81_0000;
const EXEC_ONE: u32 = 0xbefe_0381;

/// One walk of one program, cut out.
/// The program up to one point where registers are compared: the walk's exit, or
/// just past one load of hit data (later code reuses those registers).
pub(super) struct Slice {
    pub(super) console: Vec<Instruction>,
    pub(super) module: Vec<u8>,
    pub(super) registers: Vec<(Reg, u32)>,
    /// VGPRs, and what each means (`None`: a loaded word).
    pub(super) compared: Vec<(u8, Option<Meaning>)>,
    pub(super) word: Option<Word>,
}

pub(super) struct Walk {
    pub(super) name: String,
    pub(super) slices: Vec<Slice>,
    /// `(user SGPR, block slot)` of the tables.
    pub(super) user: Vec<(u8, u8)>,
    pub(super) ray: Ray,
    /// VGPRs the code before E sets to the ray flags with bits added.
    pub(super) copies: Vec<(u8, u32)>,
    /// The byte offset the structure view's slot is loaded from.
    pub(super) table: u64,
    /// From the console's own walk: the ray registers it gives the node test.
    pub(super) node: Vec<u8>,
    pub(super) tlas_shifted: u8,
    /// `(SGPR, high half)` of every register holding the full address.
    pub(super) tlas: Vec<(u8, bool)>,
    /// SGPR pairs holding the address >> 8 that the loads after X shift back.
    pub(super) shifted: Vec<(u8, u8)>,
    pub(super) root: u8,
    pub(super) vgprs: u16,
}

fn scalar(o: &Operand) -> Option<u8> {
    match o {
        Operand::Scalar { code, .. } => Some(*code),
        _ => None,
    }
}

fn vector(o: &Operand) -> Option<u8> {
    match o {
        Operand::Vector { reg, .. } => Some(*reg),
        _ => None,
    }
}

/// The first `name` in `list` that `pick` accepts.
fn find<T>(list: &[Instruction], name: &str, pick: impl Fn(&Fields) -> Option<T>) -> Result<T, String> {
    list.iter()
        .filter(|i| i.name() == Some(name))
        .find_map(|i| pick(&i.fields(false)))
        .ok_or_else(|| format!("no {name} in the walk at {:#x}", list.first().map_or(0, |i| i.offset)))
}

fn and_with(list: &[Instruction], literal: impl Fn(&Operand) -> bool) -> Result<u8, String> {
    find(list, "s_and_b32", |f| match f {
        Fields::Sop { src, .. } if literal(&src[1]) => scalar(&src[0]),
        Fields::Sop { src, .. } if literal(&src[0]) => scalar(&src[1]),
        _ => None,
    })
}

/// A mask before E left the address in its destinations; after E the walk still
/// has to make it, from its sources. Either set of registers may hold something
/// else at the other time.
fn full_address<'a>(before: impl Iterator<Item = &'a Instruction>, entry: usize) -> Vec<(u8, bool)> {
    let list: Vec<&Instruction> = before.collect();
    let and = |i: &Instruction, mask: Operand| match i.fields(false) {
        Fields::Sop { dst: Some(d), src, .. } if i.name() == Some("s_and_b32") && src[1] == mask => {
            Some((scalar(&src[0])?, scalar(&d)?))
        }
        _ => None,
    };
    let Some(n) = list.iter().rposition(|i| and(i, Operand::Literal(0xffff_ff00)).is_some()) else { return Vec::new() };
    let (from, to) = and(list[n], Operand::Literal(0xffff_ff00)).expect("found");
    let early = list[n].offset < entry;
    let pick = |from: u8, to: u8| if early { to } else { from };
    let mut out = vec![(pick(from, to), false)];
    let high = list.get(n + 1).and_then(|i| and(i, Operand::Literal(0xff)));
    match high {
        Some((from_high, to_high)) => out.push((pick(from_high, to_high), true)),
        None => out.push((from + 1, true)),
    }
    out
}

/// `code[entry..end]`, a branch out of it sent to `end`: what it would reach is
/// not compared, and may be the next walk.
fn slice(list: &[Instruction], code: &[u8], entry: usize, end: usize) -> Vec<u8> {
    let mut out = code[entry..end].to_vec();
    for i in list.iter().filter(|i| (entry..end).contains(&i.offset)) {
        if !i.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch") {
            continue;
        }
        let target = i.offset as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16);
        if !(entry as i64..=end as i64).contains(&target) {
            let to = ((end - i.offset - 4) / 4) as u32;
            let at = i.offset - entry;
            out[at..at + 4].copy_from_slice(&(i.words[0] & 0xffff_0000 | to).to_le_bytes());
        }
    }
    out
}

/// `samplers`: also set up the sampler words a candidate body builds inline.
/// Only for a walk that does not translate without them, since those SGPRs hold
/// other things at E.
pub(super) fn walk(program: &NativeProgram, cut: &Cut, table: usize, k: usize, samplers: bool) -> Result<Walk, String> {
    let site = &SHADOW32[table].sites[k];
    let (entry, exit) = (site.entry as usize, site.exit as usize);
    let list = gfx10::decode(&program.code).map_err(|e| e.to_string())?;
    let cut_list = gfx10::decode(&cut.code).map_err(|e| e.to_string())?;
    let inside: Vec<Instruction> = list.iter().filter(|i| (entry..exit).contains(&i.offset)).cloned().collect();

    let ray = cut
        .ops
        .range(entry..exit)
        .find_map(|(_, op)| match op {
            Op::Begin(r) => Some(r.clone()),
            _ => None,
        })
        .ok_or("no begin")?;
    let loads: Vec<usize> =
        cut.ops.range(exit..exit + POST).filter(|(_, o)| matches!(o, Op::Committed(_))).map(|(&at, _)| at).collect();
    let past = |at: usize| at + 4 * list.iter().find(|i| i.offset == at).expect("a load").words.len();
    let end = loads.iter().max().map_or(exit, |&at| past(at));
    let around: Vec<Instruction> = list.iter().filter(|i| (entry..end).contains(&i.offset)).cloned().collect();

    // Destinations of the carriers, by the IR of the cut code.
    let ir = victory_shader::ir::build(&cut.code, program.wave64, program.vgprs).map_err(|e| e.to_string())?;
    let writes: HashMap<usize, Reg> = ir
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| Some((i.machine.offset, i.writes.first()?.0)))
        .collect();
    let written = |at: usize| match writes.get(&at).copied() {
        Some(Reg::V(v)) => Ok(v),
        _ => Err(format!("no VGPR written at {at:#x}")),
    };
    let mut outputs: Vec<(u8, Option<Meaning>)> = Vec::new();
    for (&at, op) in cut.ops.range(entry..exit) {
        let Op::Output(m) = *op else { continue };
        let v = written(at)?;
        outputs.retain(|c| c.0 != v);
        outputs.push((v, Some(m)));
    }
    let mut points = vec![(exit, outputs, None)];
    for &at in &loads {
        let Some(&Op::Committed(word)) = cut.ops.get(&at) else { unreachable!() };
        // A zero word is part of an address the console loads node data through;
        // the loads through it are carriers themselves, compared below.
        if word != Word::Zero {
            points.push((past(at), vec![(written(at)?, None)], Some(word)));
        }
    }

    let table_load = cut_list
        .iter()
        .filter(|i| (entry..exit).contains(&i.offset) && i.name() == Some("s_load_dwordx4"))
        .find_map(|i| match i.fields(false) {
            Fields::Smem { data: Some(data), base, offset, .. } if scalar(&data) == Some(ray.slot) => {
                scalar(&base).map(|_| offset as u64)
            }
            _ => None,
        })
        .ok_or("no view load")?;

    let node = find(&inside, "image_bvh_intersect_ray", |f| match f {
        Fields::Image { addr, .. } if addr.len() == 11 => addr.iter().map(vector).collect::<Option<Vec<u8>>>(),
        _ => None,
    })?;
    let bvh_at = inside.iter().position(|i| i.name() == Some("image_bvh_intersect_ray")).expect("found");
    let descriptor = find(&inside, "image_bvh_intersect_ray", |f| match f {
        Fields::Image { rsrc, .. } => scalar(rsrc),
        _ => None,
    })?;
    let tlas_shifted = inside[..bvh_at]
        .iter()
        .rev()
        .filter(|i| i.name() == Some("s_mov_b32"))
        .find_map(|i| match i.fields(false) {
            Fields::Sop { dst: Some(d), src, .. } if scalar(&d) == Some(descriptor) => scalar(&src[0]),
            _ => None,
        })
        .ok_or("no descriptor source")?;
    // The full address, where the program rebuilds it: `lo & ~0xff` and
    // `hi & 0xff`, the last time before the end of this walk's loads.
    let tlas = full_address(list.iter().filter(|i| i.offset < end), entry);
    let root = and_with(&inside, |o| *o == Operand::Const(128 + 7)).map_err(|e| format!("root: {e}"))?;
    let shifted = around
        .iter()
        .enumerate()
        .filter_map(|(n, i)| match i.fields(false) {
            Fields::Valu(u) if i.name() == Some("v_lshlrev_b64") && u.src[0] == Operand::Const(128 + 8) => {
                let low = vector(&u.src[1])?;
                let moved = |reg: u8| {
                    around[..n].iter().rev().find_map(|m| match m.fields(false) {
                        Fields::Valu(u) if u.dst.as_ref().and_then(vector) == Some(reg) => Some(scalar(&u.src[0])),
                        _ => None,
                    })?
                };
                Some((moved(low)?, moved(low + 1)?))
            }
            _ => None,
        })
        .collect();

    let copies = match ray.flags {
        Flags::Reg(flags) => list
            .iter()
            .filter(|i| i.offset < entry && i.name() == Some("v_or_b32"))
            .filter_map(|i| match i.fields(false) {
                Fields::Valu(u) if vector(&u.src[1]) == Some(flags) => match u.src[0] {
                    Operand::Literal(bits) => Some((u.dst.as_ref().and_then(vector)?, bits)),
                    _ => None,
                },
                _ => None,
            })
            .collect(),
        Flags::Fixed(_) => Vec::new(),
    };
    let mut slices = Vec::new();
    for (end, compared, loaded) in points {
    // The address pairs the walk loads from are set by moves of the prologue.
    let bases: Vec<u8> = cut_list
        .iter()
        .filter(|i| (entry..end).contains(&i.offset) && i.name().is_some_and(|n| n.starts_with("s_load")))
        .filter_map(|i| match i.fields(false) {
            Fields::Smem { base, .. } => scalar(&base),
            _ => None,
        })
        .flat_map(|b| [b, b + 1])
        .chain(
            cut_list
                .iter()
                .filter(|i| samplers && (entry..end).contains(&i.offset))
                .filter_map(|i| match i.fields(false) {
                    Fields::Image { sampler: Some(s), .. } => scalar(&s),
                    _ => None,
                })
                .flat_map(|s| s..s + 4),
        )
        .collect();
    let prefix: Vec<Instruction> = list
        .iter()
        .filter(|i| i.offset < entry && matches!(i.name(), Some("s_mov_b32" | "s_movk_i32")))
        .filter(|i| matches!(i.fields(false), Fields::Sop { dst: Some(d), src, .. }
            if scalar(&d).is_some_and(|d| bases.contains(&d)) && !matches!(src.first().and_then(scalar), Some(8..))))
        .cloned()
        .collect();

    // The translated program: those moves, the walk and what follows it, then
    // every compared register stored.
    let mut code: Vec<u8> = prefix.iter().flat_map(|i| &i.words).flat_map(|w| w.to_le_bytes()).collect();
    let start = code.len();
    code.extend(slice(&cut_list, &cut.code, entry, end));
    let moved = |at: usize| at - entry + start;
    let mut word = |w: u32| code.extend(w.to_le_bytes());
    word(EXEC_ONE);
    let address = u32::from(program.vgprs);
    for (n, &(reg, _)) in compared.iter().enumerate() {
        word(0xdc70_8000 | (4 * n as u32));
        word(0x007d_0000 | u32::from(reg) << 8 | address);
    }
    word(S_ENDPGM);
    let small = NativeProgram {
        stage: program.stage,
        wave64: program.wave64,
        vgprs: program.vgprs + 2,
        layout: program.layout.clone(),
        used: program.used.clone(),
        io: program.io.clone(),
        code,
        float_mode: program.float_mode,
    };
    let shifted = Cut {
        code: small.code.clone(),
        ops: cut.ops.range(entry..end).map(|(&at, op)| (moved(at), op.clone())).collect(),
        bodies: cut.bodies.iter().filter(|b| b.0 >= entry && b.1 <= end).map(|b| (moved(b.0), moved(b.1))).collect(),
        wired: vec![k],
        refused: Vec::new(),
    };
    TEST_CUT.with(|c| *c.borrow_mut() = Some(Arc::new(shifted)));
    let translated = crate::driver::translate_with_registers(&small);
    TEST_CUT.with(|c| *c.borrow_mut() = None);
    let (module, registers) = translated.map_err(|e| format!("translate: {e}"))?;

    let mut original = slice(&list, &program.code, entry, end);
    original.extend(S_ENDPGM.to_le_bytes());
    let mut console = prefix;
    for mut i in gfx10::decode(&original).map_err(|e| e.to_string())? {
        i.offset += entry;
        console.push(i);
    }
        slices.push(Slice { console, module, registers, compared, word: loaded });
    }
    Ok(Walk {
        name: format!("{}:{k}", SHADOW32[table].name),
        slices,
        user: program.layout.iter().filter(|p| p.root == RootType::Table).map(|p| (p.user_data, p.slot)).collect(),
        copies,
        ray,
        table: table_load,
        node,
        tlas_shifted,
        shifted,
        tlas,
        root,
        vgprs: program.vgprs,
    })
}
