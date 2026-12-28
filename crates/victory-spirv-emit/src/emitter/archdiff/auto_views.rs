//! Real image views for the whole-workgroup runs: every descriptor `program` hands to an image instruction, at a table
//! offset known from the code, becomes a T# on the console's side and a stamped record on ours (`VIEW` tag, a slot of its own,
//! the tag of the dimension the instruction asks for). The seeded windows stamp every record as 2D and answer no size: a program
//! that writes 3D images, or first asks how large its image is, then left without a write and its comparison held nothing
//! (`e484f336` CS_AerialPerspectiveVolumes, 2026-12-26).
//!
//! All images of a run have one size: 64x48x24 with 5 levels, and with every third seed 18x6x6 with 3, so that part of a small
//! workgroup lies outside. Every fourth seed the formats are unsigned integers.

use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Reg, Value};
use victory_shader::native::NativeProgram;

use super::fake::{MAGIC, TSHARP_SHAPE, TSHARP_SLOTS};
use super::run;
use super::tests_tsharp_archdiff::native_tsharp;
use crate::emitter::{ImageDim, ImageOp, UINT_IMAGE_BIT};

/// The first slot given to a descriptor; slot 0 is "none", 4 the seeded windows' own.
const FIRST: u32 = 16;

/// Lays the views of `program` over this thread's memory for `seed`: how many, and how many image descriptors have an address
/// that is not known from the code.
pub(super) fn lay(program: &NativeProgram, seed: u64) -> (usize, usize) {
    clear();
    let [w, h, d, levels] = if seed % 3 == 0 { [18, 6, 6, 3] } else { [64, 48, 24, 5] };
    TSHARP_SHAPE.with(|s| s.set(Some([w, h, d, levels])));
    let (Some(slots), unknown) = slots(program, seed, [w, h, d, levels]) else { return (0, usize::MAX) };
    let n = slots.len();
    TSHARP_SLOTS.with(|s| *s.borrow_mut() = slots);
    (n, unknown)
}

pub(super) fn clear() {
    TSHARP_SLOTS.with(|s| s.borrow_mut().clear());
    TSHARP_SHAPE.with(|s| s.set(None));
}

type Slots = Vec<(u64, [u32; 8], [u32; 8])>;

fn slots(program: &NativeProgram, seed: u64, [w, h, d, levels]: [u32; 4]) -> (Option<Slots>, usize) {
    let made = || {
        let p = victory_shader::spill::build(program).ok()?;
        let io = victory_shader::io::raise(&p, program).ok()?;
        let s = run::setup(program, &p, &io, seed, 0).ok()?;
        let res = victory_shader::resource::track(&p, &program.layout, program.stage, None).ok()?;
        Some((p, s, res))
    };
    let Some((p, s, res)) = made() else { return (None, 0) };
    let (mut out, mut unknown) = (Slots::new(), HashSet::new());
    // Two uses of one record: the first one's dimension.
    let add = |out: &mut Slots, at: u64, dim: u8| {
        if out.iter().any(|o| o.0 == at) {
            return;
        }
        let size = match dim & 7 {
            0 => [w, 1, 1],
            3 => [w, h, d / 6],
            4 => [w, 1, h],
            2 | 5 | 7 => [w, h, d],
            _ => [w, h, 1],
        };
        let uint = if seed % 4 == 3 { UINT_IMAGE_BIT } else { 0 };
        let slot = (FIRST + out.len() as u32) | ImageDim::for_op(dim, ImageOp::Query).encoded_bits() | uint;
        out.push((at, native_tsharp(dim, size, levels), [MAGIC, 3, 0x55, 0, 0x5201_9000, 5, slot, 0x1234]));
    };
    let defs: HashMap<Value, (usize, usize, usize)> = p.blocks.iter().enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .flat_map(|(b, i, inst)| inst.writes.iter().enumerate().map(move |(k, w)| (w.1, (b, i, k))))
        .collect();
    let phis: HashMap<Value, Vec<Value>> =
        p.blocks.iter().flat_map(|b| &b.phis).map(|f| (f.value, f.args.clone())).collect();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Image { rsrc: Operand::Scalar { code, .. }, dim, .. } = &inst.fields else { continue };
        let Some(&(_, first)) = inst.reads.iter().find(|r| r.0 == Reg::S(*code)) else { continue };
        // The loads its first word may come from, through copies and joins.
        let (mut left, mut seen) = (vec![first], HashSet::new());
        while let Some(v) = left.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(args) = phis.get(&v) {
                left.extend(args);
                continue;
            }
            let Some(&(b, i, k)) = defs.get(&v) else { continue };
            let def = &p.blocks[b].insts[i];
            if def.name().starts_with("s_mov") && def.reads.len() == def.writes.len() {
                left.push(def.reads[k].1);
                continue;
            }
            let place = res.scalar.iter().find(|(at, _)| *at == (b, i)).map(|(_, a)| a);
            match place.filter(|a| a.dynamic.is_none() && a.param < program.layout.len()) {
                Some(a) => {
                    let at = s.block[program.layout[a.param].slot as usize] + u64::from(a.offset) + 4 * k as u64;
                    add(&mut out, at, *dim);
                }
                None => _ = unknown.insert((b, i, k)),
            }
        }
    }
    (Some(out), unknown.len())
}
