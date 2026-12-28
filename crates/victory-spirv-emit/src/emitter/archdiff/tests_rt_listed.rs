//! The walks of `rt_tables`' programs, cut (`rt_sites::cut::listed`), against
//! the console. The console interpreter runs the program from its start to the
//! walk's E on a small structure in the shadow walks' node format; the ray
//! registers are then set to the scene's ray, and both sides go on from that
//! state: the console through its walk, the translated module of the cut code
//! with its ray query (`sim/rayq.rs`). Every listed output register and every
//! field load after X is compared.
//!
//! `cargo nextest run -p victory-spirv-emit rt_listed --run-ignored all --no-capture`

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use victory_isa_ref::Wave;
use victory_shader::gfx10::{self, Instruction};
use victory_shader::ir::{self, Reg};
use victory_shader::native::NativeProgram;
use victory_shader::rt_sites::cut::{self, Cut, Op, STRUCTURE_MARK};
use victory_shader::rt_tables::{self, Tmin};
use victory_shader::{io, rt_sites};


use super::{Scene, T_MAX, T_MIN, TLAS};
use crate::emitter::TEST_CUT;
use crate::emitter::archdiff::fake::{Mem, Side};
use crate::emitter::archdiff::native::{CODE_BASE, Flow, Native};
use crate::emitter::archdiff::run::{GUARD_HEADER, Setup, setup, texel};
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::rayq::RayTriangle;
use crate::emitter::sim::{self, Val};

#[path = "tests_rt_listed_console.rs"]
mod console_side;
#[path = "tests_rt_listed_run.rs"]
mod run;
#[path = "tests_rt_listed_whole.rs"]
mod whole;
use console_side::*;

const CELL: u64 = 0x33_0000_0000;
const OUT: u64 = 0x34_0000_0000;
const UNREACHED: &str = "no seed reaches E";
const ZERO: u32 = 1 << 31;
/// A tag's reciprocal: walks take `1 / direction` before E.
const RECIPROCAL: u32 = 1 << 30;
const ARRIVED: u32 = 0x1234_5678;
const ELSEWHERE: &str = "the translated lane did not come to E";
const S_ENDPGM: u32 = 0xbf81_0000;
const EXEC_ONE: u32 = 0xbefe_0381;

struct Program {
    name: String,
    native: NativeProgram,
    ir: ir::Program,
    io: io::Io,
    list: Vec<Instruction>,
    cut: Cut,
    walks: Vec<rt_tables::Walk>,
}

/// Registers, masks and memories as the console leaves them at E of one walk.
struct AtEntry {
    setup: Setup,
    #[allow(dead_code)]
    wave: Wave,
    /// The root table's address the view was read through.
    table: u64,
    /// [`follow`]'s tag of each VGPR at E.
    tags: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Compared {
    reg: u8,
    /// `None`: a loaded field.
    meaning: Option<rt_sites::Meaning>,
    word: Option<cut::Word>,
}

struct Module {
    module: Vec<u8>,
    registers: Vec<(Reg, u32)>,
}

/// The cut program up to `end`, then the compared registers stored. The ray
/// registers are set by moves over the walk's first (dead) words, so both
/// sides walk the scene's ray from the state the prefix leaves.
fn translate(p: &Program, k: usize, ray: &[(u8, u32)], end: usize, compared: &[Compared]) -> Result<Module, String> {
    let w = &p.walks[k];
    let entry = w.entry as usize;
    // The whole program stays: a walk can be reached through blocks laid out
    // after it. A lane that comes to `end` having come through E leaves for the
    // stores, past the program; any other pass goes on, as the console's run
    // does. (The test of the arrival mark takes VCC, which no walk leaves
    // anything in that is read after X.)
    let mut code = p.cut.code.clone();
    let branch = |from: usize, to: usize| 0xbf82_0000 | ((to as i64 - from as i64 - 4) / 4) as u32 & 0xffff;
    let list = gfx10::decode(&code).map_err(|e| e.to_string())?;
    let at_end = list.iter().find(|i| i.offset == end).ok_or("no instruction at the compare point")?;
    let size = 4 * at_end.words.len();
    let mut moved = code[end..end + size].to_vec();
    let tramp = code.len();
    let kept = tramp + 16;
    if at_end.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch") {
        let target = end as i64 + 4 + 4 * i64::from(at_end.words[0] as u16 as i16);
        let word = at_end.words[0] & 0xffff_0000 | branch(kept, target as usize) & 0xffff;
        moved.copy_from_slice(&word.to_le_bytes());
    }
    let stores = kept + size + 4;
    code[end..end + 4].copy_from_slice(&branch(end, tramp).to_le_bytes());
    // v_cmp_eq_u32 vcc, ARRIVED, v[mark]; s_cbranch_vccz over the leave.
    for word in [0x7d84_00ff | u32::from(p.native.vgprs + 2) << 9, ARRIVED, 0xbf86_0001] {
        code.extend(word.to_le_bytes());
    }
    code.extend(branch(tramp + 12, stores).to_le_bytes());
    code.extend(moved);
    code.extend(branch(kept + size, end + size).to_le_bytes());
    let mut word = |w: u32| code.extend(w.to_le_bytes());
    word(EXEC_ONE);
    // The cut's temporary is v[vgprs], the address's low half (a store is only
    // taken through an address something in the program writes): set it again.
    let low = u32::from(p.native.vgprs);
    // v_or_b32 of one register with itself: a move would be followed back to
    // the input, which is no address the translator takes.
    word(0x1c << 25 | low << 17 | (low + 3) << 9 | (256 + low + 3));
    let address = u32::from(p.native.vgprs);
    for (n, c) in compared.iter().enumerate() {
        word(0xdc70_8000 | (4 * n as u32));
        word(0x007d_0000 | u32::from(c.reg) << 8 | address);
    }
    word(0xdc70_8000 | (4 * compared.len() as u32));
    word(0x007d_0000 | u32::from(p.native.vgprs + 2) << 8 | address);
    word(S_ENDPGM);
    // The ray is set on the way into E: a branch out to the moves, which end
    // with E's own first word (the head's save of EXEC) and a branch back. A last
    // move says the lane came to E.
    let out = code.len();
    let first = u32::from_le_bytes(code[entry..entry + 4].try_into().expect("a word"));
    code[entry..entry + 4].copy_from_slice(&branch(entry, out).to_le_bytes());
    for &(reg, value) in ray.iter().chain(&[(p.native.vgprs as u8 + 2, ARRIVED)]) {
        code.extend((0x7E00_0000 | u32::from(reg) << 17 | 0x01 << 9 | 255).to_le_bytes());
        code.extend(value.to_le_bytes());
    }
    code.extend(first.to_le_bytes());
    let back = code.len();
    code.extend(branch(back, entry + 4).to_le_bytes());
    let small = NativeProgram { vgprs: p.native.vgprs + 4, code, ..p.native.clone() };
    let shifted = Cut {
        code: small.code.clone(),
        ops: p.cut.ops.iter().filter(|o| *o.0 != end).map(|(&at, op)| (at, op.clone())).collect(),
        bodies: p.cut.bodies.clone(),
        ..Cut::default()
    };
    TEST_CUT.with(|c| *c.borrow_mut() = Some(Arc::new(shifted)));
    let translated = std::panic::catch_unwind(|| crate::driver::translate_with_registers(&small));
    TEST_CUT.with(|c| *c.borrow_mut() = None);
    let (module, registers) = translated.map_err(|_| "translate: panic")?.map_err(|e| format!("translate: {e}"))?;
    Ok(Module { module, registers })
}

struct Simulated {
    mem: Mem,
    block: Vec<u64>,
    presets: BTreeMap<u32, u32>,
    triangles: Vec<RayTriangle>,
}

impl Hooks for Simulated {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.block.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.mem.read(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.mem.write(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
    fn texel(&mut self, _op: u32, channel: u32) -> Option<f32> {
        Some(texel()[channel as usize % 4])
    }
    fn step_limit(&self) -> u64 {
        60_000_000
    }
    fn preset(&self, variable: u32) -> Option<Val> {
        self.presets.get(&variable).map(|&v| Val::Int(v))
    }
    fn ray_scene(&mut self, address: u64) -> Option<Vec<RayTriangle>> {
        (address == TLAS).then(|| self.triangles.clone())
    }
}

/// The translated module's values with the structure's triangles given in the
/// scene's order or `reversed`.
#[allow(clippy::too_many_arguments)]
fn translated(p: &Program, m: &Module, setup: &Setup, table: u64, scene: &Scene, seed: u64, count: usize, reversed: bool) -> Result<Vec<u32>, String> {
    let start = &setup.wave;
    let presets = m
        .registers
        .iter()
        .filter_map(|&(reg, id)| {
            let value = match reg {
                Reg::S(r) if r < 106 => start.sgpr[usize::from(r)],
                Reg::V(r) if u16::from(r) == p.native.vgprs || u16::from(r) == p.native.vgprs + 3 => OUT as u32,
                Reg::V(r) if u16::from(r) == p.native.vgprs + 1 => (OUT >> 32) as u32,
                Reg::V(r) => start.vgpr[usize::from(r)][0],
                _ => return None,
            };
            Some((id, value))
        })
        .collect();
    let mut block = setup.block.clone();
    block[62] = GUARD_HEADER;
    let mut mem = memory(p, setup, scene, seed, Side::Stamped);
    for w in &p.walks {
        let slot = table + u64::from(w.view_offset);
        for (i, word) in [TLAS as u32, (TLAS >> 32) as u32].into_iter().enumerate() {
            mem.poke(slot + 4 * i as u64, 4, u64::from(word));
        }
        for (i, word) in [STRUCTURE_MARK, CELL as u32, (CELL >> 32) as u32, 0].into_iter().enumerate() {
            mem.poke(slot + 12 + 4 * i as u64, 4, u64::from(word));
        }
    }
    mem.poke(CELL, 8, TLAS);
    mem.install_guard(GUARD_HEADER);
    for n in 0..=count as u64 {
        mem.poke(OUT + 4 * n, 4, 0xdead_beef);
    }
    let mut triangles = scene.ray_triangles();
    if reversed {
        triangles.reverse();
    }
    let mut hooks = Simulated { mem, block, presets, triangles };
    let vec3 = |a: [u32; 3]| Val::Comp(a.iter().map(|x| Val::Int(*x)).collect());
    let builtins =
        [(41, Val::Int(0)), (29, Val::Int(0)), (26, vec3(setup.group)), (27, vec3(setup.local))];
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sim::run_hooked(&m.module, &builtins, &mut hooks);
    }));
    ran.map_err(|e| {
        let text = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("sim: {}", text.unwrap_or_default())
    })?;
    if hooks.mem.read(OUT + 4 * count as u64, 4) as u32 != ARRIVED {
        return Err(ELSEWHERE.into());
    }
    Ok((0..count as u64).map(|n| hooks.mem.read(OUT + 4 * n, 4) as u32).collect())
}

/// Where walk `k`'s registers are compared: X, then past each field load after it.
fn points(p: &Program, k: usize) -> Result<Vec<(usize, Vec<Compared>)>, String> {
    let w = &p.walks[k];
    let (entry, exit) = (w.entry as usize, w.exit as usize);
    let cut_ir = ir::build(&p.cut.code, false, p.native.vgprs).map_err(|e| e.to_string())?;
    let writes: HashMap<usize, Reg> = cut_ir
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| Some((i.machine.offset, i.writes.first()?.0)))
        .collect();
    let written = |at: usize| match writes.get(&at) {
        Some(&Reg::V(v)) => Ok(v),
        other => Err(format!("{other:?} written at {at:#x}")),
    };
    let mut outputs = Vec::new();
    for (&at, op) in p.cut.ops.range(entry..exit) {
        let Op::Output(m) = *op else { continue };
        outputs.push(Compared { reg: written(at)?, meaning: Some(m), word: None });
    }
    let mut points = vec![(exit, outputs)];
    for &(at, _) in w.site.loads {
        let Some(&Op::Committed(word)) = p.cut.ops.get(&at) else { return Err(format!("no load op at {at:#x}")) };
        if word == cut::Word::Zero {
            continue;
        }
        let size = 4 * p.list.iter().find(|i| i.offset == at).ok_or("no load")?.words.len();
        points.push((at + size, vec![Compared { reg: written(at)?, meaning: None, word: Some(word) }]));
    }
    Ok(points)
}
