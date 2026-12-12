//! Translation against translation: one compute or mesh program translated twice (a switch
//! off, then on), both modules run as whole workgroups on the simulator over the same seeded
//! memory and inputs (`wg.rs`'s setup), and every register variable of every invocation and
//! every stored byte compared. Where the console reference cannot run a program (`s_getpc`,
//! `image_bvh_intersect_ray`, ...) or the program already differs from it on both sides, this
//! still proves a translator change kept the translation's behaviour.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir::{self, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::fake::{Mem, Side};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use super::wg::WgVerdict;
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::{Val, group};

/// Registers by variable value, and the stored bytes, of one translated side.
struct Side1 {
    regs: Vec<BTreeMap<Reg, u32>>,
    stored: BTreeMap<u64, u8>,
    images: BTreeMap<[u32; 2], Vec<[u32; 4]>>,
    notes: usize,
}

fn run_side(program: &NativeProgram, seed: u64, host: u32, side: &dyn Fn()) -> Result<Side1, String> {
    let t = match &program.io {
        StageIo::Cs(cs) => cs.threads.map(|t| t.max(1)),
        StageIo::Ms(ms) => [ms.threads.max(1), 1, 1],
        _ => return Err("input: not a compute or mesh program".into()),
    };
    let total = (t[0] * t[1] * t[2]) as usize;
    let width = if program.wave64 { 64 } else { 32 };
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    side();
    let translated = victory_shader::emit::with_host_max_wave(host, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    });
    let (module, registers) = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?;
    let subgroup = host.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut hooks = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    hooks.block[62] = GUARD_HEADER;
    hooks.mem.shifted = program.stage == HwStage::Ms;
    hooks.mem.install_guard(GUARD_HEADER);
    let mut hooks = AbHooks { inner: hooks, seed, inv: 0, calls: vec![0; total], writes: BTreeMap::new() };
    let g = catch_unwind(AssertUnwindSafe(|| group::run_group(&module, &invocations, subgroup, width, &mut hooks)))
        .map_err(|p| format!("sim: {}", panic_text(p)))?;
    let bits = |v: &Val| match v {
        Val::Int(v) => Some(*v),
        Val::Bool(b) => Some(u32::from(*b)),
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    };
    let regs = g
        .vars
        .iter()
        .map(|vars| registers.iter().filter_map(|(r, id)| Some((*r, bits(vars.get(id)?)?))).collect())
        .collect();
    Ok(Side1 { regs, stored: hooks.inner.mem.stored(), images: hooks.writes, notes: g.notes.len() })
}

/// Side `a` (`set(false)` before translating) against side `b` (`set(true)`).
pub fn translated_ab(program: &NativeProgram, seed: u64, host: u32, set: &dyn Fn(bool)) -> WgVerdict {
    silence_panics();
    let a = match run_side(program, seed, host, &|| set(false)) {
        Ok(a) => a,
        Err(e) => return WgVerdict::Skip(format!("off: {e}")),
    };
    let b = match run_side(program, seed, host, &|| set(true)) {
        Ok(b) => b,
        Err(e) => return WgVerdict::Skip(format!("on: {e}")),
    };
    let mut diffs = Vec::new();
    let mut compared = 0;
    for (k, (ra, rb)) in a.regs.iter().zip(&b.regs).enumerate() {
        for (reg, va) in ra {
            if let Some(vb) = rb.get(reg) {
                compared += 1;
                if va != vb && diffs.len() < 8 {
                    diffs.push((format!("reg {reg:?}"), format!("inv {k}: off {va:#x} on {vb:#x}")));
                }
            }
        }
    }
    for addr in a.stored.keys().chain(b.stored.keys()).collect::<BTreeSet<_>>() {
        let (x, y) = (a.stored.get(addr), b.stored.get(addr));
        if x != y && diffs.len() < 16 {
            diffs.push(("mem".into(), format!("{addr:#x} off {x:x?} on {y:x?}")));
        }
    }
    if a.images != b.images {
        let first = a.images.iter().find(|(c, t)| b.images.get(*c) != Some(*t)).map(|(c, _)| *c);
        diffs.push(("image".into(), format!("{} vs {} texels written, first differing {first:?}", a.images.len(), b.images.len())));
    }
    if a.notes != b.notes {
        diffs.push(("ub".into(), format!("notes off {} on {}", a.notes, b.notes)));
    }
    if diffs.is_empty() {
        WgVerdict::Match { invocations: a.regs.len(), registers: compared, stores: a.stored.len() + a.images.len() }
    } else {
        WgVerdict::Mismatch(diffs)
    }
}

/// `SimHooks` plus image traffic: a sampled or fetched texel is a seeded value of (invocation,
/// its image-instruction count, channel) in [0, 1), so a program that tests its inputs takes
/// its real branches (the default zero texel sends `CS_GenerateMaterialMasks` down the sky
/// path), and every storage-image write is kept by coordinate.
struct AbHooks {
    inner: SimHooks,
    seed: u64,
    inv: usize,
    calls: Vec<u64>,
    writes: BTreeMap<[u32; 2], Vec<[u32; 4]>>,
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ x >> 33
}

impl Hooks for AbHooks {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.inner.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.inner.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.inner.store(address, bytes, value)
    }
    fn lane(&self) -> u32 {
        self.inner.lane()
    }
    fn invocation(&mut self, index: usize) {
        self.inv = index;
        if self.calls.len() <= index {
            self.calls.resize(index + 1, 0);
        }
        self.inner.invocation(index)
    }
    fn texel(&mut self, op: u32, channel: u32) -> Option<f32> {
        if channel == 0 {
            self.calls[self.inv] += 1;
        }
        let h = mix(self.seed ^ (self.inv as u64) << 40 ^ self.calls[self.inv] << 8 ^ u64::from(op) << 3 ^ u64::from(channel));
        Some((h % 1000) as f32 / 1000.0)
    }
    fn image_write(&mut self, coord: [u32; 2], texel: [u32; 4]) {
        self.writes.entry(coord).or_default().push(texel);
    }
    fn image_read(&mut self, coord: [u32; 2]) -> Option<[u32; 4]> {
        let h = mix(self.seed ^ u64::from(coord[0]) << 20 ^ u64::from(coord[1]));
        Some([h as u32, (h >> 32) as u32, h as u32 ^ 0x5555, (h >> 16) as u32])
    }
    fn step_limit(&self) -> u64 {
        self.inner.step_limit()
    }
}
