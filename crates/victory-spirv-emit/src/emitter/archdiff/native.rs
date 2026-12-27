//! The reference side: native GFX10 run on `victory-isa-ref`.
//!
//! Decoding is `victory_shader::gfx10`'s (the encoding is a fact, shared);
//! what an instruction *does* is `victory_isa_ref::run_one`, or, for control
//! flow, EXEC handling and memory, the few rules written out here from the
//! manual. One lane executes (EXEC is that lane's bit alone, the shape the
//! one-invocation simulator has); an instruction neither knows is a counted
//! skip, never a guess.

use std::collections::{BTreeMap, HashMap};

use victory_isa_ref::{Op, Operands, Wave, run_one, run_wave};
use victory_isa_ref::{Dest, WAVE_LANES};
use victory_shader::gfx10::{Fields, Instruction, NULL, Operand, Valu};

use super::fake::Mem;
use super::native_dpp::{finish, float_clamp};
use super::pixel_ref;
use super::native_src::{is_wide, sdwa_pick, sdwa_put};

/// Which register a write lands in, for triage.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Key {
    S(u8),
    V(u8),
    Scc,
    /// One lane of a VGPR, written by `v_writelane_b32` (a spilled SGPR): taint and mask marks only.
    Lane(u8, u8),
}

/// What a finished native run leaves.
pub struct Done {
    pub wave: Wave,
    /// The mnemonic that last wrote each register.
    pub writer: BTreeMap<Key, &'static str>,
    pub steps: usize,
    pub taint: std::collections::BTreeSet<Key>,
    /// Position exports (`exp pos0..3`) of the lane, in order: target and the enabled channels.
    pub exports: Vec<(u8, [Option<u32>; 4])>,
}

pub struct Native<'a> {
    pub wave: Wave,
    pub wave64: bool,
    pub lane: usize,
    pub mem: &'a mut Mem,
    pub writer: BTreeMap<Key, &'static str>,
    pub(super) now: &'static str,
    pub(super) lds: Vec<u8>,
    /// Registers holding descriptor words (or values computed from them): the
    /// stamped form the translator holds differs by design, so they are not compared.
    pub taint: std::collections::BTreeSet<Key>,
    /// Whether the register writes of the instruction now running are tainted.
    pub(super) tainting: bool,
    /// Exports `(lane, target, channels)`: positions 12..=15 and (whole-wave runs) primitives 20.
    pub(super) exports: Vec<(usize, u8, [Option<u32>; 4])>,
    /// Whole-wave execution: every lane of EXEC runs, cross-lane operations are the wave's.
    pub full: bool,
    /// `m0` at the last `s_sendmsg GS_ALLOC_REQ`.
    pub sent: Option<u32>,
    /// Whole-wave runs: registers holding lane masks (not compared; a mask is the
    /// translator's control flow), apart from the descriptor taint.
    pub mask_keys: std::collections::BTreeSet<Key>,
    pub(super) masking: bool,
    /// EXEC when each register was last written: a scalar written while a lane is off
    /// is, by design, not that lane's value in the translation (it skips the region).
    pub written_exec: BTreeMap<Key, u64>,
    /// Whether `HW_REG_MODE[3:2]` is 3 (round 16-bit floats toward zero, matching `round16.rs`).
    pub(super) round_rtz: bool,
}

/// Where the native model places the program's own code for `s_getpc_b64`.
pub const CODE_BASE: u64 = 0x5c00_0000_0000;

const IGNORED: &[&str] = &[
    "s_nop", "s_waitcnt", "s_waitcnt_vmcnt", "s_waitcnt_vscnt", "s_waitcnt_lgkmcnt",
    "s_waitcnt_expcnt", "s_inst_prefetch", "v_nop", "s_setprio", "s_clause", "s_barrier",
    "s_setreg_imm32_b32", "s_denorm_mode", "s_round_mode", "s_code_end", "s_icache_inv",
    "s_dcache_inv", "s_gl1_inv", "buffer_gl0_inv", "buffer_gl1_inv", "s_waitcnt_depctr",
    "s_delay_alu", "s_ttracedata", "s_sleep",
    // Mesh (NGG) exports and message: outputs are not simulated, registers before them are.
    "exp", "s_sendmsg",
];

/// Where one instruction leaves a wave.
pub enum Flow {
    Next(usize),
    /// `s_barrier` (only a whole-workgroup run waits at it).
    Barrier(usize),
    End,
}

pub fn run(
    list: &[Instruction],
    wave64: bool,
    wave: Wave,
    lane: usize,
    mem: &mut Mem,
    max_steps: usize,
    taint: std::collections::BTreeSet<Key>,
) -> Result<Done, String> {
    let at: HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut n = Native::new(wave, wave64, lane, mem, taint);
    // `ARCHDIFF_FULL=1`: whole-wave semantics (DPP, readlane) for the one lane that has EXEC, so a
    // wave reduction of a pixel shader runs (the other lanes hold the identity it fills in).
    n.full = std::env::var_os("ARCHDIFF_FULL").is_some();
    let mut pc = 0usize;
    let mut steps = 0;
    let mut hits = vec![0u32; list.len()];
    loop {
        steps += 1;
        if steps > max_steps {
            // The hottest backward branch names the loop that did not end.
            let (k, _) = (0..list.len())
                .filter(|&k| list[k].name().is_some_and(|x| x.starts_with("s_cbranch") || x == "s_branch"))
                .map(|k| (k, hits[k]))
                .max_by_key(|x| x.1)
                .unwrap_or((pc, 0));
            if std::env::var_os("ARCHDIFF_BOUND_WHERE").is_some() {
                eprintln!("bound: hottest branch at {:#x} ({}x)", list[k].offset, hits[k]);
            }
            return Err("bound: the native program does not stop".into());
        }
        hits[pc] += 1;
        pc = match n.step(list, &at, pc)? {
            Flow::Next(p) | Flow::Barrier(p) => p,
            Flow::End => {
                let exports = n.exports.iter().filter(|e| (12..=15).contains(&e.1)).map(|e| (e.1, e.2)).collect();
                return Ok(Done { wave: n.wave, writer: n.writer, steps, taint: n.taint, exports });
            }
        };
    }
}

impl<'a> Native<'a> {
    pub fn new(wave: Wave, wave64: bool, lane: usize, mem: &'a mut Mem, taint: std::collections::BTreeSet<Key>) -> Self {
        Native {
            wave,
            wave64,
            lane,
            mem,
            writer: BTreeMap::new(),
            now: "",
            lds: vec![0; 0x10000],
            taint,
            tainting: false,
            exports: Vec::new(),
            full: false,
            sent: None,
            mask_keys: std::collections::BTreeSet::new(),
            masking: false,
            written_exec: BTreeMap::new(),
            round_rtz: false,
        }
    }

    /// Runs the instruction at `pc` of `list` (`at`: offset -> index).
    pub fn step(&mut self, list: &[Instruction], at: &HashMap<usize, usize>, pc: usize) -> Result<Flow, String> {
        let n = self;
        let inst = list.get(pc).ok_or("ref: ran off the code")?;
        let name = inst.name().ok_or("ref: unknown opcode")?;
        n.now = name;
        n.tainting = false;
        n.masking = false;
        let fields = inst.fields(n.wave64);
        let next = inst.offset + 4 * inst.words.len();
        let mut target = None;
        if name == "s_endpgm" {
            return Ok(Flow::End);
        } else if name == "s_barrier" && n.full {
            return Ok(Flow::Barrier(pc + 1));
        } else if name == "s_sendmsg" && n.full {
            n.message(&fields);
        } else if matches!(name, "s_getpc_b64" | "s_setpc_b64" | "s_swappc_b64") {
            // Addresses with the code at `CODE_BASE` (`wg.rs` pokes it there), so the constant
            // table the compiler appends is readable and a computed jump lands (`native_exec.rs`).
            target = n.pc_op(name, &fields, next)?;
        } else if matches!(name, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64") {
            // VOP3 64-bit shifts (`victory-isa-ref` has none): src1 shifted by src0 & 63.
            let Fields::Valu(v) = &fields else { return Err(format!("ref: {name} form")) };
            let (Some(d), [s0, s1]) = (v.dst, v.src.as_slice()) else { return Err(format!("ref: {name} form")) };
            if v.neg != 0 || v.abs != 0 || v.omod != 0 || v.clamp || v.dpp.is_some() || v.sdwa.is_some() {
                return Err(format!("ref: modifier on {name}"));
            }
            n.per_lane(|n| {
                let (k, x) = (n.read(s0)? & 63, n.read64(s1)?);
                let r = match name {
                    "v_lshlrev_b64" => x << k,
                    "v_lshrrev_b64" => x >> k,
                    _ => ((x as i64) >> k) as u64,
                };
                n.write64(&d, r)
            })?;
        } else if name == "exp" {
            n.per_lane(|n| if pixel_ref::on() { n.pixel_export(&fields) } else { n.record_export(&fields) })?;
        } else if name.starts_with("v_interp_") && pixel_ref::on() {
            n.per_lane(|n| n.interpolate(name, &fields))?;
        } else if matches!(name, "s_round_mode" | "s_setreg_imm32_b32" | "s_setreg_b32") {
            if let Some(rtz) = pixel_ref::mode16_rtz(name, &fields) {
                n.round_rtz = rtz;
            }
        } else if IGNORED.contains(&name) {
        } else if name == "s_branch" || name.starts_with("s_cbranch_") {
            let Fields::Sopp { imm } = fields else { return Err("ref: branch fields".into()) };
            let mine = if n.full { n.wave.exec } else { n.wave.exec >> n.lane & 1 };
            let taken = match name {
                "s_branch" => true,
                "s_cbranch_scc0" => !n.wave.scc,
                "s_cbranch_scc1" => n.wave.scc,
                "s_cbranch_vccz" => n.wave.vcc == 0,
                "s_cbranch_vccnz" => n.wave.vcc != 0,
                // One lane: the branch follows it (the other lanes hold nothing seeded).
                "s_cbranch_execz" => mine == 0,
                "s_cbranch_execnz" => mine != 0,
                other => return Err(format!("ref: {other}")),
            };
            if taken {
                target = Some((next as i64 + 4 * i64::from(imm as i16)) as usize);
            }
        } else if !n.opaque_any(name, &fields)?
            && !n.counts(name, &fields)? && !n.mad64(name, &fields)?
            && !n.special(name, &fields)?
            && !n.wave_op(name, &fields)?
            && !n.memory_any(name, &fields)?
        {
            n.alu(name, &fields)?;
        }
        Ok(Flow::Next(match target {
            Some(t) => *at.get(&t).ok_or("ref: branch into an instruction")?,
            None => pc + 1,
        }))
    }
}

fn pairs(wave64: bool) -> u32 {
    if wave64 { 2 } else { 1 }
}

impl Native<'_> {
    pub(super) fn mask_all(&self) -> u64 {
        if self.wave64 { u64::MAX } else { u64::from(u32::MAX) }
    }

    pub(super) fn taint_key(&mut self, key: Key) {
        if self.masking {
            self.mask_keys.insert(key);
        } else {
            self.mask_keys.remove(&key);
        }
        if self.tainting {
            self.taint.insert(key);
        } else {
            self.taint.remove(&key);
        }
    }

    /// Whether an operand reads a tainted register.
    pub(super) fn tainted(&self, op: &Operand) -> bool {
        match *op {
            // A lane mask (VCC, EXEC) is the wave's, not a register of this lane: the
            // translator keeps it as control flow and ballots.
            Operand::Scalar { code: 106 | 107 | 126 | 127, .. } => !self.full,
            Operand::Scalar { code, dwords } if code <= 105 || (108..=123).contains(&code) => {
                (0..dwords.max(1)).any(|k| self.taint.contains(&Key::S(code + k)))
            }
            Operand::Vector { reg, dwords } => {
                (0..dwords.max(1)).any(|k| self.taint.contains(&Key::V(reg + k)) || self.taint.contains(&Key::Lane(reg + k, self.lane as u8)))
            }
            _ => false,
        }
    }

    pub(super) fn set_writer(&mut self, key: Key) {
        let now = self.now;
        self.written_exec.insert(key, self.wave.exec);
        self.writer.insert(key, now);
    }

    /// One 32-bit read of an operand at the executing lane.
    pub(super) fn read(&self, op: &Operand) -> Result<u32, String> {
        Ok(match *op {
            Operand::Scalar { code, .. } => match code {
                // 108..=123: the trap registers, which a cut walk borrows.
                0..=105 | 108..=123 => self.wave.sgpr[code as usize],
                106 => self.wave.vcc as u32,
                107 => (self.wave.vcc >> 32) as u32,
                124 => self.wave.sgpr[124],
                NULL => 0,
                126 => self.wave.exec as u32,
                127 => (self.wave.exec >> 32) as u32,
                other => return Err(format!("ref: scalar operand {other}")),
            },
            Operand::Vector { reg, .. } => self.wave.vgpr[reg as usize][self.lane],
            Operand::Literal(v) => v,
            Operand::Const(c) => match c {
                128 => 0,
                129..=192 => u32::from(c) - 128,
                193..=208 => (-(i32::from(c) - 192)) as u32,
                240 => 0.5f32.to_bits(),
                241 => (-0.5f32).to_bits(),
                242 => 1.0f32.to_bits(),
                243 => (-1.0f32).to_bits(),
                244 => 2.0f32.to_bits(),
                245 => (-2.0f32).to_bits(),
                246 => 4.0f32.to_bits(),
                247 => (-4.0f32).to_bits(),
                248 => 0.159_154_94f32.to_bits(),
                251 => u32::from(self.wave.vcc == 0),
                252 => u32::from(self.wave.exec == 0),
                253 => u32::from(self.wave.scc),
                other => return Err(format!("ref: constant operand {other}")),
            },
            Operand::Attr { .. } => return Err("ref: interpolation operand".into()),
        })
    }

    /// A 64-bit read: a pair of registers, or a constant extended as the
    /// manual says (inline integers sign-extend, a literal zero-extends).
    pub(super) fn read64(&self, op: &Operand) -> Result<u64, String> {
        Ok(match *op {
            Operand::Scalar { code: 106, .. } => self.wave.vcc,
            Operand::Scalar { code: 126, .. } => self.wave.exec,
            Operand::Scalar { code, dwords: 2 } if code <= 104 || (108..=122).contains(&code) => {
                u64::from(self.wave.sgpr[code as usize])
                    | u64::from(self.wave.sgpr[code as usize + 1]) << 32
            }
            Operand::Vector { reg, dwords: 2 } => {
                u64::from(self.wave.vgpr[reg as usize][self.lane])
                    | u64::from(self.wave.vgpr[reg as usize + 1][self.lane]) << 32
            }
            Operand::Const(c @ (128..=208)) => i64::from(self.read(&Operand::Const(c))? as i32) as u64,
            Operand::Literal(v) => u64::from(v),
            _ => u64::from(self.read(op)?),
        })
    }

    pub(super) fn write32(&mut self, op: &Operand, v: u32) -> Result<(), String> {
        match *op {
            Operand::Scalar { code, .. } => match code {
                0..=105 | 108..=123 => {
                    self.wave.sgpr[code as usize] = v;
                    self.set_writer(Key::S(code));
                    self.taint_key(Key::S(code));
                }
                106 => self.wave.vcc = (self.wave.vcc & !0xffff_ffff) | u64::from(v),
                107 => self.wave.vcc = (self.wave.vcc & 0xffff_ffff) | u64::from(v) << 32,
                124 => self.wave.sgpr[124] = v,
                NULL => {}
                126 => self.wave.exec = (self.wave.exec & !0xffff_ffff) | u64::from(v),
                127 => self.wave.exec = (self.wave.exec & 0xffff_ffff) | u64::from(v) << 32,
                other => return Err(format!("ref: write scalar {other}")),
            },
            Operand::Vector { reg, .. } => {
                self.wave.vgpr[reg as usize][self.lane] = v;
                self.set_writer(Key::V(reg));
                self.taint_key(Key::V(reg));
                let slot = Key::Lane(reg, self.lane as u8);
                self.taint.remove(&slot);
                self.mask_keys.remove(&slot);
            }
            _ => return Err("ref: write to a non-register".into()),
        }
        Ok(())
    }

    pub(super) fn write64(&mut self, op: &Operand, v: u64) -> Result<(), String> {
        match *op {
            Operand::Scalar { code: 106, .. } => self.wave.vcc = v & self.mask_all(),
            Operand::Scalar { code: 126, .. } => self.wave.exec = v & self.mask_all(),
            Operand::Scalar { code, .. } if code <= 104 || (108..=122).contains(&code) => {
                self.write32(&Operand::Scalar { code, dwords: 1 }, v as u32)?;
                self.write32(&Operand::Scalar { code: code + 1, dwords: 1 }, (v >> 32) as u32)?;
            }
            Operand::Vector { reg, .. } => {
                self.write32(&Operand::Vector { reg, dwords: 1 }, v as u32)?;
                self.write32(&Operand::Vector { reg: reg + 1, dwords: 1 }, (v >> 32) as u32)?;
            }
            _ => return Err("ref: 64-bit write to a non-register".into()),
        }
        Ok(())
    }

    /// A lane-mask destination: one dword in wave32, a pair in wave64.
    pub(super) fn write_mask(&mut self, op: &Operand, m: u64) -> Result<(), String> {
        self.tainting = true;
        if self.full {
            (self.tainting, self.masking) = (false, true);
        }
        let m = m & self.mask_all();
        if self.wave64 {
            self.write64(op, m)
        } else {
            self.write32(op, m as u32)
        }
    }

    fn read_mask(&self, op: &Operand) -> Result<u64, String> {
        if self.wave64 { self.read64(op) } else { Ok(u64::from(self.read(op)?)) }
    }

    fn alu(&mut self, name: &'static str, f: &Fields) -> Result<(), String> {
        let alias = match name {
            "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" => Some(Op::VFmaF32),
            "v_add_co_ci_u32" => Some(Op::VAddcU32),
            "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => Some(Op::VSubbU32),
            _ => None,
        };
        let op = if alias.is_some() { alias } else { Op::from_name(name) }
            .ok_or_else(|| format!("ref: no semantics for {name}"))?;
        let info = op.info();
        let (dst, srcs, valu, imm): (Option<Operand>, Vec<Operand>, Option<&Valu>, u32) = match f {
            Fields::Sop { dst, src, imm } => {
                let mut s = src.clone();
                if imm.is_some() && s.is_empty() {
                    s.extend(*dst);
                }
                (*dst, s, None, imm.map_or(0, |i| u32::from(i)))
            }
            Fields::Valu(v) => {
                if v.opsel != 0 && name.contains("16") && !name.starts_with("v_permlane") && !name.starts_with("v_pk_") {
                    return Err(format!("ref: modifier (opsel) on {name}"));
                }
                if v.clamp && !float_clamp(name) && !name.starts_with("v_pk_") {
                    return Err(format!("ref: clamp (saturation) on {name}"));
                }
                if v.dpp.is_some() && info.dest != Dest::Vgpr {
                    return Err(format!("ref: dpp on {name}, which writes a mask"));
                }
                // An SDWA compare: the selects below pick the sources, the decoder names the
                // mask (VCC unless `sd` gives an SGPR pair; `v_cmpx` writes EXEC only on GFX10).
                if !self.full && (name.contains("readlane") || name.starts_with("v_permlane")) && name != "v_readfirstlane_b32" {
                    return Err("ref: single-lane model has no readlane".into());
                }
                (v.dst, v.src.clone(), Some(v), 0)
            }
            _ => return Err(format!("ref: encoding of {name}")),
        };
        // `v_fmac_f32` accumulates into its destination: the fma's third source.
        let mut srcs = srcs;
        match name {
            "v_fmac_f32" => {
                srcs.truncate(2);
                srcs.extend(dst);
            }
            // `D = S0 * S1 + K` and `D = S0 * K + S1`; the decoder keeps the literal
            // in operand order.
            "v_fmaak_f32" | "v_fmamk_f32" if srcs.len() == 3 => {}
            _ => {}
        }
        // A read-modify-write scalar (`s_bitset*`) names its destination first.
        if srcs.len() + 1 == info.sources as usize && dst.is_some() && matches!(f, Fields::Sop { .. }) {
            srcs.insert(0, dst.expect("checked"));
        }
        let mut used = (info.sources as usize).min(3);
        if name == "v_readfirstlane_b32" {
            used = 1;
        }
        if srcs.len() < used {
            return Err(format!("ref: {name} operand shape"));
        }
        let mut sources = Vec::new();
        let mut dpp_writes = u64::MAX;
        let packed = name.starts_with("v_pk_");
        for (k, s) in srcs.iter().take(used).enumerate() {
            let mut one = if packed && name.ends_with("f16") && matches!(s, Operand::Const(_)) {
                victory_isa_ref::Source::of(self.read16(s)?)
            } else {
                self.source(s, is_wide(s, name, k))?
            };
            if name == "v_readfirstlane_b32" && !self.full {
                // One lane is modelled; the first active lane of a wave-uniform value holds the same.
                one.lanes = [one.scalar; WAVE_LANES];
            }
            if let Some(sd) = valu.and_then(|v| v.sdwa).filter(|_| k < 2) {
                let (sel, sext) = (sd.src_sel[k], sd.sext >> k & 1 != 0);
                one.scalar = sdwa_pick(one.scalar, sel, sext);
                one.lanes = one.lanes.map(|w| sdwa_pick(w, sel, sext));
            }
            if let (0, Some(d)) = (k, valu.and_then(|v| v.dpp)) {
                (one, dpp_writes) = self.dpp_source(&one, d)?;
            }
            if let Some(v) = valu.filter(|_| !packed) {
                one = self.modify(one, v, k, name)?;
            }
            sources.push(one);
        }
        if let (true, Some(v)) = (packed, valu) {
            self.packed_halves(&mut sources, v, name)?;
        }
        // The VOP3 output stage is omod, then clamp: the oracle's clamp runs only when no omod follows.
        let late_clamp = valu.is_some_and(|v| v.clamp && v.omod != 0 && name.contains("f32"));
        if name == "v_subrev_co_ci_u32" { sources.swap(0, 1) } // `S1 - S0 - carry`, modifiers kept
        let mask_in = match (valu, srcs.get(used)) {
            (Some(_), Some(m)) => self.read_mask(m)?,
            _ => self.wave.vcc,
        };
        let mut operands = Operands::with(&sources)
            .exec(self.wave.exec)
            .vcc(mask_in)
            .scc(self.wave.scc)
            .literal(imm)
            .lane(self.lane)
            .denorm32(super::float_env::denorm32_here());
        if let Some(v) = valu {
            operands = operands.with_clamp(v.clamp && !late_clamp);
        }
        if packed {
            operands = operands.half_select(0, 0b111);
        }
        let out = if self.full { run_wave(op, &operands, if self.wave64 { 64 } else { 32 }) } else { run_one(op, &operands) };
        // Whole-wave: a lane mask read per lane (`v_cndmask`, a carry in) gives values, not a mask.
        let read = if self.full && info.dest == Dest::Vgpr { &srcs[..used] } else { &srcs[..] };
        self.tainting = read.iter().any(|s| self.tainted(s));
        self.masking = self.full && info.dest == Dest::Sgpr && (info.pair || self.mask_word_op(name, &srcs)) && srcs.iter().any(|s| self.is_mask(s));
        if self.tainting && (info.writes_scc || info.dest == Dest::Scc) {
            self.taint.insert(Key::Scc);
        } else if info.writes_scc || info.dest == Dest::Scc {
            self.taint.remove(&Key::Scc);
        }
        match info.dest {
            Dest::Sgpr => {
                let d = dst.ok_or("ref: no destination")?;
                if info.pair {
                    // `pair` is the whole 64-bit result (`alu::scalar::pair_value`); its low word is
                    // `scalar`. (It was `scalar | (pair & 0xffff_ffff) << 32`: the low word written
                    // into both halves, so every mask op whose halves differ was wrong here.)
                    self.write64(&d, out.pair)?;
                } else {
                    self.write32(&d, out.scalar)?;
                }
                if info.writes_scc {
                    self.wave.scc = out.scc;
                    self.set_writer(Key::Scc);
                }
            }
            Dest::Scc => {
                self.wave.scc = out.scc;
                self.set_writer(Key::Scc);
            }
            Dest::Vgpr if self.full => {
                let d = dst.ok_or("ref: no destination")?;
                if info.pair {
                    return Err(format!("ref: 64-bit vector result of {name}"));
                }
                let lane = self.lane;
                let on = self.wave.exec & dpp_writes;
                for l in (0..WAVE_LANES).filter(|l| on >> l & 1 != 0) {
                    self.lane = l;
                    let mut r = out.vector[l];
                    if let Some(v) = valu {
                        r = finish(name, 0, late_clamp, self.omod_flushed(name, v.omod, r));
                        if let Some(sd) = v.sdwa {
                            r = sdwa_put(r, self.read(&d)?, sd.dst_sel, sd.dst_unused);
                        }
                    }
                    self.write32(&d, r)?;
                }
                self.lane = lane;
                if info.writes_vcc {
                    let c = valu.and_then(|v| v.carry).unwrap_or(Operand::Scalar { code: 106, dwords: 2 });
                    self.write_mask(&c, out.vcc & self.carry_lanes())?;
                }
            }
            Dest::Vgpr => {
                if (self.wave.exec & dpp_writes) >> self.lane & 1 != 0 {
                    let d = dst.ok_or("ref: no destination")?;
                    if info.pair {
                        return Err(format!("ref: 64-bit vector result of {name}"));
                    }
                    let mut r = out.vector[self.lane];
                    if let Some(v) = valu {
                        r = finish(name, 0, late_clamp, self.omod_flushed(name, v.omod, r));
                        if let Some(sd) = v.sdwa {
                            r = sdwa_put(r, self.read(&d)?, sd.dst_sel, sd.dst_unused);
                        }
                    }
                    self.write32(&d, r)?;
                }
                if info.writes_vcc {
                    let c = valu.and_then(|v| v.carry).unwrap_or(Operand::Scalar { code: 106, dwords: 2 });
                    self.write_mask(&c, out.vcc & self.carry_lanes())?;
                }
            }
            Dest::Vcc => {
                let d = dst.ok_or("ref: no destination")?;
                self.write_mask(&d, out.vcc & self.wave.exec)?;
            }
            Dest::Exec => {
                self.wave.exec = out.exec & self.mask_all();
            }
        }
        let _ = (pairs(self.wave64), WAVE_LANES);
        Ok(())
    }
}
