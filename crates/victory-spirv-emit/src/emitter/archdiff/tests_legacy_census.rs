//! `ARCHDIFF_LEGACY_CENSUS=1` (with `ARCHDIFF_HASH` / `ARCHDIFF_FILTER`): every
//! `v_mul_legacy_f32` / `v_mad_legacy_f32` the finite-facts analysis leaves to the exact
//! expansion, tallied by what produced each operand (the instruction's name, `phi`, `const`,
//! `input` for a value no instruction of the program wrote) and the facts it carries. Says
//! which transfer functions would lift the most products.

use std::collections::{BTreeMap, HashMap};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Value;

use super::archive;
use crate::emitter::finite::{self, Facts, Lift};
use crate::emitter::operands::register_of;

#[test]
fn legacy_census() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_LEGACY_CENSUS")) else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let mut by_producer: BTreeMap<String, usize> = BTreeMap::new();
    let (mut seen, mut unlifted) = (0usize, 0usize);
    // Shape counters over the products left to the expansion: same SSA value on both sides
    // (modifiers equal / different), a literal or inline constant on one side, VOP3 clamp / omod.
    let mut shapes: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in archive::compute(&data, &filter, usize::MAX) {
        let Ok(p) = victory_shader::spill::build(&e.program) else { continue };
        let facts = Facts::analyze(&p);
        let mut producer: HashMap<Value, &'static str> = HashMap::new();
        for block in &p.blocks {
            for phi in &block.phis {
                producer.insert(phi.value, "phi");
            }
            for inst in &block.insts {
                for (_, v) in &inst.writes {
                    producer.insert(*v, inst.name());
                }
            }
        }
        let mut cone = Cone {
            defs: p.blocks.iter().flat_map(|b| &b.insts).flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect(),
            phis: p.blocks.iter().flat_map(|b| &b.phis).map(|ph| (ph.value, ph.args.as_slice())).collect(),
            memo: HashMap::new(),
            open: Default::default(),
        };
        let (mut here, mut left) = (0, 0);
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if !matches!(inst.name(), "v_mul_legacy_f32" | "v_mad_legacy_f32") {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            here += 1;
            let (a, c) = (facts.operand(inst, v, 0), facts.operand(inst, v, 1));
            if finite::lift_of(a, c) != Lift::No {
                continue;
            }
            left += 1;
            let value_of = |at: usize| match v.src.get(at) {
                Some(&o @ (Operand::Vector { .. } | Operand::Scalar { .. })) => inst.read(register_of(o)),
                _ => None,
            };
            if let (Some(x), Some(y)) = (value_of(0), value_of(1))
                && x == y
            {
                let same_mods = (v.neg & 1) == (v.neg >> 1 & 1) && (v.abs & 1) == (v.abs >> 1 & 1);
                let key = if same_mods { "same value, same modifiers" } else { "same value, different modifiers" };
                *shapes.entry(key).or_default() += 1;
            }
            let cone_of = |cone: &mut Cone, at: usize| match v.src.get(at) {
                Some(Operand::Literal(_) | Operand::Const(_)) => C_BOUNDED,
                Some(&o @ (Operand::Vector { .. } | Operand::Scalar { .. })) => {
                    inst.read(register_of(o)).map_or(C_OPAQUE, |val| cone.of(val))
                }
                _ => C_OPAQUE,
            };
            let (ca, cc) = (cone_of(&mut cone, 0), cone_of(&mut cone, 1));
            let key = match (ca | cc) & (C_OPAQUE | C_RECIP) {
                0 => "cone: both operands bounded-only",
                C_RECIP => "cone: bounded + rcp/rsq/sqrt/log/exp only",
                _ => "cone: reaches opaque (loads etc.)",
            };
            *shapes.entry(key).or_default() += 1;
            let is_const = |at: usize| matches!(v.src.get(at), Some(Operand::Literal(_) | Operand::Const(_)));
            if is_const(0) || is_const(1) {
                *shapes.entry("one constant side").or_default() += 1;
            }
            if v.clamp {
                *shapes.entry("clamp bit").or_default() += 1;
            }
            if v.omod != 0 {
                *shapes.entry("omod").or_default() += 1;
            }
            if v.sdwa.is_some() || v.dpp.is_some() {
                *shapes.entry("sdwa/dpp").or_default() += 1;
            }
            let name = |at: usize, f: u8| {
                let what = match v.src.get(at) {
                    Some(Operand::Literal(_) | Operand::Const(_)) => "const".to_owned(),
                    Some(&o @ (Operand::Vector { .. } | Operand::Scalar { .. })) => inst
                        .read(register_of(o))
                        .map_or("?".to_owned(), |val| producer.get(&val).copied().unwrap_or("input").to_owned()),
                    _ => "other".to_owned(),
                };
                format!("{what}[{f:x}]")
            };
            let mut pair = [name(0, a), name(1, c)];
            pair.sort();
            *by_producer.entry(format!("{} x {}", pair[0], pair[1])).or_default() += 1;
        }
        seen += here;
        unlifted += left;
        println!("{} {}: legacy {here}, left to the expansion {left}", e.hash, e.name);
    }
    println!("shapes of the expanded products: {shapes:?}");
    let mut rows: Vec<_> = by_producer.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    println!("legacy census: {seen} products, {unlifted} expanded; by operand producers [facts: 1 FIN 2 NZN 4 NONNEG 8 BND]:");
    for (k, n) in rows.iter().take(40) {
        println!("  {n:6}  {k}");
    }
}

/// Which kinds of leaf a value's dependency cone reaches (a census of how far an interval
/// lattice could go): `BOUNDED` constants / integer conversions / clamps, `RECIP` (rcp, rsq,
/// sqrt, log, exp: finite only on a proven domain), `OPAQUE` (loads, interpolants, lane reads).
const C_BOUNDED: u8 = 1;
const C_RECIP: u8 = 2;
const C_OPAQUE: u8 = 4;

struct Cone<'a> {
    defs: HashMap<Value, &'a victory_shader::ir::Inst>,
    phis: HashMap<Value, &'a [Value]>,
    memo: HashMap<Value, u8>,
    open: std::collections::HashSet<Value>,
}

impl Cone<'_> {
    fn of(&mut self, value: Value) -> u8 {
        if let Some(&m) = self.memo.get(&value) {
            return m;
        }
        if !self.open.insert(value) {
            return 0;
        }
        let out = if let Some(&args) = self.phis.get(&value) {
            args.iter().fold(0, |acc, &a| acc | self.of(a))
        } else if let Some(&inst) = self.defs.get(&value) {
            self.of_inst(inst)
        } else {
            C_OPAQUE
        };
        self.open.remove(&value);
        self.memo.insert(value, out);
        out
    }

    fn of_inst(&mut self, inst: &victory_shader::ir::Inst) -> u8 {
        let Fields::Valu(v) = &inst.fields else { return C_OPAQUE };
        let name = inst.name();
        if v.sdwa.is_some() || v.dpp.is_some() {
            return C_OPAQUE;
        }
        if v.clamp {
            return C_BOUNDED;
        }
        let from_src = |me: &mut Self, upto: usize| {
            let mut acc = 0;
            #[allow(clippy::needless_range_loop)] for at in 0..upto.min(v.src.len()) {
                acc |= match v.src[at] {
                    Operand::Literal(_) | Operand::Const(_) => C_BOUNDED,
                    o @ (Operand::Vector { .. } | Operand::Scalar { .. }) => {
                        inst.read(register_of(o)).map_or(C_OPAQUE, |val| me.of(val))
                    }
                    _ => C_OPAQUE,
                };
            }
            acc
        };
        match name {
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" | "v_fract_f32"
            | "v_sin_f32" | "v_cos_f32" => C_BOUNDED,
            "v_mov_b32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" => from_src(self, 1),
            "v_cndmask_b32" => from_src(self, 2),
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_min_f32" | "v_max_f32" => from_src(self, 2),
            "v_fma_f32" | "v_mad_f32" | "v_mad_legacy_f32" | "v_fma_legacy_f32" | "v_med3_f32" => from_src(self, 3),
            "v_fmac_f32" | "v_mac_f32" | "v_fmac_legacy_f32" | "v_mac_legacy_f32" => {
                // the accumulator is the destination's earlier value
                let mut acc = from_src(self, 2);
                if let Some(d) = v.dst
                    && let Some(val) = inst.read(register_of(d))
                {
                    acc |= self.of(val);
                }
                acc
            }
            "v_rcp_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_rcp_iflag_f32" | "v_log_f32" | "v_exp_f32" => from_src(self, 1) | C_RECIP,
            _ => C_OPAQUE,
        }
    }
}
