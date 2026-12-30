//! Whether each walk of a program has exactly the shape its table entry and
//! the cut assume. Anything else is refused, with the reason.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::flow::{Defs, Leaf, constant, scalar_code, source, vector_reg};
use super::input::Bound;
use super::{Cut, Flags, Ray, Walk, Word, live};
use crate::gfx10::{self, Fields, Instruction, Operand};
use crate::ir::{self, Inst, Reg, Value};
use crate::native::{NativeProgram, RootType};
use crate::rt_sites::{self, Meaning, Site};

/// The root parameter the structure views are in.
const VIEW_TABLE: u8 = 1;

/// One walk as found, ready to be written.
pub struct Found {
    pub index: usize,
    pub entry: usize,
    /// The candidate body, and the offset after its compare.
    pub body: (usize, usize),
    /// First byte after E that must stay (the miss epilogue, else X).
    pub end: usize,
    pub exit: usize,
    /// The root node's load and register: forced non-zero.
    pub root: Option<(usize, u8)>,
    /// SGPR mask of tracing lanes and VGPR lane index at E.
    pub lanes: (u8, u8),
    /// SGPR pair of the view table, byte offset of the view.
    pub table: (u8, u32),
    pub ray: Ray,
    pub t: u8,
    pub triangle: Vec<u8>,
    pub instance: Vec<u8>,
    pub zero: Vec<u8>,
    pub decision: u8,
    /// A VGPR and two SGPRs nothing else uses.
    pub temp: u8,
    pub save: (u8, u8),
    pub loads: Vec<(usize, Word)>,
    pub own: Vec<(usize, u8)>,
    pub outputs: &'static [(u8, Meaning)],
}

pub struct Matched {
    pub sites: Vec<Found>,
    pub post: Vec<(usize, Word)>,
    pub refused: Vec<(usize, String)>,
}

struct Ctx<'a> {
    native: &'a NativeProgram,
    raw: &'a [Instruction],
    defs: Defs<'a>,
    insts: Vec<&'a Inst>,
}

fn range(s: &Site) -> std::ops::Range<usize> {
    s.entry as usize..s.exit as usize
}

fn reg_is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(126 | 127))
}

pub fn program(native: &NativeProgram, views: &[u8], walks: &[Walk]) -> Result<Matched, String> {
    if native.wave64 {
        return Err("a 64-lane program".into());
    }
    let raw = gfx10::decode(&native.code).map_err(|e| e.to_string())?;
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let mut insts: Vec<&Inst> = p.blocks.iter().flat_map(|b| &b.insts).collect();
    insts.sort_by_key(|i| i.machine.offset);
    insts.dedup_by_key(|i| i.machine.offset);
    let cx = Ctx { native, raw: &raw, defs: Defs::new(&p), insts };
    let (temp, sgprs) = free_registers(&p, native)?;
    let mut sites = Vec::new();
    let mut refused = Vec::new();
    for (index, walk) in walks.iter().enumerate() {
        match cx.site(&p, views, index, walk, temp, sgprs) {
            Ok(f) => sites.push(f),
            Err(why) => refused.push((index, why)),
        }
    }
    let listed: Vec<Site> = walks.iter().map(|w| w.site).collect();
    let bodies: Vec<(u32, u32)> = walks.iter().map(|w| w.body).collect();
    cx.live_after(&listed, &bodies, &mut sites, &mut refused)?;
    let post = cx.post_loads(&listed)?;
    Ok(Matched { sites, post, refused })
}

/// A VGPR, and four aligned plus two more scalar registers, that no instruction names.
pub(super) fn free_registers(p: &ir::Program, native: &NativeProgram) -> Result<(u8, (u8, u8, u8)), String> {
    let mut used = BTreeSet::new();
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        used.extend(i.reads.iter().chain(&i.writes).map(|r| r.0));
    }
    used.extend(p.inputs.iter().map(|i| i.0));
    let top = used.iter().filter_map(|r| match r {
        Reg::V(v) => Some(u16::from(*v) + 1),
        _ => None,
    });
    let vgpr = top.max().unwrap_or(0).max(native.vgprs);
    let vgpr = u8::try_from(vgpr).map_err(|_| "no free VGPR")?;
    // `ttmp0`-`ttmp5` (codes 108-113) belong to the console's trap handler: no
    // title program names them.
    let (slot, save, spin) = (108u8, 112u8, 113u8);
    if (slot..=spin).any(|s| used.contains(&Reg::S(s))) {
        return Err("the program uses the trap registers".into());
    }
    Ok((vgpr, (slot, save, spin)))
}

impl<'a> Ctx<'a> {
    fn in_range(&self, r: std::ops::Range<usize>) -> impl Iterator<Item = &&'a Inst> {
        let from = self.insts.partition_point(|i| i.machine.offset < r.start);
        self.insts[from..].iter().take_while(move |i| i.machine.offset < r.end)
    }

    fn at(&self, offset: usize) -> Option<&'a Inst> {
        let k = self.insts.binary_search_by_key(&offset, |i| i.machine.offset).ok()?;
        Some(self.insts[k])
    }

    #[allow(clippy::too_many_arguments)]
    fn site(
        &self,
        p: &ir::Program,
        views: &[u8],
        index: usize,
        walk: &Walk,
        temp: u8,
        (slot, save, spin): (u8, u8, u8),
    ) -> Result<Found, String> {
        let (site, (c, j)) = (&walk.site, walk.body);
        let checked = rt_sites::check_site(site, p, self.raw)?;
        let (entry, exit, c, j) = (site.entry as usize, site.exit as usize, c as usize, j as usize);
        let end = checked.bypass.iter().map(|b| b.1).min().unwrap_or(exit);
        if !(entry < c && c < j && j < end) {
            return Err("E < C < J < end does not hold".into());
        }
        let compare = self.at(j).ok_or("J is not an instruction")?;
        let decision = match (compare.name(), source(compare, 0), source(compare, 1)) {
            ("v_cmp_eq_u32", Some(Operand::Const(193)), Some(v)) => vector_reg(v),
            _ => None,
        }
        .ok_or_else(|| format!("J is {}, not v_cmp_eq_u32 -1, vD", compare.name()))?;
        let body = (c, j + 4 * compare.machine.words.len());
        self.self_contained(body)?;

        let at = match checked.ray.len() {
            11 => 2,
            12 => 3,
            n => return Err(format!("a node test with {n} address registers")),
        };
        let origin: [u8; 3] = checked.ray[at..at + 3].try_into().map_err(|_| "ray")?;
        let direction: [u8; 3] = checked.ray[at + 3..at + 6].try_into().map_err(|_| "ray")?;
        let mut ray_regs: Vec<u8> = origin.iter().chain(&direction).copied().collect();
        ray_regs.push(site.tmin);
        if let Flags::Reg(r) = walk.flags {
            ray_regs.push(r);
        }
        for i in self.in_range(entry..checked.test) {
            if let Some(w) = i.writes.iter().find(|w| matches!(w.0, Reg::V(v) if ray_regs.contains(&v))) {
                return Err(format!("{:?} of the ray is written in the walk before its test", w.0));
            }
        }

        let lanes = self.lanes(entry, c)?;
        let view = *views.get(site.view as usize).ok_or("no such view")?;
        let base = self.view_table(u32::from(view) * 4)?;
        if walk.view_base.is_some_and(|b| b != base) {
            return Err(format!("the view is not loaded through root parameter 1 (s{base})"));
        }
        let root = self.root(&checked.bypass, entry)?;
        let loads = self.body_loads(body)?;
        let own = self.first_lanes(body)?;
        let (t, triangle, instance, zero) = self.live_ins(entry..exit, body, &direction)?;
        Ok(Found {
            index,
            entry,
            body,
            end,
            exit,
            root,
            lanes,
            table: (base, u32::from(view) * 4),
            ray: Ray {
                table: None,
                origin,
                direction,
                tmin: Bound::Reg(site.tmin),
                tmax: Bound::Const(site.tmax),
                flags: walk.flags,
                mask: walk.mask,
                mask_reg: None,
                slot,
            },
            t,
            triangle,
            instance,
            zero,
            decision,
            temp,
            save: (save, spin),
            loads,
            own,
            outputs: site.outputs,
        })
    }

    /// No branch leaves the body, and it has no effect a query loop would repeat differently.
    fn self_contained(&self, (from, to): (usize, usize)) -> Result<(), String> {
        for i in self.raw.iter().filter(|i| (from..to).contains(&i.offset)) {
            let name = i.name().unwrap_or("?");
            let next = i.offset + 4 * i.words.len();
            if name.starts_with("s_branch") || name.starts_with("s_cbranch") {
                let target = next.wrapping_add_signed(4 * isize::from(i.words[0] as u16 as i16));
                if !(from..to).contains(&target) {
                    return Err(format!("the body branches out at {:#x}", i.offset));
                }
            }
            let effect = ["ds_", "buffer_store", "image_store", "global_store", "flat_", "scratch_"];
            if effect.iter().any(|p| name.starts_with(p))
                || name.contains("atomic")
                || matches!(name, "v_readlane_b32" | "v_writelane_b32" | "s_setpc_b64" | "s_endpgm")
            {
                return Err(format!("{name} in the body"));
            }
        }
        Ok(())
    }

    /// The walk's first `v_and_b32 x, sM, 1 << vL`.
    fn lanes(&self, entry: usize, body: usize) -> Result<(u8, u8), String> {
        let mut bit: BTreeMap<Value, u8> = BTreeMap::new();
        for i in self.in_range(entry..body) {
            if i.name() == "v_lshlrev_b32"
                && source(i, 1).and_then(constant) == Some(1)
                && let Some(lane) = source(i, 0).and_then(vector_reg)
                && let Some(w) = i.writes.first()
            {
                bit.insert(w.1, lane);
            }
            if i.name() == "v_and_b32"
                && let Some(mask) = source(i, 0).and_then(scalar_code)
                && let Some(Operand::Vector { reg, .. }) = source(i, 1)
                && let Some(&lane) = i.read(Reg::V(reg)).and_then(|v| bit.get(&v))
            {
                // The walk may narrow the mask for its later passes; the value the
                // code before E gave it is the one the cut reads.
                if let Some(v) = i.read(Reg::S(mask))
                    && !self.defs.writers(v).iter().any(|w| *w < entry)
                {
                    return Err("the lane mask is only made inside the walk".into());
                }
                return Ok((mask, lane));
            }
        }
        Err("no lane mask test after E".into())
    }

    fn view_table(&self, offset: u32) -> Result<u8, String> {
        let entry = self
            .native
            .layout
            .iter()
            .find(|e| e.slot == VIEW_TABLE && e.root == RootType::Table)
            .ok_or("no root parameter 1")?;
        let user = self.native.stage.user_sgpr(entry.user_data);
        let found = self.insts.iter().find_map(|i| {
            let Fields::Smem { base: Operand::Scalar { code, .. }, offset: o, .. } = i.fields else {
                return None;
            };
            let lo = self.defs.leaf(i.read(Reg::S(code))?)?;
            let hi = self.defs.leaf(i.read(Reg::S(code + 1))?)?;
            (o == offset as i32 && lo == Leaf::Input(Reg::S(user)) && hi == Leaf::Const(0)).then_some(code)
        });
        found.ok_or_else(|| format!("no load of the view at {offset:#x} from root parameter 1"))
    }

    /// The root node's `s_load_dword` that the bypass of the walk tests.
    fn root(&self, bypass: &[(usize, usize)], entry: usize) -> Result<Option<(usize, u8)>, String> {
        let mut root = None;
        for &(from, _) in bypass {
            let cmp = self
                .insts
                .iter()
                .rev()
                .filter(|i| i.machine.offset < from)
                .take(16)
                .find(|i| i.name() == "s_cmp_gt_i32" && source(i, 1).and_then(constant) == Some(0))
                .ok_or("no root test before the bypass")?;
            let reg = source(cmp, 0).and_then(scalar_code).ok_or("root test")?;
            let value = cmp.read(Reg::S(reg)).ok_or("root test")?;
            let load = self.defs.inst(value).filter(|i| i.name() == "s_load_dword").ok_or("the root is not loaded")?;
            let at = load.machine.offset;
            if at >= entry || load.machine.words.len() != 2 {
                return Err("the root load is not before E".into());
            }
            if root.replace((at, reg)).is_some_and(|r| r != (at, reg)) {
                return Err("two root loads".into());
            }
        }
        Ok(root)
    }

    fn address(&self, load: &Inst) -> Option<Value> {
        load.reads[..load.src_reads].iter().find(|r| matches!(r.0, Reg::V(_))).map(|r| r.1)
    }

    /// The `or` of a field offset that made a load's address, through copies.
    fn field(&self, load: &Inst) -> Option<(bool, u32)> {
        let mut at = self.address(load)?;
        for _ in 0..3 {
            let d = self.defs.inst(at)?;
            if d.name().ends_with("_or_b32") {
                let k = source(d, 0).and_then(constant).or_else(|| source(d, 1).and_then(constant))?;
                return Some((d.name().starts_with("v_"), k));
            }
            if !d.name().contains("mov") {
                return None;
            }
            at = d.reads.first()?.1;
        }
        None
    }

    fn body_loads(&self, (from, to): (usize, usize)) -> Result<Vec<(usize, Word)>, String> {
        let mut out = Vec::new();
        for i in self.in_range(from..to).filter(|i| i.name().starts_with("global_load")) {
            let flat = matches!(i.fields, Fields::Flat { offset: 0, .. });
            let word = match self.field(i) {
                Some((false, 52)) => Word::Contribution,
                Some((false, 60)) => Word::Zero,
                Some((true, 48)) => Word::Geometry,
                Some((false, 48)) => Word::CustomIndex,
                other => return Err(format!("unknown node load at {:#x} ({other:?})", i.machine.offset)),
            };
            if i.name() != "global_load_dword" || !flat {
                return Err(format!("{} at {:#x}", i.name(), i.machine.offset));
            }
            out.push((i.machine.offset, word));
        }
        Ok(out)
    }

    fn first_lanes(&self, (from, to): (usize, usize)) -> Result<Vec<(usize, u8)>, String> {
        self.in_range(from..to)
            .filter(|i| i.name() == "v_readfirstlane_b32")
            .map(|i| {
                let v = source(i, 0).and_then(vector_reg).ok_or("readfirstlane of a non-VGPR")?;
                Ok((i.machine.offset, v))
            })
            .collect()
    }

    /// The registers the body reads that the walk made: t, the two node
    /// pointers, and address pieces only the replaced loads use.
    #[allow(clippy::type_complexity)]
    fn live_ins(
        &self,
        walk: std::ops::Range<usize>,
        body: (usize, usize),
        direction: &[u8; 3],
    ) -> Result<(u8, Vec<u8>, Vec<u8>, Vec<u8>), String> {
        let mut users: BTreeMap<Reg, Vec<&Inst>> = BTreeMap::new();
        for i in self.in_range(body.0..body.1) {
            for &(r, v) in &i.reads[..i.src_reads] {
                let from_walk = self
                    .defs
                    .writers(v)
                    .iter()
                    .any(|w| walk.contains(w) && !(body.0..body.1).contains(w));
                if from_walk && !reg_is_exec(r) {
                    users.entry(r).or_default().push(i);
                }
            }
        }
        let (mut t, mut triangle, mut instance, mut zero) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (&r, by) in &users {
            let all = |names: &[&str]| by.iter().all(|i| names.contains(&i.name()));
            match r {
                Reg::S(s) if all(&["s_cmp_lg_u32"]) => instance.push(s),
                Reg::S(s) if all(&["s_add_u32", "s_addc_u32", "s_and_b32"]) => zero.push(s),
                Reg::V(v) if all(&["v_cmp_ne_u32", "v_lshrrev_b32"]) => triangle.push(v),
                Reg::V(v)
                    if all(&["v_mad_f32", "v_fma_f32"])
                        && by.iter().all(|i| {
                            (0..2).any(|k| source(i, k).and_then(vector_reg).is_some_and(|x| direction.contains(&x)))
                        }) =>
                {
                    t.push(v)
                }
                _ => {
                    let names: Vec<&str> = by.iter().map(|i| i.name()).collect();
                    return Err(format!("the body reads {r:?} from the walk ({names:?})"));
                }
            }
        }
        match (t.as_slice(), triangle.len(), instance.len()) {
            (&[t], 0 | 1, 0 | 1) => Ok((t, triangle, instance, zero)),
            _ => Err("the body's t or node pointers are not the expected ones".into()),
        }
    }

    /// Refuses every walk a register of which is read elsewhere without the
    /// cut writing it ([`live`]). Read elsewhere: by code outside all walks,
    /// by the candidate bodies, and by a walk's BEGIN (ray and lane mask).
    fn live_after(
        &self,
        listed: &[Site],
        bodies: &[(u32, u32)],
        sites: &mut Vec<Found>,
        refused: &mut Vec<(usize, String)>,
    ) -> Result<(), String> {
        let walks: Vec<_> = listed.iter().map(range).collect();
        let mut readers: Vec<live::Reader<'_>> = Vec::new();
        for &i in &self.insts {
            let o = i.machine.offset;
            let in_body = bodies.iter().any(|&(c, j)| (c as usize..=j as usize).contains(&o));
            if in_body || !walks.iter().any(|w| w.contains(&o)) {
                readers.push((i, None));
            }
        }
        for f in sites.iter() {
            let ray = &f.ray;
            let mut regs: Vec<Reg> = ray.origin.iter().chain(&ray.direction).map(|&v| Reg::V(v)).collect();
            if let Bound::Reg(r) = ray.tmin {
                regs.push(Reg::V(r));
            }
            if let Flags::Reg(r) = ray.flags {
                regs.push(Reg::V(r));
            }
            regs.extend([Reg::V(f.lanes.1), Reg::S(f.lanes.0)]);
            for &i in self.in_range(f.entry..f.body.0) {
                readers.push((i, Some(regs.clone())));
            }
        }
        let set = sites
            .iter()
            .map(|f| {
                let scalars = f.instance.iter().chain(&f.zero).map(|&s| Reg::S(s));
                let vectors = f.triangle.iter().copied().chain([f.t]).chain(f.outputs.iter().map(|o| o.0));
                (f.entry, scalars.chain(vectors.map(Reg::V)).collect())
            })
            .collect();
        let bad = live::check(&live::successors(self.raw)?, &self.insts, &readers, listed, bodies, &set);
        sites.retain(|f| !bad.contains_key(&f.index));
        for (k, why) in bad {
            if !refused.iter().any(|r| r.0 == k) {
                refused.push((k, why));
            }
        }
        Ok(())
    }

    /// The node loads through a committed node pointer, after the walks.
    fn post_loads(&self, listed: &[Site]) -> Result<Vec<(usize, Word)>, String> {
        let walks: Vec<_> = listed.iter().map(range).collect();
        let mut out = Vec::new();
        for i in &self.insts {
            let at = i.machine.offset;
            if !i.name().starts_with("global_load") || walks.iter().any(|w| w.contains(&at)) {
                continue;
            }
            let Some(address) = self.address(i) else { continue };
            let ancestors = self.defs.ancestors(address);
            let through_pointer = ancestors.iter().any(|d| {
                walks.iter().zip(listed).any(|(w, s)| {
                    w.contains(&d.machine.offset)
                        && s.outputs.iter().any(|&(x, m)| {
                            matches!(m, Meaning::Hit | Meaning::Instance) && d.write(Reg::V(x)).is_some()
                        })
                })
            });
            if !through_pointer {
                continue;
            }
            let word = match self.field(i) {
                Some((_, 52)) => Word::Contribution,
                Some((_, 60)) => Word::Zero,
                Some((_, 48)) => Word::Geometry,
                _ if ancestors.iter().any(|d| {
                    d.name() == "v_and_b32" && source(d, 0).and_then(constant) == Some(7)
                }) =>
                {
                    Word::Primitive
                }
                _ => return Err(format!("unknown committed load at {at:#x}")),
            };
            if i.name() != "global_load_dword" {
                return Err(format!("{} at {at:#x}", i.name()));
            }
            out.push((at, word));
        }
        Ok(out)
    }
}

/// The written code still decodes, and each view load reads root parameter 1.
pub fn verify(native: &NativeProgram, cut: &Cut) -> Result<(), String> {
    let p = ir::build(&cut.code, native.wave64, native.vgprs).map_err(|e| format!("the cut code: {e}"))?;
    let defs = Defs::new(&p);
    let entry = native.layout.iter().find(|e| e.slot == VIEW_TABLE && e.root == RootType::Table).ok_or("no root parameter 1")?;
    let user = native.stage.user_sgpr(entry.user_data);
    let slots: HashSet<u8> = cut
        .ops
        .values()
        .filter_map(|o| match o {
            super::Op::Begin(r) => Some(r.slot),
            _ => None,
        })
        .collect();
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Smem { data: Some(Operand::Scalar { code, .. }), base: Operand::Scalar { code: base, .. }, .. } =
            i.fields
        else {
            continue;
        };
        if i.name() == "s_load_dwordx4" && slots.contains(&code) {
            let lo = i.read(Reg::S(base)).and_then(|v| defs.leaf(v));
            let hi = i.read(Reg::S(base + 1)).and_then(|v| defs.leaf(v));
            if lo != Some(Leaf::Input(Reg::S(user))) || hi != Some(Leaf::Const(0)) {
                return Err(format!("the view table is not in s{base} at {:#x}", i.machine.offset));
            }
        }
    }
    Ok(())
}
