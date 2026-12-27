//! One instruction of one invocation: everything but the cross-invocation
//! operations (subgroup collectives and barriers), which `group.rs` runs over
//! the invocations that reach them together.

use std::collections::HashMap;

use super::mem::{Hooks, ImageArgs, load_phys, size_of_ty, store_phys};
use super::ops::{atomic_new, exec};
use super::prep::{OUTPUT, Prep};
use super::race::{Access, Races};
use super::{Ty, Val, store, zero_of};

/// One invocation's state.
#[derive(Clone)]
pub(crate) struct Inv {
    pub pc: usize,
    pub prev: u32,
    pub current: u32,
    pub vals: HashMap<u32, Val>,
    /// Variables only this invocation sees (function, private, input).
    pub vars: HashMap<u32, Val>,
    /// `(return pc, result id, prev, current)` per active call.
    pub calls: Vec<(usize, u32, u32, u32)>,
    pub stores: HashMap<u32, u32>,
    pub steps: u64,
    /// Calls executed, by callee id (`OpFunctionCall`).
    pub callees: HashMap<u32, u64>,
    /// `OpSetMeshOutputsEXT` operands, the last one this invocation executed.
    pub mesh: Option<(u32, u32)>,
    pub emitted: Vec<HashMap<u32, Val>>,
    /// This invocation's index in the workgroup.
    pub index: usize,
    /// Private variables not stored to yet (a read of one is undefined on a GPU).
    pub undefined: std::collections::HashSet<u32>,
    /// The host subgroup this invocation is in (poisoned values differ by it).
    pub sg: usize,
    /// It ended by `OpKill`.
    pub killed: bool,
    /// Ray queries initialized, by their variable.
    pub queries: HashMap<u32, super::rayq::Query>,
}

/// What the scheduler watches across invocations: reads of variables nothing
/// stored yet, and races between host subgroups on shared variables (`race.rs`,
/// which also says what is assumed ordered).
#[derive(Default)]
pub(crate) struct Watch {
    pub races: Races,
    pub undefined: std::collections::HashSet<u32>,
    pub notes: Vec<String>,
    pub seen: std::collections::HashSet<(u8, u32)>,
}

impl Watch {
    fn note(&mut self, kind: u8, var: u32, what: String) {
        if self.seen.insert((kind, var)) && self.notes.len() < 32 {
            self.notes.push(what);
        }
    }

    fn access(&mut self, inv: &Inv, shared: bool, var: u32, path: &[usize], access: Access) {
        // A read-modify-write is left out of the `undefined` checks, on both sides.
        let reads = matches!(access, Access::Read | Access::AtomicLoad);
        if !shared {
            if reads && inv.undefined.contains(&var) {
                self.note(0, var, format!("undefined: %{var} read before any store (invocation {})", inv.index));
            }
            return;
        }
        if reads && self.undefined.contains(&var) {
            self.note(1, var, format!("undefined: workgroup %{var} read before any store (invocation {})", inv.index));
        }
        super::race::inside_waves(var, path, inv.index, access);
        for race in self.races.access(var, path, inv.index, access) {
            let (at, first, now) = (&race.path, race.invocation, inv.index);
            let (kind, what) = match (race.access, access) {
                (Access::Write, Access::Read) => {
                    (2, format!("race: %{var}{at:?} written by invocation {first}, read by {now} in the same barrier interval"))
                }
                (a, b) => (
                    if a.atomic() || b.atomic() { 4 } else { 3 },
                    format!("race: %{var}{at:?} {}, then {} in the same barrier interval (invocation {first}, then {now})", a.name(), b.name()),
                ),
            };
            self.note(kind, var, what);
        }
    }

    /// A plain or atomic store: `var` is defined from here on.
    fn wrote(&mut self, inv: &Inv, shared: bool, var: u32, path: &[usize], access: Access) {
        if shared {
            self.undefined.remove(&var);
        }
        self.access(inv, shared, var, path, access);
    }
}

/// What the instruction just run asks of the scheduler.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Event {
    Next,
    /// `OpControlBarrier` of workgroup execution scope (the pc is past it).
    Barrier,
    End,
    /// A subgroup collective at `pc`: not run; the scheduler runs it.
    Collective,
}

/// Subgroup operations: `OpGroupNonUniform*` (333..=366 and the quad forms).
pub(crate) fn is_collective(op: u32) -> bool {
    (333..=367).contains(&op)
}

impl Inv {
    pub fn new(p: &Prep, builtins: &[(u32, Val)]) -> Inv {
        let mut vars = HashMap::new();
        for (id, init) in &p.vars {
            if !p.shared(*id) {
                vars.insert(*id, init.clone());
            }
        }
        for (id, n) in &p.builtins {
            // An output's `Location` is another numbering than an input's.
            let output = p.class.get(id) == Some(&OUTPUT);
            if let Some((_, value)) = builtins.iter().find(|(b, _)| b == n && !output) {
                vars.insert(*id, value.clone());
            }
        }
        Inv {
            pc: p.body,
            prev: 0,
            current: 0,
            vals: p.vals.clone(),
            vars,
            calls: Vec::new(),
            stores: HashMap::new(),
            steps: 0,
            callees: HashMap::new(),
            mesh: None,
            emitted: Vec::new(),
            index: 0,
            undefined: p.vars.keys().filter(|v| !p.shared(**v) && !p.defined.contains(*v) && !builtins.iter().any(|b| p.builtins.iter().any(|(id, n)| id == *v && *n == b.0))).copied().collect(),
            sg: 0,
            killed: false,
            queries: HashMap::new(),
        }
    }

    pub fn get(&self, id: u32) -> Val {
        self.vals.get(&id).unwrap_or_else(|| panic!("no value %{id}")).clone()
    }

    /// The position in the program as a scheduler orders it: each active
    /// call's site, outermost first, then the pc.
    pub fn position(&self) -> impl Iterator<Item = usize> + '_ {
        self.calls.iter().map(|c| c.0).chain(std::iter::once(self.pc))
    }
}

fn root<'a>(inv: &'a mut Inv, shared: &'a mut HashMap<u32, Val>, var: u32) -> &'a mut Val {
    if shared.contains_key(&var) {
        shared.get_mut(&var).expect("checked")
    } else {
        inv.vars.get_mut(&var).expect("a variable")
    }
}

pub(crate) fn read_var(inv: &Inv, shared: &HashMap<u32, Val>, var: u32, path: &[usize]) -> Val {
    let mut at = shared.get(&var).or_else(|| inv.vars.get(&var)).expect("a variable");
    for &k in path {
        let Val::Comp(parts) = at else { panic!("indexing a scalar") };
        at = &parts[k];
    }
    at.clone()
}

pub(crate) fn step(p: &Prep, inv: &mut Inv, shared: &mut HashMap<u32, Val>, hooks: &mut dyn Hooks, watch: &mut Watch) -> Event {
    inv.steps += 1;
    assert!(inv.steps < hooks.step_limit(), "the module does not stop");
    let i = &p.insts[inv.pc];
    let o = &i.operands;
    if is_collective(i.op) {
        return Event::Collective;
    }
    inv.pc += 1;
    match i.op {
        248 => {
            inv.prev = inv.current;
            inv.current = o[0];
            hooks.label(o[0]);
            // `SIM_LABEL_LOG=<label>:<var>,<var>@<invocation>[#<first>]`: the named variables of that
            // invocation each time it enters the block (tests only; a loop header's trip values).
            #[cfg(test)]
            if let Ok(spec) = std::env::var("SIM_LABEL_LOG") {
                let parse = |s: &str| -> Option<(u32, Vec<u32>, usize)> {
                    let (head, at) = s.split_once('@')?;
                    let (l, vars) = head.split_once(':')?;
                    Some((l.parse().ok()?, vars.split(',').filter_map(|v| v.parse().ok()).collect(), if at == "*" { usize::MAX } else { at.parse().ok()? }))
                };
                if let Some((label, vars, at)) = parse(&spec)
                    && label == o[0]
                    && (at == inv.index || at == usize::MAX)
                {
                    let shown: Vec<String> = vars
                        .iter()
                        .map(|v| match inv.vars.get(v) {
                            Some(Val::Int(x)) => format!("%{v}={x:#x}"),
                            Some(Val::Bool(x)) => format!("%{v}={x}"),
                            _ => format!("%{v}=?"),
                        })
                        .collect();
                    println!("    label {label} inv {} steps {}: {}", inv.index, inv.steps, shown.join(" "));
                }
            }
        }
        // Variables inside the function: declared where they are.
        59 => {
            let Ty::Pointer(pointee) = p.types[&o[0]].clone() else { panic!("variable of a non-pointer") };
            let fresh = match (hooks.preset(o[1]), super::poison_seed(o[1], inv.sg)) {
                (Some(value), _) => value,
                (None, Some(mut seed)) if o.get(3).is_none() => super::poison_of(&p.types, pointee, &mut seed),
                _ => zero_of(&p.types, pointee),
            };
            inv.vars.insert(o[1], fresh);
            if o.get(3).is_none() {
                inv.undefined.insert(o[1]);
            }
            inv.vals.insert(o[1], Val::Ptr(o[1], vec![]));
        }
        // A call: the callee's parameters take the arguments; the frame
        // saves where to come back to. Ids are unique, so no frame copies.
        57 => {
            let entry = p.funcs[&o[2]];
            let mut k = entry;
            for arg in &o[3..] {
                assert_eq!(p.insts[k].op, 55, "a parameter per argument");
                let v = inv.get(*arg);
                inv.vals.insert(p.insts[k].operands[1], v);
                k += 1;
            }
            *inv.callees.entry(o[2]).or_default() += 1;
            inv.calls.push((inv.pc, o[1], inv.prev, inv.current));
            inv.pc = k;
        }
        253 | 254 | 56 if !inv.calls.is_empty() => {
            let (back, result, pr, cu) = inv.calls.pop().expect("a frame");
            if i.op == 254 {
                let value = inv.get(o[0]);
                inv.vals.insert(result, value);
            }
            (inv.pc, inv.prev, inv.current) = (back, pr, cu);
        }
        56 | 253 => return Event::End,
        252 => {
            inv.killed = true;
            return Event::End;
        }
        120 => {
            let address = match inv.get(o[2]) {
                Val::Long(a) => a,
                Val::Int(a) => u64::from(a),
                other => panic!("OpConvertUToPtr of {other:?}"),
            };
            inv.vals.insert(o[1], Val::Phys(address));
        }
        117 => {
            let Val::Phys(a) = inv.get(o[2]) else { panic!("PtrToU of a non-address") };
            inv.vals.insert(o[1], Val::Long(a));
        }
        61 | 227 if matches!(inv.get(o[2]), Val::Phys(_)) => {
            let Val::Phys(address) = inv.get(o[2]) else { unreachable!() };
            let value = load_phys(&p.types, hooks, o[0], address);
            inv.vals.insert(o[1], value);
        }
        229..=242 if matches!(inv.get(o[2]), Val::Phys(_)) => {
            let Val::Phys(address) = inv.get(o[2]) else { unreachable!() };
            let old = load_phys(&p.types, hooks, o[0], address);
            let word = |k: usize| o.get(k).map(|id| inv.get(*id).u());
            let new = atomic_new(i.op, old.u(), word(5).unwrap_or(0), word(6), word(7));
            store_phys(hooks, address, &Val::Int(new));
            inv.vals.insert(o[1], old);
        }
        62 if matches!(inv.get(o[0]), Val::Phys(_)) => {
            let Val::Phys(address) = inv.get(o[0]) else { unreachable!() };
            if let Some(&bytes) = p.narrow.get(&o[1]) {
                hooks.store(address, bytes, u64::from(inv.get(o[1]).u()));
            } else {
                store_phys(hooks, address, &inv.get(o[1]));
            }
        }
        65 | 66 if matches!(inv.get(o[2]), Val::Phys(_)) => {
            let Val::Phys(address) = inv.get(o[2]) else { unreachable!() };
            let Ty::Pointer(pointee) = p.types[&o[0]].clone() else { panic!("a pointer type") };
            let at = if let Some(&base_pointee) = p.ptr_pointee.get(&o[2]) {
                let mut cur = base_pointee;
                let mut off_addr = address;
                for &idx_id in &o[3..] {
                    let idx = inv.get(idx_id).u();
                    match p.types.get(&cur) {
                        Some(Ty::Array(elem, _)) => {
                            let stride = p
                                .array_strides
                                .get(&cur)
                                .copied()
                                .unwrap_or_else(|| size_of_ty(&p.types, *elem));
                            off_addr = off_addr.wrapping_add(u64::from(idx) * u64::from(stride));
                            cur = *elem;
                        }
                        Some(Ty::Struct(fields)) => {
                            let member_off = p
                                .member_offsets
                                .get(&(cur, idx))
                                .copied()
                                .unwrap_or_else(|| panic!("no Offset on struct {cur} member {idx}"));
                            off_addr = off_addr.wrapping_add(u64::from(member_off));
                            cur = fields[idx as usize];
                        }
                        other => panic!("a physical chain of {:?} through {other:?}", &o[3..]),
                    }
                }
                off_addr
            } else {
                // One index, or a block's first member and then one.
                let last = match o.len() {
                    4 => o[3],
                    5 if inv.get(o[3]).u() == 0 => o[4],
                    _ => panic!("a physical chain of {:?}", &o[3..]),
                };
                let index = u64::from(inv.get(last).u());
                address.wrapping_add(index * u64::from(size_of_ty(&p.types, pointee)))
            };
            inv.vals.insert(o[1], Val::Phys(at));
        }
        249 => inv.pc = p.labels[&o[0]],
        250 => {
            let target = if inv.get(o[0]).b() { o[1] } else { o[2] };
            inv.pc = p.labels[&target];
        }
        251 => {
            let selector = inv.get(o[0]).u();
            let mut target = o[1];
            for pair in o[2..].chunks(2) {
                if pair[0] == selector {
                    target = pair[1];
                }
            }
            inv.pc = p.labels[&target];
        }
        255 => panic!("reached OpUnreachable"),
        245 => {
            let prev = inv.prev;
            let value = o[2..].chunks(2).find(|q| q[1] == prev).map(|q| inv.get(q[0]));
            inv.vals.insert(o[1], value.expect("a phi with no edge from the previous block"));
        }
        218 => {
            let mut all = inv.vars.clone();
            all.extend(shared.iter().map(|(k, v)| (*k, v.clone())));
            inv.emitted.push(all);
        }
        // `OpControlBarrier`: a workgroup execution scope waits for the workgroup.
        224 => {
            if inv.get(o[0]).u() == 2 {
                return Event::Barrier;
            }
        }
        5295 => inv.mesh = Some((inv.get(o[0]).u(), inv.get(o[1]).u())),
        219 | 246 | 247 | 71 | 72 | 5 | 6 | 225 | 5364 | 5365 => {}
        // OpUntypedAccessChainKHR into a resource or sampler heap. The slot
        // becomes the opaque handle below. Buffer contents need a separate
        // access chain and are deliberately outside this case.
        4419 if o.len() == 5 && p.class.get(&o[3]) == Some(&0) => {
            let index = inv.get(o[4]).u();
            inv.vals.insert(o[1], Val::Ptr(o[3], vec![index as usize]));
        }
        // An image or sampler handle, and what images answer: zero.
        61 if matches!(inv.get(o[2]), Val::Ptr(v, _) if p.class.get(&v) == Some(&0)) => {
            // An image is its slot in the descriptor array.
            let slot = if let Val::Ptr(_, path) = inv.get(o[2]) { path.last().map_or(0, |&s| s as u32) } else { 0 };
            inv.vals.insert(o[1], Val::Int(slot));
        }
        // `OpImageRead` of a storage image: the host's texel at the coordinate (zero by default).
        98 if hooks.image_read(coord_of(&inv.get(o[3]))).is_some() => {
            let bits = hooks.image_read(coord_of(&inv.get(o[3]))).unwrap_or([0; 4]);
            let mut v = zero_of(&p.types, o[0]);
            if let Val::Comp(parts) = &mut v {
                for (c, part) in parts.iter_mut().enumerate() {
                    *part = match part { Val::Int(_) => Val::Int(bits[c]), _ => Val::Float(f32::from_bits(bits[c])) };
                }
            }
            inv.vals.insert(o[1], v);
        }
        // `OpImageQuerySizeLod` / `OpImageQuerySize` / `OpImageQueryLevels`: the host's shape.
        103 | 104 | 106 if hooks.image_query(i.op).is_some() => {
            let words = hooks.image_query(i.op).unwrap_or([0; 3]);
            let mut v = zero_of(&p.types, o[0]);
            match &mut v {
                Val::Comp(parts) => {
                    for (c, part) in parts.iter_mut().enumerate() {
                        *part = Val::Int(words[c.min(2)]);
                    }
                }
                other => *other = Val::Int(words[0]),
            }
            inv.vals.insert(o[1], v);
        }
        // `OpSampledImage`, `OpImage`: still the image's slot.
        86 | 100 => {
            let image = inv.get(o[2]);
            inv.vals.insert(o[1], image);
        }
        87..=98 | 101..=107 => {
            let mut v = zero_of(&p.types, o[0]);
            let slot = if let Val::Int(s) = inv.get(o[2]) { s } else { 0 };
            // The image operands behind the coordinate and a Dref or component: mask, then its ids.
            let more = |at: usize| ImageArgs { mask: o.get(at).copied().unwrap_or(0), words: o.get(at + 1..).unwrap_or(&[]).iter().map(|id| words_of(&inv.get(*id))).collect() };
            if (87..=95).contains(&i.op) {
                let args = more(if matches!(i.op, 89 | 90 | 93 | 94) { 5 } else { 4 });
                let coord = words_of(&inv.get(o[3]));
                if let Val::Comp(parts) = &mut v {
                    for (c, part) in parts.iter_mut().enumerate() {
                        if let Some(x) = hooks.texel_slot(slot, i.op, c as u32, &coord, &args) {
                            *part = match part { Val::Int(_) => Val::Int(x.to_bits()), _ => Val::Float(x) };
                        }
                    }
                }
            }
            // `OpImageGather`: the four texels' channel `component`, each the host's texel channel
            // (what the reference's `image_gather4*` answers).
            if i.op == 96 {
                let (coord, component) = (words_of(&inv.get(o[3])), inv.get(o[4]).u());
                if let Val::Comp(parts) = &mut v {
                    for part in parts.iter_mut() {
                        if let Some(x) = hooks.texel_slot(slot, i.op, component, &coord, &ImageArgs::default()) {
                            *part = match part { Val::Int(_) => Val::Int(x.to_bits()), _ => Val::Float(x) };
                        }
                    }
                }
            }
            inv.vals.insert(o[1], v);
        }
        99 => {
            let texel = match inv.get(o[2]) {
                Val::Comp(parts) => parts.iter().map(|x| match x { Val::Float(f) => f.to_bits(), other => other.u() }).collect::<Vec<u32>>(),
                other => vec![other.u()],
            };
            let mut four = [0u32; 4];
            four[..texel.len().min(4)].copy_from_slice(&texel[..texel.len().min(4)]);
            let at = inv.get(o[1]);
            let [x, y] = coord_of(&at);
            let z = if let Val::Comp(p) = &at { p.get(2).map_or(0, |v| v.u()) } else { 0 };
            let slot = if let Val::Int(s) = inv.get(o[0]) { s } else { 0 };
            hooks.image_write_slot(slot, [x, y, z], four);
        }
        61 | 227 => {
            let Val::Ptr(var, path) = inv.get(o[2]) else { panic!("load through a non-pointer") };
            let access = if i.op == 61 { Access::Read } else { Access::AtomicLoad };
            watch.access(inv, shared.contains_key(&var), var, &path, access);
            let v = read_var(inv, shared, var, &path);
            inv.vals.insert(o[1], v);
        }
        62 | 228 => {
            let (Val::Ptr(var, path), value) = (inv.get(o[0]), inv.get(o[if i.op == 62 { 1 } else { 3 }])) else {
                panic!("store through a non-pointer")
            };
            *inv.stores.entry(var).or_default() += 1;
            inv.undefined.remove(&var);
            let access = if i.op == 62 { Access::Write } else { Access::AtomicModify };
            watch.wrote(inv, shared.contains_key(&var), var, &path, access);
            store(root(inv, shared, var), &path, value);
        }
        229..=242 => {
            let Val::Ptr(var, path) = inv.get(o[2]) else { panic!("atomic through a non-pointer") };
            watch.access(inv, shared.contains_key(&var), var, &path, Access::AtomicModify);
            let old = read_var(inv, shared, var, &path);
            let word = |k: usize| o.get(k).map(|id| inv.get(*id).u());
            let new = atomic_new(i.op, old.u(), word(5).unwrap_or(0), word(6), word(7));
            store(root(inv, shared, var), &path, Val::Int(new));
            inv.vals.insert(o[1], old);
        }
        65 | 66 => {
            let Val::Ptr(var, mut path) = inv.get(o[2]) else { panic!("access chain of a non-pointer") };
            for index in &o[3..] {
                path.push(inv.get(*index).u() as usize);
            }
            // `UniformConstant`: a descriptor array.
            if p.class.get(&var) == Some(&0)
                && let Some(&slot) = path.last()
            {
                hooks.image_slot(slot as u32);
            }
            inv.vals.insert(o[1], Val::Ptr(var, path));
        }
        op if super::rayq::is_ray_query(op) => super::rayq::step(inv, hooks, op, o),
        _ => {
            let mut none = HashMap::new();
            if let Some((id, value)) = exec(&p.types, &inv.vals, &p.glsl_sets, &mut none, i.op, o) {
                // `ARCHDIFF_FTZ=1`: float arithmetic flushes subnormal results to zero, as the
                // console default mode (and the reference) does.
                let value = match value {
                    Val::Float(f) if f.is_subnormal() && matches!(i.op, 12 | 129 | 131 | 133 | 136 | 140 | 141 | 142 | 148) && ftz() => Val::Float(0.0f32.copysign(f)),
                    other => other,
                };
                inv.vals.insert(id, value);
            }
        }
    }
    Event::Next
}

/// A 2D integer image coordinate (`x`, `y`) as raw words.
/// Every word of `v`, flattened (an image coordinate for [`Hooks::texel_at`]).
fn words_of(v: &Val) -> Vec<u32> {
    match v {
        Val::Comp(p) => p.iter().flat_map(words_of).collect(),
        Val::Bool(b) => vec![u32::from(*b)],
        Val::Int(x) => vec![*x],
        Val::Half(h) => vec![u32::from(*h)],
        Val::Float(f) => vec![f.to_bits()],
        Val::Long(l) | Val::Phys(l) => vec![*l as u32, (*l >> 32) as u32],
        Val::Double(d) => vec![d.to_bits() as u32, (d.to_bits() >> 32) as u32],
        Val::Ptr(..) => Vec::new(),
    }
}

fn coord_of(v: &Val) -> [u32; 2] {
    match v {
        Val::Comp(p) if p.len() >= 2 => [p[0].u(), p[1].u()],
        other => [other.u(), 0],
    }
}

/// `ARCHDIFF_FTZ`, read once.
fn ftz() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARCHDIFF_FTZ").is_some())
}
