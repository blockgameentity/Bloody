//! A CPU interpreter for the clamp shaders' SPIR-V: just the instructions
//! glslang emits for them (scalar integer arithmetic, function variables,
//! structured branches and loops, push-constant blocks with arrays of structs,
//! physical-storage-buffer access, `OpAtomicIAdd`). It exists so the *compiled
//! module* -- not a Rust copy of the rule -- is run against edge records. Any
//! other opcode panics.

use std::collections::{HashMap, HashSet};

/// Device memory: regions of words at fake addresses.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Memory {
    regions: Vec<(u64, Vec<u32>)>,
}

impl Memory {
    pub fn add(&mut self, base: u64, words: Vec<u32>) {
        self.regions.push((base, words));
    }

    pub fn words(&self, base: u64) -> &[u32] {
        &self.regions.iter().find(|r| r.0 == base).expect("region").1
    }

    fn slot(&mut self, addr: u64) -> &mut u32 {
        for (base, w) in &mut self.regions {
            if addr >= *base && addr < *base + 4 * w.len() as u64 {
                assert_eq!(addr % 4, 0, "unaligned access");
                return &mut w[((addr - *base) / 4) as usize];
            }
        }
        panic!("access to {addr:#x} is outside every buffer");
    }
}

#[derive(Clone, Copy, Debug)]
enum Val {
    Int(u64),
    /// A place in the push block: byte offset and the type there.
    Push(u64, u32),
    /// A built-in input vector, or one component of it.
    Input(u32),
    Component(u32, u64),
    Var(u32),
    Mem(u64),
}

struct Inst {
    op: u16,
    w: Vec<u32>,
}

/// `BuiltIn` values of the compute inputs.
const WORKGROUP_ID: u32 = 26;
const LOCAL_INVOCATION_ID: u32 = 27;
const GLOBAL_INVOCATION_ID: u32 = 28;

/// A parsed module.
pub struct Module {
    insts: Vec<Inst>,
    width: HashMap<u32, u32>,
    pointer_types: HashSet<u32>,
    members: HashMap<u32, Vec<u32>>,
    elements: HashMap<u32, u32>,
    strides: HashMap<u32, u64>,
    offsets: HashMap<(u32, u32), u64>,
    /// Constants and global variables.
    globals: HashMap<u32, Val>,
    label_at: HashMap<u32, usize>,
    entry: usize,
}

fn parse(words: &[u32]) -> Vec<Inst> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        out.push(Inst {
            op: (words[i] & 0xffff) as u16,
            w: words[i + 1..i + n].to_vec(),
        });
        i += n;
    }
    out
}

impl Module {
    pub fn new(spirv: &[u32]) -> Module {
        let mut m = Module {
            insts: parse(spirv),
            width: HashMap::new(),
            pointer_types: HashSet::new(),
            members: HashMap::new(),
            elements: HashMap::new(),
            strides: HashMap::new(),
            offsets: HashMap::new(),
            globals: HashMap::new(),
            label_at: HashMap::new(),
            entry: 0,
        };
        let mut pointees = HashMap::new();
        let mut builtins = HashMap::new();
        for (n, i) in m.insts.iter().enumerate() {
            let w = &i.w;
            match i.op {
                20 => {
                    m.width.insert(w[0], 1);
                }
                21 => {
                    m.width.insert(w[0], w[1]);
                }
                28 => {
                    m.elements.insert(w[0], w[1]);
                }
                30 => {
                    m.members.insert(w[0], w[1..].to_vec());
                }
                32 => {
                    m.pointer_types.insert(w[0]);
                    pointees.insert(w[0], w[2]);
                }
                41 | 42 => {
                    m.globals.insert(w[1], Val::Int(u64::from(i.op == 41)));
                }
                43 => {
                    let mut v = u64::from(w[2]);
                    if w.len() > 3 {
                        v |= u64::from(w[3]) << 32;
                    }
                    m.globals.insert(w[1], Val::Int(v));
                }
                // OpDecorate target ArrayStride(6) | BuiltIn(11) n
                71 if w[1] == 6 => {
                    m.strides.insert(w[0], u64::from(w[2]));
                }
                71 if w[1] == 11 => {
                    builtins.insert(w[0], w[2]);
                }
                // OpMemberDecorate target member Offset(35) n
                72 if w[2] == 35 => {
                    m.offsets.insert((w[0], w[1]), u64::from(w[3]));
                }
                // OpVariable: type, id, storage class (9 push constant, 1 input)
                59 if w[2] == 9 => {
                    m.globals.insert(w[1], Val::Push(0, pointees[&w[0]]));
                }
                59 if w[2] == 1 => {
                    m.globals.insert(w[1], Val::Input(builtins[&w[1]]));
                }
                248 => {
                    m.label_at.insert(w[0], n);
                }
                54 => m.entry = n,
                _ => {}
            }
        }
        m
    }

    /// Runs global invocation `gid` (groups of 64) over `mem` with `push` constants.
    pub fn run(&self, push: &[u8], mem: &mut Memory, gid: u32) {
        let mut vals: HashMap<u32, Val> = HashMap::new();
        let mut vars: HashMap<u32, Val> = HashMap::new();
        let mask = |ty: u32, v: u64| match self.width.get(&ty).copied().unwrap_or(32) {
            64 => v,
            1 => v & 1,
            w => v & ((1u64 << w) - 1),
        };
        let get = |vals: &HashMap<u32, Val>, id: u32| match vals.get(&id) {
            Some(v) => *v,
            None => self.globals[&id],
        };
        let int = |vals: &HashMap<u32, Val>, id: u32| match get(vals, id) {
            Val::Int(v) => v,
            other => panic!("%{id} is {other:?}, not an integer"),
        };
        let mut pc = self.entry + 1;
        let mut prev_label = 0;
        let mut cur_label = 0;
        loop {
            let i = &self.insts[pc];
            pc += 1;
            let w = &i.w;
            match i.op {
                248 => {
                    prev_label = cur_label;
                    cur_label = w[0];
                }
                59 => {
                    vals.insert(w[1], Val::Var(w[1]));
                }
                65 => {
                    // OpAccessChain: type, id, base, indexes...
                    let idx: Vec<u64> = w[3..].iter().map(|&x| int(&vals, x)).collect();
                    let v = match get(&vals, w[2]) {
                        Val::Push(mut off, mut ty) => {
                            for k in idx {
                                if let Some(members) = self.members.get(&ty) {
                                    off += self.offsets[&(ty, k as u32)];
                                    ty = members[k as usize];
                                } else {
                                    off += self.strides[&ty] * k;
                                    ty = self.elements[&ty];
                                }
                            }
                            Val::Push(off, ty)
                        }
                        Val::Input(builtin) => Val::Component(builtin, idx[0]),
                        Val::Mem(a) => Val::Mem(a + 4 * idx[1]),
                        other => panic!("access chain on {other:?}"),
                    };
                    vals.insert(w[1], v);
                }
                61 => {
                    // OpLoad: type, id, pointer
                    let wide = |off: u64| u64::from_le_bytes(push[off as usize..off as usize + 8].try_into().unwrap());
                    let loaded = match get(&vals, w[2]) {
                        Val::Push(off, _) if self.pointer_types.contains(&w[0]) => Val::Mem(wide(off)),
                        Val::Push(off, _) if self.width.get(&w[0]) == Some(&64) => Val::Int(wide(off)),
                        Val::Push(off, _) => {
                            let b: [u8; 4] = push[off as usize..off as usize + 4].try_into().unwrap();
                            Val::Int(u64::from(u32::from_le_bytes(b)))
                        }
                        Val::Component(builtin, axis) => Val::Int(u64::from(match (builtin, axis) {
                            (WORKGROUP_ID, 0) => gid / 64,
                            (LOCAL_INVOCATION_ID, 0) => gid % 64,
                            (GLOBAL_INVOCATION_ID, 0) => gid,
                            other => panic!("input {other:?}"),
                        })),
                        Val::Var(id) => vars[&id],
                        Val::Mem(a) => Val::Int(u64::from(*mem.slot(a))),
                        other => panic!("load from {other:?}"),
                    };
                    vals.insert(w[1], loaded);
                }
                62 => {
                    // OpStore: pointer, value
                    let value = get(&vals, w[1]);
                    match (get(&vals, w[0]), value) {
                        (Val::Var(id), _) => {
                            vars.insert(id, value);
                        }
                        (Val::Mem(a), Val::Int(v)) => *mem.slot(a) = v as u32,
                        other => panic!("store to {other:?}"),
                    }
                }
                // OpConvertPtrToU
                117 => {
                    let Val::Mem(a) = get(&vals, w[2]) else { panic!("not a pointer") };
                    vals.insert(w[1], Val::Int(a));
                }
                // OpConvertUToPtr
                120 => {
                    let a = int(&vals, w[2]);
                    vals.insert(w[1], Val::Mem(a));
                }
                // OpUConvert
                113 => {
                    let v = mask(w[0], int(&vals, w[2]));
                    vals.insert(w[1], Val::Int(v));
                }
                128 | 130 | 132 | 134 | 194 | 196 | 197 | 198 | 199 => {
                    // IAdd, ISub, IMul, UDiv(134), shifts (194, 196), Or, Xor, And
                    let (a, b) = (int(&vals, w[2]), int(&vals, w[3]));
                    let r = match i.op {
                        128 => a.wrapping_add(b),
                        130 => a.wrapping_sub(b),
                        132 => a.wrapping_mul(b),
                        194 => a >> b,
                        196 => a << b,
                        197 => a | b,
                        198 => a ^ b,
                        199 => a & b,
                        _ => a / b,
                    };
                    vals.insert(w[1], Val::Int(mask(w[0], r)));
                }
                170 | 171 | 172 | 174 | 176 | 178 => {
                    // IEqual, INotEqual, UGreaterThan, UGreaterThanEqual, ULessThan, ...
                    let (a, b) = (int(&vals, w[2]), int(&vals, w[3]));
                    let r = match i.op {
                        170 => a == b,
                        171 => a != b,
                        172 => a > b,
                        174 => a >= b,
                        176 => a < b,
                        _ => a <= b,
                    };
                    vals.insert(w[1], Val::Int(u64::from(r)));
                }
                166..=168 => {
                    // LogicalOr(166), LogicalAnd(167), LogicalNot(168)
                    let a = int(&vals, w[2]) != 0;
                    let r = match i.op {
                        168 => !a,
                        166 => a || int(&vals, w[3]) != 0,
                        _ => a && int(&vals, w[3]) != 0,
                    };
                    vals.insert(w[1], Val::Int(u64::from(r)));
                }
                169 => {
                    // OpSelect: type, id, cond, a, b
                    let c = int(&vals, w[2]) != 0;
                    let r = int(&vals, if c { w[3] } else { w[4] });
                    vals.insert(w[1], Val::Int(r));
                }
                12 => {
                    // OpExtInst: type, id, set, instruction, operands (UMin = 38)
                    assert_eq!(w[3], 38, "only UMin is supported");
                    let r = int(&vals, w[4]).min(int(&vals, w[5]));
                    vals.insert(w[1], Val::Int(r));
                }
                234 => {
                    // OpAtomicIAdd: type, id, pointer, scope, semantics, value
                    let Val::Mem(a) = get(&vals, w[2]) else { panic!("atomic on a non-buffer") };
                    let add = int(&vals, w[5]) as u32;
                    let slot = mem.slot(a);
                    let old = *slot;
                    *slot = old.wrapping_add(add);
                    vals.insert(w[1], Val::Int(u64::from(old)));
                }
                245 => {
                    // OpPhi: type, id, (value, parent)*
                    let from = w[2..].chunks(2).find(|p| p[1] == prev_label).expect("phi parent");
                    let v = get(&vals, from[0]);
                    vals.insert(w[1], v);
                }
                246 | 247 => {}
                249 => pc = self.label_at[&w[0]],
                250 => {
                    let target = if int(&vals, w[0]) != 0 { w[1] } else { w[2] };
                    pc = self.label_at[&target];
                }
                253 | 254 => return,
                op => panic!("opcode {op} is not supported by the clamp simulator"),
            }
        }
    }
}

/// Runs invocation `gid` of the module over `mem` with `push` constants.
pub fn run(spirv: &[u32], push: &[u8], mem: &mut Memory, gid: u32) {
    Module::new(spirv).run(push, mem, gid);
}
