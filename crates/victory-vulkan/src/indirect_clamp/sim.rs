//! A CPU interpreter for the clamp shader's SPIR-V: just the instructions
//! glslang emits for it (scalar integer arithmetic, function variables,
//! structured branches, push-constant and physical-storage-buffer access,
//! `OpAtomicIAdd`). It exists so the *compiled module* -- not a Rust copy of
//! the rule -- is run against edge records. Any other opcode panics.

use std::collections::HashMap;

/// Device memory: regions of words at fake addresses.
#[derive(Default)]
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
    Push(u64),
    Gid,
    Var(u32),
    Mem(u64),
}

struct Inst {
    op: u16,
    w: Vec<u32>,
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

/// Runs invocation `gid` of the module over `mem` with `push` constants.
pub fn run(spirv: &[u32], push: &[u8], mem: &mut Memory, gid: u32) {
    let insts = parse(spirv);
    let mut width: HashMap<u32, u32> = HashMap::new();
    let mut pointer_types: Vec<u32> = Vec::new();
    let mut vals: HashMap<u32, Val> = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u64> = HashMap::new();
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    let mut entry = 0;
    for (n, i) in insts.iter().enumerate() {
        match i.op {
            20 => {
                width.insert(i.w[0], 1);
            }
            21 => {
                width.insert(i.w[0], i.w[1]);
            }
            32 => pointer_types.push(i.w[0]),
            41 | 42 => {
                vals.insert(i.w[1], Val::Int(u64::from(i.op == 41)));
            }
            43 => {
                let mut v = u64::from(i.w[2]);
                if i.w.len() > 3 {
                    v |= u64::from(i.w[3]) << 32;
                }
                vals.insert(i.w[1], Val::Int(v));
            }
            72 => {
                // OpMemberDecorate target member Offset n
                if i.w[2] == 35 {
                    offsets.insert((i.w[0], i.w[1]), u64::from(i.w[3]));
                }
            }
            59 => {
                // OpVariable: type, id, storage class
                match i.w[2] {
                    9 => {
                        vals.insert(i.w[1], Val::Push(0));
                    }
                    1 => {
                        vals.insert(i.w[1], Val::Gid);
                    }
                    _ => {}
                }
            }
            248 => {
                label_at.insert(i.w[0], n);
            }
            54 => entry = n,
            _ => {}
        }
    }
    // The struct type behind the push-constant variable, for member offsets.
    let push_struct = insts
        .iter()
        .find(|i| i.op == 59 && i.w[2] == 9)
        .map(|v| {
            let ptr = insts.iter().find(|i| i.op == 32 && i.w[0] == v.w[0]).unwrap();
            ptr.w[2]
        })
        .unwrap();
    let mask = |ty: u32, v: u64| match width.get(&ty).copied().unwrap_or(32) {
        64 => v,
        1 => v & 1,
        w => v & ((1u64 << w) - 1),
    };
    let int = |vals: &HashMap<u32, Val>, id: u32| match vals[&id] {
        Val::Int(v) => v,
        other => panic!("%{id} is {other:?}, not an integer"),
    };
    let mut vars: HashMap<u32, u64> = HashMap::new();
    let mut pc = entry + 1;
    let mut prev_label = 0;
    let mut cur_label = 0;
    loop {
        let i = &insts[pc];
        pc += 1;
        let w = &i.w;
        match i.op {
            248 => {
                prev_label = cur_label;
                cur_label = w[0];
            }
            59 => {
                vars.insert(w[1], 0);
                vals.insert(w[1], Val::Var(w[1]));
            }
            65 => {
                // OpAccessChain: type, id, base, indexes...
                let base = vals[&w[2]];
                let idx: Vec<u64> = w[3..].iter().map(|&x| int(&vals, x)).collect();
                let v = match base {
                    Val::Push(_) => Val::Push(offsets[&(push_struct, idx[0] as u32)]),
                    Val::Gid => Val::Gid,
                    Val::Mem(a) => Val::Mem(a + 4 * idx[1]),
                    other => panic!("access chain on {other:?}"),
                };
                vals.insert(w[1], v);
            }
            61 => {
                // OpLoad: type, id, pointer
                let loaded = match vals[&w[2]] {
                    Val::Push(off) if pointer_types.contains(&w[0]) => {
                        let b: [u8; 8] = push[off as usize..off as usize + 8].try_into().unwrap();
                        Val::Mem(u64::from_le_bytes(b))
                    }
                    Val::Push(off) => {
                        let b: [u8; 4] = push[off as usize..off as usize + 4].try_into().unwrap();
                        Val::Int(u64::from(u32::from_le_bytes(b)))
                    }
                    Val::Gid => Val::Int(u64::from(gid)),
                    Val::Var(id) => Val::Int(vars[&id]),
                    Val::Mem(a) => Val::Int(u64::from(*mem.slot(a))),
                    other => panic!("load from {other:?}"),
                };
                vals.insert(w[1], loaded);
            }
            62 => {
                // OpStore: pointer, value
                let v = int(&vals, w[1]);
                match vals[&w[0]] {
                    Val::Var(id) => {
                        vars.insert(id, v);
                    }
                    Val::Mem(a) => *mem.slot(a) = v as u32,
                    other => panic!("store to {other:?}"),
                }
            }
            // OpConvertPtrToU
            117 => {
                let Val::Mem(a) = vals[&w[2]] else { panic!("not a pointer") };
                vals.insert(w[1], Val::Int(a));
            }
            // OpUConvert
            113 => {
                let v = mask(w[0], int(&vals, w[2]));
                vals.insert(w[1], Val::Int(v));
            }
            128 | 132 | 196 | 197 | 198 | 199 | 134 => {
                // IAdd, IMul, ShiftLeftLogical(196), BitwiseOr, Xor, And, UDiv(134)
                let (a, b) = (int(&vals, w[2]), int(&vals, w[3]));
                let r = match i.op {
                    128 => a.wrapping_add(b),
                    132 => a.wrapping_mul(b),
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
            167 | 166 | 168 => {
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
                let Val::Mem(a) = vals[&w[2]] else { panic!("atomic on a non-buffer") };
                let add = int(&vals, w[5]) as u32;
                let slot = mem.slot(a);
                let old = *slot;
                *slot = old.wrapping_add(add);
                vals.insert(w[1], Val::Int(u64::from(old)));
            }
            245 => {
                // OpPhi: type, id, (value, parent)*
                let from = w[2..].chunks(2).find(|p| p[1] == prev_label).expect("phi parent");
                let v = vals[&from[0]];
                vals.insert(w[1], v);
            }
            247 | 246 => {}
            249 => pc = label_at[&w[0]],
            250 => {
                let target = if int(&vals, w[0]) != 0 { w[1] } else { w[2] };
                pc = label_at[&target];
            }
            253 | 254 => return,
            op => panic!("opcode {op} is not supported by the clamp simulator"),
        }
    }
}
