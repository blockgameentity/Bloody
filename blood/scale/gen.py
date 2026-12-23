import sys,os
n=int(sys.argv[1]); root=sys.argv[2]
# `fast`: Rust with the hash and allocator this project uses, instead of std's.
fast=len(sys.argv)>3 and sys.argv[3]=='fast'
B='''namespace big.m@I

@derive(Copy, Eq)
pub enum Op { Nop, Load { reg: u64, value: u64 }, Add { dst: u64, a: u64, b: u64 }, Xor { dst: u64, a: u64, b: u64 }, Shift { dst: u64, by: u64 } }

pub struct Program { ops: Vec<Op>, names: Map<str, u64>, loads: u64 = 0 }

pub trait Cost {
    fn cost(x: Self) -> u64
}

impl Cost for Op {
    fn cost(x: Op) -> u64 {
        match x {
            .Nop => 0,
            .Load { value, .. } => 1 + value % 3,
            .Add { .. } => @K,
            .Xor { .. } => 2,
            .Shift { by, .. } => by,
        }
    }
}

fn total<T: Cost>(items: [T]) -> u64 {
    let sum: u64 = 0
    for item in items { sum += T.cost(item) }
    sum
}

fn next(mut seed: u64) -> u64 {
    seed = seed ^ (seed << 13)
    seed = seed ^ (seed >> 7)
    seed = seed ^ (seed << 17)
    seed
}

pub fn build(count: u64) -> Program {
    let p = Program { ops: [], names: Map.new() }
    let seed: u64 = @S
    for i in 0..count {
        let r = next(mut seed)
        let dst = r % 8
        let a = (r >> 8) % 8
        let b = (r >> 16) % 8
        let kind = (r >> 24) % 5
        let op: Op = if kind == 0 {
            .Nop
        } else if kind == 1 {
            p.loads += 1
            .Load { reg: dst, value: r >> 40 }
        } else if kind == 2 {
            .Add { dst, a, b }
        } else if kind == 3 {
            .Xor { dst, a, b }
        } else {
            .Shift { dst, by: 1 + a }
        }
        p.ops.push(op)
        if i % 7 == 0 { p.names.insert("op$i", i) }
    }
    p
}

@overflow(wrap)
pub fn Program.run(p: Program) -> u64 {
    let regs: [u64; 8] = [@Ku64; 8]
    for op in p.ops {
        match op {
            .Nop => {},
            .Load { reg, value } => { regs[reg] = value },
            .Add { dst, a, b } => { regs[dst] = regs[a] + regs[b] },
            .Xor { dst, a, b } => { regs[dst] = regs[a] ^ regs[b] },
            .Shift { dst, by } => { regs[dst] = regs[dst] << by },
        }
    }
    let out: u64 = 0
    for r in regs { out = out * 31 + r }
    out
}

fn words(text: str) -> Vec<str> {
    let out: Vec<str> = []
    let word = ""
    for c in std.bytes.of_str(text) {
        if c == 32u8 {
            if word.len() > 0 { out.push(word.clone()) }
            word = ""
        } else {
            word.push("x")
        }
    }
    if word.len() > 0 { out.push(word) }
    out
}

@overflow(wrap)
pub fn answer(count: u64) -> u64 {
    let p = build(count)
    let costly: u64 = 0
    for op in p.ops { if Op.cost(op) > 2 { costly += 1 } }
    let found: u64 = 0
    for i in 0..count { if p.names.contains("op$i") { found += 1 } }
    p.run() + total(p.ops) + costly * 3 + found + p.loads + words("the module @I has some words").len()
}
'''
R='''use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op { Nop, Load { reg: u64, value: u64 }, Add { dst: u64, a: u64, b: u64 }, Xor { dst: u64, a: u64, b: u64 }, Shift { dst: u64, by: u64 } }

pub struct Program { ops: Vec<Op>, names: HashMap<String, u64>, loads: u64 }

pub trait Cost {
    fn cost(&self) -> u64;
}

impl Cost for Op {
    fn cost(&self) -> u64 {
        match *self {
            Op::Nop => 0,
            Op::Load { value, .. } => 1 + value % 3,
            Op::Add { .. } => @K,
            Op::Xor { .. } => 2,
            Op::Shift { by, .. } => by,
        }
    }
}

fn total<T: Cost>(items: &[T]) -> u64 {
    let mut sum: u64 = 0;
    for item in items { sum += item.cost() }
    sum
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

pub fn build(count: u64) -> Program {
    let mut p = Program { ops: vec![], names: HashMap::new(), loads: 0 };
    let mut seed: u64 = @S;
    for i in 0..count {
        let r = next(&mut seed);
        let dst = r % 8;
        let a = (r >> 8) % 8;
        let b = (r >> 16) % 8;
        let kind = (r >> 24) % 5;
        let op: Op = if kind == 0 {
            Op::Nop
        } else if kind == 1 {
            p.loads += 1;
            Op::Load { reg: dst, value: r >> 40 }
        } else if kind == 2 {
            Op::Add { dst, a, b }
        } else if kind == 3 {
            Op::Xor { dst, a, b }
        } else {
            Op::Shift { dst, by: 1 + a }
        };
        p.ops.push(op);
        if i % 7 == 0 { p.names.insert(format!("op{i}"), i); }
    }
    p
}

impl Program {
    pub fn run(&self) -> u64 {
        let mut regs: [u64; 8] = [@Ku64; 8];
        for op in &self.ops {
            match *op {
                Op::Nop => {}
                Op::Load { reg, value } => { regs[reg as usize] = value }
                Op::Add { dst, a, b } => { regs[dst as usize] = regs[a as usize].wrapping_add(regs[b as usize]) }
                Op::Xor { dst, a, b } => { regs[dst as usize] = regs[a as usize] ^ regs[b as usize] }
                Op::Shift { dst, by } => { regs[dst as usize] <<= by }
            }
        }
        let mut out: u64 = 0;
        for r in regs { out = out.wrapping_mul(31).wrapping_add(r) }
        out
    }
}

fn words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut word = String::new();
    for c in text.bytes() {
        if c == 32u8 {
            if word.len() > 0 { out.push(word.clone()) }
            word = String::new();
        } else {
            word.push_str("x");
        }
    }
    if word.len() > 0 { out.push(word) }
    out
}

pub fn answer(count: u64) -> u64 {
    let p = build(count);
    let mut costly: u64 = 0;
    for op in &p.ops { if op.cost() > 2 { costly += 1 } }
    let mut found: u64 = 0;
    for i in 0..count { if p.names.contains_key(&format!("op{i}")) { found += 1 } }
    p.run().wrapping_add(total(&p.ops)).wrapping_add(costly * 3).wrapping_add(found).wrapping_add(p.loads)
        .wrapping_add(words("the module @I has some words").len() as u64)
}
'''
def w(p,s):
    os.makedirs(os.path.dirname(p),exist_ok=True); open(p,'w').write(s)
if fast: R=R.replace('use std::collections::HashMap;','use rustc_hash::FxHashMap as HashMap;').replace('HashMap::new()','HashMap::default()')
def f(t,i): return t.replace('@I',str(i)).replace('@K',str(3+i%5)).replace('@S',str(88172645463325252+i*7919))
for i in range(n):
    w(f'{root}/bl/m{i}.blood',f(B,i)); w(f'{root}/rs/src/m{i}.rs',f(R,i))
w(f'{root}/bl/package.blood','Package { name: "big", entry: "big.main.main" }\n')
w(f'{root}/bl/main.blood','namespace big.main\n\n@overflow(wrap)\npub fn main() -> u8 needs { std.sys.Stdio } {\n    let sum: u64 = 0\n'+''.join(f'    sum += big.m{i}.answer(2000)\n' for i in range(n))+'    std.sys.Stdio.eprintln("$sum")\n    0\n}\n')
w(f'{root}/rs/src/main.rs',''.join(f'mod m{i};\n' for i in range(n))+('#[global_allocator]\nstatic GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;\n' if fast else '')+'fn main() {\n    let mut sum: u64 = 0;\n'+''.join(f'    sum = sum.wrapping_add(m{i}::answer(2000));\n' for i in range(n))+'    println!("{sum}");\n}\n')
w(f'{root}/rs/Cargo.toml','[package]\nname = "big"\nversion = "0.1.0"\nedition = "2024"\n[workspace]\n'+('[dependencies]\nmimalloc = "0.1"\nrustc-hash = "2"\n' if fast else ''))
