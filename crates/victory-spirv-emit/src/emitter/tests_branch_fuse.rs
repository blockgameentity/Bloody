//! Tests for `VICTORY_BRANCH_FUSE` (`emitter/branch_fuse.rs`): chains of selections with every shape of arm and memory traffic
//! between them against the simulator, `spirv-val`, what must be refused, the switch, and the cached tiled-lighting programs.

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::Id;
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::branch_fuse::{self, run};
use super::guard_spv::to_words;
use super::sim::{self, mem::Hooks};

const BASE: u64 = 0x2000_0000;

/// Eight words of title memory, and the log of its stores.
struct Memory {
    storage: Vec<u64>,
    words: [u32; 8],
    stores: Vec<(u64, u64)>,
}

impl Hooks for Memory {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, a: u64, _b: u32) -> u64 {
        self.words[((a - BASE) / 4) as usize].into()
    }
    fn store(&mut self, a: u64, _b: u32, v: u64) {
        self.words[((a - BASE) / 4) as usize] = v as u32;
        self.stores.push((a, v));
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn validate(spv: &[u8], tag: &str) {
    let path = std::env::temp_dir().join(format!("branch_fuse_{}_{tag}.spv", std::process::id()));
    std::fs::write(&path, spv).unwrap();
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    if let Ok(out) = out {
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

fn count(spv: &[u8], op: Op) -> usize {
    to_words(spv).unwrap().1.iter().filter(|i| i.op == op as u32).count()
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
}

/// What the code of a module may hold.
#[derive(Clone, Copy)]
struct Kind {
    selections: usize,
    /// One in this many instructions touches title memory or the variable; 0 = none.
    memory: usize,
    /// Atomics between the selections.
    barrier: bool,
    /// A condition of its own for every selection.
    conditions: bool,
}

struct Code<'a> {
    b: &'a mut Builder,
    rng: &'a mut Rng,
    u32_: Id,
    pointers: Vec<Id>,
    kind: Kind,
}

impl Code<'_> {
    /// Some instructions over `pool`, whose results join it.
    fn some(&mut self, pool: &mut Vec<Id>, n: usize) {
        for _ in 0..n {
            let pick = |r: &mut Rng, p: &[Id]| p[p.len() - 1 - r.below(p.len().min(6))];
            let (x, y) = (pick(self.rng, pool), pick(self.rng, pool));
            if self.kind.memory > 0 && self.rng.below(self.kind.memory) == 0 {
                let k = self.rng.below(self.pointers.len());
                let p = self.pointers[k];
                let title = k > 0;
                match (self.rng.below(2) == 0, title) {
                    (true, true) => self.b.store_aligned(p, x, 4),
                    (true, false) => self.b.store(p, x),
                    (false, true) => pool.push(self.b.load_aligned(self.u32_, p, 4)),
                    (false, false) => pool.push(self.b.load(self.u32_, p)),
                }
                continue;
            }
            pool.push(match self.rng.below(3) {
                0 => self.b.iadd(self.u32_, x, y),
                1 => self.b.bitwise_xor(self.u32_, x, y),
                _ => self.b.imul(self.u32_, x, y),
            });
        }
    }
}

/// A chain of selections on one condition, their phis feeding what follows; the last values are stored.
fn chain(rng: &mut Rng, kind: Kind) -> Vec<u8> {
    let mut b = Builder::new();
    for c in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses] {
        b.capability(c);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let (void, bool_, u32_, u64_) = (b.void(), b.bool(), b.int(32, false), b.int(64, false));
    let array = b.runtime_array(u64_);
    let block = b.struct_of(&[array]);
    b.decorate(block, Decoration::Block, &[]);
    b.member_decorate(block, 0, Decoration::Offset, &[0]);
    b.decorate(array, Decoration::ArrayStride, &[8]);
    let sb_ptr = b.pointer(StorageClass::StorageBuffer, u64_);
    let title_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let private_ptr = b.pointer(StorageClass::Private, u32_);
    let sb = b.variable(block, StorageClass::StorageBuffer, None);
    b.decorate(sb, Decoration::DescriptorSet, &[0]);
    b.decorate(sb, Decoration::Binding, &[0]);
    let _ = private_ptr;
    let private = b.variable(u32_, StorageClass::Private, None);
    let index: Vec<Id> = (0..4).map(|k| b.constant_u32(k)).collect();
    let order = b.constant_u32(0x48);
    let offsets: Vec<Id> = (0..3).map(|k| b.constant_u64(4 * k)).collect();
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb, private]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);

    let word = |b: &mut Builder, k: usize| {
        let p = b.access_chain(sb_ptr, sb, &[index[0], index[k]]);
        b.load(u64_, p)
    };
    let (address, x, c) = (word(&mut b, 0), word(&mut b, 1), word(&mut b, 2));
    let (x, c) = (b.uconvert(u32_, x), b.uconvert(u32_, c));
    let mut cond = b.inotequal(bool_, c, index[0]);
    let mut pointers = vec![private];
    for o in offsets {
        let a = b.iadd(u64_, address, o);
        pointers.push(b.convert_u_to_ptr(title_ptr, a));
    }
    b.store(private, x);
    let last = pointers[3];
    let mut pool = vec![index[3], x, c];
    let mut at = main.entry;
    let mut code = Code { b: &mut b, rng, u32_, pointers, kind };
    for n in 0..kind.selections {
        let many = code.rng.below(6);
        code.some(&mut pool, many);
        if n > 0 && kind.barrier {
            code.b.memory_barrier(index[1].0, order.0);
        }
        if n > 0 && kind.conditions {
            let v = code.b.iadd(u32_, pool[pool.len() - 1], index[1 + n % 3]);
            pool.push(v);
            cond = code.b.inotequal(bool_, v, index[1]);
        }
        let merge = code.b.reserve_label();
        // Both arms, or one of them straight to the merge.
        let has = [[true, true], [true, false], [false, true]][code.rng.below(3)];
        let arms = has.map(|h| if h { code.b.reserve_label() } else { merge });
        code.b.selection_merge(merge, 0);
        code.b.branch_conditional(cond, arms[0], arms[1]);
        let mut ends = Vec::new();
        for side in 0..2 {
            let mut own = pool.clone();
            if has[side] {
                code.b.label(arms[side].label);
                let many = 1 + code.rng.below(5);
                code.some(&mut own, many);
                code.b.branch(merge);
            }
            let values: Vec<Id> = (0..2).map(|_| own[own.len() - 1 - code.rng.below(3)]).collect();
            ends.push((values, if has[side] { arms[side] } else { at }));
        }
        at = code.b.label(merge.label);
        let phis = code.rng.below(3);
        for k in 0..phis {
            pool.push(code.b.phi(u32_, &[(ends[0].0[k], ends[0].1), (ends[1].0[k], ends[1].1)]));
        }
    }
    code.some(&mut pool, 3);
    let mut sum = pool[0];
    for &v in &pool[1..] {
        sum = b.imul(u32_, sum, index[3]);
        sum = b.iadd(u32_, sum, v);
    }
    b.store_aligned(last, sum, 4);
    b.return_void();
    b.end_function(main);
    b.finish()
}

fn result(spv: &[u8], x: u64, c: u64) -> ([u32; 8], Vec<(u64, u64)>) {
    let mut m = Memory { storage: vec![BASE, x, c, 0], words: [3, 5, 7, 11, 13, 17, 19, 23], stores: Vec::new() };
    sim::run_hooked(spv, &[], &mut m);
    (m.words, m.stores)
}

/// Selections fused over `n` modules of `kind`; each runs as before, its stores in the same order.
fn soak(seed: u64, n: usize, kind: Kind) -> usize {
    let mut rng = Rng(seed);
    let mut total = 0;
    for k in 0..n {
        let old = chain(&mut rng, kind);
        let Some((new, fused)) = run(&old) else { continue };
        total += fused;
        assert_eq!(count(&new, Op::SelectionMerge) + fused, count(&old, Op::SelectionMerge));
        if k % 8 == 0 {
            validate(&old, "old");
        }
        validate(&new, &format!("{seed:x}-{k}"));
        for (x, c) in [(1, 0), (1, 1), (0xdead_beef, 0), (0x1234_5678, 9)] {
            assert_eq!(result(&old, x, c), result(&new, x, c), "module {k} of {seed:#x}, x={x:#x} c={c}");
        }
    }
    total
}

const PLAIN: Kind = Kind { selections: 4, memory: 0, barrier: false, conditions: false };

#[test]
fn chains_without_memory_run_as_before() {
    let fused = soak(0x9e37_79b9_7f4a_7c15, 300, PLAIN);
    assert!(fused > 300, "{fused} fused");
}

#[test]
fn accesses_keep_their_order() {
    let fused = soak(0x1357_9bdf_0246_8ace, 500, Kind { memory: 5, ..PLAIN });
    assert!(fused > 50, "{fused} fused");
}

#[test]
fn other_conditions_are_left_alone() {
    assert_eq!(soak(0xfeed_f00d, 60, Kind { conditions: true, ..PLAIN }), 0);
}

#[test]
fn no_access_crosses_a_barrier() {
    let mut rng = Rng(77);
    for k in 0..200 {
        let old = chain(&mut rng, Kind { selections: 2, memory: 2, barrier: true, conditions: false });
        let Some((new, _)) = run(&old) else { continue };
        validate(&new, &format!("barrier-{k}"));
        // The accesses on either side of the barrier, in program order of the one that runs.
        for c in [0, 1] {
            assert_eq!(result(&old, 5, c), result(&new, 5, c));
        }
        let sides = |spv: &[u8]| {
            let (_, insts) = to_words(spv).unwrap();
            let at = insts.iter().position(|i| i.op == Op::MemoryBarrier as u32).unwrap();
            let n = |s: &[super::guard_spv::Inst]| s.iter().filter(|i| [Op::Load as u32, Op::Store as u32].contains(&i.op)).count();
            (n(&insts[..at]), n(&insts[at..]))
        };
        assert_eq!(sides(&old), sides(&new), "module {k}");
    }
}

#[test]
fn switch_is_default_on() {
    let base = (1..50).map(|s| chain(&mut Rng(s), PLAIN)).find(|m| run(m).is_some()).unwrap();
    for (value, changes) in [(None, true), (Some("0"), false), (Some("1"), true)] {
        // SAFETY: nextest runs each test in its own process.
        unsafe {
            match value {
                Some(v) => std::env::set_var("VICTORY_BRANCH_FUSE", v),
                None => std::env::remove_var("VICTORY_BRANCH_FUSE"),
            }
        }
        let mut m = base.clone();
        branch_fuse::apply(&mut m);
        assert_eq!(m != base, changes, "{value:?}");
    }
    unsafe { std::env::remove_var("VICTORY_BRANCH_FUSE") };
}

/// The module of a cache entry: its words up to the last `OpFunctionEnd`, before the entry's own fields.
fn module_of(entry: &[u8]) -> &[u8] {
    let word = |k: usize| entry.get(4 * k..4 * k + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let (mut at, mut end) = (5, 5);
    while word(at) >> 16 != 0 {
        let op = word(at) & 0xffff;
        at += (word(at) >> 16) as usize;
        if op == Op::FunctionEnd as u32 {
            end = at;
        }
    }
    &entry[..4 * end]
}

/// `BRANCH_FUSE_CACHE=<folder of a translator's SPIR-V>`: the tiled-lighting programs of a run, before and after.
#[test]
fn cached_tiled_lighting_programs() {
    let Some(cache) = std::env::var_os("BRANCH_FUSE_CACHE").map(std::path::PathBuf::from) else { return };
    for h in ["000d0757f026318b", "ed39f2d03ec43980", "5ff099d1eb896669", "8a807bf7cf216f60", "ed5c57c12bcda081"] {
        let raw = std::process::Command::new("zstd").arg("-dc").arg(cache.join(&h[..2]).join(format!("{h}.zst"))).output();
        let raw = raw.expect("zstd").stdout;
        let old = module_of(&raw);
        let Some((new, fused)) = run(old) else {
            eprintln!("{h} nothing to fuse");
            continue;
        };
        validate(&new, h);
        if let Some(dir) = std::env::var_os("BRANCH_FUSE_OUT") {
            std::fs::write(std::path::Path::new(&dir).join(format!("{h}.spv")), &new).unwrap();
        }
        let n = |s: &[u8]| {
            let ops = [Op::SelectionMerge, Op::Phi, Op::Load, Op::SampledImage].map(|o| count(s, o));
            (s.len() / 4, to_words(s).unwrap().1.len(), ops)
        };
        eprintln!("{h} fused {fused}: (words, instructions, [selections, phis, loads, sampled images]) {:?} -> {:?}", n(old), n(&new));
        assert!(run(&new).is_none_or(|(_, again)| again < fused));
    }
}
