//! Which programs of an archive translate to a different module with `VICTORY_BUILT_STRIDE=0`,
//! and separately with `VICTORY_LITERAL_MASK=0`. Only programs that can be affected are
//! translated (decode and resource tracking pick them), on every core.
//!
//! `cargo run --release -p victory-shaders --example switch_census -- <shaders.rpf> <out.tsv>`
//!
//! The TSV has `switch hash stage name` per changed program, `stride0 hash offset name` per
//! `idxen` access whose built descriptor has stride 0, and `error ...` for a program that did
//! not translate. Host wave 32, the other switches at their defaults.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;

use rayon::prelude::*;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::psv::Psv;
use victory_shader::resource::{self, REGISTER, Source};
use victory_shader::{Container, FourCC, NativeProgram, native_programs};
use victory_shaders::{names, sources::sources};

struct Candidate {
    hash: String,
    program: NativeProgram,
    psv: Option<std::sync::Arc<Psv>>,
    stride: bool,
    literal: bool,
    stride0: Vec<usize>,
}

/// Whether an `idxen` access goes through a built root descriptor, and where its stride is 0.
fn built(program: &NativeProgram) -> (bool, Vec<usize>) {
    let none = (false, Vec::new());
    let Ok(ir) = victory_shader::spill::build(program) else { return none };
    let Ok(res) = resource::track(&ir, &program.layout, program.stage, None) else { return (true, Vec::new()) };
    let (mut any, mut zero) = (false, Vec::new());
    for d in &res.descriptors {
        let inst = &ir.blocks[d.site.0].insts[d.site.1];
        if !matches!(inst.fields, Fields::Buffer { idxen: true, .. }) {
            continue;
        }
        let strides: BTreeSet<Option<u32>> = d
            .source
            .leaves()
            .into_iter()
            .map(|leaf| match leaf {
                Source::Built { address, bits, .. } if address.param != REGISTER => Some(bits >> 16 & 0x3fff),
                _ => None,
            })
            .collect();
        any |= strides.iter().any(Option::is_some);
        if strides.len() == 1 && strides.contains(&Some(0)) {
            zero.push(inst.machine.offset);
        }
    }
    zero.sort_unstable();
    zero.dedup();
    (any, zero)
}

/// Whether some `v_cndmask_b32` selects on an SGPR and some SGPR is moved a constant.
fn may_select_on_a_constant(program: &NativeProgram) -> bool {
    let Ok(list) = victory_shader::gfx10::decode(&program.code) else { return false };
    let constant = list.iter().any(|i| {
        let name = i.name().unwrap_or("");
        (name.starts_with("s_mov_b") || name == "s_movk_i32")
            && matches!(&i.fields(program.wave64), Fields::Sop { src, imm, .. }
                if imm.is_some() || matches!(src.first(), Some(Operand::Literal(_) | Operand::Const(128..=208))))
    });
    constant
        && list.iter().any(|i| {
            i.name() == Some("v_cndmask_b32")
                && matches!(&i.fields(program.wave64), Fields::Valu(v) if matches!(v.src.get(2), Some(Operand::Scalar { code, .. }) if *code <= 105))
        })
}

/// The `v_cndmask_b32`s whose selector value is written by a move of a constant.
fn selects_on_a_constant(program: &NativeProgram) -> usize {
    let Ok(ir) = victory_shader::ir::build(&program.code, program.wave64, program.vgprs) else { return 0 };
    let insts = || ir.blocks.iter().flat_map(|b| &b.insts);
    let constants: std::collections::HashSet<_> = insts()
        .filter(|i| {
            (i.name().starts_with("s_mov_b") && matches!(&i.fields, Fields::Sop { src, .. }
                if matches!(src.first(), Some(Operand::Literal(_) | Operand::Const(128..=208)))))
                || i.name() == "s_movk_i32"
        })
        .flat_map(|i| i.writes.iter().map(|w| w.1))
        .collect();
    insts()
        .filter(|i| {
            i.name() == "v_cndmask_b32"
                && matches!(&i.fields, Fields::Valu(v) if matches!(v.src.get(2), Some(Operand::Scalar { code, .. })
                    if i.read(victory_shader::ir::Reg::S(*code)).is_some_and(|x| constants.contains(&x))))
        })
        .count()
}

fn module(c: &Candidate) -> Result<u64, String> {
    let out = victory_shader::emit::with_host_max_wave(32, || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            victory_spirv_emit::driver::translate_full(&c.program, false, c.psv.clone())
        }))
    });
    match out {
        Ok(Ok(t)) => {
            let mut h = DefaultHasher::new();
            t.spirv.hash(&mut h);
            Ok(h.finish())
        }
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err("panic".to_owned()),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let archive = std::path::PathBuf::from(a.first().expect("usage: switch_census <shaders.rpf> <out.tsv>"));
    let cache = std::env::var("HOME").unwrap_or_default() + "/.cache/victory/cache/shader-names/shaders.names";
    let table = names::load(std::path::Path::new(&cache), &archive).unwrap_or_default();
    let name = |hash: &str| table.get(hash).cloned().unwrap_or_else(|| "?".to_owned());
    let data = std::fs::read(&archive).expect("archive");
    let started = std::time::Instant::now();
    std::panic::set_hook(Box::new(|_| {}));
    let mut candidates: Vec<Candidate> = sources(&data)
        .par_iter()
        .flat_map_iter(|s| {
            let Some(bytes) = s.bytes() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(part) = container.part(FourCC::DXIL).or_else(|| container.part(FourCC::ACCC)) else {
                return Vec::new();
            };
            let Ok(programs) = native_programs(part.data) else { return Vec::new() };
            let psv = container.part(FourCC::PSV0).and_then(|p| Psv::parse(p.data).ok()).map(std::sync::Arc::new);
            let hash = names::hash16(&bytes);
            programs
                .into_iter()
                .filter_map(|program| {
                    let (stride, stride0) = built(&program);
                    let literal = may_select_on_a_constant(&program);
                    (stride || literal).then(|| Candidate { hash: hash.clone(), program, psv: psv.clone(), stride, literal, stride0 })
                })
                .collect()
        })
        .collect();
    candidates.sort_by(|x, y| x.hash.cmp(&y.hash));
    candidates.dedup_by(|x, y| x.hash == y.hash && x.program.stage == y.program.stage);
    // Largest first, so the giants do not end up last on one core.
    candidates.sort_by_key(|c| std::cmp::Reverse(c.program.code.len()));
    eprintln!("{} candidate programs, {:?}", candidates.len(), started.elapsed());

    // `--static`: count the selects whose selector is itself a constant move, without translating.
    if a.get(2).is_some_and(|f| f == "--static") {
        let direct: Vec<usize> = candidates.par_iter().filter(|c| c.literal).map(|c| selects_on_a_constant(&c.program)).collect();
        println!("{} of {} programs select on a constant move ({} selects)", direct.iter().filter(|&&n| n > 0).count(), direct.len(), direct.iter().sum::<usize>());
        return;
    }
    let run = |pick: &dyn Fn(&Candidate) -> bool| -> BTreeMap<usize, Result<u64, String>> {
        let picked: Vec<usize> = (0..candidates.len()).filter(|&i| pick(&candidates[i])).collect();
        picked.par_iter().with_max_len(1).map(|&i| (i, module(&candidates[i]))).collect()
    };
    let plain = run(&|_| true);
    eprintln!("defaults translated, {:?}", started.elapsed());
    let mut out = std::fs::File::create(a.get(1).expect("out.tsv")).expect("create");
    for (switch, stride) in [("VICTORY_BUILT_STRIDE", true), ("VICTORY_LITERAL_MASK", false)] {
        // SAFETY: the pool is idle between the passes; nothing else reads the environment.
        unsafe { std::env::set_var(switch, "0") };
        let old = run(&|c| if stride { c.stride } else { c.literal });
        unsafe { std::env::remove_var(switch) };
        let changed: Vec<usize> = old.iter().filter(|(i, m)| plain[i] != **m).map(|(&i, _)| i).collect();
        // A translation that is not repeatable would count as changed.
        let again = run(&|c| changed.iter().any(|&i| std::ptr::eq(c, &candidates[i])));
        let unstable = again.iter().filter(|(i, m)| plain[i] != **m).count();
        eprintln!("{switch}: {} translated, {} change, {unstable} not repeatable, {:?}", old.len(), changed.len(), started.elapsed());
        for i in changed {
            let c = &candidates[i];
            writeln!(out, "{switch}\t{}\t{:?}\t{}", c.hash, c.program.stage, name(&c.hash)).expect("write");
        }
    }
    for c in &candidates {
        for at in &c.stride0 {
            writeln!(out, "stride0\t{}\t{at:#x}\t{}", c.hash, name(&c.hash)).expect("write");
        }
    }
    for (i, m) in &plain {
        if let Err(e) = m {
            writeln!(out, "error\t{}\t{:?}\t{}\t{e}", candidates[*i].hash, candidates[*i].program.stage, name(&candidates[*i].hash)).expect("write");
        }
    }
}
