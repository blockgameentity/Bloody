//! Size census of named compute shaders: `lighting_census <shaders.rpf> <substr>... [--force-machine]`.
//! Per shader: module bytes, blocks (OpLabel), whether the state machine was
//! used, and the top opcodes by count.
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::HwStage;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names, sources::sources};

fn opcodes(spirv: &[u8]) -> BTreeMap<u16, usize> {
    let w: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut m = BTreeMap::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        *m.entry((w[i] & 0xffff) as u16).or_default() += 1;
        i += n.max(1);
    }
    m
}

fn op_name(op: u16) -> String {
    match op {
        248 => "OpLabel".into(), 61 => "OpLoad".into(), 62 => "OpStore".into(),
        65 => "OpAccessChain".into(), 251 => "OpSwitch".into(), 247 => "OpSelectionMerge".into(),
        246 => "OpLoopMerge".into(), 250 => "OpBranchConditional".into(), 249 => "OpBranch".into(),
        245 => "OpPhi".into(), 59 => "OpVariable".into(), 169 => "OpSelect".into(),
        o => format!("op{o}"),
    }
}

fn main() {
    // `RUST_LOG=info` shows why a program fell back to the state machine.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .try_init();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(&a[0]);
    let force = a.iter().any(|x| x == "--force-machine");
    let pats: Vec<&String> = a[1..].iter().filter(|x| !x.starts_with("--")).collect();
    let cache = std::env::var("HOME").unwrap() + "/.cache/victory/cache/shader-names/shaders.names";
    let table = names::load(std::path::Path::new(&cache), &path).expect("names table");
    let data = std::fs::read(&path).unwrap();
    let rows: Vec<_> = sources(&data).par_iter().filter_map(|s| {
        let bytes = s.bytes()?;
        let h = names::hash16(&bytes);
        let name = table.get(&h)?;
        if !pats.iter().any(|p| !p.starts_with('!') && name.contains(p.as_str())) || pats.iter().any(|p| p.starts_with('!') && name.contains(&p[1..])) { return None; }
        eprintln!("start {h} {name}");
        let c = Container::parse(&bytes).ok()?;
        let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
        let p = progs.into_iter().find(|p| matches!(p.stage, HwStage::Cs | HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Gs))?;
        let started = std::time::Instant::now();
        let t = victory_spirv_emit::driver::translate_with(&p, force);
        // `done <hash> <ms> <name>`: sort on the second column for the slowest.
        eprintln!("done {h} {} {name}", started.elapsed().as_millis());
        let nblocks = victory_shader::ir::build(&p.patched_code(), p.wave64, p.vgprs).map(|x| x.blocks.len()).unwrap_or(0);
        Some((name.clone(), h, (p.code.len(), nblocks), t.map(|t| (t.spirv.len(), t.machine, opcodes(&t.spirv), t.spirv)).map_err(|e| e.to_string())))
    }).collect();
    let mut rows = rows;
    rows.sort_by(|x, y| x.0.cmp(&y.0));
    let (mut total, mut n, mut mach) = (0, 0, 0);
    for (name, h, code, r) in &rows {
        match r {
            Ok((len, machine, ops, spv)) => {
                total += len; n += 1; mach += *machine as usize;
                let mut top: Vec<_> = ops.iter().collect();
                top.sort_by_key(|x| std::cmp::Reverse(*x.1));
                let n = if std::env::var_os("FULL").is_some() { 40 } else { 6 };
                if let Some(d) = std::env::var_os("DUMP") { let _ = std::fs::write(std::path::Path::new(&d).join(format!("{h}.spv")), spv); }
                println!("  instrs {}", ops.values().sum::<usize>());
                let top: Vec<String> = top.iter().take(n).map(|(o, c)| format!("{}={c}", op_name(**o))).collect();
                println!("{h} {len:>9} B code={:>6} B ir_blocks={} labels={} machine={machine} {name} | {}", code.0, code.1, ops.get(&248).unwrap_or(&0), top.join(" "));
            }
            Err(e) => println!("{h} REFUSED {name}: {e}"),
        }
    }
    println!("shaders {n} machine {mach} total_spirv_bytes {total}");
    let c = victory_spirv_emit::emitter::finite::counts();
    println!("legacy_mul sites {} plain {} legacy_mad sites {} plain {}", c[0], c[1], c[2], c[3]);
}
