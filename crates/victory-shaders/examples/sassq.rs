//! `sassq <shaders.rpf> [--opt] [--variants "name:VAR=v;VAR=v,name2:..."] [--set hot|<file>] [hash-prefix...]`
//!
//! The SASS-quality scoreboard, static (no device). For a fixed set of hot
//! shaders it translates every program of each container as a run would and
//! reports, per program: RDNA instruction count, SPIR-V instruction count,
//! their ratio, guarded accesses (calls of `guarded_load_*`/`guarded_store_*`),
//! helper calls, descriptor resolves (`resolve_table_*`), and the *expanded*
//! size (helper bodies counted at every call: NVIDIA inlines most of them).
//! `--opt` adds the same after `spirv-opt -O` (needs spirv-opt on PATH, as in
//! `scripts/shell`); that is a proxy only: the driver returns no SASS offline.
//!
//! Each variant runs in its own child process (switches are read once per
//! process), and the table prints every variant beside the first with deltas.
//! Set `VICTORY_HOST_MAX_WAVE=32` is applied by default (NVIDIA host).
use std::collections::HashMap;
use std::process::Command;

use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_program;

/// label, container hash prefix.
const HOT: &[(&str, &str)] = &[
    ("TAA2_Resolve", "225f7456"),
    ("sr_denoise_TR_a", "3971f541"),
    ("sr_denoise_TR_b", "d2c25592"),
    ("scattering_a", "a829080d"),
    ("scattering_b", "627e7923"),
    ("UpdateParticles", "2f302729"),
    ("PS_Textured_Eight", "0087f3d8"),
    ("MS_VS_Transform", "0111cb30"),
    ("MSR_VS_TransformSkin", "24728626"),
    ("LightMixOutput", "653c4fa6"),
    ("composite_PS", "331104cb"),
    ("ClearInfRR_small", "88a48dc0"),
];

#[derive(Default, Clone)]
struct Row {
    label: String,
    stage: String,
    rdna: usize,
    spv: usize,
    expanded: usize,
    guarded: usize,
    calls: usize,
    resolves: usize,
    loads: usize,
    stores: usize,
    vars: usize,
    samples: usize,
    opt: usize,
    opt_expanded: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rpf = args.first().expect("shaders.rpf").clone();
    let mut opt = false;
    let mut variants = String::from("base:");
    let mut hashes: Vec<(String, String)> = Vec::new();
    let mut child = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--opt" => opt = true,
            "--child" => child = true,
            "--variants" => {
                i += 1;
                variants = args[i].clone();
            }
            "--set" => {
                i += 1;
                if args[i] != "hot" {
                    for l in std::fs::read_to_string(&args[i]).expect("set file").lines() {
                        if let Some((a, b)) = l.split_once(' ') {
                            hashes.push((a.into(), b.trim().into()));
                        }
                    }
                }
            }
            h => hashes.push((h.to_owned(), h.to_owned())),
        }
        i += 1;
    }
    if hashes.is_empty() {
        hashes = HOT.iter().map(|(l, h)| (l.to_string(), h.to_string())).collect();
    }
    if child {
        for r in measure(&rpf, &hashes, opt) {
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.label, r.stage, r.rdna, r.spv, r.expanded, r.guarded, r.calls, r.resolves, r.loads,
                r.stores, r.vars, r.samples, r.opt, r.opt_expanded
            );
        }
        return;
    }
    let me = std::env::current_exe().expect("exe");
    let mut results: Vec<(String, Vec<Row>)> = Vec::new();
    for v in variants.split(',') {
        let (name, envs) = v.split_once(':').unwrap_or((v, ""));
        let mut cmd = Command::new(&me);
        cmd.arg(&rpf).arg("--child");
        if opt {
            cmd.arg("--opt");
        }
        // pass hashes through an env var instead of a file
        cmd.env("SASSQ_SET", hashes.iter().map(|(l, h)| format!("{l} {h}")).collect::<Vec<_>>().join("\n"));
        cmd.env("VICTORY_HOST_MAX_WAVE", "32");
        for kv in envs.split(';').filter(|s| !s.is_empty()) {
            let (k, val) = kv.split_once('=').expect("VAR=v");
            cmd.env(k, val);
        }
        let out = cmd.output().expect("child");
        if !out.status.success() {
            eprintln!("variant {name}: {}", String::from_utf8_lossy(&out.stderr));
        }
        let rows = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f.len() == 14).then(|| {
                    let n = |k: usize| f[k].parse::<usize>().unwrap_or(0);
                    Row {
                        label: f[0].into(),
                        stage: f[1].into(),
                        rdna: n(2),
                        spv: n(3),
                        expanded: n(4),
                        guarded: n(5),
                        calls: n(6),
                        resolves: n(7),
                        loads: n(8),
                        stores: n(9),
                        vars: n(10),
                        samples: n(11),
                        opt: n(12),
                        opt_expanded: n(13),
                    }
                })
            })
            .collect();
        results.push((name.to_owned(), rows));
    }
    print_table(&results, opt);
    rank(&results, opt);
}

fn print_table(results: &[(String, Vec<Row>)], opt: bool) {
    println!(
        "{:<22} {:<5} {:<8} {:>6} {:>7} {:>6} {:>8} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6}{}",
        "shader", "stage", "variant", "rdna", "spv", "ratio", "expanded", "exp/rd", "guard", "calls",
        "resolv", "vars", "smpl",
        if opt { "    opt  optexp" } else { "" }
    );
    let base: HashMap<(String, String), &Row> =
        results[0].1.iter().map(|r| ((r.label.clone(), r.stage.clone()), r)).collect();
    for (name, rows) in results {
        for r in rows {
            let d = base.get(&(r.label.clone(), r.stage.clone())).filter(|_| name != &results[0].0);
            let pct = |a: usize, b: usize| {
                if b == 0 { String::new() } else { format!(" ({:+.0}%)", (a as f64 / b as f64 - 1.0) * 100.0) }
            };
            println!(
                "{:<22} {:<5} {:<8} {:>6} {:>7} {:>6.1} {:>8} {:>7.1} {:>6} {:>6} {:>6} {:>6} {:>6}{}{}",
                r.label, r.stage, name, r.rdna, r.spv, r.spv as f64 / r.rdna.max(1) as f64, r.expanded,
                r.expanded as f64 / r.rdna.max(1) as f64, r.guarded, r.calls, r.resolves, r.vars, r.samples,
                if opt { format!(" {:>6} {:>7}", r.opt, r.opt_expanded) } else { String::new() },
                d.map(|b| pct(r.expanded, b.expanded)).unwrap_or_default()
            );
        }
    }
}

fn measure(rpf: &str, hashes: &[(String, String)], opt: bool) -> Vec<Row> {
    let hashes: Vec<(String, String)> = match std::env::var("SASSQ_SET") {
        Ok(s) if !s.is_empty() => s.lines().filter_map(|l| l.split_once(' ')).map(|(a, b)| (a.into(), b.into())).collect(),
        _ => hashes.to_vec(),
    };
    let data = std::fs::read(rpf).expect("read");
    let mut rows: Vec<Row> = sources(&data)
        .par_iter()
        .flat_map(|s| {
            let Some(bytes) = s.bytes() else { return vec![] };
            let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
            let Some((label, _)) = hashes.iter().find(|(_, p)| hash.starts_with(p.as_str())) else { return vec![] };
            let Ok(c) = Container::parse(&bytes) else { return vec![] };
            let Some(dxil) = c.part(FourCC::DXIL) else { return vec![] };
            let Ok(progs) = native_programs(dxil.data) else { return vec![] };
            let mut out = Vec::new();
            for p in progs {
                let Ok(t) = victory_shader::emit::with_program(&hash, || translate_program(&p)) else { continue };
                let rdna = victory_shader::gfx10::decode(&p.code).map(|v| v.len()).unwrap_or(0);
                let mut r = analyse(&t.spirv);
                r.label = format!("{label}:{}", &hash[..8]);
                r.stage = format!("{:?}", p.stage);
                r.rdna = rdna;
                if opt {
                    if let Some(o) = spirv_opt(&t.spirv) {
                        let a = analyse(&o);
                        r.opt = a.spv;
                        r.opt_expanded = a.expanded;
                    }
                }
                out.push(r);
            }
            out
        })
        .collect();
    rows.sort_by(|a, b| (&a.label, &a.stage).cmp(&(&b.label, &b.stage)));
    rows
}

fn spirv_opt(spv: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("sassq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let id = format!("{:?}", std::thread::current().id()).replace(|c: char| !c.is_ascii_digit(), "");
    let (i, o) = (dir.join(format!("{id}.spv")), dir.join(format!("{id}.o.spv")));
    std::fs::File::create(&i).ok()?.write_all(spv).ok()?;
    let ok = Command::new("spirv-opt")
        .args(["-O", "--max-id-bound=4194303"])
        .arg(&i)
        .arg("-o")
        .arg(&o)
        .status()
        .ok()?
        .success();
    let r = ok.then(|| std::fs::read(&o).ok()).flatten();
    let _ = (std::fs::remove_file(&i), std::fs::remove_file(&o));
    r
}

/// Walks the module: function sizes, call graph, helper roles.
fn analyse(spv: &[u8]) -> Row {
    let w: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut funcs: Vec<(u32, usize, Vec<u32>)> = Vec::new(); // id, body size, callees
    let mut entry_fn = 0u32;
    let mut r = Row::default();
    let mut cur: Option<usize> = None;
    let mut at = 5;
    while at < w.len() {
        let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
        if n == 0 {
            break;
        }
        match op {
            5 => {
                let s: Vec<u8> = w[at + 2..at + n].iter().flat_map(|x| x.to_le_bytes()).take_while(|&b| b != 0).collect();
                names.insert(w[at + 1], String::from_utf8_lossy(&s).into_owned());
            }
            15 => entry_fn = w[at + 2],
            54 => {
                funcs.push((w[at + 2], 0, Vec::new()));
                cur = Some(funcs.len() - 1);
            }
            56 => cur = None,
            _ => {}
        }
        if let Some(c) = cur {
            if op != 54 && op != 248 && op != 55 {
                funcs[c].1 += 1;
            }
            match op {
                57 => funcs[c].2.push(w[at + 3]),
                61 => r.loads += 1,
                62 => r.stores += 1,
                59 if w[at + 3] == 7 => r.vars += 1,
                87..=100 => r.samples += (matches!(op, 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94)) as usize,
                _ => {}
            }
        }
        at += n;
    }
    let size: HashMap<u32, (usize, &Vec<u32>)> = funcs.iter().map(|(id, n, c)| (*id, (*n, c))).collect();
    let nm = |id: u32| names.get(&id).map(String::as_str).unwrap_or("");
    let mut memo: HashMap<u32, usize> = HashMap::new();
    fn expand(id: u32, size: &HashMap<u32, (usize, &Vec<u32>)>, memo: &mut HashMap<u32, usize>, depth: u32) -> usize {
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        let Some(&(n, calls)) = size.get(&id) else { return 0 };
        let t = if depth > 16 { n } else { n + calls.iter().map(|c| expand(*c, size, memo, depth + 1)).sum::<usize>() };
        memo.insert(id, t);
        t
    }
    let root = if size.contains_key(&entry_fn) { entry_fn } else { funcs.first().map(|f| f.0).unwrap_or(0) };
    r.expanded = expand(root, &size, &mut memo, 0);
    r.spv = funcs.iter().map(|f| f.1).sum();
    for (_, _, calls) in &funcs {
        for c in calls {
            let n = nm(*c);
            r.calls += 1;
            if n.starts_with("guarded_load") || n.starts_with("guarded_store") {
                r.guarded += 1;
            } else if n.starts_with("resolve_table") {
                r.resolves += 1;
            }
        }
    }
    r
}

/// Gap ranking against the goal "translated <= RDNA": per variant, programs
/// ordered by how far (optimised-)expanded SPIR-V instructions per RDNA
/// instruction is above 1.0 (the target; `spirv-opt -O` expanded when `--opt`
/// was given, else the raw expanded size).
fn rank(results: &[(String, Vec<Row>)], opt: bool) {
    for (name, rows) in results {
        let q = |r: &Row| (if opt { r.opt_expanded } else { r.expanded }) as f64 / r.rdna.max(1) as f64;
        let mut v: Vec<&Row> = rows.iter().collect();
        v.sort_by(|a, b| q(b).total_cmp(&q(a)));
        println!("\ngap ranking [{name}]: expanded{} / RDNA, target <= 1.0", if opt { " (opt)" } else { "" });
        for r in v {
            println!("  {:>6.1}x  excess {:>7} instr  {} {}", q(r), (q(r) - 1.0).max(0.0) as usize * r.rdna, r.label, r.stage);
        }
    }
}
