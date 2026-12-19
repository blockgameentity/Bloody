//! `occupancy_table <shaders.rpf> <spirv cache dir> <report.txt|hash,hash,...> [frame-dump.txt]`:
//! one row per compute pipeline of a run's `perf gpu` top list (or the named hashes) with what
//! decides GPU occupancy of its translation. Static (no device, no translation: the cached
//! SPIR-V is read and the console program is decoded from the archive).
//!
//! Columns: console wave (64/32), thread group (the container's `numthreads`), declared LDS
//! (header, bytes) and the SPIR-V `Workgroup` bytes (more than the header = the exact plan's
//! exchange slots or a retained 64 KiB array), VGPRs of the console program, fold verdict for
//! direct and indirect dispatch and for the subgroup-aware fold at `VICTORY_WG_FOLD_SUBGROUP`
//! (subgroup width 32), the subgroup ops / barriers the module holds, the module size, and a
//! register-pressure *estimate*: the maximum number of 32-bit SPIR-V values live at once in the
//! entry function's linear order (back edges extend a value to the loop's end). It is not the
//! driver's allocation: take that from `VICTORY_SHADER_STATS=1 VICTORY_GPL=0` (the `sass` column
//! of the report's `tax` section).
use std::collections::{BTreeMap, HashMap};

use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::fast_cache::{CachedSpirv, decode_zstd};
use victory_shaders::names::hash16;
use victory_shaders::sources::sources;

struct Spv {
    words: Vec<u32>,
    insts: Vec<(usize, u32, usize)>, // (start, opcode, len)
}

impl Spv {
    fn parse(bytes: &[u8]) -> Option<Spv> {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if words.len() < 6 || words[0] != 0x0723_0203 {
            return None;
        }
        let (mut at, mut insts) = (5, Vec::new());
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if n == 0 || at + n > words.len() {
                return None;
            }
            insts.push((at, words[at] & 0xffff, n));
            at += n;
        }
        Some(Spv { words, insts })
    }

    /// Bytes of a type (scalar widths, vectors, arrays of constant length, structs).
    fn size(&self, ty: u32, types: &HashMap<u32, usize>, consts: &HashMap<u32, u32>, depth: u32) -> u64 {
        let Some(&i) = types.get(&ty) else { return 0 };
        if depth > 8 {
            return 0;
        }
        let (s, op, n) = self.insts[i];
        let w = &self.words[s..s + n];
        match op {
            21 | 22 => u64::from(w[2]) / 8,
            20 => 4,
            23 => u64::from(w[3]) * self.size(w[2], types, consts, depth + 1),
            28 => u64::from(consts.get(&w[3]).copied().unwrap_or(0)) * self.size(w[2], types, consts, depth + 1),
            30 => w[2..].iter().map(|m| self.size(*m, types, consts, depth + 1)).sum(),
            _ => 0,
        }
    }
}

struct Facts {
    local: [u32; 3],
    workgroup_bytes: u64,
    barriers: usize,
    subgroup_ops: BTreeMap<u32, usize>,
    subgroup_builtins: Vec<u32>,
    atomics: usize,
    est_live: usize,
    kib: usize,
}

fn op_name(op: u32) -> String {
    match op {
        333 => "elect",
        334 => "all",
        335 => "any",
        336 => "allEqual",
        337 => "broadcast",
        338 => "broadcastFirst",
        339 => "ballot",
        340 => "inverseBallot",
        341 => "ballotBitExtract",
        342 => "ballotBitCount",
        343 => "ballotFindLSB",
        344 => "ballotFindMSB",
        345 => "shuffle",
        346 => "shuffleXor",
        347 => "shuffleUp",
        348 => "shuffleDown",
        349..=360 => "reduce",
        361..=364 => "quad",
        4421..=4432 => "khr-ballot",
        264..=276 => "group",
        o => return format!("op{o}"),
    }
    .to_owned()
}

fn facts(spirv: &[u8]) -> Option<Facts> {
    let m = Spv::parse(spirv)?;
    let (mut types, mut consts) = (HashMap::new(), HashMap::new());
    let mut local = [0; 3];
    let mut builtin_of: HashMap<u32, u32> = HashMap::new();
    for (i, &(s, op, n)) in m.insts.iter().enumerate() {
        let w = &m.words[s..s + n];
        match op {
            20 | 21 | 22 | 23 | 28 | 30 => {
                types.insert(w[1], i);
            }
            43 if n == 4 => {
                consts.insert(w[2], w[3]);
            }
            16 if w[2] == 17 => local = [w[3], w[4], w[5]],
            71 if w[2] == 11 => {
                builtin_of.insert(w[1], w[3]);
            }
            _ => {}
        }
    }
    let mut ptr_to: HashMap<u32, u32> = HashMap::new();
    let mut workgroup_bytes = 0;
    for &(s, op, n) in &m.insts {
        let w = &m.words[s..s + n];
        if op == 32 {
            ptr_to.insert(w[1], w[3]);
        }
        if op == 59 && w[3] == 4 {
            workgroup_bytes += m.size(*ptr_to.get(&w[1]).unwrap_or(&0), &types, &consts, 0);
        }
    }
    let mut subgroup_ops: BTreeMap<u32, usize> = BTreeMap::new();
    let (mut barriers, mut atomics) = (0, 0);
    // Liveness over the first function's linear order.
    let first_fn = m.insts.iter().position(|i| i.1 == 54)?;
    let mut def: HashMap<u32, usize> = HashMap::new();
    let mut last: HashMap<u32, usize> = HashMap::new();
    let mut label_at: HashMap<u32, usize> = HashMap::new();
    let mut backs: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    for &(s, op, n) in &m.insts[first_fn..] {
        let w = &m.words[s..s + n];
        if (264..=276).contains(&op) || (333..=366).contains(&op) || (4421..=4432).contains(&op) || op == 5296 {
            *subgroup_ops.entry(op).or_default() += 1;
        }
        barriers += usize::from(op == 224);
        atomics += usize::from((227..=242).contains(&op));
        match op {
            248 => {
                label_at.insert(w[1], pos);
            }
            249 => {
                if let Some(&h) = label_at.get(&w[1]) {
                    backs.push((h, pos));
                }
            }
            250 => {
                for t in [w[2], w[3]] {
                    if let Some(&h) = label_at.get(&t) {
                        backs.push((h, pos));
                    }
                }
            }
            _ => {}
        }
        // Result id positions: most value ops have (type, result) first.
        let has_result = !matches!(op, 248 | 249 | 250 | 251 | 253 | 254 | 255 | 247 | 246 | 62 | 63 | 224 | 225 | 226 | 54 | 56 | 55);
        let operands_from = if has_result && n >= 3 { 3 } else { 1 };
        if has_result && n >= 3 {
            def.insert(w[2], pos);
        }
        for &x in &w[operands_from.min(n)..] {
            if def.contains_key(&x) {
                last.insert(x, pos);
            }
        }
        pos += 1;
    }
    for &(h, b) in &backs {
        for (id, d) in &def {
            if *d < h {
                if let Some(l) = last.get_mut(id) {
                    if *l >= h && *l < b {
                        *l = b;
                    }
                }
            }
        }
    }
    let mut delta = vec![0i32; pos + 2];
    for (id, d) in &def {
        let l = last.get(id).copied().unwrap_or(*d);
        delta[*d] += 1;
        delta[l + 1] -= 1;
    }
    let (mut cur, mut best) = (0i32, 0i32);
    for d in &delta {
        cur += d;
        best = best.max(cur);
    }
    let mut subgroup_builtins: Vec<u32> = builtin_of.values().copied().filter(|b| matches!(*b, 36 | 38 | 40 | 41 | 4416..=4420)).collect();
    subgroup_builtins.sort_unstable();
    Some(Facts {
        local,
        workgroup_bytes,
        barriers,
        subgroup_ops,
        subgroup_builtins,
        atomics,
        est_live: best as usize,
        kib: spirv.len() / 1024,
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let rpf = args.next().expect("shaders.rpf");
    let dir = args.next().expect("spirv cache dir");
    let what = args.next().expect("report.txt or hashes");
    let dump = args.next();
    // (hash, ms/frame, name)
    let mut want: Vec<(String, f64, String)> = Vec::new();
    if std::path::Path::new(&what).is_file() {
        let mut seen = std::collections::HashSet::new();
        for line in std::fs::read_to_string(&what).expect("report").lines() {
            let Some(at) = line.find("compute:") else { continue };
            if !line.trim_start().starts_with('#') {
                continue;
            }
            let hash: String = line[at + 8..].chars().take(16).collect();
            let name = line[at + 25..].split(')').next().unwrap_or("").to_owned();
            let ms: f64 = line.split_whitespace().nth(1).and_then(|t| t.parse().ok()).unwrap_or(0.0);
            if seen.insert(hash.clone()) {
                want.push((hash, ms, name));
            }
        }
    } else {
        want = what.split(',').map(|h| (h.trim().to_owned(), 0.0, String::new())).collect();
    }
    // Indirect / direct dispatch counts from a `--frame-dump` frame.
    let mut disp: HashMap<String, (usize, usize)> = HashMap::new();
    if let Some(p) = dump {
        for l in std::fs::read_to_string(p).expect("dump").lines() {
            let Some(at) = l.find("compute:") else { continue };
            if !l.contains("lane=") {
                continue;
            }
            let h: String = l[at + 8..].chars().take(16).collect();
            let e = disp.entry(h).or_default();
            e.0 += 1;
            e.1 += usize::from(l.contains(" indirect buf="));
        }
    }
    let data = std::fs::read(&rpf).expect("read archive");
    let mut native: HashMap<String, (bool, u16, u32, [u32; 3])> = HashMap::new();
    let wanted: std::collections::HashSet<&str> = want.iter().map(|w| w.0.as_str()).collect();
    for s in sources(&data) {
        let Some(bytes) = s.bytes() else { continue };
        let h = hash16(&bytes);
        if !wanted.contains(h.as_str()) {
            continue;
        }
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(progs) = native_programs(dxil.data) else { continue };
        for p in progs {
            if let (HwStage::Cs, StageIo::Cs(cs)) = (&p.stage, &p.io) {
                native.insert(h.clone(), (p.wave64, p.vgprs, cs.lds_bytes(), cs.threads));
            }
        }
    }
    println!(
        "{:<16} {:>6} {:<44} {:>4} {:>9} {:>6} {:>7} {:>5} {:>7} {:<14} {:<14} {:<16} {:>6} {:>5} {}",
        "hash", "ms/fr", "name", "wave", "group", "ldsHdr", "ldsSpv", "vgpr", "estLive", "fold direct", "fold indirect", "fold subgroup", "KiB", "disp", "subgroup ops / barriers / atomics"
    );
    for (h, ms, name) in &want {
        let path = std::path::Path::new(&dir).join(&h[..2]).join(format!("{h}.zst"));
        let Some(c) = std::fs::read(&path).ok().and_then(|b| decode_zstd::<CachedSpirv>(&b).ok()) else {
            println!("{h} {ms:6.2} {name:<44} (no cached module)");
            continue;
        };
        let Some(f) = facts(&c.spirv) else { continue };
        let n = native.get(h);
        let verdict = |r: Result<victory_vulkan::wg_fold::Folded, &'static str>| match r {
            Ok(f) => format!("k={}", f.k),
            Err(w) => w.chars().take(13).collect::<String>(),
        };
        let direct = verdict(victory_vulkan::wg_fold::fold(&c.spirv, 64));
        let indirect = verdict(victory_vulkan::wg_fold::fold_indirect(&c.spirv, 64));
        let sub = verdict(victory_vulkan::wg_fold::fold_subgroup(&c.spirv, 64, false, 32));
        let ops: Vec<String> = f.subgroup_ops.iter().map(|(o, n)| format!("{}x{n}", op_name(*o))).collect();
        let d = disp.get(h).map_or("-".to_owned(), |d| format!("{}/{}i", d.0, d.1));
        println!(
            "{h:<16} {ms:6.2} {:<44} {:>4} {:>9} {:>6} {:>7} {:>5} {:>7} {direct:<14} {indirect:<14} {sub:<16} {:>6} {d:>5} {} / {} / {}{}",
            name.chars().take(44).collect::<String>(),
            n.map_or(String::from("?"), |n| String::from(if n.0 { "64" } else { "32" })),
            format!("{}x{}x{}", f.local[0], f.local[1], f.local[2]),
            n.map_or(String::from("?"), |n| n.2.to_string()),
            f.workgroup_bytes,
            n.map_or(String::from("?"), |n| n.1.to_string()),
            f.est_live,
            f.kib,
            if ops.is_empty() { "-".to_owned() } else { ops.join(",") },
            f.barriers,
            f.atomics,
            if f.subgroup_builtins.is_empty() { String::new() } else { format!(" builtins {:?}", f.subgroup_builtins) },
        );
        if let Some(n) = n {
            assert_eq!(n.3.map(|t| t.max(1)), f.local.map(|t| t.max(1)), "{h}: console group != SPIR-V LocalSize");
        }
    }
}
