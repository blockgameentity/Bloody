//! `[CENSUS_STAGE=Ps] prologue_census <shaders.rpf> [hash-prefix ...]`: translates every container of the archive (or the
//! named ones) as a run would and prints one `modstats|<hash>|<stage>|...` line per program on stdout:
//! module size, `main`'s size, guard calls, whether the pointer guard's `Private` snapshot is ever read,
//! whether the root block is `NonWritable`, empty `if` bodies and unused subgroup ballots.
//! With `VICTORY_PROLOGUE_STATS=1` the emitter adds its own `prologue|...` lines on stderr (the entry
//! block by origin). Static: no device. Run it through `scripts/heavy` (an archive-wide job).
//! `VICTORY_HOST_MAX_WAVE=32 VICTORY_HOST_WAVE=32` as the NVIDIA host.
use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_full;

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn string_of(w: &[u32]) -> String {
    let mut out = Vec::new();
    for word in w {
        for b in word.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&out).into_owned();
            }
            out.push(b);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn stats(w: &[u32]) -> String {
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut private: HashSet<u32> = HashSet::new();
    let mut nonwritable = false;
    let mut insts: Vec<(usize, u32, usize)> = Vec::new();
    let mut at = 5;
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        if n == 0 || at + n > w.len() {
            break;
        }
        insts.push((at, w[at] & 0xffff, n));
        at += n;
    }
    for &(s, op, n) in &insts {
        match op {
            5 => {
                names.insert(w[s + 1], string_of(&w[s + 2..s + n]));
            }
            59 if w[s + 3] == 6 => {
                private.insert(w[s + 2]);
            }
            72 if w[s + 3] == 24 => nonwritable = true,
            _ => {}
        }
    }
    let (mut guard_calls, mut private_loads, mut empty_if, mut insts_total) = (0u32, 0u32, 0u32, 0u32);
    let (mut main_insts, mut in_main) = (0u32, false);
    let main_id = insts.iter().find(|i| i.1 == 15).map(|i| w[i.0 + 2]);
    let mut ballots: HashMap<u32, bool> = HashMap::new();
    let mut empty_branch: HashSet<u32> = HashSet::new();
    // Blocks that hold only `OpBranch`: label id -> true.
    for (k, &(s, op, _)) in insts.iter().enumerate() {
        if op == 248
            && insts.get(k + 1).is_some_and(|i| i.1 == 249)
            && insts.get(k + 2).is_some_and(|i| i.1 == 248 || i.1 == 56 || i.1 == 54)
        {
            empty_branch.insert(w[s + 1]);
        }
    }
    for (k, &(s, op, _n)) in insts.iter().enumerate() {
        if op == 54 {
            in_main = Some(w[s + 2]) == main_id;
        }
        if op == 56 {
            in_main = false;
        }
        if !matches!(op, 248 | 247 | 246 | 8 | 317 | 59 | 54 | 55 | 56) {
            insts_total += 1;
            if in_main {
                main_insts += 1;
            }
        }
        match op {
            57 => {
                let callee = names.get(&w[s + 3]).map(String::as_str).unwrap_or("");
                if callee.starts_with("guarded_") || callee.starts_with("ptr_check") || callee.starts_with("resolve_") {
                    guard_calls += 1;
                }
            }
            61 if private.contains(&w[s + 3]) => private_loads += 1,
            250 if empty_branch.contains(&w[s + 2]) && insts.get(k.wrapping_sub(1)).is_some_and(|i| i.1 == 247) => {
                empty_if += 1
            }
            _ => {}
        }
        if op == 339 {
            ballots.insert(w[s + 2], false);
        }
    }
    // `gl_FragDepth` declared (OpDecorate BuiltIn FragDepth) and the stores to it.
    let depth_var = insts
        .iter()
        .find(|i| i.1 == 71 && i.2 >= 4 && w[i.0 + 2] == 11 && w[i.0 + 3] == 22)
        .map(|i| w[i.0 + 1]);
    let depth_stores = depth_var
        .map_or(0, |d| insts.iter().filter(|i| i.1 == 62 && w[i.0 + 1] == d).count());
    let dead_ballots = ballots
        .keys()
        .filter(|id| {
            insts
                .iter()
                .filter(|i| i.1 != 339 && w[i.0 + 1..i.0 + i.2].contains(id))
                .count()
                == 0
        })
        .count();
    format!(
        "words={} insts={insts_total} main={main_insts} guard_calls={guard_calls} private_loads={private_loads} nonwritable={} empty_if={empty_if} dead_ballots={dead_ballots} depth_decl={} depth_stores={depth_stores}",
        w.len(),
        u8::from(nonwritable),
        u8::from(depth_var.is_some())
    )
}

fn main() {
    // Proof of which build a census came from.
    eprintln!("translator {}", victory_shaders::fast_cache::TRANSLATOR_HASH);
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let only: Vec<String> = args.collect();
    sources(&data).par_iter().for_each(|s| {
        let Some(bytes) = s.bytes() else { return };
        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if !only.is_empty() && !only.iter().any(|o| hash.starts_with(o.as_str())) {
            return;
        }
        let Ok(c) = Container::parse(&bytes) else { return };
        let Some(dxil) = c.part(FourCC::DXIL) else { return };
        let Ok(progs) = native_programs(dxil.data) else { return };
        for p in progs {
            let tag = format!("{:?}", p.stage);
            if std::env::var("CENSUS_STAGE").is_ok_and(|s| s != tag) {
                continue;
            }
            // As `driver::translate`: the container's own PSV0 part, when it describes this stage.
            let psv = c
                .part(FourCC::PSV0)
                .and_then(|x| victory_shader::psv::Psv::parse(x.data).ok())
                .filter(|x| x.is_stage(p.stage))
                .map(std::sync::Arc::new);
            match victory_shader::emit::with_program(&hash, || translate_full(&p, false, psv.clone())) {
                Ok(t) => println!("modstats|{hash}|{tag}|{}", stats(&words_of(&t.spirv))),
                Err(e) => println!("refused|{hash}|{tag}|{}", e.to_string().lines().next().unwrap_or("")),
            }
        }
    });
}
