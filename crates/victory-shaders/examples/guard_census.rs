//! `guard_census <hash16>...`: what the pointer guard's helpers cost in the cached SPIR-V of each
//! named program (read from `VICTORY_SPIRV_CACHE_DIR`, the exact module a run compiles). Static.
//!
//! Per program: instructions in function bodies, the *expanded* size (helper bodies counted at every
//! call, as the driver inlines them), and that expanded size split by helper family: `resolve_*`
//! (descriptor/slot reads), `ptr_check_*` (range scans and reach), `guarded_*` (full-guard
//! accesses), other helpers, and the entry point itself. Calls per family too.
use std::collections::HashMap;

#[derive(Default)]
struct Fn {
    control: u32,
    name: String,
    own: usize,
    calls: Vec<u32>,
}

fn family(name: &str) -> &'static str {
    if name.starts_with("resolve_") {
        "resolve"
    } else if name.starts_with("ptr_check_reach") || name.starts_with("ptr_check_root_reach") {
        "reach"
    } else if name.starts_with("ptr_check") {
        "scan"
    } else if name.starts_with("guarded_") {
        "guarded"
    } else {
        "other"
    }
}

fn main() {
    for hash in std::env::args().skip(1) {
        let spirv = if hash.ends_with(".spv") {
            std::fs::read(&hash).expect("read spv")
        } else if let Some(c) = victory_shaders::fast_cache::load_spirv(&hash) {
            c.spirv
        } else {
            println!("{hash} not cached");
            continue;
        };
        // `GUARD_CENSUS_DUMP=<dir>`: also writes the module as cached (for `spirv-dis`).
        if let Some(dir) = std::env::var_os("GUARD_CENSUS_DUMP") {
            let name = hash.rsplit('/').next().unwrap_or(&hash).trim_end_matches(".spv");
            std::fs::write(std::path::Path::new(&dir).join(format!("{name}.spv")), &spirv).expect("dump");
        }
        let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut names: HashMap<u32, String> = HashMap::new();
        let mut funcs: HashMap<u32, Fn> = HashMap::new();
        let (mut entry, mut cur, mut order, mut model) = (0u32, None::<u32>, Vec::new(), 0u32);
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
                15 => {
                    entry = w[at + 2];
                    model = w[at + 1];
                }
                54 => {
                    cur = Some(w[at + 2]);
                    order.push(w[at + 2]);
                    funcs.entry(w[at + 2]).or_default().control = w[at + 3];
                }
                56 => cur = None,
                _ => {}
            }
            if let Some(f) = cur.and_then(|id| funcs.get_mut(&id)) {
                if !matches!(op, 54 | 55 | 248 | 56) {
                    f.own += 1;
                }
                if op == 57 {
                    f.calls.push(w[at + 3]);
                }
            }
            at += n;
        }
        for (id, f) in &mut funcs {
            f.name = names.get(id).cloned().unwrap_or_default();
        }
        // Expanded size of each function, and per family the instructions it adds below the entry.
        fn expand(id: u32, funcs: &HashMap<u32, Fn>, memo: &mut HashMap<u32, usize>) -> usize {
            if let Some(&v) = memo.get(&id) {
                return v;
            }
            let Some(f) = funcs.get(&id) else { return 0 };
            let t = f.own + f.calls.iter().map(|c| expand(*c, funcs, memo)).sum::<usize>();
            memo.insert(id, t);
            t
        }
        let mut memo = HashMap::new();
        let root = if funcs.contains_key(&entry) { entry } else { order[0] };
        let total = expand(root, &funcs, &mut memo);
        // Walk the entry's own call tree charging each callee's *own* body to its family.
        let mut by: HashMap<&'static str, (usize, usize)> = HashMap::new(); // (instrs, calls)
        fn walk(id: u32, mult: usize, funcs: &HashMap<u32, Fn>, by: &mut HashMap<&'static str, (usize, usize)>, top: bool) {
            let Some(f) = funcs.get(&id) else { return };
            let fam = if top { "entry" } else { family(&f.name) };
            let e = by.entry(fam).or_default();
            e.0 += f.own * mult;
            if !top {
                e.1 += mult;
            }
            for c in &f.calls {
                walk(*c, mult, funcs, by, false);
            }
        }
        walk(root, 1, &funcs, &mut by, true);
        let di = funcs.values().filter(|f| f.control & 2 != 0).count();
        let calls_di: usize = funcs.values().flat_map(|f| f.calls.iter()).filter(|c| funcs.get(c).is_some_and(|f| f.control & 2 != 0)).count();
        println!("  {hash}: {} functions, {di} DontInline, {calls_di} calls to DontInline", funcs.len());
        // The driver's view: an `Inline` callee is copied at each call site, a `DontInline` one stays a
        // call (its body counted once). `code` = instructions the driver compiles, `calls` = call sites
        // left in the code it compiles (static; each one is a call at run time when reached).
        fn driver(id: u32, funcs: &HashMap<u32, Fn>, seen: &mut std::collections::HashSet<u32>, calls: &mut usize) -> usize {
            let Some(f) = funcs.get(&id) else { return 0 };
            let mut code = f.own;
            for c in &f.calls {
                let Some(callee) = funcs.get(c) else { continue };
                if callee.control & 2 != 0 {
                    *calls += 1;
                    if seen.insert(*c) {
                        code += driver(*c, funcs, seen, calls);
                    }
                } else {
                    code += driver(*c, funcs, seen, calls);
                }
            }
            code
        }
        let (mut real_calls, mut seen) = (0usize, std::collections::HashSet::new());
        let code = driver(root, &funcs, &mut seen, &mut real_calls);
        println!("DRV {} {code} {real_calls}", hash.rsplit('/').next().unwrap_or(&hash).trim_end_matches(".spv"));
        // `MODEL <hash> <execution model> <bytes> <expanded> <driver code> <real calls>`: one line a
        // script can filter (compute = 5; the `auto` byte cap is 262144).
        println!("MODEL {} {model} {} {total} {code} {real_calls}", hash.rsplit('/').next().unwrap_or(&hash).trim_end_matches(".spv"), spirv.len());
        let mut line = format!("{hash} expanded {total} own {}", funcs[&root].own);
        for fam in ["entry", "resolve", "reach", "scan", "guarded", "other"] {
            let (i, n) = by.get(fam).copied().unwrap_or_default();
            line += &format!(" | {fam} {i} ({:.0}%) x{n}", i as f64 / total.max(1) as f64 * 100.0);
        }
        println!("{line}");
    }
}
