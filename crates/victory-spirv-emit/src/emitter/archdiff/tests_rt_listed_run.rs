//! The runs of `tests_rt_listed`: each cut walk against the console, on the
//! shadow walks' one-instance scenes and on scenes of placed instances
//! (`tests_rt_world`), and the two guards before some walks, both ways.
//!
//! What a committed hit may depend on, and so what is compared:
//! - Closest hit (no `ACCEPT_FIRST_HIT`): the nearest triangle that is opaque
//!   or whose candidate the body confirms. The order candidates come in cannot
//!   change it, so every output and field load is compared however many
//!   triangles the ray crosses; only where two crossings lie at one t may
//!   either be committed (D3D12 leaves ties open), and those scenes compare
//!   hit or miss alone.
//! - `ACCEPT_FIRST_HIT` (`b999ee05`, `09db0e75`): any confirmed hit may end the
//!   search. Their one listed output is hit or miss, which every order gives.
//! - The listed outputs and field loads are all a walk leaves behind: the cut
//!   refuses a walk any other register of which (a body's included) is read
//!   after X (`rt_sites::cut::live`). So nothing kept of rejected candidates,
//!   which a traversal may or may not give beyond the committed hit, is seen
//!   outside.
//! Each translated run is made twice, the query giving the triangles in the
//! scene's order and in the reverse.

use super::*;

/// The seven of the listed programs the game's runs use.
const USED: [&str; 7] = ["de0eb520", "b999ee05", "7de70a3e", "f5ee6f5f", "3e239f11", "7a724c7f", "09db0e75"];
const ACCEPT_FIRST_HIT: u32 = 4;

#[derive(Clone, Copy, PartialEq)]
enum World {
    /// The shadow walks' scenes: one instance, moved by a translation.
    Single,
    Instanced,
    /// Instanced, with flag bits above the interface's four.
    HighFlags,
    /// Instanced, with some instances whose transform has no inverse.
    Lost,
}

#[derive(Clone, Copy)]
struct Plan {
    world: World,
    /// Seeds a walk is to be compared at, of at most twenty times as many.
    seeds: u64,
}

#[derive(Default, Debug)]
struct Tally {
    runs: u32,
    hits: u32,
    /// Runs whose ray crosses two triangles or more.
    crossed_twice: u32,
    /// Hits whose nearest crossing is in an instance after the first, and in
    /// a mirrored one.
    later_instance: u32,
    mirrored: u32,
    loads: u32,
    skipped_loads: u32,
    ties: u32,
    /// Seeds at which the console's walk ran into its iteration cap.
    capped: u32,
    walks: u32,
    unreached: Vec<usize>,
    differences: Vec<String>,
}

fn differs(c: &Compared, a: u32, b: u32, exact: bool) -> bool {
    use rt_sites::Meaning as M;
    // The console shifts the flags byte below the geometry index away; the mask
    // and instance flags above the two 24-bit fields have no getter.
    let (a, b) = match c.word {
        Some(cut::Word::Geometry) => (a >> 8, b >> 8),
        Some(cut::Word::CustomIndex | cut::Word::Contribution) => (a & 0xff_ffff, b & 0xff_ffff),
        _ => (a, b),
    };
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    match c.meaning {
        Some(M::Hit | M::Instance) => (a != 0) != (b != 0),
        Some(M::CommittedTOrEntry | M::T | M::BaryI | M::BaryJ) => {
            exact && a != b && (x - y).abs() > 1e-4 * x.abs().max(1.0)
        }
        // An iteration count on the console: the query has none.
        Some(M::Zero) => b != 0,
        _ => exact && a != b,
    }
}

fn programs(only: &[&str]) -> Vec<Program> {
    let data = crate::emitter::archdiff::archive::open().expect("shaders.rpf (ARCHDIFF_ARCHIVE)");
    let asked = std::env::var("RT_LISTED").ok();
    let mut out: Vec<Program> = Vec::new();
    for e in crate::emitter::archdiff::archive::compute(&data, "", usize::MAX) {
        let ours = u64::from_str_radix(&e.hash, 16).expect("hex");
        let wanted = asked.as_ref().is_none_or(|o| o.split(',').any(|h| e.hash.starts_with(h)))
            && (only.is_empty() || only.iter().any(|h| e.hash.starts_with(h)));
        if !wanted || out.iter().any(|p| p.name == e.hash) || rt_tables::table().iter().all(|t| t.ours != ours) {
            continue;
        }
        let cut = match cut::listed::of_listed(&e.program, ours) {
            Ok(c) => c,
            Err(why) => {
                eprintln!("{}: refused: {why}", e.hash);
                continue;
            }
        };
        let ir = ir::build(&e.program.code, false, e.program.vgprs).expect("ir");
        let walks = rt_tables::walks(ours, &ir).expect("proven");
        let io = io::raise(&ir, &e.program).expect("io");
        let list = gfx10::decode(&e.program.code).expect("decode");
        out.push(Program { name: e.hash, native: e.program, ir, io, list, cut, walks });
    }
    out
}

/// What the walks before the compared one do.
#[derive(Clone, Copy, Debug)]
enum Earlier {
    Skipped,
    Run,
    Hit,
}

/// The iteration limit of `7de70a3e`'s walks is a constant buffer word, so
/// random here: at 0 a walk tests no node, and the code after X takes its
/// "out of iterations" path (`s32 <= v25`), which the query never does. Both
/// sides get the same limit, past any of these structures.
fn limit_words(p: &Program) -> Option<(usize, Vec<u32>)> {
    if !p.name.starts_with("7de70a3e") {
        return None;
    }
    let at = 0x608;
    let load = p.list.iter().find(|i| i.offset == at).expect("the limit's load");
    assert!(load.name() == Some("s_buffer_load_dword") && load.words[1] & 0x1f_ffff == 120);
    Some((at, vec![0xbe80_03ff | ((load.words[0] >> 6) & 0x7f) << 16, 100_000]))
}

/// Walk 0 of `7a724c7f` sends every triangle to its alpha-test body, which
/// commits only on some bits of two material words. Random memory almost never
/// has them, so both sides get small words that differ by seed (the loads at
/// 0xc00 and 0xc5c become `v_mov_b32` into v50 and v52).
/// Nothing where walk 0 is branched over (`before > 0`).
fn material_words(p: &Program, before: usize, seed: u64) -> Vec<(usize, Vec<u32>)> {
    if !p.name.starts_with("7a724c7f") || before != 0 {
        return Vec::new();
    }
    [(0xc00, 50, seed >> 1 & 1), (0xc5c, 52, seed >> 2 & 1)]
        .into_iter()
        .map(|(at, reg, value)| {
            assert!(p.list.iter().any(|i| i.offset == at && i.name() == Some("buffer_load_dword") && i.words.len() == 2));
            (at, vec![0x7e00_02ff | reg << 17, value as u32])
        })
        .collect()
}

/// The words a guard before some walks is given, `open` or shut, on both sides
/// alike: what it tests is replaced, the test and its branch run as they are.
///
/// - `b999ee05` shades only pixels of one class of its G-buffer word, loaded at
///   0xb4: the load becomes `v_mov_b32 v2, class`.
/// - `3e239f11` and `f5ee6f5f` go to their far walks only where the ray leaves
///   a sphere short of its t max. The radius is a constant loaded from the
///   constant buffer at 1992: the load becomes `s_mov_b32` of it into the same
///   register (0 or less turns the sphere off). Before the last walks, the
///   length left after the sphere (`v_sub_f32`, tested by `v_cmpx_lt_f32`
///   against 0) becomes 1 or 0.
fn guard_words(p: &Program, open: bool, seed: u64) -> Vec<(usize, Vec<u32>)> {
    if p.name.starts_with("b999ee05") {
        let at = 0xb4;
        assert!(p.list.iter().any(|i| i.offset == at && i.name() == Some("image_load") && i.words.len() == 2));
        return vec![(at, vec![0x7e04_02ff, if open { 0x8800_0000 } else { 0 }])];
    }
    // `09db0e75` reads the same radius, with no walk behind it. A random one can
    // square to a denormal, which the console model flushes and the SPIR-V
    // simulator keeps (`0 < r²` then differs before any walk): it gets a normal
    // one too.
    let gated = p.name.starts_with("3e239f11") || p.name.starts_with("f5ee6f5f");
    if !(gated || p.name.starts_with("09db0e75")) {
        return Vec::new();
    }
    let radius: f32 = match (open, seed % 2) {
        (true, 0) => -1.0,
        (true, _) => 100.0,
        (false, _) => 1.0e6,
    };
    let mut words: Vec<(usize, Vec<u32>)> = p
        .list
        .iter()
        .filter(|i| i.name() == Some("s_buffer_load_dword") && i.words.len() == 2 && i.words[1] & 0x1f_ffff == 1992)
        .map(|i| (i.offset, vec![0xbe80_03ff | ((i.words[0] >> 6) & 0x7f) << 16, radius.to_bits()]))
        .collect();
    assert!(!words.is_empty(), "{}: no radius load", p.name);
    if !gated {
        return words;
    }
    // The last test of the radius against 0, then the compare of what is left.
    let zero = |i: &&gfx10::Instruction, name: &str| {
        i.name() == Some(name) && matches!(i.fields(false), gfx10::Fields::Valu(ref v) if v.src.iter().any(|s| matches!(s, gfx10::Operand::Const(128))))
    };
    let sphere = p.list.iter().filter(|i| zero(i, "v_cmp_le_f32")).map(|i| i.offset).last().expect("a radius test");
    let compare = p.list.iter().find(|i| i.offset > sphere && zero(i, "v_cmpx_lt_f32")).expect("a compare");
    let left = compare.words[0] >> 9 & 0xff;
    let sub = p
        .list
        .iter()
        .filter(|i| i.offset < compare.offset && i.name() == Some("v_sub_f32") && i.words[0] >> 17 & 0xff == left)
        .last()
        .expect("a length left");
    assert_eq!(sub.words.len(), 1);
    words.push((sub.offset, vec![0x7e00_0200 | left << 17 | if open { 242 } else { 128 }]));
    words
}

/// `p` with every walk before `k` branched over and the guard before it set,
/// on both sides alike: the translated module runs the program from its start,
/// and must come to E by the console's path whatever the earlier walks'
/// structures would answer.
fn alone(p: &Program, k: usize, hit: bool, open: bool, seed: u64) -> Program {
    let (mut native, mut cut) = (p.native.clone(), p.cut.clone());
    for w in &p.walks[..k] {
        let (from, to) = (w.entry as usize, w.exit as usize);
        let mut words = Vec::new();
        // The code after X restores EXEC from the register the walk saved it in:
        // save it, or both sides restore a preset that means nothing.
        let restore = p.list.iter().find(|i| i.offset == to && i.name() == Some("s_mov_b32"));
        if let Some(i) = restore.filter(|i| i.words[0] >> 16 & 0x7f == 126 && i.words[0] & 0xff < 106) {
            words.push(0xbe80_037e | (i.words[0] & 0xff) << 16);
        }
        let register = w.site.outputs.iter().find(|o| o.1 == rt_tables::Meaning::Hit);
        if let Some(&(r, _)) = register.filter(|_| hit) {
            words.push(0x7E00_0000 | u32::from(r) << 17 | 0x01 << 9 | 129);
        }
        words.push(0xbf82_0000 | ((to - from - 4 * words.len() - 4) / 4) as u32);
        // Whole instructions are overwritten: the rest of the last one is padding.
        let end = p.list.iter().map(|i| i.offset).find(|&o| o >= from + 4 * words.len()).expect("code goes on");
        words.resize((end - from) / 4, 0xbf80_0000);
        for code in [&mut native.code, &mut cut.code] {
            for (n, word) in words.iter().enumerate() {
                code[from + 4 * n..from + 4 * n + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        cut.ops.retain(|&at, _| !(from..to).contains(&at));
        cut.bodies.retain(|b| !(from..to).contains(&b.1));
    }
    for (at, words) in guard_words(p, open, seed).into_iter().chain(limit_words(p)).chain(material_words(p, k, seed)) {
        for code in [&mut native.code, &mut cut.code] {
            for (n, word) in words.iter().enumerate() {
                code[at + 4 * n..at + 4 * n + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    let list = gfx10::decode(&native.code).expect("decode");
    let (name, ir, io, walks) = (p.name.clone(), p.ir.clone(), p.io.clone(), p.walks.clone());
    Program { name, native, ir, io, list, cut, walks }
}

/// The scene of `seed`, with some triangles wound the other way: some walks
/// cull or refuse the front ones.
fn scene_of(world: World, seed: u64) -> Scene {
    let mut scene = match world {
        World::Instanced | World::HighFlags | World::Lost => Scene::instanced(seed),
        World::Single if seed % 9 == 8 => Scene::flat(-1.0),
        World::Single => Scene::random(seed),
    };
    for (n, i) in scene.instances.iter_mut().enumerate() {
        let n = seed as usize + n;
        match world {
            World::HighFlags => i.flags |= [0x40, 0x80, 0xc0, 0xf0][n % 4],
            World::Lost if n % 3 != 0 => i.lost = 1 + (n / 3 % 3) as u8,
            _ => {}
        }
    }
    for (n, t) in scene.triangles.iter_mut().enumerate() {
        if seed >> (n % 3) & 1 == 1 {
            t.vertices.swap(1, 2);
        }
    }
    scene
}

/// The address of the root table the walk reads its view from. It does not
/// depend on the seed: any seed that reaches the view load.
fn table_of(p: &Program, k: usize) -> Option<u64> {
    let probe = Scene::random(1);
    (1..=40).find_map(|seed| {
        let s = setup(&p.native, &p.ir, &p.io, seed, 0).ok()?;
        s.windows.iter().find_map(|w| run_to_entry(p, k, &probe, seed, w.0).ok().filter(|e| e.table == w.0).map(|e| e.table))
    })
}

fn run_walk(program: &Program, k: usize, earlier: Earlier, plan: Plan, t: &mut Tally) -> Result<(), String> {
    let points = points(program, k)?;
    let changed = |seed| match earlier {
        Earlier::Skipped => alone(program, k, false, true, seed),
        Earlier::Run => alone(program, 0, false, true, seed),
        Earlier::Hit => alone(program, k, true, true, seed),
    };
    // Two, for the two radii an open sphere guard is given.
    let changed = [changed(0), changed(1)];
    let table = table_of(&changed[0], k).ok_or(UNREACHED)?;
    let mut ran = 0;
    let mut hits = 0;
    let loads = t.loads;
    // Not every memory sends a lane to this walk: draw until `seeds` of them did.
    for seed in 1..=plan.seeds * 20 {
        if ran >= plan.seeds {
            break;
        }
        if std::env::var("RT_SEED").is_ok_and(|v| v != seed.to_string()) {
            continue;
        }
        let p = &changed[(seed % 2) as usize];
        let mut scene = scene_of(plan.world, seed);
        let Ok(entry) = run_to_entry(p, k, &scene, seed, table) else { continue };
        // A direction component that is a literal zero in the shader stays one.
        for a in 0..3 {
            if entry.tags[usize::from(p.walks[k].direction[a])] == ZERO {
                scene.direction[a] = 0.0;
            }
        }
        let w = &p.walks[k];
        let mut crossings: Vec<(f32, usize)> = scene
            .crossed()
            .into_iter()
            .filter(|&n| scene.instances.get(scene.triangles[n].instance).is_none_or(|i| u32::from(i.mask) & u32::from(w.site.mask) != 0))
            .map(|n| (scene.crossing(n).expect("crossed").0, scene.triangles[n].instance))
            .collect();
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        let tie = crossings.windows(2).any(|c| c[1].0 - c[0].0 <= 1e-4 * c[0].0.abs().max(1.0));
        let exact = crossings.len() <= 1 || (w.site.flags & ACCEPT_FIRST_HIT == 0 && !tie);
        let mut hit = false;
        for (end, compared) in &points {
            let ray = ray_values(w, &entry.tags, &scene, extent(&scene, seed));
            let module = translate(p, k, &ray, *end, compared)?;
            let a = console(p, k, &entry, &scene, seed, *end, compared);
            // The path to a load after X is the shader's own: not every lane takes it.
            if compared[0].word.is_some() && a.as_ref().is_err_and(|e| e.starts_with(SKIPPED)) {
                t.skipped_loads += 1;
                continue;
            }
            let run = |reversed| translated(p, &module, &entry.setup, entry.table, &scene, seed, compared.len(), reversed);
            let (forward, backward) = (run(false), run(true));
            let (a, forward, backward) = match (a, forward, backward) {
                (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                (a, b, c) => return Err(format!("seed {seed}: console {:?}, translated {:?} {:?}", a.err(), b.err(), c.err())),
            };
            // A walk that ran into the console's cap says so in a register the
            // query leaves 0: it gave up, the query does not.
            if compared.iter().zip(&a).any(|(c, &v)| c.meaning == Some(rt_sites::Meaning::Zero) && v == u32::MAX) {
                t.capped += 1;
                break;
            }
            let words = compared[0].word.is_some();
            if !words {
                hit = compared.iter().zip(&a).any(|(c, &v)| c.meaning == Some(rt_sites::Meaning::Hit) && v != 0);
            }
            // A loaded field means something on a hit only.
            if words && !(hit && exact) {
                continue;
            }
            t.loads += u32::from(words);
            for (order, b) in [("in order", &forward), ("reversed", &backward)] {
                for (c, (&x, &y)) in compared.iter().zip(a.iter().zip(b)) {
                    if differs(c, x, y, exact) {
                        let all: Vec<_> = compared.iter().zip(a.iter().zip(b)).map(|(c, (x, y))| format!("v{} {:?}{:?} {x:#x}/{y:#x}", c.reg, c.meaning, c.word)).collect();
                        let placed: Vec<_> = scene.instances.iter().map(|i| (i.mask, i.flags, i.mirrored())).collect();
                        return Err(format!("seed {seed} {order}: v{}: crossings {crossings:?}, (mask, flags, mirrored) {placed:?}; {all:?}", c.reg));
                    }
                }
            }
        }
        ran += 1;
        t.runs += 1;
        t.hits += u32::from(hit);
        hits += u32::from(hit);
        t.ties += u32::from(tie);
        t.crossed_twice += u32::from(crossings.len() > 1);
        if let Some(&(_, instance)) = crossings.first().filter(|_| hit) {
            t.later_instance += u32::from(instance > 0);
            t.mirrored += u32::from(scene.instances.get(instance).is_some_and(|i| i.mirrored()));
        }
    }
    if ran == 0 {
        return Err(UNREACHED.into());
    }
    eprintln!("walk {}:{k}: {ran} runs, {hits} hit, {} loads, earlier walks {earlier:?}", program.name, t.loads - loads);
    Ok(())
}

/// Every wired walk of one program.
fn run_program(p: &Program, plan: Plan) -> Tally {
    let mut t = Tally::default();
    for &k in &p.cut.wired {
        if std::env::var("RT_WALK").is_ok_and(|v| v != k.to_string()) {
            continue;
        }
        // A walk behind an earlier walk's answer is reached with that one
        // running, or answering with a hit.
        let mut why = Err(UNREACHED.to_string());
        for earlier in [Earlier::Skipped, Earlier::Run, Earlier::Hit] {
            if why.as_ref().is_err_and(|w| w == UNREACHED) {
                why = run_walk(p, k, earlier, plan, &mut t);
            }
        }
        match why {
            Ok(()) => t.walks += 1,
            // A walk no memory sends a lane to is unproven, not different.
            Err(why) if why == UNREACHED => t.unreached.push(k),
            Err(why) => {
                eprintln!("{}:{k}: {why}", p.name);
                t.differences.push(format!("{}:{k}: {why}", p.name));
            }
        }
    }
    t
}

fn check(only: &[&str], world: World, seeds: u64) {
    let seeds = std::env::var("RT_SIM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(seeds);
    let programs = programs(only);
    assert!(!programs.is_empty(), "no program of {only:?}");
    let mut differences = Vec::new();
    for p in &programs {
        let mut t = run_program(p, Plan { world, seeds });
        differences.append(&mut t.differences);
        eprintln!("{}: {t:?}", p.name);
    }
    assert!(differences.is_empty(), "{} differences: {differences:#?}", differences.len());
}

/// The other listed programs.
const OTHERS: [&str; 8] = ["b47b61cb", "85ee1ebe", "255698e5", "f5af2ebd", "f3a1c3c9", "c11626a6", "b758a019", "00b3ee0f"];

/// Every listed program on the one-instance scenes, in two tests that run side
/// by side.
#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_listed_walks_match_the_console_used() {
    check(&USED, World::Single, 16);
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_listed_walks_match_the_console_others() {
    check(&OTHERS, World::Single, 16);
}

/// About a minute: a few scenes of instances for every walk the game uses.
#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_world_quick() {
    check(&USED, World::Instanced, 4);
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_world_flag_bits() {
    check(&USED, World::HighFlags, 12);
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_world_lost_instances() {
    check(&USED, World::Lost, 24);
}

/// The long sweeps, a test a program so that they run side by side.
macro_rules! sweeps {
    ($($name:ident: $program:literal),*) => { $(
        #[test]
        #[ignore = "a long sweep over the title's shaders.rpf"]
        fn $name() {
            check(&[$program], World::Instanced, 100);
        }
    )* };
}

sweeps!(
    rt_world_sweep_de0eb520: "de0eb520",
    rt_world_sweep_b999ee05: "b999ee05",
    rt_world_sweep_7de70a3e: "7de70a3e",
    rt_world_sweep_f5ee6f5f: "f5ee6f5f",
    rt_world_sweep_3e239f11: "3e239f11",
    rt_world_sweep_7a724c7f: "7a724c7f",
    rt_world_sweep_09db0e75: "09db0e75"
);

/// The pixel class and the sphere before some walks, both ways: the translated
/// module comes to the walk exactly where the console does, and behind a guard
/// that decides, neither comes with it shut.
#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_world_guards_both_ways() {
    let seeds: u64 = std::env::var("RT_SIM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let mut failures = Vec::new();
    for p in &programs(&["b999ee05", "3e239f11", "f5ee6f5f"]) {
        let mut decides = 0;
        for &k in &p.cut.wired {
            // Behind an earlier walk's answer as in the runs, over more seeds
            // until the open guard lets one through.
            let found = [Earlier::Skipped, Earlier::Run, Earlier::Hit].into_iter().find_map(|earlier| {
                let changed = |open, seed| match earlier {
                    Earlier::Skipped => alone(p, k, false, open, seed),
                    Earlier::Run => alone(p, 0, false, open, seed),
                    Earlier::Hit => alone(p, k, true, open, seed),
                };
                let table = table_of(&changed(true, 0), k)?;
                let mut counts = [[0u32; 2]; 2];
                let mut seed = 0;
                while seed < seeds || (counts[1][1] == 0 && seed < 20 * seeds) {
                    seed += 1;
                    for open in [true, false] {
                        let q = changed(open, seed);
                        let scene = scene_of(World::Instanced, seed);
                        let console = run_to_entry(&q, k, &scene, seed, table).is_ok();
                        let module = translate(&q, k, &[], q.walks[k].exit as usize, &[]).expect("translate");
                        let s = setup(&q.native, &q.ir, &q.io, seed, 0).expect("setup");
                        let arrived = match translated(&q, &module, &s, table, &scene, seed, 0, false) {
                            Ok(_) => true,
                            Err(e) if e == ELSEWHERE => false,
                            Err(e) => panic!("{}:{k} seed {seed}: {e}", p.name),
                        };
                        // The console's run stops at E, the module's runs on: a
                        // lane it has there and the console never does is as
                        // wrong as one it lacks.
                        if console != arrived {
                            failures.push(format!("{}:{k} {earlier:?} seed {seed} open {open}: console {console}, translated {arrived}", p.name));
                        }
                        counts[usize::from(open)][usize::from(console)] += 1;
                    }
                }
                (counts[1][1] != 0).then_some((earlier, counts))
            });
            let Some((earlier, counts)) = found else {
                eprintln!("guard {}:{k}: no seed comes to this walk", p.name);
                continue;
            };
            let gated = counts[0][1] == 0;
            decides += u32::from(gated);
            eprintln!("guard {}:{k} ({earlier:?}): shut {} kept out, {} came; open {} kept out, {} came; gated {gated}", p.name, counts[0][0], counts[0][1], counts[1][0], counts[1][1]);
        }
        if decides == 0 {
            failures.push(format!("{}: no walk is behind its guard", p.name));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
