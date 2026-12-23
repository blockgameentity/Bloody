//! The console side of `tests_rt_listed`: the run to E, the ray registers there
//! and the walk on the console interpreter.

use super::*;

pub(super) fn memory(p: &Program, s: &Setup, scene: &Scene, seed: u64, side: Side) -> Mem {
    let mut mem = Mem::new(seed, side, s.windows.clone());
    for (i, &byte) in p.native.code.iter().enumerate() {
        mem.poke(CODE_BASE + i as u64, 1, u64::from(byte));
    }
    scene.write(&mut mem);
    mem
}

/// The title's view of the structure, in the slot of every walk's view.
pub(super) fn name_views(p: &Program, mem: &mut Mem, table: u64) {
    for w in &p.walks {
        let slot = table + u64::from(w.view_offset);
        for (i, word) in [TLAS as u32, (TLAS >> 32) as u32, u32::MAX, 0x0002_4fac].into_iter().enumerate() {
            mem.poke(slot + 4 * i as u64, 4, u64::from(word));
        }
    }
}

pub(super) fn step(n: &mut Native, p: &Program, at: &HashMap<usize, usize>, pc: &mut usize) -> Result<bool, String> {
    let offset = p.list[*pc].offset;
    *pc = match n.step(&p.list, at, *pc) {
        Ok(Flow::Next(x) | Flow::Barrier(x)) => x,
        Ok(Flow::End) => return Ok(false),
        Err(why) => return Err(format!("{why} at {offset:#x}")),
    };
    Ok(*pc < p.list.len())
}

/// Runs the console to E of walk `k`, the view slot of `table` naming the scene.
pub(super) fn run_to_entry(p: &Program, k: usize, scene: &Scene, seed: u64, table: u64) -> Result<AtEntry, String> {
    let w = &p.walks[k];
    let s = setup(&p.native, &p.ir, &p.io, seed, 0)?;
    let at: HashMap<usize, usize> = p.list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut mem = memory(p, &s, scene, seed, Side::Native);
    name_views(p, &mut mem, table);
    let writes: HashMap<usize, Vec<u8>> = p
        .ir
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|i| (i.machine.offset, i.writes.iter().filter_map(|w| match w.0 { Reg::V(v) => Some(v), _ => None }).collect()))
        .collect();
    let mut tags: Vec<u32> = (0..s.wave.vgpr.len() as u32).collect();
    let mut next = tags.len() as u32;
    let mut n = Native::new(s.wave.clone(), false, 0, &mut mem, Default::default());
    n.full = true;
    let (mut pc, mut steps, mut seen) = (0, 0u32, 0);
    loop {
        let offset = p.list[pc].offset;
        if offset == w.site.view {
            let base = usize::from(w.view_base);
            seen = u64::from(n.wave.sgpr[base]) | u64::from(n.wave.sgpr[base + 1]) << 32;
        }
        if offset == w.entry as usize && n.wave.exec & 1 != 0 {
            break;
        }
        let (ran, on) = (pc, n.wave.exec & 1 != 0);
        let (was, exec) = (pc, n.wave.exec);
        steps += 1;
        if steps > 100_000 || !step(&mut n, p, &at, &mut pc)? {
            return Err("E not reached".into());
        }
        if std::env::var_os("RT_WHY").is_some() {
            let i = &p.list[was];
            // The lane turned off, or a jump past E, before E.
            let jumped = p.list[was].offset < w.entry as usize && p.list.get(pc).is_some_and(|x| x.offset > w.entry as usize);
            if jumped || (exec & 1 != 0 && n.wave.exec & 1 == 0 && i.offset < w.entry as usize) {
                eprintln!("why {k} {:#x} {} scc {} vcc {:x} jumped {jumped}", i.offset, i.name().unwrap_or(""), n.wave.scc, n.wave.vcc & 1);
            }
        }
        if on {
            follow(&mut tags, &mut next, &p.list[ran], &writes);
        }
    }
    let wave = n.wave.clone();
    if seen == 0 {
        return Err("the view load was not passed".into());
    }
    Ok(AtEntry { setup: s, wave, table: seen, tags })
}

/// A seed's t min and t max, drawn apart from its origin and direction: each
/// short of, past, or between the triangles the ray crosses.
pub(super) fn extent(scene: &Scene, seed: u64) -> (f32, f32) {
    // The exact bounds, on the one triangle a ray meets at exactly t = 3: t min
    // on it, one step past it, and t max on it.
    if seed % 9 == 8 && scene.instances.is_empty() {
        return [(3.0, T_MAX), (3.0f32.next_up(), T_MAX), (T_MIN, 3.0)][(seed / 9 % 3) as usize];
    }
    let mut t: Vec<f32> = scene.crossed().iter().filter_map(|&n| scene.crossing(n)).map(|c| c.0).collect();
    t.sort_by(f32::total_cmp);
    let near = t.first().copied().unwrap_or(2.0);
    let far = t.last().copied().unwrap_or(4.0);
    let t_max = match seed % 4 {
        0 => near * 0.75,
        1 => near * 1.25,
        _ => T_MAX - (seed % 7) as f32,
    };
    let t_min = match seed % 5 {
        0 => near * 1.01,
        1 => far * 1.25,
        2 => near * 0.5,
        _ => T_MIN,
    };
    (t_min, t_max)
}

/// The scene's ray and `extent`, for the registers the walk reads them from and
/// for their copies: the walks keep the ray in more registers than the table
/// names, to come back out of an instance. A copy is a VGPR with a ray
/// register's `tag` (moved from the same write), of no other ray component.
pub(super) fn ray_values(w: &rt_tables::Walk, tags: &[u32], scene: &Scene, extent: (f32, f32)) -> Vec<(u8, u32)> {
    let (t_min, t_max) = extent;
    let mut named = vec![(w.tmax, t_max.to_bits())];
    for a in 0..3 {
        named.push((w.origin[a], scene.origin[a].to_bits()));
        named.push((w.direction[a], scene.direction[a].to_bits()));
    }
    if let Tmin::Reg { reg, .. } = w.tmin {
        named.push((reg, t_min.to_bits()));
    }
    let mut out = named.clone();
    for (r, &tag) in tags.iter().enumerate() {
        let Ok(r) = u8::try_from(r) else { break };
        if named.iter().any(|n| n.0 == r) || w.site.outputs.iter().any(|o| o.0 == r) {
            continue;
        }
        let inverse = (0..3).find(|&a| tag == tags[usize::from(w.direction[a])] | RECIPROCAL);
        if let Some(a) = inverse {
            out.push((r, scene.direction[a].recip().to_bits()));
            continue;
        }
        let mut held = named.iter().filter(|n| tags[usize::from(n.0)] == tag).map(|n| (n.0, n.1));
        if let Some((_, value)) = held.next()
            && held.all(|n| n.1 == value)
        {
            out.push((r, value));
        }
    }
    out
}

/// Follows which write each VGPR's value is from, `i` having just run in a lane
/// that is on: a move keeps its source's tag, any other write is a new one.
pub(super) fn follow(tags: &mut [u32], next: &mut u32, i: &Instruction, writes: &HashMap<usize, Vec<u8>>) {
    // A literal zero is one value wherever it goes (`v_mov vN, 0`).
    if i.name() == Some("v_mov_b32") && i.words[0] & 0x1ff == 128 {
        tags[usize::from((i.words[0] >> 17) as u8)] = ZERO;
        return;
    }
    if i.name() == Some("v_mov_b32") && i.words[0] & 0x1ff >= 256 {
        tags[usize::from((i.words[0] >> 17) as u8)] = tags[usize::from(i.words[0] as u8)];
        return;
    }
    if i.name() == Some("v_rcp_f32") && i.words[0] & 0x1ff >= 256 {
        tags[usize::from((i.words[0] >> 17) as u8)] = tags[usize::from(i.words[0] as u8)] | RECIPROCAL;
        return;
    }
    for &v in writes.get(&i.offset).into_iter().flatten() {
        *next += 1;
        tags[usize::from(v)] = *next;
    }
}

pub(super) const SKIPPED: &str = "the walk did not reach ";

/// Every node test reads the ray the query is given, whatever registers the walk
/// took it through after E: the world ray, or below an instance the ray as that
/// instance moves it. The first test is the top level's: the world ray, its
/// extent the ray's t max.
pub(super) fn node_ray(i: &Instruction, wave: &Wave, scene: &Scene, t_max: Option<f32>) -> Result<(), String> {
    let gfx10::Fields::Image { addr, .. } = i.fields(false) else { return Err("no node test".into()) };
    let regs: Vec<u8> = addr
        .iter()
        .filter_map(|o| match o {
            gfx10::Operand::Vector { reg, .. } => Some(*reg),
            _ => None,
        })
        .collect();
    let want: Vec<u32> = scene.origin.iter().chain(&scene.direction).map(|x| x.to_bits()).collect();
    // The address ends in extent, origin, direction, inverse direction.
    let tail = regs.len().checked_sub(10).ok_or("a node test of another form")?;
    let held = |r: u8| wave.vgpr[usize::from(r)][0];
    let read: Vec<u32> = regs[tail + 1..tail + 7].iter().map(|&r| held(r)).collect();
    // (-0 moved through an instance is +0.)
    let mut same = read.iter().zip(&want).all(|(a, b)| f32::from_bits(*a) == f32::from_bits(*b));
    if !same && t_max.is_none() {
        same = scene.instances.iter().any(|placed| {
            let (o, d) = placed.ray(scene.origin, scene.direction);
            read.iter().zip(o.iter().chain(&d)).all(|(a, b)| (f32::from_bits(*a) - b).abs() <= 1e-4 * b.abs().max(1.0))
        });
    }
    // In the space of an instance without an inverse there is no ray: all zero,
    // or an origin that is no number.
    if !same && t_max.is_none() && scene.instances.iter().any(|placed| placed.lost != 0) {
        let read = read.iter().map(|&w| f32::from_bits(w));
        same = read.clone().all(|v| v == 0.0) || read.take(3).all(f32::is_nan);
    }
    if !same {
        return Err(format!("node test at {:#x} ({:?}) reads {read:x?}, the ray is {want:x?}", i.offset, &regs[tail + 1..tail + 7]));
    }
    if let Some(t) = t_max.filter(|t| t.to_bits() != held(regs[tail])) {
        return Err(format!("first node test reads extent {:x}, t max is {:x}", held(regs[tail]), t.to_bits()));
    }
    Ok(())
}

/// The console from E to `end`: the compared registers there.
pub(super) fn console(p: &Program, k: usize, entry: &AtEntry, scene: &Scene, seed: u64, end: usize, compared: &[Compared]) -> Result<Vec<u32>, String> {
    let w = &p.walks[k];
    let at: HashMap<usize, usize> = p.list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut mem = memory(p, &entry.setup, scene, seed, Side::Native);
    name_views(p, &mut mem, entry.table);
    // From the start again: the prefix leaves its traversal stack in LDS.
    let mut n = Native::new(entry.setup.wave.clone(), false, 0, &mut mem, Default::default());
    n.full = true;
    let (mut pc, mut steps) = (0, 0u32);
    while p.list[pc].offset != w.entry as usize || n.wave.exec & 1 == 0 {
        steps += 1;
        if steps > 100_000 || !step(&mut n, p, &at, &mut pc)? {
            return Err("E not reached again".into());
        }
    }
    for (r, value) in ray_values(w, &entry.tags, scene, extent(scene, seed)) {
        n.wave.vgpr[usize::from(r)][0] = value;
    }
    // The iteration cap is a root value, so random here: the query has none.
    for i in p.list.iter().filter(|i| (w.entry as usize..w.exit as usize).contains(&i.offset)) {
        let (src, vector) = (i.words[0] & 0x1ff, (i.words[0] >> 9) as u8);
        if i.name() == Some("v_cmp_le_u32") && src < 106 && w.site.outputs.iter().any(|o| o.0 == vector) {
            n.wave.sgpr[src as usize] = 100_000;
        }
    }
    steps = 0;
    let mut first = true;
    while p.list[pc].offset != end {
        if p.list[pc].offset < w.exit as usize
            && n.wave.exec & 1 != 0
            && p.list[pc].name().is_some_and(|x| x.starts_with("image_bvh"))
        {
            node_ray(&p.list[pc], &n.wave, scene, first.then(|| extent(scene, seed).1))?;
            first = false;
        }
        if std::env::var_os("RT_DBG").is_some() && p.list[pc].name().is_some_and(|x| x.starts_with("image_bvh") || x == "v_cmp_le_u32") {
            let i = &p.list[pc];
            let regs: Vec<String> = (0..8).map(|r| format!("{:x}", n.wave.vgpr[usize::from((i.words[0] >> 9) as u8) + r][0])).collect();
            eprintln!("at {:#x} {} exec {} {regs:?}", i.offset, i.name().unwrap_or(""), n.wave.exec & 1);
            if let gfx10::Fields::Image { addr, .. } = i.fields(false) {
                let v: Vec<String> = addr.iter().filter_map(|o| match o { gfx10::Operand::Vector { reg, .. } => Some(format!("v{reg}={:x}", n.wave.vgpr[usize::from(*reg)][0])), _ => None }).collect();
                eprintln!("  {v:?}");
            }
        }
        steps += 1;
        if steps > 100_000 || !step(&mut n, p, &at, &mut pc)? {
            let at = p.list.get(pc).map_or(0, |i| i.offset);
            return Err(format!("{SKIPPED}{end:#x}: {steps} steps, at {at:#x}"));
        }
    }
    Ok(compared.iter().map(|c| n.wave.vgpr[usize::from(c.reg)][0]).collect())
}

