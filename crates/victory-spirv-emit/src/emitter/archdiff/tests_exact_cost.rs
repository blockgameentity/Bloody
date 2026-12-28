//! Static cost of the exact lane plan (`lane_exact.rs`) per program and mode.
//!
//! `ARCHDIFF_COST=<hash,..> [ARCHDIFF_COST_MODES=0,1,narrow] cargo nextest run -p victory-spirv-emit
//! exact_cost_census --run-ignored all --no-capture`: for each program at host wave 32 and each
//! `VICTORY_LANE_EXACT_LOOPS` mode (plus host 64 as the console reference), the SPIR-V
//! instruction count, `OpControlBarrier` count, barriers inside a cycle of the CFG and the
//! number of blocks in cycles.

use super::archive;
use crate::emitter::lds_barrier::blocks_in_cycles;

#[derive(Default, Debug)]
pub(super) struct Cost {
    #[allow(dead_code)] insts: usize,
    barriers: usize,
    loop_barriers: usize,
    /// Barriers at loop nesting depth 0, 1, 2, 3+ (`OpLoopMerge` header..merge in block order).
    by_depth: [usize; 4],
    cyc_blocks: usize,
    blocks: usize,
}

/// Per function: split into blocks at `OpLabel`, edges from the terminators.
pub(super) fn cost_of(spirv: &[u8]) -> Cost {
    let Some(ins) = victory_spirv::parse::parse(spirv) else { return Cost::default() };
    let mut c = Cost { insts: ins.len(), ..Cost::default() };
    let mut f = 0;
    while f < ins.len() {
        if ins[f].op != 54 {
            f += 1;
            continue;
        }
        let mut end = f;
        while ins[end].op != 56 {
            end += 1;
        }
        let mut ids: Vec<u32> = Vec::new();
        let mut bar: Vec<usize> = Vec::new();
        let mut term: Vec<Vec<u32>> = Vec::new();
        let mut loops: Vec<(usize, u32)> = Vec::new();
        for i in &ins[f..end] {
            let o = i.operands();
            match i.op {
                248 => {
                    ids.push(o[0]);
                    bar.push(0);
                    term.push(Vec::new());
                }
                224 => *bar.last_mut().unwrap() += 1,
                246 => loops.push((ids.len() - 1, o[0])),
                249 => *term.last_mut().unwrap() = vec![o[0]],
                250 => *term.last_mut().unwrap() = vec![o[1], o[2]],
                251 => {
                    let mut t = vec![o[1]];
                    t.extend(o[2..].chunks(2).filter_map(|p| p.get(1).copied()));
                    *term.last_mut().unwrap() = t;
                }
                _ => {}
            }
        }
        let succ: Vec<Vec<usize>> =
            term.iter().map(|t| t.iter().filter_map(|x| ids.iter().position(|y| y == x)).collect()).collect();
        let cyc = blocks_in_cycles(ids.len(), &succ);
        for (i, b) in bar.iter().enumerate() {
            let d = loops.iter().filter(|(h, m)| *h <= i && ids.iter().position(|x| x == m).is_some_and(|mi| i < mi)).count();
            c.by_depth[d.min(3)] += b;
        }
        c.blocks += ids.len();
        c.cyc_blocks += cyc.iter().filter(|&&x| x).count();
        c.barriers += bar.iter().sum::<usize>();
        c.loop_barriers += bar.iter().zip(&cyc).filter(|(_, y)| **y).map(|(b, _)| *b).sum::<usize>();
        f = end + 1;
    }
    c
}

#[test]
#[ignore = "reads shaders.rpf"]
fn exact_cost_census() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_COST")) else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    let modes: Vec<String> = std::env::var("ARCHDIFF_COST_MODES")
        .unwrap_or_else(|_| "0,1".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    for e in archive::compute(&data, "", 64) {
        println!("== {} {} wave64={} {} B", e.hash, e.name, e.program.wave64, e.program.code.len());
        let run = |host: u32, mode: &str| {
            // `mode` = `<loops>[:VAR=val]...`; extras are set for this run only.
            let mut parts = mode.split(':');
            let loops = parts.next().unwrap_or("0");
            let extra: Vec<(&str, &str)> = parts.filter_map(|p| p.split_once('=')).collect();
            // SAFETY: single-threaded test body.
            unsafe { std::env::set_var("VICTORY_LANE_EXACT_LOOPS", loops) };
            for (k, v) in &extra {
                // SAFETY: as above.
                unsafe { std::env::set_var(k, v) };
            }
            let _undo = Undo(extra.iter().map(|(k, _)| k.to_string()).collect());
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(&e.program))
            }));
            match r {
                Ok(Ok(m)) => {
                    // `ARCHDIFF_COST_DUMP=<dir>`: the module, `<hash>-h<host>-<mode>.spv`.
                    if let Ok(dir) = std::env::var("ARCHDIFF_COST_DUMP") {
                        let tag = mode.replace([':', '='], "_");
                        let _ = std::fs::write(format!("{dir}/{}-h{host}-{tag}.spv", &e.hash[..8]), &m.spirv);
                    }
                    format!("{:?}", cost_of(&m.spirv))
                }
                Ok(Err(err)) => format!("REFUSED {err}"),
                Err(_) => "PANIC".into(),
            }
        };
        println!("  host64          {}", run(64, "0"));
        for m in &modes {
            println!("  host32 loops={m:6} {}", run(32, m));
        }
    }
}

struct Undo(Vec<String>);
impl Drop for Undo {
    fn drop(&mut self) {
        for k in &self.0 {
            // SAFETY: single-threaded test body.
            unsafe { std::env::remove_var(k) };
        }
    }
}
