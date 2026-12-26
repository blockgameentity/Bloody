//! What `VICTORY_LDS_NO_SKIP` does to the exact plan's exchanges, over the archive.
//!
//! `ARCHDIFF_XCHG_CENSUS=1`: every compute program some lane instruction of which stands at a uniform point with the
//! switch off and not with it on (or the other way round), one line each: `site <hash> <name> threads <n> off <n>
//! on <n> lost <n> cross <n>`, `cross` the lost reads of a constant lane at or past 32, which then answer 0.
//! `ARCHDIFF_XCHG_CENSUS=module`: each program translated as a run does, off and on: `module <hash> <name>` with the
//! barriers, whether it is the state machine, or the refusal, and `zeroed`, the reads of the other half answered 0.
//! `ARCHDIFF_XCHG_CENSUS=today`: with the switch off, the programs with such a read, or with an exchange nested as
//! copies that lanes of one workgroup may take apart (`copied`; the second word of the totals line counts the
//! structured ones). Host wave 32. `ARCHDIFF_HASH=<prefix>,..` splits a run.

use victory_shader::gfx10::Fields;
use victory_shader::native::{NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::archive;
use crate::emitter::lane_agree::{COPIED, ZEROED};
use crate::emitter::lane_rendezvous::is_collective_kind;
use crate::emitter::{lane_xchg::LaneXchg, wave};

fn set(on: bool) {
    // SAFETY: nextest runs each test in its own process; no other thread reads it.
    unsafe { std::env::set_var("VICTORY_LDS_NO_SKIP", if on { "1" } else { "0" }) };
}

/// Lane instructions at uniform points: (offset, reads a constant lane of the upper half).
fn sites(p: &NativeProgram) -> Option<Vec<(usize, bool)>> {
    let ir = victory_shader::spill::build(p).ok()?;
    let io = victory_shader::io::raise(&ir, p).ok()?;
    let st = crate::emitter::exact_structure(p, &ir, &io).ok()?;
    let plan = LaneXchg::analyze(p, &ir, &st, 32);
    let mut out: Vec<(usize, bool)> = ir
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| plan.exact && plan.uniform.get(*b).copied().unwrap_or(false))
        .flat_map(|(_, blk)| blk.insts.iter().filter(|i| is_collective_kind(i)))
        .map(|i| {
            let upper = i.name() == "v_readlane_b32"
                && matches!(&i.fields, Fields::Valu(v) if wave::constant_lane(v.src[1]).is_some_and(|l| l >= 32));
            (i.machine.offset, upper)
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// The module's shape, and how many reads of the other half's lanes it answers with 0.
fn shape(e: &archive::Entry) -> (String, usize) {
    // A program is translated again for a second plan: count each time from here.
    ZEROED.set(0);
    let shape = match victory_shader::emit::with_program(&e.hash, || {
        crate::driver::translate_program(&e.program)
    }) {
        Ok(t) => {
            let barriers = crate::emitter::tests::count(&t.spirv, Op::ControlBarrier);
            format!(
                "{} barriers {barriers}",
                if t.machine { "machine" } else { "structured" }
            )
        }
        Err(err) => format!("refused: {err}"),
    };
    (shape, ZEROED.get())
}

#[test]
fn exchange_census() {
    let (Some(data), Ok(mode)) = (archive::open(), std::env::var("ARCHDIFF_XCHG_CENSUS")) else {
        return;
    };
    victory_shader::emit::set_host_max_wave(32);
    let (mut seen, mut with, mut moved) = (0usize, 0usize, 0usize);
    for e in archive::compute(&data, "", usize::MAX) {
        seen += 1;
        let StageIo::Cs(cs) = &e.program.io else {
            continue;
        };
        let threads = cs.threads.iter().product::<u32>();
        if mode == "today" {
            set(false);
            COPIED.set(Some(0));
            let (shape, zeroed) = shape(&e);
            let copied = COPIED.get().unwrap_or(0);
            with += usize::from(shape.starts_with("structured") && copied > 0);
            if zeroed > 0 || copied > 0 {
                moved += 1;
                println!("today {} {} threads {threads} | {shape} zeroed {zeroed} copied {copied}", e.hash, e.name);
            }
            continue;
        }
        if mode == "module" {
            let [off, on] = [false, true].map(|on| {
                set(on);
                shape(&e)
            });
            with += 1;
            if off != on {
                moved += 1;
                println!(
                    "module {} {} threads {threads} | {} zeroed {} | {} zeroed {}",
                    e.hash, e.name, off.0, off.1, on.0, on.1
                );
            }
            continue;
        }
        let [off, on] = [false, true].map(|on| {
            set(on);
            sites(&e.program)
        });
        let (Some(off), Some(on)) = (off, on) else {
            continue;
        };
        with += usize::from(!off.is_empty());
        if off != on {
            moved += 1;
            let lost: Vec<_> = off.iter().filter(|s| !on.contains(s)).collect();
            let cross = lost.iter().filter(|s| s.1).count();
            println!(
                "site {} {} threads {threads} off {} on {} lost {} cross {cross}",
                e.hash,
                e.name,
                off.len(),
                on.len(),
                lost.len()
            );
        }
    }
    println!("exchange census: {seen} programs, {with} with sites, {moved} change");
}
