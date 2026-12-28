//! `image_atomic64_census <shaders.rpf> [out dir]`: the 64-bit image atomics (`dmask` 0x3, `cmpswap` 0xF) of the
//! archive by stage, operation and dimension, and every pixel program that has one translated as on a device
//! with the fragment interlock. Run with `VICTORY_HOST_MAX_WAVE=32`; with `out dir` the
//! modules are written as `<hash>.spv` for `spirv-val`. Static, CPU only. `ONLY=<hash,...>` = those programs. The `addr` lines give each distinct texel address
//! as an expression of the program's inputs: `v_cvt_u32_f32(pos_x)` is the fragment's own pixel.
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, ir, native_programs};
use victory_shaders::{names, sources::sources};

fn count_op(spirv: &[u8], wanted: u32) -> usize {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut n) = (5, 0);
    while at < w.len() {
        n += usize::from(w[at] & 0xffff == wanted);
        at += ((w[at] >> 16) as usize).max(1);
    }
    n
}

/// Instructions from the first Begin that is not an empty pair to the last End, of all in function bodies; and
/// whether the section is unordered (`VICTORY_ATOMIC64_TIGHT`).
fn section(spirv: &[u8]) -> (usize, usize, bool) {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut n, mut first, mut last, mut unordered, mut code) = (5, 0, None, 0, false, false);
    while at < w.len() {
        let len = ((w[at] >> 16) as usize).max(1);
        match w[at] & 0xffff {
            16 => unordered |= w[at + 2] == 5367,
            54 => code = true,
            5364 if w.get(at + len).is_none_or(|next| next & 0xffff != 5365) => first = first.or(Some(n)),
            // The End of an empty pair is not the section's.
            5365 if w[at - 1] != (1 << 16 | 5364) => last = n,
            _ => {}
        }
        n += usize::from(code);
        at += len;
    }
    (last.saturating_sub(first.unwrap_or(last)), n, unordered)
}

/// Returns and kills of the entry function; a kill in any other function is counted as 1000: no End precedes it.
fn exits(spirv: &[u8]) -> usize {
    let w: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut n, mut entry, mut here) = (5, 0, 0, 0);
    while at < w.len() {
        match w[at] & 0xffff {
            15 => entry = w[at + 2],
            54 => here = w[at + 2],
            253 if here == entry => n += 1,
            252 | 4416 => n += if here == entry { 1 } else { 1000 },
            _ => {}
        }
        at += ((w[at] >> 16) as usize).max(1);
    }
    n
}

/// PS input VGPRs in `SPI_PS_INPUT_ADDR` order.
fn input_name(input_addr: u32, reg: u8) -> String {
    const COUNT: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let mut next = 0;
    for (bit, count) in COUNT.into_iter().enumerate() {
        if input_addr >> bit & 1 != 0 {
            if (next..next + count).contains(&reg) {
                return match bit {
                    8 => "pos_x".into(),
                    9 => "pos_y".into(),
                    15 => "pos_fixed".into(),
                    _ => format!("in{bit}.{}", reg - next),
                };
            }
            next += count;
        }
    }
    format!("v{reg}?")
}

/// The definition of `v` as an expression, `depth` instructions deep.
fn expression(p: &ir::Program, input_addr: u32, v: ir::Value, depth: u32) -> String {
    if let Some((reg, _)) = p.inputs.iter().find(|i| i.1 == v) {
        return match reg {
            ir::Reg::V(r) => input_name(input_addr, *r),
            other => format!("{other:?}"),
        };
    }
    if depth == 0 {
        return "...".into();
    }
    for b in &p.blocks {
        if let Some(phi) = b.phis.iter().find(|f| f.value == v) {
            let mut arms: Vec<String> =
                phi.args.iter().filter(|a| **a != v).map(|a| expression(p, input_addr, *a, depth - 1)).collect();
            arms.sort_unstable();
            arms.dedup();
            return if arms.len() == 1 { arms.remove(0) } else { format!("phi({})", arms.join(" | ")) };
        }
        if let Some(i) = b.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) {
            let args: Vec<String> =
                i.reads[..i.src_reads].iter().map(|r| expression(p, input_addr, r.1, depth - 1)).collect();
            if i.name() == "v_mov_b32" && args.len() == 1 {
                return args.into_iter().next().expect("one");
            }
            return format!("{}({})", i.name(), args.join(", "));
        }
    }
    "undefined".into()
}

/// The x and y of the texel `i` names.
fn texel(p: &ir::Program, input_addr: u32, i: &ir::Inst) -> String {
    let Fields::Image { addr, a16, .. } = &i.fields else { return String::new() };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(|a| match a {
            Operand::Vector { reg, dwords } => (*reg..*reg + *dwords).collect(),
            _ => vec![],
        })
        .collect();
    let words = regs.iter().map(|r| i.read(ir::Reg::V(*r)).map_or("?".into(), |v| expression(p, input_addr, v, 6)));
    format!("a16={a16} {}", words.collect::<Vec<_>>().join(" ; "))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("archive")).expect("read");
    let out = args.next().map(std::path::PathBuf::from);
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir).expect("mkdir");
    }
    let only = std::env::var("ONLY").unwrap_or_default();
    let rows: Vec<(Vec<String>, Vec<String>)> = sources(&data)
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = names::hash16(&bytes);
            if !only.is_empty() && !only.split(',').any(|h| hash.starts_with(h)) {
                return None;
            }
            let c = Container::parse(&bytes).ok()?;
            let progs = native_programs(c.part(FourCC::DXIL)?.data).ok()?;
            let (mut kinds, mut lines, mut addresses) = (vec![], vec![], vec![]);
            for p in &progs {
                let Ok(prog) = ir::build(&p.patched_code(), p.wave64, p.vgprs) else { continue };
                let before = kinds.len();
                for i in prog.blocks.iter().flat_map(|b| b.insts.iter()) {
                    let Fields::Image { dim, dmask, cache, .. } = &i.fields else { continue };
                    let wide = if i.name().ends_with("cmpswap") { 0xF } else { 0x3 };
                    if i.name().starts_with("image_atomic_") && *dmask == wide {
                        kinds.push(format!("{:?} {} dim {dim} glc {}", p.stage, i.name(), cache.glc));
                        if let StageIo::Ps { input_addr, .. } = &p.io {
                            addresses.push(format!("addr {}", texel(&prog, *input_addr, i)));
                        }
                    }
                }
                if kinds.len() == before || p.stage != HwStage::Ps {
                    continue;
                }
                let made = victory_shader::interlock::with_supported(true, || {
                    victory_shader::emit::with_program(&hash, || victory_spirv_emit::driver::translate_program(p))
                });
                lines.push(match made {
                    Ok(t) => {
                        if let Some(dir) = &out {
                            std::fs::write(dir.join(format!("{hash}.spv")), &t.spirv).expect("write");
                        }
                        format!(
                            "{hash} atomics={} words={} begin={} end={} exits={} image_read={} section={}/{} unordered={}",
                            kinds.len() - before,
                            t.spirv.len() / 4,
                            count_op(&t.spirv, 5364),
                            count_op(&t.spirv, 5365),
                            exits(&t.spirv),
                            count_op(&t.spirv, 98),
                            section(&t.spirv).0,
                            section(&t.spirv).1,
                            section(&t.spirv).2
                        )
                    }
                    Err(e) => format!("{hash} REFUSED {e}"),
                });
            }
            kinds.extend(addresses);
            Some((kinds, lines))
        })
        .collect();
    let mut tally: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (kinds, _) in &rows {
        let mut seen: Vec<&str> = kinds.iter().map(String::as_str).collect();
        for k in &seen {
            tally.entry(k).or_default().0 += 1;
        }
        seen.sort_unstable();
        seen.dedup();
        for k in seen {
            tally.entry(k).or_default().1 += 1;
        }
    }
    for l in rows.iter().flat_map(|(_, l)| l) {
        println!("{l}");
    }
    for (k, (n, c)) in tally {
        println!("kind {k}: {n} instructions in {c} containers");
    }
}
