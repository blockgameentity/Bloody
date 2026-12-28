//! `VICTORY_FRAME_JOBS=1` (with `VICTORY_FRAME_DUMP`): `frame-jobs.txt` beside the frame dump, the frame's
//! work in recorded order with everything its root parameters name. Read offline to find which jobs depend on
//! which, i.e. how much of a frame could overlap (`docs/status/overlap-bound-2026-12-25.md`).
//!
//! Tab-separated lines. Work, in order:
//! `S <submission> <lane>`, `D <label> <x,y,z|I:<args host address>> <offset>`,
//! `P <WxH> <colour image,...> <depth image|->`, `E` (pass end), `G <label> <offset>` (a draw; repeats of one
//! pipeline and offset are written once), `B <src stages> <dst stages> <image|->`, `C <kind> <from> <to>`
//! (copies and clears). Then what the offsets mean:
//! `R <c|g><offset> <slot>:<address>[u] ...` (`u`: last set as a root UAV) and, per distinct address,
//! `T <address> <slot>:<r|w><b|i>:<start>:<bytes> ...` (`b`: title addresses, `i`: a Vulkan image, 0 bytes), or
//! `U <address> <room>` for a root that is not a table.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::OnceLock;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use victory_vulkan::command::Barrier;
use victory_vulkan::stream::{Command, Stream, handles};

/// Table slots looked at (`views::SLOTS`).
const SLOTS: u64 = 256;
/// Work lines kept for a frame at most.
const MAX_LINES: usize = 262_144;

/// `(root slot, address, last set as a root UAV)`.
type Roots = SmallVec<[(u32, u64, bool); 8]>;

/// A line of the frame, its label left as a pipeline handle until it is written.
enum Line {
    Text(String),
    Dispatch { pipeline: u64, what: String, at: Option<u64> },
    Draw { pipeline: u64, at: Option<u64> },
}

#[derive(Default)]
struct Log {
    lines: Vec<Line>,
    /// `(compute, ring offset)` -> the roots published there.
    roots: FxHashMap<(bool, u64), Roots>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::active() && std::env::var_os("VICTORY_FRAME_JOBS").is_some_and(|v| v == "1"))
}

/// The root addresses published at ring offset `at`.
pub(crate) fn record_roots(at: u32, compute: bool, addrs: &[(u32, u64)]) {
    let roots = addrs.iter().map(|&(s, a)| (s, a, crate::list::root_kinds::is_uav(compute, s))).collect();
    LOG.lock().get_or_insert_with(Log::default).roots.insert((compute, u64::from(at)), roots);
}

/// The commands of a submission, in order.
pub(super) fn record_streams(streams: &[Stream], lane: &'static str, seq: u64) {
    let mut lines = vec![Line::Text(format!("S\t{seq}\t{lane}"))];
    for s in streams {
        walk(s.commands(), &mut lines);
    }
    let mut log = LOG.lock();
    let log = log.get_or_insert_with(Log::default);
    if log.lines.len() + lines.len() <= MAX_LINES {
        log.lines.append(&mut lines);
    }
}

fn img(i: handles::Image) -> String {
    format!("{:#x}", handles::image_raw(i))
}

fn walk(commands: &[Command], out: &mut Vec<Line>) {
    let (mut graphics, mut compute) = (0u64, 0u64);
    let mut at = None;
    let mut last_draw = None;
    for c in commands {
        if victory_vulkan::stream_opt::is_draw(c) {
            if last_draw.replace((graphics, at)) != Some((graphics, at)) {
                out.push(Line::Draw { pipeline: graphics, at });
            }
            continue;
        }
        let text = match c {
            Command::PushDescriptorBuffer { offset, .. } => {
                at = Some(*offset);
                continue;
            }
            Command::BindDescriptorSets { dynamic_offsets, .. } => {
                at = dynamic_offsets.first().map(|&o| u64::from(o)).or(at);
                continue;
            }
            Command::BindPipeline { point, pipeline, .. } => {
                *(if *point == handles::compute() { &mut compute } else { &mut graphics }) = handles::pipeline_raw(*pipeline);
                continue;
            }
            Command::Dispatch { x, y, z } => {
                out.push(Line::Dispatch { pipeline: compute, what: format!("{x},{y},{z}"), at });
                continue;
            }
            Command::DispatchIndirect { buffer, offset } => {
                let host = crate::indirect_audit::host_addr_of(*buffer, *offset).unwrap_or(0);
                out.push(Line::Dispatch { pipeline: compute, what: format!("I:{host:#x}"), at });
                continue;
            }
            Command::BeginTarget { color, depth, extent, .. } => {
                last_draw = None;
                let c: Vec<String> = color.iter().map(|(i, _, _)| img(*i)).collect();
                let d = depth.map_or_else(|| "-".to_owned(), |(i, _, _)| img(i));
                format!("P\t{}x{}\t{}\t{d}", extent.width, extent.height, c.join(","))
            }
            Command::BeginRendering { extent, .. } => format!("P\t{}x{}\t?\t?", extent.width, extent.height),
            Command::EndRendering => "E".to_owned(),
            Command::Barrier(bs) => {
                for b in bs {
                    let (src, dst, image) = match *b {
                        Barrier::Image { image, src, dst, .. } => (src.as_raw(), dst.as_raw(), img(image)),
                        Barrier::Memory { .. } => (0x1_0000, 0x1_0000, "-".to_owned()),
                        Barrier::MemoryScoped { src_stage, dst_stage, .. } => (src_stage.as_raw(), dst_stage.as_raw(), "-".to_owned()),
                    };
                    out.push(Line::Text(format!("B\t{src:#x}\t{dst:#x}\t{image}")));
                }
                continue;
            }
            Command::ClearTarget { image, .. } => format!("C\tclear\t-\t{}", img(*image)),
            Command::ClearColorImage { image, .. } => format!("C\tclear\t-\t{}", img(*image)),
            Command::CopyImage { from, to, .. } => format!("C\timage\t{}\t{}", img(*from), img(*to)),
            Command::CopyImageRegion(r) => format!("C\timage\t{}\t{}", img(r.from), img(r.to)),
            Command::CopyDepthFromImage(d) => format!("C\tdepth\t{}\t{}", img(d.src_image), img(d.dst_image)),
            Command::CopyBufferToImage { image, .. } => format!("C\tupload\t?\t{}", img(*image)),
            Command::CopyImageToBuffer(c) => format!("C\treadback\t{}\t?", img(c.image)),
            Command::CopyBuffer { size, .. } => format!("C\tbuffer\t?\t?\t{size}"),
            Command::CopyMemory(m) => format!("C\tbuffer\t?\t?\t{}", m.size),
            Command::Accel(_) => "C\taccel\t?\t?".to_owned(),
            Command::Ambient(op) => format!("C\t{}\t?\t?", op.name()),
            _ => continue,
        };
        out.push(Line::Text(text));
    }
}

/// `T`/`U` line of root address `addr`, `None` when nothing readable is there.
fn describe(addr: u64) -> Option<String> {
    let mut out = format!("T\t{addr:#x}");
    let mut any = false;
    for i in 0..SLOTS {
        let at = addr + i * 32;
        let Some(w) = super::preview::read_words(at, 8) else { break };
        if w[0] != super::views::VIEW_TAG {
            continue;
        }
        if let Some(v) = crate::img_dump::image_view(at) {
            any = true;
            let raw = v.image.as_ref().map_or(v.key as u64, |i| i.raw);
            let _ = write!(out, "\t{i}:{}i:{raw:#x}:0", if v.uav { 'w' } else { 'r' });
            continue;
        }
        let view = crate::descriptor::view(at);
        let uav = matches!(view, Some(crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)));
        if let (Some(host), full) = super::views::host_and_full(view) {
            any = true;
            let _ = write!(out, "\t{i}:{}b:{host:#x}:{}", if uav { 'w' } else { 'r' }, full.unwrap_or(u64::from(w[3])));
        }
    }
    if any {
        return Some(out);
    }
    crate::resource::device_span(addr).map(|(_, _, room)| format!("U\t{addr:#x}\t{room}"))
}

/// The recorded frame is dropped (no dump is due) or written beside the dump at `path`.
pub(super) fn on_present(path: Option<&Path>) {
    let Some(lines) = LOG.lock().as_mut().map(|l| std::mem::take(&mut l.lines)) else { return };
    let Some(dir) = path.and_then(Path::parent) else { return };
    let mut used: BTreeSet<(bool, u64)> = BTreeSet::new();
    let mut out = String::new();
    let mut labels: FxHashMap<u64, String> = FxHashMap::default();
    let mut label = |p: u64| labels.entry(p).or_insert_with(|| super::pipeline_label(p).unwrap_or_else(|| format!("pipe:{p:#x}"))).clone();
    let place = |at: Option<u64>| at.map_or_else(|| "-".to_owned(), |a| a.to_string());
    for l in &lines {
        match l {
            Line::Text(t) => out.push_str(t),
            Line::Dispatch { pipeline, what, at } => {
                used.extend(at.map(|a| (true, a)));
                let _ = write!(out, "D\t{}\t{what}\t{}", label(*pipeline), place(*at));
            }
            Line::Draw { pipeline, at } => {
                used.extend(at.map(|a| (false, a)));
                let _ = write!(out, "G\t{}\t{}", label(*pipeline), place(*at));
            }
        }
        out.push('\n');
    }
    let mut addrs: BTreeSet<u64> = BTreeSet::new();
    {
        let log = LOG.lock();
        for (compute, at) in used {
            let Some(roots) = log.as_ref().and_then(|l| l.roots.get(&(compute, at))) else { continue };
            let _ = write!(out, "R\t{}{at}", if compute { 'c' } else { 'g' });
            for &(slot, addr, uav) in roots {
                addrs.extend((addr >= 0x10000).then_some(addr));
                let _ = write!(out, "\t{slot}:{addr:#x}{}", if uav { "u" } else { "" });
            }
            out.push('\n');
        }
    }
    for line in addrs.into_iter().filter_map(describe) {
        out.push_str(&line);
        out.push('\n');
    }
    if let Err(e) = std::fs::write(dir.join("frame-jobs.txt"), out) {
        tracing::warn!(%e, "frame-jobs.txt was not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_is_kept_in_order_and_repeated_draws_once() {
        let _serial = crate::test_serial::lock();
        let bind = |point, raw| Command::BindPipeline { point, pipeline: handles::pipeline(raw), layout: handles::no_layout() };
        let draw = || Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let cmds = vec![
            bind(handles::compute(), 7),
            Command::Dispatch { x: 1, y: 2, z: 3 },
            Command::Barrier(vec![Barrier::Memory { src_access: Default::default(), dst_access: Default::default() }]),
            draw(),
            draw(),
            Command::EndRendering,
        ];
        let mut out = Vec::new();
        walk(&cmds, &mut out);
        assert_eq!(out.len(), 4);
        assert!(matches!(&out[0], Line::Dispatch { pipeline: 7, what, at: None } if what == "1,2,3"));
        assert!(matches!(&out[1], Line::Text(t) if t == "B\t0x10000\t0x10000\t-"));
        assert!(matches!(out[2], Line::Draw { pipeline: 0, at: None }));
        assert!(matches!(&out[3], Line::Text(t) if t == "E"));
    }
}
