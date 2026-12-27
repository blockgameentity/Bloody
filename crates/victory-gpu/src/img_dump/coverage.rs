//! `VICTORY_DRAW_COVERAGE=1`: whcolor.filter(|_| wide).and_then(|i|depth.filter(|_| wide).and_then(|(i, _)| planech draw put what where, for whole frames.
//!
//! At every `VICTORY_DUMP_AT=t:<s>,...` time (20 s after the first present without one), for the next
//! two frames, a grid of 48x27 texels of the first colour attachment and of the depth attachment is
//! copied after *every* draw into a target at least 1280 texels wide. Comparing a draw's grid with the
//! one before it on the same image names the draw that changed each cell, without a guess at a shader:
//!
//! `<VICTORY_SCREENSHOT_DIR>/at-<s>/coverage-f<frame>.txt` holds, for each image in submission order,
//! a line per draw that changed a cell (cells, bounding box in texels, colour before and after,
//! depth range of the cells, the draw call, its shaders, its root tables) and a map of the last draw to
//! change every cell. `coverage-f<frame>-<image>.txt`'s draws are numbered in the order they ran.
//!
//! With `VICTORY_SKIN_ALLOC=1` a pre-skinned ped draw's line ends with the skinning output it read: the program
//! that wrote it, its job and input addresses, and the runs of vertices that are far away, zero or killed. The
//! bytes themselves (32-byte header, then positions) are `at-<s>/skin/f<frame>-<order>-<address>-<program>.bin`.
//! The section `skinning outputs` at the end lists every such draw, shadow maps of any size included, with a hash of the positions it read.
//! Beside them, `....out` is the same allocation right after each skinning dispatch, then the 16 bytes of the job
//! record (`b7` +0x30) as the GPU had them: `<order>` counts both, so it says what came between.
//!
//! A draw smaller than a cell (53 texels at 2560) can be missed, and a draw that writes the value already there
//! is. Each copy ends the rendering pass and reopens it, so frame times of such a run mean nothing.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;
use victory_vulkan::copy_memory::{ImageToBuffer, MemoryCopy, Staging, grid_stride};
use victory_vulkan::stream::{Command, Stream, handles};

use crate::skin_alloc::Writer;

use super::{This, attachment, skin_inputs, texels};

#[path = "coverage_skins.rs"]
mod skins;
#[path = "graph_sample.rs"]
mod graph_sample;

/// Set in a tagged copy's `note`.
const NOTE: u64 = 1 << 60;
const OTHER_NOTES: u64 = 0b11 << 61;
const GRID: (u32, u32) = (48, 27);
const CELLS: usize = (GRID.0 * GRID.1) as usize;
const MIN_WIDTH: u32 = 1280;
const CHUNK: u64 = 4 << 20;
const FRAMES: u64 = 2;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DRAW_COVERAGE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// A staging buffer samples share; back to the pool when the last is read.
struct Chunk(Option<Staging>);

impl Chunk {
    fn staging(&self) -> &Staging {
        self.0.as_ref().expect("kept until dropped")
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            crate::texcopy::give(s);
        }
    }
}

/// One image's grid inside a chunk.
#[derive(Clone, Copy)]
struct Plane {
    image: u64,
    bits: i32,
    fmt: texels::Fmt,
    size: (u32, u32),
    offset: u64,
    stride: u64,
}

/// The skinning output a pre-skinned ped draw reads, and who made it.
#[derive(Clone)]
struct Skin {
    writer: Writer,
    start: u64,
    offset: u64,
    bytes: u64,
    /// Right after the dispatch, with the job record behind the positions.
    dispatched: bool,
    /// What the dispatch read (`skin_inputs`), laid out behind `bytes`.
    inputs: Vec<skin_inputs::Part>,
}

struct Sample {
    graph: Vec<skin_inputs::Part>,
    skin: Option<Skin>,
    chunk: Arc<Chunk>,
    color: Option<Plane>,
    depth: Option<Plane>,
    /// The first draw of its pass: what it changed may be the pass's clear.
    first: bool,
    draw: String,
    label: String,
    tables: String,
}

/// A sample read back.
struct Seen {
    graph: Vec<u8>,
    skin: Option<(Skin, Vec<u8>, Vec<u8>)>,
    color: Option<(Plane, Vec<[f32; 4]>)>,
    depth: Option<(Plane, Vec<[f32; 4]>)>,
    first: bool,
    draw: String,
    label: String,
    tables: String,
}

#[derive(Default)]
struct State {
    /// `(first frame, directory)` of the open round.
    round: Option<(u64, PathBuf)>,
    next_due: usize,
    id: u64,
    chunk: Option<(Arc<Chunk>, u64)>,
    recorded: HashMap<u64, Sample>,
    /// `(compute lane, value, frame issued in, issue order, sample)`.
    due: Vec<(bool, u64, u64, u64, Sample)>,
    issued: u64,
    seen: Vec<(u64, u64, Seen)>,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(|| Mutex::new(State::default()));

/// Whether the draws of `frame` are sampled, opening a round when its time has come.
fn open(st: &mut State, frame: u64) -> bool {
    if let Some((first, _)) = &st.round {
        return frame < first + FRAMES;
    }
    let timed = crate::settled::timed();
    let Some(now) = crate::settled::dump_clock() else { return false };
    let due = if timed.is_empty() { (st.next_due == 0).then_some(20.0) } else { timed.get(st.next_due).copied() };
    let Some(at) = due.filter(|&at| now >= at) else { return false };
    st.next_due += 1;
    st.round = Some((frame, super::base_dir().join(crate::settled::dump_dir(at))));
    true
}

/// `(color image, depth image, extent, draws since the pass opened)` of the list's open pass.
type Open = (Option<u64>, Option<(u64, i32)>, (u32, u32), usize);

fn open_pass(commands: &[Command]) -> Option<Open> {
    let mut draws = 0;
    for c in commands.iter().rev() {
        match c {
            Command::EndRendering => return None,
            Command::BeginTarget { color, depth, extent, .. } => {
                let color = color.first().map(|c| handles::image_raw(c.0));
                let depth = depth.map(|d| (handles::image_raw(d.0), handles::format_bits(d.2)));
                return Some((color, depth, (extent.width, extent.height), draws));
            }
            c if attachment::is_draw(c) => draws += 1,
            _ => {}
        }
    }
    None
}

fn describe(draw: &Command) -> String {
    use Command as C;
    match draw {
        C::Draw { vertex_count: v, instance_count: i, .. } => format!("draw {v}x{i}"),
        C::DrawIndexed { index_count: v, instance_count: i, first_index, vertex_offset, .. } => format!("indexed {v}x{i} first {first_index} base {vertex_offset}"),
        C::DrawMeshTasks { x, y, z } => format!("mesh {x}x{y}x{z}"),
        C::DrawMeshTasksIndirect { offset, count, .. } => format!("mesh indirect +{offset:#x} x{count}"),
        C::DrawMeshTasksIndirectCount { offset, max_count, .. } => format!("mesh indirect +{offset:#x} up to {max_count}"),
        _ => "indirect".into(),
    }
}

fn plane(image: u64, size: (u32, u32), at: &mut u64) -> Option<Plane> {
    let info = crate::target::info_of_key(crate::target::key_of_image(image)?)?;
    if info.raw != image || (info.width, info.height) != size {
        return None;
    }
    let fmt = texels::classify(info.bits)?;
    let stride = grid_stride(handles::format(info.bits));
    let offset = at.next_multiple_of(16);
    *at = offset + stride * CELLS as u64;
    Some(Plane { image, bits: info.bits, fmt, size, offset, stride })
}

/// The allocation the draw just recorded reads, its writer, and where to copy it from.
fn skin_of(this: This) -> Option<(Writer, u64, (handles::Buffer, u64))> {
    let start = crate::skin_alloc::allocation_of(this)??;
    let writer = crate::skin_alloc::writer_of(start)?;
    let (buffer, offset, room) = crate::resource::device_span(start)?;
    let bytes = 32 + u64::from(writer.count) * writer.stride;
    (bytes <= room && offset.is_multiple_of(4)).then(|| (writer, start, (handles::buffer(buffer), offset)))
}

/// A draw was just recorded on `this`: copies the grids of what it drew into.
pub(super) fn after_draw(this: This, push: fn(This, Command)) {
    if !enabled() || !open(&mut STATE.lock(), crate::frame::current()) {
        return;
    }
    let Some((color, depth, size, draws, draw)) = crate::list::vulkan(this).and_then(|l| {
        let commands = l.stream().commands();
        let last = commands.last().filter(|c| attachment::is_draw(c))?;
        let (color, depth, size, draws) = open_pass(commands)?;
        Some((color, depth, size, draws, describe(last)))
    }) else {
        return;
    };
    // A shadow map may be small: its ped draws are kept for what they read, without a grid.
    let wide = size.0 >= MIN_WIDTH;
    let skin = skin_of(this);
    if !wide && skin.is_none() {
        return;
    }
    let draw = format!("{draw} in {}x{}{}", size.0, size.1, if color.is_none() { " depth only" } else { "" });
    let Some(queue) = crate::record::shared() else { return };
    let mut need = 0;
    let mut color = color.and_then(|i| plane(i, size, &mut need));
    let mut depth = depth.and_then(|(i, _)| plane(i, size, &mut need));
    if color.is_none() && depth.is_none() && skin.is_none() {
        return;
    }
    let skin = skin.map(|(writer, start, source)| {
        let offset = need.next_multiple_of(16);
        let bytes = 32 + u64::from(writer.count) * writer.stride;
        need = offset + bytes;
        (Skin { writer, start, offset, bytes, dispatched: false, inputs: Vec::new() }, source)
    });
    let (mut skin, source) = skin.map_or((None, None), |(s, at)| (Some(s), Some(at)));
    let tag = need.next_multiple_of(16);
    if tag + 16 > CHUNK {
        return;
    }
    let tables = format!("{:x?}", crate::list::roots::parameters_of(this, false));
    let label = super::draw_label(this).unwrap_or_default();
    let sample = |chunk, base| {
        for p in [&mut color, &mut depth].into_iter().flatten() {
            p.offset += base;
        }
        if let Some(s) = skin.as_mut() {
            s.offset += base;
        }
        Sample { graph: Vec::new(), skin: skin.clone(), chunk, color, depth, first: draws == 1, draw, label, tables }
    };
    let Some((id, chunk, base)) = keep(queue, tag, sample) else { return };
    let buffer = chunk.staging().buffer();
    for p in [color, depth].into_iter().flatten() {
        push(
            this,
            Command::CopyImageToBuffer(ImageToBuffer::rect(handles::image(p.image), handles::format(p.bits), p.size, buffer, p.offset).grid(GRID.0, GRID.1)),
        );
    }
    if let (Some(s), Some((src, src_offset))) = (&skin, source) {
        push(this, Command::CopyMemory(MemoryCopy { src, src_offset, dst: buffer, dst_offset: s.offset, size: s.bytes, note: 0 }));
    }
    let at = base + tag;
    push(this, Command::CopyMemory(MemoryCopy { src: buffer, src_offset: at, dst: buffer, dst_offset: at + 8, size: 8, note: NOTE | id }));
}

/// Room for `tag + 16` bytes in the open chunk, and the sample `make` builds over them.
fn keep(queue: &crate::record::Shared, tag: u64, make: impl FnOnce(Arc<Chunk>, u64) -> Sample) -> Option<(u64, Arc<Chunk>, u64)> {
    let mut st = STATE.lock();
    if st.chunk.as_ref().is_none_or(|(_, used)| used + tag + 16 > CHUNK) {
        match crate::texcopy::take(queue.device(), CHUNK) {
            Ok(s) => st.chunk = Some((Arc::new(Chunk(Some(s))), 0)),
            Err(why) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!("draw coverage: {why}; the rest of the frame is missing"));
                return None;
            }
        }
    }
    let (chunk, used) = st.chunk.as_mut()?;
    let (chunk, base) = (chunk.clone(), *used);
    *used += tag + 16;
    st.id += 1;
    let id = st.id;
    st.recorded.insert(id, make(chunk.clone(), base));
    Some((id, chunk, base))
}

/// A dispatch was just recorded on `this`: a skinning one's output and job record are copied.
pub(super) fn after_dispatch(this: This, push: fn(This, Command)) {
    if !enabled() || !open(&mut STATE.lock(), crate::frame::current()) {
        return;
    }
    if let Some((hash, parts)) = skin_inputs::graph_capture(this) {
        graph_sample::record(this, push, hash, parts);
        return;
    }
    let Some((writer, start)) = crate::skin_alloc::dispatched(this as usize) else { return };
    let (Some(queue), Some((src, src_offset, room)), Some((job, job_offset, job_room))) =
        (crate::record::shared(), crate::resource::device_span(start), crate::resource::device_span(writer.inputs[2] + 0x30))
    else {
        return;
    };
    let positions = 32 + u64::from(writer.count) * writer.stride;
    let bytes = positions + 16;
    let mut inputs = skin_inputs::of(&writer);
    let mut tag = skin_inputs::place(&mut inputs, bytes).next_multiple_of(16);
    if tag + 16 > CHUNK {
        inputs.clear();
        tag = bytes.next_multiple_of(16);
    }
    if job_room < 16 || positions > room || tag + 16 > CHUNK {
        return;
    }
    let sample = |chunk, base| Sample {
        graph: Vec::new(),
        skin: Some(Skin { writer, start, offset: base, bytes, dispatched: true, inputs: inputs.clone() }),
        chunk,
        color: None,
        depth: None,
        first: false,
        draw: String::new(),
        label: String::new(),
        tables: String::new(),
    };
    let Some((id, chunk, base)) = keep(queue, tag, sample) else { return };
    let dst = chunk.staging().buffer();
    let copy = |src, src_offset, at, size, note| Command::CopyMemory(MemoryCopy { src, src_offset, dst, dst_offset: at, size, note });
    push(this, copy(handles::buffer(src), src_offset, base, positions, 0));
    push(this, copy(handles::buffer(job), job_offset, base + positions, 16, 0));
    for part in &inputs {
        let mut to = base + part.at;
        for &(buffer, offset, size) in &part.pieces {
            push(this, copy(handles::buffer(buffer), offset, to, size, 0));
            to += size;
        }
    }
    push(this, copy(dst, base + tag, base + tag + 8, 8, NOTE | id));
}

pub(super) fn issued(compute: bool, value: u64, streams: &[Stream]) {
    if !enabled() {
        return;
    }
    let mut st = STATE.lock();
    if st.recorded.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    for command in streams.iter().flat_map(|s| s.commands()) {
        if let Command::CopyMemory(copy) = command
            && copy.note & (NOTE | OTHER_NOTES) == NOTE
            && let Some(sample) = st.recorded.remove(&(copy.note & !NOTE))
        {
            st.issued += 1;
            let order = st.issued;
            st.due.push((compute, value, frame, order, sample));
        }
    }
}

pub(super) fn completed(compute: bool, done: u64) {
    if !enabled() {
        return;
    }
    let mut st = STATE.lock();
    let Some((first, dir)) = st.round.clone() else { return };
    let (ready, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut st.due).into_iter().partition(|d| d.0 == compute && d.1 <= done);
    st.due = kept;
    for (_, _, frame, order, s) in ready {
        // SAFETY: the queue completed the submission that copied into it.
        let all = unsafe { s.chunk.staging().bytes(CHUNK as usize) };
        let read = |p: Plane| {
            let cell = |i: usize| texels::texel(p.fmt, &all[(p.offset + p.stride * i as u64) as usize..], 0);
            (p, (0..CELLS).map(cell).collect())
        };
        let skin = s.skin.map(|k| {
            let bytes = all[k.offset as usize..(k.offset + k.bytes) as usize].to_vec();
            let inputs = skin_inputs::file(&k.inputs, all, k.offset);
            (k, bytes, inputs)
        });
        let graph = skin_inputs::file(&s.graph, all, 0);
        let seen = Seen { graph, skin, color: s.color.map(read), depth: s.depth.map(read), first: s.first, draw: s.draw, label: s.label, tables: s.tables };
        st.seen.push((frame, order, seen));
    }
    // Lists recorded in the window have gone out two frames later, or never will.
    if crate::frame::current() < first + FRAMES + 2 || !st.due.is_empty() {
        return;
    }
    let mut seen = std::mem::take(&mut st.seen);
    let unsent = std::mem::take(&mut st.recorded).len();
    (st.round, st.chunk) = (None, None);
    drop(st);
    seen.sort_by_key(|s| s.1);
    let _ = std::fs::create_dir_all(&dir);
    for group in seen.chunk_by(|a, b| a.0 == b.0) {
        let path = dir.join(format!("coverage-f{}.txt", group[0].0));
        for (frame, order, s) in group {
            if !s.graph.is_empty() {
                let at = dir.join("graph");
                let _ = std::fs::create_dir_all(&at);
                if let Err(e) = std::fs::write(at.join(format!("f{frame}-{order}-{}.in", s.label)), &s.graph) {
                    tracing::warn!("face graph dump: {e}");
                }
            }
            if let Some((k, bytes, inputs)) = &s.skin {
                let at = dir.join("skin");
                let _ = std::fs::create_dir_all(&at);
                let _ = std::fs::write(at.join(format!("f{frame}-{order}-{:x}-{}.{}", k.start, k.writer.hash, if k.dispatched { "out" } else { "bin" })), bytes);
                if !inputs.is_empty() {
                    let _ = std::fs::write(at.join(format!("f{frame}-{order}-{:x}-{}.in", k.start, k.writer.hash)), inputs);
                }
            }
        }
        let draws: Vec<&Seen> = group.iter().map(|g| &g.2).collect();
        let _ = std::fs::write(&path, report(&draws) + &skins::table(&draws));
        tracing::info!("draw coverage: {} draws ({unsent} never submitted) -> {}", draws.len(), path.display());
    }
}

/// What a skinning output holds: its header, and the runs of vertices that are not a ped's
/// (non-finite, or past 64 m from its root), never written (zero) or killed (all ones).
fn skin_line(s: &Skin, bytes: &[u8]) -> String {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    let w = &s.writer;
    let mut out = format!(
        " skin @{:#x} {} job {:#010x} n={} stride {} header {}/{:#x} inputs {:x?}",
        s.start, w.hash, w.job, w.count, w.stride, word(0), word(4), w.inputs
    );
    let kind = |i: usize| {
        let at = 32 + i * w.stride as usize;
        let v = &bytes[at..at + w.stride as usize];
        if v.iter().all(|&b| b == 0) {
            return Some("zero");
        }
        if v.iter().all(|&b| b == 0xff) {
            return Some("killed");
        }
        let far = w.stride == 12 && (0..3).map(|c| f32::from_bits(word(at + 4 * c))).any(|f| !f.is_finite() || f.abs() > 64.0);
        far.then_some("far")
    };
    let mut runs: Vec<(usize, usize, &str)> = Vec::new();
    for (i, k) in (0..w.count as usize).filter_map(|i| Some((i, kind(i)?))) {
        match runs.last_mut() {
            Some(r) if r.1 == i && r.2 == k => r.1 = i + 1,
            _ => runs.push((i, i + 1, k)),
        }
    }
    for name in ["far", "zero", "killed"] {
        let mine = || runs.iter().filter(|r| r.2 == name);
        let n: usize = mine().map(|r| r.1 - r.0).sum();
        if n > 0 {
            let _ = write!(out, " {name} {n} in {} runs:", mine().count());
            for r in mine().take(12) {
                let _ = write!(out, " {}..{}", r.0, r.1);
            }
        }
    }
    out
}

fn differs(a: &[f32; 4], b: &[f32; 4]) -> bool {
    a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
}

fn short(v: [f32; 4], n: usize) -> String {
    v[..n.min(4)].iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join("/")
}

const KEYS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

fn report(draws: &[&Seen]) -> String {
    let mut images: Vec<u64> = Vec::new();
    for p in draws.iter().filter_map(|d| d.color.as_ref()) {
        if !images.contains(&p.0.image) {
            images.push(p.0.image);
        }
    }
    let mut out = String::new();
    for image in images {
        let mut before: Option<&Vec<[f32; 4]>> = None;
        let mut owner: Vec<Option<usize>> = vec![None; CELLS];
        let mut lines: Vec<(usize, usize, String)> = Vec::new();
        let mut total = 0;
        let mut head = String::new();
        for (n, d) in draws.iter().enumerate() {
            let Some((p, now)) = d.color.as_ref().filter(|c| c.0.image == image) else { continue };
            if head.is_empty() {
                head = format!("image {image:#x} vkfmt {} {}x{}", p.bits, p.size.0, p.size.1);
            }
            total += 1;
            let changed: Vec<usize> = match before {
                Some(b) => (0..CELLS).filter(|&i| differs(&b[i], &now[i])).collect(),
                None => Vec::new(),
            };
            let was = before.replace(now);
            let (Some(was), Some(&mid)) = (was, changed.get(changed.len() / 2)) else { continue };
            let cols = GRID.0 as usize;
            let px = |v: usize, size: u32, of: u32| v as u32 * size / of;
            let (x0, x1) = changed.iter().fold((cols, 0), |a, i| (a.0.min(i % cols), a.1.max(i % cols)));
            let (y0, y1) = (changed[0] / cols, changed[changed.len() - 1] / cols);
            let z = d.depth.as_ref().map_or_else(String::new, |(_, z)| {
                let (lo, hi) = changed.iter().fold((f32::MAX, f32::MIN), |a, &i| (a.0.min(z[i][0]), a.1.max(z[i][0])));
                let zero = changed.iter().filter(|&&i| z[i][0] == 0.0).count();
                format!(" z {lo:.5}..{hi:.5} ({zero} at 0)")
            });
            let black = changed.iter().filter(|&&i| now[i][..3].iter().all(|v| v.abs() < 1e-4)).count();
            let wild = changed.iter().filter(|&&i| now[i].iter().any(|v| !v.is_finite())).count();
            for &i in &changed {
                owner[i] = Some(n);
            }
            let line = format!(
                "#{n}{} {} cells x {}..{} y {}..{} {} -> {}{z}{}{} | {} | {} | {}",
                if d.first { "*" } else { "" },
                changed.len(),
                px(x0, p.size.0, GRID.0),
                px(x1 + 1, p.size.0, GRID.0),
                px(y0, p.size.1, GRID.1),
                px(y1 + 1, p.size.1, GRID.1),
                short(was[mid], p.fmt.channels),
                short(now[mid], p.fmt.channels),
                if black > 0 { format!(" BLACK {black}") } else { String::new() },
                if wild > 0 { format!(" NONFINITE {wild}") } else { String::new() },
                d.label,
                d.draw,
                d.tables,
            );
            let skin = d.skin.as_ref().map_or_else(String::new, |(s, b, _)| format!(" |{}", skin_line(s, b)));
            lines.push((n, changed.len(), line + &skin));
        }
        let _ = writeln!(out, "== {head}: {total} draws, {} changed a cell (* = first of its pass, its clear included)", lines.len());
        for l in &lines {
            let _ = writeln!(out, "{}", l.2);
        }
        let mut last: Vec<(usize, usize)> = lines.iter().map(|l| (l.0, owner.iter().filter(|o| **o == Some(l.0)).count())).filter(|l| l.1 > 0).collect();
        last.sort_by_key(|l| std::cmp::Reverse(l.1));
        let key = |n: usize| last.iter().position(|l| l.0 == n).and_then(|i| KEYS.get(i)).map_or('?', |&b| b as char);
        let _ = writeln!(out, "last writer of each cell (. = none, ? = past the {} largest):", KEYS.len());
        for row in owner.chunks(GRID.0 as usize) {
            let _ = writeln!(out, "  {}", row.iter().map(|o| o.map_or('.', key)).collect::<String>());
        }
        for &(n, cells) in last.iter().take(KEYS.len()) {
            let label = &draws[n].label;
            let _ = writeln!(out, "  {} #{n} {cells} cells {label}", key(n));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(value: impl Fn(usize) -> f32, label: &str) -> Seen {
        let fmt = texels::classify(97).expect("RGBA16F");
        let p = Plane { image: 7, bits: 97, fmt, size: (2560, 1440), offset: 0, stride: 8 };
        Seen {
            graph: Vec::new(),
            skin: None,
            color: Some((p, (0..CELLS).map(|i| [value(i); 4]).collect())),
            depth: None,
            first: false,
            draw: "Draw".into(),
            label: label.into(),
            tables: String::new(),
        }
    }

    #[test]
    fn a_cell_belongs_to_the_last_draw_that_changed_it() {
        let a = seen(|_| 0.5, "base");
        let b = seen(|i| if i < 48 { 0.0 } else { 0.5 }, "box");
        let c = seen(|i| if i == 0 { f32::NAN } else if i < 48 { 0.0 } else { 0.5 }, "dot");
        let text = report(&[&a, &b, &c]);
        assert!(text.contains("3 draws, 2 changed a cell"), "{text}");
        assert!(text.contains("#1 48 cells x 0..2560 y 0..53 0.500"), "{text}");
        assert!(text.contains("BLACK 48"), "{text}");
        assert!(text.contains("#2 1 cells x 0..53 y 0..53"), "{text}");
        assert!(text.contains("NONFINITE 1"), "{text}");
        assert!(text.contains(&format!("  B{}", "A".repeat(47))), "{text}");
    }

    #[test]
    fn only_an_open_pass_is_sampled() {
        let begin = Command::BeginTarget {
            color: vec![(handles::image(3), handles::image_view(1), handles::format(97))],
            depth: None,
            extent: handles::extent(2560, 1440),
            clear: [0.0; 4],
        };
        let draw = || Command::DrawMeshTasks { x: 1, y: 1, z: 1 };
        assert_eq!(open_pass(&[begin, draw(), draw()]), Some((Some(3), None, (2560, 1440), 2)));
        assert_eq!(open_pass(&[Command::EndRendering, draw()]), None);
    }
}
