//! The words a hung submission is named by (`collect` per submission, `format` on the
//! warning path, `hang_list`): what was in flight
//! when the queue's timeline stopped, so a `still waiting for a timeline
//! value` line says which shaders ran, how often, and how big.
//!
//! Layout of the text, one line (`victory-harness` reads the first token as
//! the command counts and lifts the `stuck submission` section from it):
//!
//! ```text
//! kind=n,... lists=N largest[dispatch=XxYxZ draw=VxI mesh=XxYxZ indirect_count=N]
//!   pipelines=N [#i <label> draws=n dispatches=n indirect=n args=buf@off*count ...]
//!   culprits=[...] tails[listK=[last commands] ...]
//! ```
//!
//! Every distinct pipeline bound in any list of the submission is counted,
//! graphics, mesh and compute alike, with the draws/dispatches that ran under
//! it. A list's binds are its own: a command before its list's first bind
//! counts as `unbound`.

use std::fmt::Write;

use rustc_hash::FxHashMap;
use victory_vulkan::stream::{Command, Stream, handles};

use crate::shader_traits::Traits;

/// Pipelines listed in full; the rest are counted.
const SHOWN: usize = 24;
/// Indirect argument sites kept per pipeline.
const ARGS: usize = 2;
/// Trailing non-empty lists whose last commands are printed.
const TAILS: usize = 4;
/// Workgroups or vertices past which one command is named a likely culprit.
const HUGE_WORK: u64 = 1 << 24;
/// An indirect count past which a command is named a likely culprit.
const HUGE_INDIRECT: u32 = 4096;

/// One pipeline's share of a submission.
#[derive(Debug, Default, Clone)]
pub(super) struct Entry {
    pub(super) raw: u64,
    pub(super) first_list: usize,
    pub(super) draws: u32,
    pub(super) dispatches: u32,
    pub(super) indirect: u32,
    /// `(buffer, offset, count)`, the first [`ARGS`] indirect sites.
    pub(super) args: Vec<(u64, u64, u32)>,
    /// The biggest single command under it: workgroups, or vertices*instances.
    pub(super) max_work: u64,
    pub(super) max_indirect: u32,
}

/// What [`collect`] found.
#[derive(Debug, Default)]
pub(super) struct Summary {
    pub(super) kinds: Vec<(&'static str, usize)>,
    pub(super) lists: usize,
    pub(super) entries: Vec<Entry>,
    /// Commands before any bind of their list.
    pub(super) unbound: u32,
    pub(super) dispatch: Option<(u32, u32, u32)>,
    pub(super) draw: Option<(u32, u32)>,
    pub(super) mesh: Option<(u32, u32, u32)>,
    pub(super) indirect_count: u32,
    pub(super) tails: Vec<(usize, String)>,
}

fn volume(x: u32, y: u32, z: u32) -> u64 {
    u64::from(x) * u64::from(y) * u64::from(z)
}

fn bigger3(slot: &mut Option<(u32, u32, u32)>, v: (u32, u32, u32)) {
    if slot.is_none_or(|o| volume(o.0, o.1, o.2) < volume(v.0, v.1, v.2)) {
        *slot = Some(v);
    }
}

/// Appends one command as the stream dump words it.
pub(super) fn write_word(out: &mut String, command: &Command) {
    let _ = match command {
        Command::Draw { vertex_count, instance_count, first_vertex, .. } => {
            write!(out, "draw({vertex_count}x{instance_count}@{first_vertex})")
        }
        Command::DrawIndexed { index_count, instance_count, .. } => {
            write!(out, "draw_indexed({index_count}x{instance_count})")
        }
        Command::Dispatch { x, y, z } => write!(out, "dispatch({x}x{y}x{z})"),
        other => {
            out.push_str(other.name());
            Ok(())
        }
    };
}

/// Where `kind` is counted. By address first: one kind is one literal, and streams alternate kinds,
/// so a string compare per earlier entry would be paid on most commands.
fn kind_at(kinds: &[(&'static str, usize)], kind: &'static str) -> Option<usize> {
    let ptr = kind.as_ptr();
    kinds.iter().position(|(k, _)| std::ptr::eq(k.as_ptr(), ptr)).or_else(|| kinds.iter().position(|(k, _)| *k == kind))
}

/// Walks `streams` once.
pub(super) fn collect(streams: &[Stream]) -> Summary {
    let mut s = Summary { lists: streams.len(), ..Summary::default() };
    let mut last_kind: (*const u8, usize) = (std::ptr::null(), 0);
    let mut pipe_map: Option<FxHashMap<u64, usize>> = None;
    for (at, stream) in streams.iter().enumerate() {
        let commands = stream.commands();
        let mut current: Option<usize> = None;
        let mut last_pipe: (u64, usize) = (0, 0);
        for command in commands {
            let kind = command.name();
            let kptr = kind.as_ptr();
            if last_kind.0 == kptr {
                s.kinds[last_kind.1].1 += 1;
            } else if let Some(pos) = kind_at(&s.kinds, kind) {
                s.kinds[pos].1 += 1;
                last_kind = (kptr, pos);
            } else {
                let pos = s.kinds.len();
                s.kinds.push((kind, 1));
                last_kind = (kptr, pos);
            }
            if let Command::BindPipeline { pipeline, .. } = command {
                let raw = handles::pipeline_raw(*pipeline);
                if raw == 0 {
                    current = None;
                    continue;
                }
                if last_pipe.0 == raw {
                    current = Some(last_pipe.1);
                    continue;
                }
                let idx = if let Some(map) = pipe_map.as_mut() {
                    *map.entry(raw).or_insert_with(|| {
                        let i = s.entries.len();
                        s.entries.push(Entry { raw, first_list: at, ..Entry::default() });
                        i
                    })
                } else if let Some(i) = s.entries.iter().position(|e| e.raw == raw) {
                    i
                } else {
                    let i = s.entries.len();
                    s.entries.push(Entry { raw, first_list: at, ..Entry::default() });
                    if s.entries.len() == 8 {
                        let mut map = FxHashMap::with_capacity_and_hasher(32, Default::default());
                        for (ei, e) in s.entries.iter().enumerate() {
                            map.insert(e.raw, ei);
                        }
                        pipe_map = Some(map);
                    }
                    i
                };
                last_pipe = (raw, idx);
                current = Some(idx);
                continue;
            }
            work(&mut s, current, command);
        }
    }
    // The last [`TAILS`] non-empty lists only (this runs for every submission).
    s.tails.reserve(TAILS);
    for (at, stream) in streams.iter().enumerate().rev().filter(|(_, s)| !s.commands().is_empty()).take(TAILS) {
        let commands = stream.commands();
        let mut tail = String::with_capacity(64);
        for (i, c) in commands[commands.len().saturating_sub(4)..].iter().enumerate() {
            if i > 0 {
                tail.push(' ');
            }
            write_word(&mut tail, c);
        }
        s.tails.push((at, tail));
    }
    s.tails.reverse();
    s.kinds.sort_unstable_by_key(|(k, _)| *k);
    s
}

/// Counts a draw or dispatch under the pipeline bound in its list.
fn work(s: &mut Summary, current: Option<usize>, command: &Command) {
    // (is_dispatch, size, indirect site, indirect count)
    let mut draws = 0u32;
    let mut dispatches = 0u32;
    let mut size = 0u64;
    let mut site: Option<(u64, u64, u32)> = None;
    match command {
        Command::Draw { vertex_count, instance_count, .. } => {
            draws = 1;
            size = u64::from(*vertex_count) * u64::from(*instance_count);
            let v = (*vertex_count, *instance_count);
            if s.draw.is_none_or(|o| u64::from(o.0) * u64::from(o.1) < size) {
                s.draw = Some(v);
            }
        }
        Command::DrawIndexed { index_count, instance_count, .. } => {
            draws = 1;
            size = u64::from(*index_count) * u64::from(*instance_count);
            if s.draw.is_none_or(|o| u64::from(o.0) * u64::from(o.1) < size) {
                s.draw = Some((*index_count, *instance_count));
            }
        }
        Command::MultiDraw { draws: d, .. } => draws = d.len() as u32,
        Command::MultiDrawIndexed { draws: d, .. } => draws = d.len() as u32,
        Command::DrawMeshTasks { x, y, z } => {
            draws = 1;
            size = volume(*x, *y, *z);
            bigger3(&mut s.mesh, (*x, *y, *z));
        }
        Command::Dispatch { x, y, z } => {
            dispatches = 1;
            size = volume(*x, *y, *z);
            bigger3(&mut s.dispatch, (*x, *y, *z));
        }
        Command::DispatchIndirect { buffer, offset } => {
            dispatches = 1;
            site = Some((handles::buffer_raw(*buffer), *offset, 1));
        }
        Command::DrawIndirect { buffer, offset, count }
        | Command::DrawIndexedIndirect { buffer, offset, count }
        | Command::DrawMeshTasksIndirect { buffer, offset, count } => {
            draws = 1;
            site = Some((handles::buffer_raw(*buffer), *offset, *count));
        }
        Command::DrawIndirectCount { buffer, offset, max_count, .. }
        | Command::DrawIndexedIndirectCount { buffer, offset, max_count, .. }
        | Command::DrawMeshTasksIndirectCount { buffer, offset, max_count, .. } => {
            draws = 1;
            site = Some((handles::buffer_raw(*buffer), *offset, *max_count));
        }
        _ => return,
    }
    let count = site.map_or(0, |t| t.2);
    s.indirect_count = s.indirect_count.max(count);
    let Some(i) = current else {
        s.unbound += draws + dispatches;
        return;
    };
    let e = &mut s.entries[i];
    e.draws += draws;
    e.dispatches += dispatches;
    e.max_work = e.max_work.max(size);
    if let Some(t) = site {
        e.indirect += 1;
        e.max_indirect = e.max_indirect.max(t.2);
        if e.args.len() < ARGS && !e.args.contains(&t) {
            e.args.push(t);
        }
    }
}

/// Renders `s`; `label` names a pipeline handle, `traits` reads a label's
/// loops and machine shape.
pub(super) fn format(
    s: &Summary,
    label: &dyn Fn(u64) -> String,
    traits: &dyn Fn(&str) -> Traits,
) -> String {
    let mut out = String::with_capacity(2048);
    for (i, (kind, n)) in s.kinds.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{kind}={n}");
    }
    let _ = write!(out, " lists={} largest[", s.lists);
    let mut first = true;
    let mut put = |out: &mut String, text: String| {
        if !first {
            out.push(' ');
        }
        first = false;
        out.push_str(&text);
    };
    if let Some((x, y, z)) = s.dispatch {
        put(&mut out, format!("dispatch={x}x{y}x{z}"));
    }
    if let Some((v, i)) = s.draw {
        put(&mut out, format!("draw={v}x{i}"));
    }
    if let Some((x, y, z)) = s.mesh {
        put(&mut out, format!("mesh={x}x{y}x{z}"));
    }
    put(&mut out, format!("indirect_count={}", s.indirect_count));
    let _ = write!(out, "] pipelines={} [", s.entries.len());
    let mut order: Vec<&Entry> = s.entries.iter().collect();
    order.sort_by_key(|e| std::cmp::Reverse(e.draws + e.dispatches));
    for (i, e) in order.iter().take(SHOWN).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let name = label(e.raw);
        let t = traits(&name);
        let _ = write!(out, "#{} {name} draws={} dispatches={}", e.first_list, e.draws, e.dispatches);
        if t.machine {
            out.push_str(" machine");
        } else if t.loops > 0 {
            let _ = write!(out, " loops={}", t.loops);
        }
        if e.indirect > 0 {
            let _ = write!(out, " indirect={}", e.indirect);
            for (buf, off, count) in &e.args {
                let _ = write!(out, " args={buf:#x}@{off:#x}*{count}");
            }
        }
    }
    if order.len() > SHOWN {
        let _ = write!(out, " ...+{}", order.len() - SHOWN);
    }
    if s.unbound > 0 {
        let _ = write!(out, " unbound_work={}", s.unbound);
    }
    out.push_str("] culprits=[");
    let mut any = false;
    for e in &s.entries {
        let name = label(e.raw);
        let t = traits(&name);
        let mut why: Vec<String> = Vec::new();
        if t.machine {
            why.push("state machine".to_owned());
        } else if t.loops > 0 {
            why.push(format!("{} loop(s)", t.loops));
        }
        if e.max_work >= HUGE_WORK {
            why.push(format!("huge command {} items", e.max_work));
        }
        if e.max_indirect >= HUGE_INDIRECT {
            why.push(format!("indirect count {}", e.max_indirect));
        }
        // Loops alone are everyday; a loop under much work, or any huge
        // command, is what hangs are made of.
        let heavy = e.max_work >= HUGE_WORK || e.max_indirect >= HUGE_INDIRECT
            || (t.machine && e.dispatches + e.draws >= 8)
            || (t.loops > 0 && e.dispatches + e.draws >= 64);
        if heavy && !why.is_empty() {
            if any {
                out.push(' ');
            }
            any = true;
            let _ = write!(out, "{name}: {}", why.join(", "));
        }
    }
    out.push_str("] tails[");
    for (i, (at, tail)) in s.tails.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "list{at}=[{tail}]");
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind(raw: u64) -> Command {
        Command::BindPipeline {
            point: handles::compute(),
            pipeline: handles::pipeline(raw),
            layout: handles::no_layout(),
        }
    }

    fn render(s: &Summary) -> String {
        format(
            s,
            &|raw| match raw {
                0x10 => "compute:aa(CS_Loop)".to_owned(),
                0x20 => "mesh:bb(MS_x)+pixel:cc(PS_y)".to_owned(),
                other => format!("{other:#x}"),
            },
            &|label| {
                if label.contains("CS_Loop") {
                    Traits { loops: 2, machine: false }
                } else {
                    Traits::default()
                }
            },
        )
    }

    #[test]
    fn graphics_mesh_and_compute_are_all_listed_with_counts() {
        let _serial = crate::test_serial::lock();
        let mut a = Stream::new();
        a.push(Command::unbind(handles::graphics()));
        a.push(Command::Dispatch { x: 2, y: 1, z: 1 });
        a.push(bind(0x10));
        a.push(Command::Dispatch { x: 4, y: 3, z: 2 });
        a.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let mut b = Stream::new();
        b.push(bind(0x20));
        b.push(Command::DrawMeshTasks { x: 5, y: 1, z: 1 });
        b.push(Command::Draw { vertex_count: 3, instance_count: 7, first_vertex: 0, first_instance: 0 });
        let s = collect(&[a, Stream::new(), b]);
        let out = render(&s);
        assert!(out.contains("lists=3 largest[dispatch=4x3x2 draw=3x7 mesh=5x1x1 indirect_count=0]"), "{out}");
        assert!(out.contains("pipelines=2"), "{out}");
        assert!(out.contains("#0 compute:aa(CS_Loop) draws=0 dispatches=2 loops=2"), "{out}");
        assert!(out.contains("#2 mesh:bb(MS_x)+pixel:cc(PS_y) draws=2 dispatches=0"), "{out}");
        assert!(out.contains("unbound_work=1"), "{out}");
        assert!(out.contains("tails[list0=[") && !out.contains("list1="), "{out}");
    }

    #[test]
    fn indirect_args_are_named_and_huge_counts_are_culprits() {
        let _serial = crate::test_serial::lock();
        let mut a = Stream::new();
        a.push(bind(0x20));
        a.push(Command::DrawMeshTasksIndirect {
            buffer: handles::buffer(0xb0),
            offset: 0x40,
            count: 100_000,
        });
        let out = render(&collect(&[a]));
        assert!(out.contains("indirect=1 args=0xb0@0x40*100000"), "{out}");
        assert!(out.contains("indirect_count=100000"), "{out}");
        assert!(out.contains("culprits=[mesh:bb(MS_x)+pixel:cc(PS_y): indirect count 100000]"), "{out}");
    }

    #[test]
    fn a_loop_under_many_dispatches_is_a_culprit_and_the_list_is_capped() {
        let _serial = crate::test_serial::lock();
        let mut a = Stream::new();
        a.push(bind(0x10));
        for _ in 0..70 {
            a.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        }
        let s = collect(&[a]);
        assert!(render(&s).contains("culprits=[compute:aa(CS_Loop): 2 loop(s)]"));
        let mut many = Stream::new();
        for raw in 1..=40u64 {
            many.push(bind(raw));
            many.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        }
        let out = render(&collect(&[many]));
        assert!(out.contains("pipelines=40 ["), "{out}");
        assert!(out.contains("...+16"), "{out}");
    }

    #[test]
    fn a_kind_is_found_by_address_or_by_name() {
        let copy: &'static str = String::from("draw").leak();
        let kinds = [("dispatch", 1), ("draw", 2)];
        assert_eq!(kind_at(&kinds, kinds[1].0), Some(1));
        assert_eq!(kind_at(&kinds, copy), Some(1));
        assert_eq!(kind_at(&kinds, "barrier"), None);
    }

    /// The cost of the walk every submission pays. Run with `--release --run-ignored all --no-capture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_collect_per_submission() {
        let _serial = crate::test_serial::lock();
        // 4 lists of 40 pipelines x (bind, 8 x (root block, dispatch), barrier): 2,880 commands.
        let streams: Vec<Stream> = (0..4)
            .map(|list| {
                let mut s = Stream::new();
                for p in 0..40u64 {
                    s.push(bind(0x1000 + list * 100 + p));
                    for _ in 0..8 {
                        s.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
                        s.push(Command::Dispatch { x: 1, y: 1, z: 1 });
                    }
                    s.barrier(Vec::new());
                }
                s
            })
            .collect();
        let commands: usize = streams.iter().map(Stream::len).sum();
        // Best of many: other work shares the machine.
        let best = (0..2000)
            .map(|_| {
                let started = std::time::Instant::now();
                std::hint::black_box(collect(std::hint::black_box(&streams)));
                started.elapsed()
            })
            .min()
            .unwrap_or_default();
        println!("collect: {commands} commands in {best:?} = {:.2} ns/command", best.as_nanos() as f64 / commands as f64);
    }
}
