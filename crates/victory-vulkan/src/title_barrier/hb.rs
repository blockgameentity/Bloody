//! A happens-before checker over a stream as `Stream::record` issues it: batches of dependencies
//! (one `vkCmdPipelineBarrier2` each, which do not chain within themselves) between work items.
//!
//! Model: an execution dependency from `a` to `b` is a chain of dependencies, each in a later batch,
//! the first naming `a`'s stage as source, each next one's source meeting the previous destination,
//! the last naming `b`'s stage as destination. A write of `a` is visible to `b` when a dependency of
//! the chain that names `a`'s stage and write access made it available, and a dependency at or after
//! it whose destination reaches `b` names `b`'s access. An image barrier moves memory for its image
//! only, but its execution dependency is global.

use std::collections::HashMap;

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::command::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages, logically_earlier, logically_later};
use crate::stream::Command;
use crate::stream_opt::{WorkStages, coalesce_barriers, command_work_stages, narrow_barriers};

/// The first resource id that names an attachment image; below are buffers.
pub const ATTACHMENT: u64 = 100;

#[derive(Clone, Copy, Debug)]
pub struct Access {
    pub res: u64,
    pub write: bool,
    pub stage: S,
    pub access: A,
}

/// The buffer accesses of the work commands, by command index.
pub type Accesses = HashMap<usize, Vec<Access>>;

#[derive(Clone, Copy, Debug)]
pub(super) struct Dep {
    /// Named stages: the access scopes are limited to these.
    pub(super) src: S,
    pub(super) dst: S,
    /// With the logically earlier / later stages: the execution scopes.
    pub(super) src_exec: S,
    pub(super) dst_exec: S,
    pub(super) src_access: A,
    pub(super) dst_access: A,
    /// `Some` for an image barrier: the image its memory scopes are limited to.
    pub(super) image: Option<u64>,
}

#[derive(Debug)]
pub(super) enum Item {
    Work(usize),
    Batch(Vec<Dep>),
}

/// A stream as issued.
pub struct Issued {
    pub(super) items: Vec<Item>,
}

fn dep(src: S, dst: S, src_access: A, dst_access: A, image: Option<u64>) -> Dep {
    let (src, dst) = (expand_stages(src).expect("modelled stage"), expand_stages(dst).expect("modelled stage"));
    Dep {
        src,
        dst,
        src_exec: logically_earlier(src),
        dst_exec: logically_later(dst),
        src_access: expand_access(src_access).expect("modelled access"),
        dst_access: expand_access(dst_access).expect("modelled access"),
        image,
    }
}

pub(super) fn lower_barrier(b: &Barrier) -> Dep {
    use ash::vk::Handle;
    match *b {
        Barrier::Memory { src_access, dst_access } => dep(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access, None),
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            dep(src_stage, dst_stage, src_access, dst_access, None)
        }
        Barrier::Image { image, src, dst, src_access, dst_access, .. } => {
            dep(src, dst, src_access, dst_access, Some(image.as_raw()))
        }
    }
}

/// The pass's close transition, as `open_pass::close_barrier` states it for a colour attachment.
fn close(image: u64) -> Dep {
    dep(
        S::COLOR_ATTACHMENT_OUTPUT,
        S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        A::COLOR_ATTACHMENT_WRITE,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE,
        Some(image),
    )
}

/// The transition into the attachment layout: its source is the image's recorded writer
/// (`TargetState::effective_writer`).
fn open(image: u64, writer: S) -> Dep {
    dep(
        writer,
        S::COLOR_ATTACHMENT_OUTPUT,
        if writer.is_empty() { A::NONE } else { A::MEMORY_WRITE },
        A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        Some(image),
    )
}

struct Recorder<'a> {
    items: Vec<Item>,
    pending: Vec<Dep>,
    commands: &'a [Command],
    dirty: WorkStages,
    /// The stages that last wrote each attachment in `GENERAL`; none for one not yet used.
    writers: HashMap<u64, S>,
}

impl Recorder<'_> {
    fn flush(&mut self) {
        if !self.pending.is_empty() {
            self.items.push(Item::Batch(std::mem::take(&mut self.pending)));
        }
    }

    fn close(&mut self, image: u64) {
        self.pending.push(close(image));
        self.writers.insert(image, S::COLOR_ATTACHMENT_OUTPUT);
    }

    fn open(&mut self, image: u64) {
        let writer = self.writers.get(&image).copied().unwrap_or(S::NONE);
        self.pending.push(open(image, writer));
    }

    fn title(&mut self, index: usize, barriers: &[Barrier]) -> Vec<Barrier> {
        narrow_barriers(barriers, &mut self.dirty, self.commands, index, false)
    }

    fn work(&mut self, index: usize, command: &Command) {
        self.flush();
        self.items.push(Item::Work(index));
        self.dirty = self.dirty.union(command_work_stages(command));
        // Shader work since an image was closed may have written it too.
        let also = match command {
            Command::Dispatch { .. } => S::COMPUTE_SHADER,
            c if crate::stream_opt::is_draw(c) => S::ALL_GRAPHICS,
            _ => S::NONE,
        };
        self.writers.values_mut().for_each(|w| *w |= also);
    }
}

/// `commands` as `Stream::record` issues them; `early` turns the before-the-draws rule on.
pub fn issue(commands: &[Command], early: bool) -> Issued {
    issue_with_opts(commands, early, |_| false, None)
}

/// `commands` as `Stream::record` issues them, with optional `early` barrier
/// hoisting, indirect clamp batch positions (`starts_batch`), and an elision plan.
pub fn issue_with_opts(
    commands: &[Command],
    early: bool,
    starts_batch: impl Fn(usize) -> bool,
    elide: Option<&crate::frame_graph::elide::Plan>,
) -> Issued {
    use ash::vk::Handle;
    let mut r = Recorder { items: Vec::new(), pending: Vec::new(), commands, dirty: WorkStages::ALL, writers: HashMap::new() };
    // The open title pass's attachment, and the one to reopen with.
    let mut open_pass: Option<u64> = None;
    let mut reopen: Option<u64> = None;
    let mut skip: Vec<usize> = Vec::new();
    let mut ran_clamp: Vec<usize> = Vec::new();
    let filter_elide = |index: usize, barriers: &[Barrier]| -> Vec<Barrier> {
        match elide {
            Some(plan) => plan.filter(index, barriers),
            None => barriers.to_vec(),
        }
    };
    let run_clamp = |r: &mut Recorder<'_>| {
        // Clamp pre-barrier (conservative ALL_COMMANDS -> COMPUTE_SHADER), clamp dispatch,
        // and post-barrier (COMPUTE_SHADER -> DRAW_INDIRECT).
        r.flush();
        r.pending.push(dep(S::ALL_COMMANDS, S::COMPUTE_SHADER, A::MEMORY_WRITE, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE, None));
        r.flush();
        r.pending.push(dep(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_STORAGE_WRITE, A::INDIRECT_COMMAND_READ, None));
        r.flush();
    };
    for (index, command) in commands.iter().enumerate() {
        if skip.contains(&index) {
            continue;
        }
        if starts_batch(index) && !ran_clamp.contains(&index) {
            if let Some(image) = open_pass.take() {
                r.close(image);
                reopen = Some(image);
            }
            run_clamp(&mut r);
        }
        match command {
            Command::Barrier(barriers) => {
                let left = filter_elide(index, barriers);
                if left.is_empty() {
                    continue;
                }
                if let Some(image) = open_pass.take() {
                    r.close(image);
                    reopen = Some(image);
                }
                let narrowed = r.title(index, &left);
                r.pending.extend(narrowed.iter().map(lower_barrier));
            }
            Command::BeginTarget { color, .. } => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                }
                let image = color[0].0.as_raw();
                let mut front = Vec::new();
                let mut early_clamp = None;
                if early {
                    let (found, clamp_at) = super::before_draws_with_clamp_of(commands, index, &starts_batch, |_, _| true);
                    for &at in &found {
                        let Command::Barrier(b) = &commands[at] else { unreachable!() };
                        let left = filter_elide(at, b);
                        if left.is_empty() {
                            continue;
                        }
                        let narrowed = r.title(at, &left);
                        if front.is_empty() {
                            front.push(super::empty_close_order(command));
                        }
                        coalesce_barriers(&mut front, narrowed);
                    }
                    skip.extend_from_slice(&found);
                    early_clamp = clamp_at;
                }
                r.open(image);
                r.flush();
                r.pending.extend(front.iter().map(lower_barrier));
                if let Some(batch_at) = early_clamp {
                    run_clamp(&mut r);
                    ran_clamp.push(batch_at);
                }
                r.work(index, command);
                open_pass = Some(image);
                reopen = None;
            }
            Command::EndRendering => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                }
                reopen = None;
            }
            c if crate::stream_opt::is_pure_state(c) => {}
            c if crate::stream_opt::is_draw(c) => {
                if open_pass.is_none()
                    && let Some(image) = reopen.take()
                {
                    r.open(image);
                    open_pass = Some(image);
                }
                r.work(index, command);
            }
            _ => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                    reopen = Some(image);
                }
                r.work(index, command);
            }
        }
    }
    if let Some(image) = open_pass {
        r.close(image);
    }
    r.flush();
    Issued { items: r.items }
}

/// Issues `commands` with Wave 17-D optimizations (producer/consumer narrowing via
/// `DomainState`, optional trailing-pass deferral, noop-close skip, and `early_clear`)
/// so `tests_narrow.rs` can verify zero lost orderings against [`issue`].
pub fn issue_narrowed(
    commands: &[Command],
    use_src: bool,
    use_dst: bool,
    defer_trailing: bool,
    use_elide: bool,
    early_clear: bool,
) -> Issued {
    issue_narrowed_inner(commands, use_src, use_dst, defer_trailing, use_elide, early_clear, true)
}

/// Like [`issue_narrowed`], except barriers inside an open empty pass are never
/// dropped (so accidental `r.open -> r.close` execution chains from `issue` stay intact).
pub fn issue_narrowed_strict(
    commands: &[Command],
    use_src: bool,
    use_dst: bool,
    defer_trailing: bool,
    use_elide: bool,
    early_clear: bool,
) -> Issued {
    issue_narrowed_inner(commands, use_src, use_dst, defer_trailing, use_elide, early_clear, false)
}

fn issue_narrowed_inner(
    commands: &[Command],
    use_src: bool,
    use_dst: bool,
    defer_trailing: bool,
    use_elide: bool,
    early_clear: bool,
    allow_empty_pass_drop: bool,
) -> Issued {
    use super::narrow::{DomainState, covering_dst_stages_for, narrow_dst, narrow_src};
    use super::{before_draws_with_fused_of, is_noop_barrier, is_trailing_in_pass};
    use ash::vk::Handle;

    let elide = use_elide.then(|| crate::frame_graph::elide::plan(commands));
    let last_cond = crate::stream_opt::last_conditional_index(commands);
    let mut r = Recorder {
        items: Vec::new(),
        pending: Vec::new(),
        commands,
        dirty: WorkStages::ALL,
        writers: HashMap::new(),
    };
    let mut domains = DomainState::default();
    let mut open_pass: Option<u64> = None;
    let mut has_draw_in_pass = false;
    let mut reopen: Option<u64> = None;
    let mut deferred: Vec<Dep> = Vec::new();
    let mut skip: Vec<usize> = Vec::new();

    let run_narrow = |index: usize,
                      barriers: &[Barrier],
                      allow_drop: bool,
                      allow_dst: bool,
                      domains: &mut DomainState,
                      dirty: &mut WorkStages|
     -> Vec<Barrier> {
        let cond = last_cond.is_some_and(|last| last > index);
        let mut eff_dirty = if use_src { domains.to_work_stages() } else { *dirty };
        let orig_dirty = *dirty;
        let base = crate::stream_opt::narrow_barriers_cow(barriers, &mut eff_dirty, || cond, false);
        *dirty = eff_dirty;
        let src_domains = *domains;
        let mut next_domains = src_domains;
        let mut out = Vec::with_capacity(base.len());
        let mut any_dst_narrowed = false;
        for &b in base.iter() {
            let Some(cur) = (if use_src {
                narrow_src(b, src_domains, cond, allow_drop)
            } else {
                Some(b)
            }) else {
                continue;
            };
            let (after_dst, dst_narrowed) = if use_dst && allow_dst && !cond {
                if let Some(used) = covering_dst_stages_for(
                    commands,
                    index,
                    &cur,
                    allow_drop,
                    |_, _| true,
                    |_| false,
                    elide.as_ref(),
                ) {
                    narrow_dst(cur, used, allow_drop)
                } else {
                    (Some(cur), false)
                }
            } else {
                (Some(cur), false)
            };
            any_dst_narrowed |= dst_narrowed;
            if let Some(final_b) = after_dst {
                if !dst_narrowed {
                    next_domains.note_barrier(&final_b, cond);
                }
                out.push(final_b);
            }
        }
        *domains = next_domains;
        if use_src {
            *dirty = next_domains.to_work_stages();
        } else if any_dst_narrowed {
            *dirty = orig_dirty;
        }
        out
    };

    for (index, command) in commands.iter().enumerate() {
        if skip.contains(&index) {
            continue;
        }
        match command {
            Command::Barrier(barriers) => {
                let left = match &elide {
                    Some(plan) => plan.filter(index, barriers),
                    None => barriers.to_vec(),
                };
                if left.is_empty() {
                    continue;
                }
                let in_pass = open_pass.is_some();
                let allow_drop = if in_pass {
                    allow_empty_pass_drop
                        && !(has_draw_in_pass
                            && super::has_draw_after_in_pass(commands, index, |_, _| true, |_| false))
                } else {
                    true
                };
                let narrowed = run_narrow(index, &left, allow_drop, allow_drop, &mut domains, &mut r.dirty);
                if in_pass && defer_trailing {
                    if narrowed.is_empty() || narrowed.iter().all(is_noop_barrier) {
                        continue;
                    }
                    if is_trailing_in_pass(commands, index, |_, _| true, |_| false) {
                        deferred.extend(narrowed.iter().map(lower_barrier));
                        continue;
                    }
                }
                if let Some(image) = open_pass.take() {
                    r.close(image);
                    r.pending.append(&mut deferred);
                    reopen = Some(image);
                    has_draw_in_pass = false;
                }
                r.pending.extend(narrowed.iter().map(lower_barrier));
            }
            Command::BeginTarget { color, depth, clear, .. } => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                }
                r.pending.append(&mut deferred);
                let image = color[0].0.as_raw();
                let color_from = vec![vk::ImageLayout::GENERAL; color.len()];
                let depth_from = depth.map(|_| vk::ImageLayout::GENERAL);
                let fused_clears = if early_clear {
                    crate::stream_opt::plan_fused_clears(
                        commands,
                        index,
                        color,
                        *depth,
                        &color_from,
                        depth_from,
                        *clear,
                        0.0,
                        true,
                    )
                    .skipped_indices
                } else {
                    Vec::new()
                };
                let (found, _) = before_draws_with_fused_of(commands, index, &fused_clears, early_clear, |_| false, |_, _| true);
                let mut front = Vec::new();
                for &at in &found {
                    let Command::Barrier(b) = &commands[at] else { unreachable!() };
                    let left = match &elide {
                        Some(plan) => plan.filter(at, b),
                        None => b.to_vec(),
                    };
                    if left.is_empty() {
                        continue;
                    }
                    let narrowed = run_narrow(at, &left, allow_empty_pass_drop, allow_empty_pass_drop, &mut domains, &mut r.dirty);
                    if !narrowed.is_empty() {
                        if front.is_empty() {
                            front.push(super::empty_close_order(command));
                        }
                        coalesce_barriers(&mut front, narrowed);
                    }
                }
                skip.extend_from_slice(&found);
                skip.extend_from_slice(&fused_clears);
                r.open(image);
                r.flush();
                r.pending.extend(front.iter().map(lower_barrier));
                r.work(index, command);
                domains.note_stages(WorkStages::GRAPHICS);
                open_pass = Some(image);
                has_draw_in_pass = false;
                reopen = None;
            }
            Command::EndRendering => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                }
                r.pending.append(&mut deferred);
                reopen = None;
                has_draw_in_pass = false;
            }
            c if crate::stream_opt::is_pure_state(c) => {}
            c if crate::stream_opt::is_draw(c) => {
                if open_pass.is_none()
                    && let Some(image) = reopen.take()
                {
                    r.open(image);
                    open_pass = Some(image);
                }
                has_draw_in_pass = true;
                r.work(index, command);
                domains.note_command(command);
            }
            _ => {
                if let Some(image) = open_pass.take() {
                    r.close(image);
                    reopen = Some(image);
                    has_draw_in_pass = false;
                }
                r.pending.append(&mut deferred);
                r.work(index, command);
                domains.note_command(command);
            }
        }
    }
    if let Some(image) = open_pass {
        r.close(image);
    }
    r.pending.append(&mut deferred);
    r.flush();
    Issued { items: r.items }
}

impl Issued {
    pub(super) fn position(&self, command: usize) -> Option<usize> {
        self.items.iter().position(|i| matches!(i, Item::Work(c) if *c == command))
    }

    /// Whether access `a` of command `i` is ordered before access `b` of the later command `j`.
    pub fn orders(&self, i: usize, a: Access, j: usize, b: Access) -> bool {
        let (Some(from), Some(to)) = (self.position(i), self.position(j)) else {
            return false;
        };
        // Stages reached by the execution chain, by a chain that made the write available, and
        // where the write is visible to `b`'s access.
        let (mut exec, mut avail, mut visible) = (S::empty(), S::empty(), S::empty());
        for item in &self.items[from + 1..to] {
            let Item::Batch(deps) = item else { continue };
            let (mut new_exec, mut new_avail, mut new_visible) = (exec, avail, visible);
            for d in deps {
                let direct = d.src_exec.contains(a.stage);
                if direct || d.src_exec.intersects(exec) {
                    new_exec |= d.dst_exec;
                }
                let mine = d.image.is_none_or(|image| image == a.res);
                let available_here = d.src.contains(a.stage) && mine && d.src_access.contains(a.access);
                if available_here || d.src_exec.intersects(avail) {
                    new_avail |= d.dst_exec;
                    if mine && d.dst_access.contains(b.access) {
                        new_visible |= d.dst;
                    }
                }
            }
            (exec, avail, visible) = (new_exec, new_avail, new_visible);
        }
        if a.write { visible.contains(b.stage) } else { exec.contains(b.stage) }
    }

    /// Every conflicting pair (two accesses of one buffer, one of them a write) of work commands,
    /// earlier first.
    pub fn pairs(accesses: &Accesses) -> impl Iterator<Item = (usize, Access, usize, Access)> {
        let mut at: Vec<usize> = accesses.keys().copied().collect();
        at.sort_unstable();
        let mut out = Vec::new();
        for (n, &i) in at.iter().enumerate() {
            for &j in &at[n + 1..] {
                for &a in &accesses[&i] {
                    for &b in &accesses[&j] {
                        if a.res == b.res && (a.write || b.write) {
                            out.push((i, a, j, b));
                        }
                    }
                }
            }
        }
        out.into_iter()
    }
}

/// The conflicting pairs `old` orders and `new` does not.
pub fn lost(old: &Issued, new: &Issued, accesses: &Accesses) -> Vec<(usize, usize)> {
    Issued::pairs(accesses)
        .filter(|&(i, a, j, b)| old.orders(i, a, j, b) && !new.orders(i, a, j, b))
        .map(|(i, _, j, _)| (i, j))
        .collect()
}
