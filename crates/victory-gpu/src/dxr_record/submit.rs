//! Resolve list-local jobs in issue order, before parallel stream recording.
//! Publication is transactional. A rejected submit cannot expose an unbuilt
//! handle, and an old generation survives every submission and referencing TLAS.
use super::inputs::{Inputs, Request, Resources};
use super::storage::{Kind, Pool, Range};
use super::tally::{Holds, REASONS, Tally, Totals};
use super::{BuildPlan, C, CopyMode, count};
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use victory_vulkan::{
    accel::{self, AccelCommand, Build, Operation, PlacedStructure, Work},
    accel_passes::{Decode, Decoders},
    command::CommandBuffer,
    device::Device,
    stream::{Command, Stream},
};

pub(super) enum Pending {
    Builds(Vec<(u64, Option<Request>)>),
    Copy { dest: u64, source: u64, mode: CopyMode },
}
impl Operation for Pending {
    fn record(&self, _: &CommandBuffer<'_>) -> bool {
        false
    }
}
impl Pending {
    pub fn command(self) -> Command {
        Command::Accel(AccelCommand::Work(Work(Arc::new(self))))
    }
    pub fn enqueue(self, list: usize) {
        if let Some(mut target) = crate::list::vulkan(list as crate::object::This) {
            target.push(self.command());
        } else {
            count(C::NotRecorded, 1);
        }
    }
}

mod compact;
mod prepared;
mod release;
use prepared::Prepared;
pub(super) mod life;
#[allow(unused_imports)] // Re-exported for `heap_roots::on_import_retired` (outside SW-03 scope) and tests.
pub(crate) use release::{release_range, release_ranges, release_unmapped};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
struct Object {
    built: AtomicBool,
    compacted: AtomicU64,
    // Drop the handle before returning its range.
    structure: PlacedStructure<'static>,
    storage: Range,
    plan: BuildPlan,
    children: Arc<Vec<Arc<Object>>>,
}

#[derive(Default)]
struct Flight {
    resources: Resources,
    keep: Vec<Arc<Object>>,
    sizes: Vec<Arc<compact::Sizes>>,
    tallies: Vec<Arc<Tally<Range>>>,
}
type Publication = life::Publication<Object>;
#[derive(Default)]
struct State {
    pool: Pool,
    objects: BTreeMap<u64, Arc<Object>>,
    /// What each cell names on the card, as far as recorded writes say. Held
    /// apart from `objects`: a generation whose cell write was not recorded
    /// stays alive here.
    named: BTreeMap<u64, Arc<Object>>,
    /// Never freed: an abandoned submission may have written a cell.
    pinned: Vec<Arc<Object>>,
    /// Detached by title release tracking; drained into the next submission's flight.
    pending_release: Vec<Arc<Object>>,
    /// Released top-level keys waiting for a GPU `Publish { value: 0 }` cell clear.
    pending_clears: BTreeSet<u64>,
    last_unmaps_seen: u64,
    flights: VecDeque<(u64, Flight)>,
    totals: Totals,
    pipelines: Option<Arc<Decoders<'static>>>,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// What a structure view's slot holds for the top level at `title`: its cell's
/// address (`cells`, locked apart from `STATE`: a stamp may re-enter through an
/// import made by `prepare`), or 0 with no device, no cell, or async compute,
/// whose submissions neither the retirement nor the cell's barriers cover.
pub(crate) fn cell_address(title: u64) -> u64 {
    let Some(shared) = crate::record::shared_if_open() else { return 0 };
    let d = shared.device();
    if crate::record::async_compute_enabled() && d.has_async_compute() {
        count(C::ViewsAsync, 1);
        return 0;
    }
    let cell = super::cells::cell(d, title);
    if cell.is_none() {
        count(C::ViewsNoCell, 1);
    }
    cell.map_or(0, |c| c.address)
}

/// The device address of the top level published at `title`.
#[cfg(test)]
pub(crate) fn address(title: u64) -> u64 {
    let state = STATE.lock();
    let object = state.as_ref().and_then(|s| s.objects.get(&title));
    object.filter(|o| o.plan.top).map_or(0, |o| o.structure.address)
}

pub(crate) fn retire(done: u64) {
    if let Some(s) = STATE.lock().as_mut() {
        let before = s.totals.snapshot();
        for flight in life::due(&mut s.flights, done) {
            for sizes in flight.sizes {
                sizes.retired();
            }
            // Read before the flight gives its ranges back.
            for tally in &flight.tallies {
                for title in s.totals.add(tally) {
                    let holds = match s.objects.get(&title) {
                        Some(o) if o.plan.top => Holds::Top,
                        Some(_) => Holds::Bottom,
                        None => Holds::Nothing,
                    };
                    if let Some(line) = REASONS.lock().line(title, holds) {
                        tracing::warn!("{line}");
                    }
                }
            }
        }
        release::sweep_unmapped(s);
        s.totals.report(&before);
        s.pool.trim();
    }
}

type AddressTable = (u64, u32, Arc<Vec<Arc<Object>>>);

#[derive(Default)]
pub(crate) struct Submission {
    table: Option<AddressTable>,
    changes: BTreeMap<u64, Option<Arc<Object>>>,
    /// Cell writes in issue order.
    publications: Vec<Arc<Publication>>,
    flight: Flight,
    recorded: u64,
    /// Why the last build or copy made nothing (`tally::Reasons`).
    why: &'static str,
}

impl Submission {
    fn get(&self, state: &State, key: u64) -> Option<Arc<Object>> {
        self.changes
            .get(&key)
            .cloned()
            .unwrap_or_else(|| state.objects.get(&key).cloned())
    }

    fn table(&mut self, state: &mut State, d: &'static Device) -> Option<AddressTable> {
        // Several TLASes can use one immutable snapshot until a BLAS changes.
        if self.table.is_some() {
            return self.table.clone();
        }
        let mut bottom: BTreeMap<_, _> = state
            .objects
            .iter()
            .filter(|(_, o)| !o.plan.top)
            .map(|(&a, o)| (a, o.clone()))
            .collect();
        for (&key, obj) in &self.changes {
            if let Some(o) = obj
                && !o.plan.top
            {
                bottom.insert(key, o.clone());
            } else {
                bottom.remove(&key);
            }
        }
        let count = u32::try_from(bottom.len()).ok()?;
        let n = bottom.len();
        let mut keep = Vec::with_capacity(n);
        let table = if n == 0 {
            0
        } else if n >= 32 && victory_blood::dxr_fast_v2::enabled() {
            type PackS = (Vec<u64>, Vec<u64>, Vec<u8>);
            std::thread_local! { static PACK: std::cell::RefCell<PackS> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) }; }
            PACK.with(|cell| {
                let (titles, hosts, words) = &mut *cell.borrow_mut();
                titles.clear();
                hosts.clear();
                titles.reserve(n);
                hosts.reserve(n);
                for (addr, obj) in bottom {
                    titles.push(addr);
                    hosts.push(obj.structure.address);
                    keep.push(obj);
                }
                words.resize(n * 16, 0);
                if victory_blood::dxr_fast_v2::pack_blas_table_bytes(titles, hosts, n, words) {
                    self.flight.resources.upload(&mut state.pool, d, words)
                } else {
                    None
                }
            })?
        } else {
            let mut words = Vec::with_capacity(n * 16);
            for (addr, obj) in bottom {
                words.extend_from_slice(&addr.to_le_bytes());
                words.extend_from_slice(&obj.structure.address.to_le_bytes());
                keep.push(obj);
            }
            self.flight.resources.upload(&mut state.pool, d, &words)?
        };
        self.table = Some((table, count, Arc::new(keep)));
        self.table.clone()
    }

    fn place(
        state: &mut State,
        d: &'static Device,
        plan: BuildPlan,
        size: u64,
        children: Arc<Vec<Arc<Object>>>,
    ) -> Option<Arc<Object>> {
        let storage = state.pool.take(d, Kind::Structure, size, super::ALIGN)?;
        // SAFETY: exclusive suballocation, handle drops before its storage.
        let structure = unsafe { d.place_structure(storage.buffer(), storage.offset, storage.size, plan.top) }.ok()?;
        Some(Arc::new(Object {
            compacted: AtomicU64::new(0),
            structure,
            storage,
            plan,
            children,
            built: AtomicBool::new(false),
        }))
    }

    fn build(&mut self, state: &mut State, d: &'static Device, request: &Request) -> Option<(Arc<Object>, Prepared)> {
        let job = &request.job;
        let plan = &job.plan;
        state.pool.refused = None;
        self.why = "the driver gave it no result size";
        if job.dest == 0 || request.sizes.result == 0 {
            return None;
        }
        self.why = "its instance table could not be made";
        let table = if plan.top { Some(self.table(state, d)?) } else { None };
        self.why = "its vertex, index or transform memory is not imported, or its format is not supported";
        let mut input = Inputs {
            device: d,
            pool: &mut state.pool,
            resources: &mut self.flight.resources,
            decode: Vec::new(),
            tally: None,
        };
        let (geometries, children) = if let Some((table, n, refs)) = table {
            (input.top(plan, table, n)?, refs)
        } else {
            (input.bottom(request)?, Arc::new(Vec::new()))
        };
        let decode = input.decode;
        let tally = input.tally;
        self.why = "no pass decodes its input";
        let pipeline = if decode.is_empty() {
            None
        } else {
            if state.pipelines.is_none() {
                state.pipelines = Some(Arc::new(Decoders::new(d).ok()?));
            }
            let p = state.pipelines.as_ref()?;
            if !p.supports(&decode) {
                return None;
            }
            Some(p.clone())
        };
        // Build a fresh generation for updates to avoid mutating a BLAS
        // still reachable through a previously submitted TLAS.
        // A missing BLAS can change an instance's active state in the
        // remapped table. Always rebuild TLASes, even on a title update.
        let mut built = plan.clone();
        let mut src = vk::AccelerationStructureKHR::null();
        let mut bytes = request.sizes.scratch;
        if !plan.top
            && plan.mode == vk::BuildAccelerationStructureModeKHR::UPDATE
            && let Some(prev) = self.get(state, if job.source == 0 { job.dest } else { job.source })
            && prev.plan.flags == plan.flags
            && crate::dxr_vk::update_compatible(&prev.plan, plan)
        {
            src = prev.structure.handle;
            bytes = request.sizes.update_scratch;
            self.flight.keep.push(prev);
        } else {
            built.mode = vk::BuildAccelerationStructureModeKHR::BUILD;
        }
        self.why = "no structure could be made";
        let mode = built.mode;
        let object = Self::place(state, d, built, request.sizes.result, children)?;
        self.why = "no scratch for its build";
        let scratch = self
            .flight
            .resources
            .reserve(&mut state.pool, d, bytes.max(1), d.accel_scratch_alignment()?)?;
        let build = Build {
            top: plan.top,
            flags: plan.flags,
            mode,
            src,
            dst: object.structure.handle,
            scratch,
            geometries,
            primitives: plan.primitive_counts(),
        };
        Some((
            object,
            Prepared {
                compactable: Vec::new(),
                sizes: None,
                tally,
                publish: None,
                makes: Vec::new(),
                pipeline,
                decode,
                command: AccelCommand::Build(vec![build]),
            },
        ))
    }

    fn copy(
        &mut self,
        state: &mut State,
        d: &'static Device,
        src: u64,
        mode: CopyMode,
    ) -> Option<(Arc<Object>, Prepared)> {
        state.pool.refused = None;
        self.why = "copied from an address that holds no structure";
        let source = self.get(state, src)?;
        self.why = "no structure could be made for the copy";
        // Reserve the full upper bound until a compacted-size query retires.
        let compact = mode == CopyMode::Compact
            && source
                .plan
                .flags
                .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION);
        let queried = source.compacted.load(Ordering::Relaxed);
        let size = if compact && queried != 0 {
            queried
        } else {
            source.storage.size
        };
        let obj = Self::place(state, d, source.plan.clone(), size, source.children.clone())?;
        let command = AccelCommand::Copy {
            src: source.structure.handle,
            dst: obj.structure.handle,
            mode: if compact {
                vk::CopyAccelerationStructureModeKHR::COMPACT
            } else {
                vk::CopyAccelerationStructureModeKHR::CLONE
            },
        };
        self.flight.keep.push(source);
        Some((
            obj,
            Prepared {
                compactable: Vec::new(),
                sizes: None,
                tally: None,
                publish: None,
                makes: Vec::new(),
                pipeline: None,
                decode: vec![],
                command,
            },
        ))
    }

    /// Makes the cell of `key` name `object`'s address, or nothing.
    fn publication(&mut self, d: &'static Device, key: u64, object: Option<&Arc<Object>>) -> Option<(AccelCommand, Arc<Publication>)> {
        let cell = super::cells::cell(d, key)?;
        let value = object.map_or(0, |o| o.structure.address);
        let publication = Arc::new(Publication::new(key, object.cloned()));
        self.publications.push(publication.clone());
        Some((AccelCommand::Publish { buffer: cell.buffer, offset: cell.offset, value }, publication))
    }

    fn append(
        &mut self,
        d: &'static Device,
        state: &State,
        key: u64,
        result: Option<(Arc<Object>, Prepared)>,
        out: &mut Vec<Prepared>,
    ) -> bool {
        if self.table.is_some()
            && (result.as_ref().is_some_and(|(o, _)| !o.plan.top) || self.get(state, key).is_some_and(|o| !o.plan.top))
        {
            self.table = None;
        }
        // A cell that may still name an older top level is written too.
        let was_top = self.get(state, key).is_some_and(|o| o.plan.top) || state.named.contains_key(&key);
        let Some((obj, mut prepared)) = result else {
            let why = state.pool.refused.unwrap_or(self.why);
            if !why.is_empty() {
                REASONS.lock().refused(key, why);
            }
            // What was there is retired with this submission: unname it.
            if was_top && let Some((command, publication)) = self.publication(d, key, None) {
                // The command of a lone publish is the publish itself: nothing else.
                let mut prepared = Prepared::only(AccelCommand::Build(Vec::new()));
                prepared.publish = Some((command, publication));
                out.push(prepared);
            }
            self.changes.insert(key, None);
            count(C::Refused, 1);
            count(C::NotRecorded, 1);
            return false;
        };
        if matches!(&prepared.command, AccelCommand::Build(_))
            && !obj.plan.top
            && obj.plan.mode == vk::BuildAccelerationStructureModeKHR::BUILD
            && obj
                .plan
                .flags
                .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION)
        {
            prepared.compactable.push(obj.clone());
        }
        if was_top || obj.plan.top {
            prepared.publish = self.publication(d, key, Some(&obj).filter(|o| o.plan.top));
        }
        let decoded = !prepared.decode.is_empty();
        prepared.makes.push(obj.clone());
        self.flight.keep.push(obj.clone());
        self.changes.insert(key, Some(obj));
        self.recorded += 1;
        if !out.last_mut().is_some_and(|p| p.combine(&mut prepared)) {
            out.push(prepared);
        }
        decoded
    }

    pub(crate) fn finish(mut self, value: u64) {
        let mut slot = STATE.lock();
        let state = slot.get_or_insert_with(State::default);
        // What no command built is not there: say so for a miss later.
        {
            let mut reasons = REASONS.lock();
            for (&key, next) in &self.changes {
                match next {
                    Some(o) if o.built.load(Ordering::Relaxed) => reasons.built(key),
                    Some(_) => reasons.refused(key, "its build was not recorded"),
                    None if state.objects.contains_key(&key) => reasons.released(key),
                    None => {}
                }
            }
        }
        life::drop_unbuilt(&mut self.changes, |o| o.built.load(Ordering::Relaxed));
        self.flight.keep.append(&mut state.pending_release);
        life::replace(&mut state.objects, self.changes, &mut self.flight.keep);
        life::rename(&mut state.named, &self.publications, &mut self.flight.keep);
        count(C::InstanceBuilds, self.flight.tallies.iter().filter(|t| t.was_recorded()).count() as u64);
        state.flights.push_back((value, self.flight));
        drop(slot);
        count(C::Recorded, self.recorded);
    }

    /// The submission failed. If a cell write was recorded, part of it may
    /// have run: what it made is kept for ever.
    pub(crate) fn abandon(mut self) {
        if self.publications.iter().any(|p| p.was_written()) {
            STATE.lock().get_or_insert_with(State::default).pinned.append(&mut self.flight.keep);
        }
    }
}

fn pending(command: &Command) -> Option<&Pending> {
    let Command::Accel(AccelCommand::Work(w)) = command else {
        return None;
    };
    (w.0.as_ref() as &dyn std::any::Any).downcast_ref::<Pending>()
}

pub(crate) fn prepare(d: &'static Device, streams: &mut [Stream]) -> Option<Submission> {
    let mut batch = Submission::default();
    let mut touched = false;
    if let Some(first) = streams.first_mut() {
        let mut clears = release::take_clears(d, &mut batch);
        if !clears.is_empty() {
            touched = true;
            clears.extend(std::mem::take(first).into_commands());
            *first = Stream::from_commands(clears);
        }
    }
    for stream in streams {
        if !stream.commands().iter().any(|c| pending(c).is_some()) {
            continue;
        }
        touched = true;
        let commands = std::mem::take(stream).into_commands();
        let mut out = Vec::with_capacity(commands.len());
        let mut bind = None;
        let mut pushes = Vec::new();
        for command in commands {
            let Some(op) = pending(&command) else {
                match &command {
                    Command::BindPipeline {
                        point: vk::PipelineBindPoint::COMPUTE,
                        ..
                    } => bind = Some(command.clone()),
                    Command::PushConstants {
                        stages,
                        layout,
                        offset,
                        constants,
                    } if stages.contains(vk::ShaderStageFlags::COMPUTE) => {
                        // Only the most recent writes need replay after the internal pipeline.
                        // Preserve overlapping partial writes and other stage ranges.
                        let end = u64::from(*offset) + constants.len() as u64 * 4;
                        pushes.retain(|p| {
                            !matches!(p,Command::PushConstants {stages:s,layout:l,offset:o,constants:c}
                            if l==layout && stages.contains(*s) && o>=offset && u64::from(*o)+c.len() as u64*4<=end)
                        });
                        pushes.push(command.clone())
                    }
                    _ => {}
                }
                out.push(command);
                continue;
            };
            let mut slot = STATE.lock();
            let state = slot.get_or_insert_with(State::default);
            let mut restore = false;
            let mut ready = Vec::new();
            match op {
                Pending::Builds(jobs) => {
                    for (dest, req) in jobs {
                        // With no request `builds` already said why.
                        batch.why = "";
                        state.pool.refused = None;
                        let result = req.as_ref().and_then(|req| batch.build(state, d, req));
                        restore |= batch.append(d, state, *dest, result, &mut ready);
                    }
                }
                Pending::Copy { dest, source, mode } if dest != source && *dest != 0 => {
                    let result = batch.copy(state, d, *source, *mode);
                    batch.append(d, state, *dest, result, &mut ready);
                }
                _ => {}
            }
            drop(slot);
            out.extend(ready.into_iter().map(|p| p.command(d, &mut batch.flight)));
            if restore {
                out.push(
                    bind.clone()
                        .unwrap_or_else(|| Command::unbind(vk::PipelineBindPoint::COMPUTE)),
                );
                out.extend(pushes.iter().cloned());
            }
        }
        *stream = Stream::from_commands(out);
    }
    touched.then_some(batch)
}

#[cfg(test)]
pub(crate) fn compacted_size(title: u64) -> u64 {
    STATE
        .lock()
        .as_ref()
        .and_then(|s| s.objects.get(&title))
        .map_or(0, |obj| obj.compacted.load(Ordering::Relaxed))
}

#[cfg(test)]
#[path = "submit/tests.rs"]
mod tests;
