//! A texture mip copied on the card into another texture's memory, and what
//! the host does with it once the card is done.
//!
//! The title's GPU texture compressor writes BC blocks into a UAV texture by
//! address and copies each mip into the BC texture with `CopyTextureRegion`.
//! Neither has a Vulkan image, and the two are tiled by different swizzle
//! modes, so the card cannot move the bytes into place. What it can do, in
//! order with the compute pass that wrote them and before the pass writes
//! the next texture into the same scratch texture, is take a **snapshot** of
//! the source's memory into a staging buffer ([`MemoryCopy`] into
//! [`Staging`]). The recording registers a [`Job`] naming the snapshot and
//! both textures, and tags that last copy with the job's id.
//!
//! The submission path finds the tags in the streams it sends ([`issued`]) and
//! learns the queue value they run under; once the queue has completed it
//! ([`completed`], from the same path on a later submission) the host detiles
//! the mip out of the snapshot, tiles it into the destination's memory, and
//! copies the rows into the destination's image if one was made from memory
//! ([`crate::target::refresh_level`]). Nothing waits: a mip shows in the image
//! a submission or two after it was copied, and a texture with no image yet
//! costs nothing more than the memory, because its image is made from the
//! memory as it is then.
//!
//! shortcut: a list executed more than once refreshes on its first
//! execution; the later ones copy into a staging buffer that went back to the
//! pool (and may name another job's).
//!
//! [`MemoryCopy`]: victory_vulkan::copy_memory::MemoryCopy

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::copy_memory::Staging;
use victory_vulkan::device::Device;
use victory_vulkan::stream::{Command, Stream};

use crate::resource::ResourceDesc;

/// One mip the card copied.
pub(crate) struct Job {
    /// The source's memory up to the mip, as the card had it.
    pub staging: Staging,
    pub snapshot: u64,
    pub src_desc: ResourceDesc,
    pub src_sub: (u32, u32),
    /// The destination: the title's resource (the key its image is kept
    /// under), where its memory starts, what it is, which mip.
    pub dst_resource: usize,
    pub dst_memory: usize,
    pub dst_desc: ResourceDesc,
    pub dst_sub: (u32, u32),
}

/// Jobs recorded and not yet in a submission, oldest first. A list reset
/// before it ran leaves its job here, so the table is bounded.
const KEPT: usize = 8192;

/// What all the staging buffers may add up to, taken from the host's memory.
const BUDGET: u64 = 768 << 20;
/// Whether `class` more bytes fit under `budget`.
fn fits(made: u64, class: u64, budget: u64) -> bool {
    made + class <= budget
}

#[cold]
fn init_budget(slot: &AtomicU64) -> u64 {
    let b = std::env::var("VICTORY_SNAPSHOT_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(BUDGET, |m| m << 20);
    slot.store(b, Relaxed);
    b
}

/// `BUDGET`, or `VICTORY_SNAPSHOT_BUDGET_MIB` (a dump of a lit pass wants 512 MiB beside jobs still waiting to be written).
#[inline]
fn budget() -> u64 {
    static B: AtomicU64 = AtomicU64::new(u64::MAX);
    match B.load(Relaxed) {
        u64::MAX => init_budget(&B),
        v => v,
    }
}

#[cold]
fn init_tile_on_copy(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_COPY_NO_TILE").is_none();
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn tile_on_copy_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_tile_on_copy(&ON),
    }
}

struct Table {
    jobs: HashMap<u64, Job>,
    order: VecDeque<u64>,
    next: u64,
}

static TABLE: std::sync::LazyLock<Mutex<Table>> =
    std::sync::LazyLock::new(|| Mutex::new(Table { jobs: HashMap::new(), order: VecDeque::new(), next: 1 }));

/// Jobs in a submission, tagged with `(is_compute_lane, timeline_value, job)`.
static DUE: Mutex<Vec<(bool, u64, Job)>> = Mutex::new(Vec::new());

/// Staging buffers nothing uses.
static POOL: Mutex<Vec<Staging>> = Mutex::new(Vec::new());

/// Bytes of staging made so far (in the pool or in a job).
static MADE: AtomicU64 = AtomicU64::new(0);

/// Microseconds the host spent putting mips in place.
static SPENT_US: AtomicU64 = AtomicU64::new(0);

/// Counts for the log: registered, reached an image, no image to reach,
/// could not be walked, refused by the driver, superseded in a batch, mips
/// whose rows held any non-zero byte, mips put in place.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Whether a job was ever registered: until then no submission can carry a tagged copy and `issued_on` need not look.
static EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The size of the staging buffer a snapshot of `bytes` is kept in.
fn class_of(bytes: u64) -> u64 {
    bytes.next_power_of_two().max(64 << 10)
}

/// A staging buffer of at least `bytes`, from the pool or new.
pub(crate) fn take(device: &Device, bytes: u64) -> Result<Staging, &'static str> {
    let class = class_of(bytes);
    {
        let mut pool = POOL.lock();
        if let Some(at) = pool.iter().position(|s| s.size() == class) {
            return Ok(pool.swap_remove(at));
        }
    }
    if !fits(MADE.load(Relaxed), class, budget()) {
        return Err("the staging budget for texture snapshots is spent");
    }
    match Staging::new(device, class) {
        Ok(staging) => {
            let made = MADE.fetch_add(staging.size(), Relaxed) + staging.size();
            if made.is_power_of_two() || made > budget() - (budget() >> 3) {
                tracing::info!(made, class, "texture snapshot staging made");
            }
            Ok(staging)
        }
        Err(why) => {
            tracing::warn!(%why, class, "a staging buffer for a texture snapshot was refused");
            Err("a staging buffer could not be made")
        }
    }
}

/// Hands back a staging buffer no copy was recorded into.
pub(crate) fn give(staging: Staging) {
    POOL.lock().push(staging);
}

/// Registers `job`; the id goes in the copy's `note`.
pub(crate) fn register(job: Job) -> u64 {
    EVER.store(true, Relaxed);
    let mut table = TABLE.lock();
    let id = table.next;
    table.next += 1;
    table.jobs.insert(id, job);
    table.order.push_back(id);
    let mut evicted = Vec::new();
    while table.order.len() > KEPT {
        if let Some(old) = table.order.pop_front()
            && let Some(job) = table.jobs.remove(&old)
        {
            evicted.push(job);
        }
    }
    drop(table);
    // The list that holds the copy may still be submitted: its buffer goes
    // once the queue is well past now.
    for job in evicted {
        crate::remap::retire(Box::new(job.staging));
    }
    COUNTS[0].fetch_add(1, Relaxed);
    id
}

/// `streams` were submitted on the graphics queue as `value`: their tagged
/// copies become due when it completes.
#[allow(dead_code)]
pub(crate) fn issued(value: u64, streams: &[Stream]) {
    issued_on(false, value, streams);
}

/// `streams` were submitted on the given lane (`compute == true` for async
/// compute, `false` for graphics) as `value`.
pub(crate) fn issued_on(compute: bool, value: u64, streams: &[Stream]) {
    if crate::queue_issue::unlocked_on() && !EVER.load(Relaxed) {
        return;
    }
    let mut found = Vec::new();
    for stream in streams {
        for command in stream.commands() {
            if let Command::CopyMemory(copy) = command
                && copy.note != 0
            {
                found.push(copy.note);
            }
        }
    }
    if found.is_empty() {
        return;
    }
    let mut table = TABLE.lock();
    let mut due = DUE.lock();
    for id in found {
        if let Some(job) = table.jobs.remove(&id) {
            due.push((compute, value, job));
        }
    }
}

/// The graphics queue has completed everything up to `done`: puts what it
/// copied in place.
#[allow(dead_code)]
pub(crate) fn completed(done: u64) {
    completed_on(false, done);
}

/// The specified lane (`compute == true` for async compute, `false` for
/// graphics) has completed everything up to `done`.
pub(crate) fn completed_on(compute: bool, done: u64) {
    let ready: Vec<Job> = {
        let mut due = DUE.lock();
        if due.is_empty() {
            return;
        }
        let (ready, kept): (Vec<_>, Vec<_>) = due
            .drain(..)
            .partition(|(lane, at, _)| *lane == compute && *at <= done);
        *due = kept;
        ready.into_iter().map(|(_, _, job)| job).collect()
    };
    if ready.is_empty() {
        return;
    }
    let Some(queue) = crate::record::shared() else {
        return;
    };
    // A mip copied twice in this batch is put in place once: the later copy
    // is what the memory holds.
    let mut last: HashMap<(usize, (u32, u32)), usize> = HashMap::new();
    for (i, job) in ready.iter().enumerate() {
        last.insert((job.dst_resource, job.dst_sub), i);
    }
    for (i, job) in ready.into_iter().enumerate() {
        if last.get(&(job.dst_resource, job.dst_sub)) != Some(&i) {
            COUNTS[5].fetch_add(1, Relaxed);
            POOL.lock().push(job.staging);
            continue;
        }
        let started = std::time::Instant::now();
        let result = put_in_place(queue.device(), &job);
        SPENT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        let slot = match &result {
            Ok((crate::target::Level::Done(_), ..)) => 1,
            Ok((crate::target::Level::NoImage, ..)) => 2,
            Ok((crate::target::Level::Unreadable(_), ..)) | Err(_) => 3,
            Ok((crate::target::Level::Refused(_), ..)) => 4,
        };
        let n = COUNTS[slot].fetch_add(1, Relaxed) + 1;
        if let Ok((_, nonzero, len)) = &result {
            COUNTS[6].fetch_add(u64::from(*nonzero > 0), Relaxed);
            COUNTS[7].fetch_add(u64::from(*len > 0), Relaxed);
        }
        let total: u64 = counts()[1..6].iter().sum();
        if (slot >= 3 && n <= 8) || total <= 4 || total.is_multiple_of(64) {
            tracing::info!(
                outcome = ?result,
                resource = format_args!("{:#x}", job.dst_resource),
                mip = job.dst_sub.0,
                n,
                totals = ?counts(),
                spent_ms = SPENT_US.load(Relaxed) / 1000,
                "a mip the card copied is put in its texture"
            );
        }
        POOL.lock().push(job.staging);
    }
}

/// Detiles the snapshot, tiles it into the destination's memory and its rows
/// into its image.
fn put_in_place(device: &Device, job: &Job) -> Result<(crate::target::Level, usize, usize), &'static str> {
    let layout = |desc: &ResourceDesc| crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1);
    let (Some(src), Some(dst)) = (layout(&job.src_desc), layout(&job.dst_desc)) else {
        return Err("a layout this cannot walk");
    };
    let (src, dst) = (&src.planes[0].layout, &dst.planes[0].layout);
    // SAFETY: the queue completed the submission that copied into the
    // staging buffer (`completed`), and it holds at least `snapshot` bytes.
    let snapshot = unsafe { job.staging.bytes(job.snapshot as usize) };
    // The destination's memory, whole, when it is still mapped: the title's
    // texture, which nothing else writes while a copy into it is pending.
    let memory = job.dst_memory as u64;
    let mapped = crate::resource::readable_end(memory).is_some_and(|end| memory.saturating_add(dst.size) <= end)
        && tile_on_copy_enabled();
    let into = mapped.then(|| {
        // SAFETY: readable for `dst.size` bytes (checked), and the title's
        // own texture memory, written here as the card would have.
        unsafe { std::slice::from_raw_parts_mut(job.dst_memory as *mut u8, dst.size as usize) }
    });
    if mapped {
        crate::counters::memory::wrote(crate::counters::memory::Writer::Retile, memory, dst.size);
    }
    let rows = crate::list::copy_plan::retile(src, snapshot, job.src_sub, dst, into, job.dst_sub)?;
    let nonzero = rows.iter().filter(|b| **b != 0).count();
    let level = crate::target::refresh_level(
        device,
        &[job.dst_resource, job.dst_memory],
        &job.dst_desc,
        job.dst_sub,
        &rows,
    );
    Ok((level, nonzero, rows.len()))
}

/// `(registered, reached an image, no image yet, not walked, refused,
/// superseded, mips with a non-zero byte in them, mips)`.
pub(crate) fn counts() -> [u64; 8] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// b32d: a 512 MiB and a 64 MiB dump job held 576 MiB until written, so the next jobs
    /// (FinalGather, RayMiss, ...) found no buffer under 768 MiB and were lost after being marked fired.
    #[test]
    fn dump_jobs_in_flight_exhaust_the_staging_budget() {
        assert!(fits(0, 512 << 20, BUDGET));
        assert!(fits(512 << 20, 64 << 20, BUDGET));
        assert!(!fits(576 << 20, 256 << 20, BUDGET), "refused (img_dump now logs it and retries)");
        assert!(fits(576 << 20, 256 << 20, 1024 << 20), "VICTORY_SNAPSHOT_BUDGET_MIB=1024 admits it");
    }

    /// A staging buffer is a power of two of at least 64 KiB, so the pool finds
    /// one again for any snapshot of about its size.
    #[test]
    fn snapshots_round_to_a_class_the_pool_reuses() {
        let _serial = crate::test_serial::lock();
        assert_eq!(class_of(1), 64 << 10);
        assert_eq!(class_of(64 << 10), 64 << 10);
        assert_eq!(class_of((64 << 10) + 1), 128 << 10);
        assert_eq!(class_of(5_600_000), 8 << 20);
    }
}
