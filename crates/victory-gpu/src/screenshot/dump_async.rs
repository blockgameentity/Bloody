//! Dumps (screenshot, pass targets, `--dump-at`, settled) never wait on the title's thread.
//!
//! The title's present thread only *begins* each readback: it takes the submit lock for at most
//! [`LOCK_BUDGET`], records the copy into the queue behind the frame's work and returns. One
//! worker thread ([`Dumper`]) waits for the copies, decodes, writes PNGs and `passes.md`.
//! A dump that finds the worker busy, or the submit lock taken, is skipped and logged, never
//! queued behind. (b17 `1-vram_pool-0`: the old path held `SUBMITTING` + the queue lock in a
//! `vkQueueWaitIdle` for 30 s on the present thread; the title's hang watchdog killed the run.)

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, mpsc};

use victory_vulkan::device::Device;

use super::{PassMdRow, format_passes_md};
use crate::target::shown_async::{PendingPng, begin_png};

type Job = Box<dyn FnOnce() + Send>;

/// One worker thread and the flag that says it has a dump in hand.
pub(crate) struct Dumper {
    tx: mpsc::SyncSender<Job>,
    busy: Arc<AtomicBool>,
}

/// The right to hand the worker one job; dropping it unused frees the worker again.
pub(crate) struct Claim<'a> {
    dumper: &'a Dumper,
    used: bool,
}

impl Dumper {
    /// Starts the worker (`dump-worker` thread).
    pub(crate) fn spawn() -> Dumper {
        let (tx, rx) = mpsc::sync_channel::<Job>(1);
        let busy = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&busy);
        std::thread::Builder::new()
            .name("dump-worker".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                    flag.store(false, std::sync::atomic::Ordering::Release);
                }
            })
            .expect("dump worker thread");
        Dumper { tx, busy }
    }

    /// Waits until the worker is idle, for at most `limit`. Only a run with the title's clock locked does this.
    pub(crate) fn wait_idle(&self, limit: std::time::Duration) {
        let until = std::time::Instant::now() + limit;
        while self.busy.load(std::sync::atomic::Ordering::Acquire) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Takes the worker if it is idle; never waits.
    pub(crate) fn try_claim(&self) -> Option<Claim<'_>> {
        self.busy
            .compare_exchange(false, true, std::sync::atomic::Ordering::AcqRel, Relaxed)
            .ok()
            .map(|_| Claim { dumper: self, used: false })
    }
}

impl Claim<'_> {
    /// Hands `job` to the worker; returns at once.
    pub(crate) fn run(mut self, job: impl FnOnce() + Send + 'static) {
        self.used = true;
        if self.dumper.tx.try_send(Box::new(job)).is_err() {
            self.dumper.busy.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if !self.used {
            self.dumper.busy.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The process-wide worker.
pub(crate) fn dumper() -> &'static Dumper {
    static D: std::sync::OnceLock<Dumper> = std::sync::OnceLock::new();
    D.get_or_init(Dumper::spawn)
}

static SKIPPED_BUSY: AtomicU64 = AtomicU64::new(0);

/// Logs (power-of-two throttled) a dump skipped because the worker had one in hand.
pub(crate) fn note_busy(frame: u64) {
    let n = SKIPPED_BUSY.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(frame, skipped = n, "a dump was skipped: the previous one is still being read back (dumps never wait on the title's thread)");
    }
}

/// One pass target whose copy has been submitted.
pub(crate) struct PassItem {
    idx: usize,
    key: usize,
    fname: String,
    format_bits: i32,
    shaders: String,
    later_passes: Vec<(usize, String)>,
    pending: PendingPng,
}

/// Begins the readback of every offscreen pass target of the last frame (not `shown`). Stops at
/// the first target whose submit lock is not free within the budget, so the total cost on the
/// calling thread is bounded.
pub(crate) fn begin_passes(device: &Device, dir: &std::path::Path, shown: Option<usize>) -> Vec<PassItem> {
    let mut items = Vec::new();
    for meta in crate::frame_dump::last_pass_metas() {
        if shown == Some(meta.target_key) {
            continue;
        }
        let fname = format!("pass-{}-{:x}.png", meta.pass_idx, meta.target_key);
        match begin_png(device, &dir.join(&fname), Some(meta.target_key), false) {
            Ok(pending) => items.push(PassItem {
                idx: meta.pass_idx,
                key: meta.target_key,
                fname,
                format_bits: meta.format_bits,
                shaders: meta.shaders,
                later_passes: meta.later_passes,
                pending,
            }),
            Err(why) if why.contains("submit lock was busy") => {
                tracing::info!(%why, done = items.len(), "pass-target dump cut short");
                break;
            }
            // Over the dump's host budget: this one is left out, a smaller one later may still fit.
            Err(why) if why.contains(crate::target::shown_async::BUDGET_REFUSED) => {
                crate::dump_mem::note_skip(&format!("pass-target dump: {why}"));
            }
            Err(_) => {}
        }
    }
    items
}

/// Reads the submitted copies back, writes the PNGs, the log lines and `passes.md`.
pub(crate) fn finish_passes(items: Vec<PassItem>, dir: &std::path::Path, number: u64) {
    finish_with_present(items, dir, number, None);
}

fn finish_with_present(items: Vec<PassItem>, dir: &std::path::Path, number: u64, present: Option<(usize, f64)>) {
    let mut rows = Vec::new();
    for item in items {
        let PassItem { idx, key, fname, format_bits, shaders, later_passes, pending } = item;
        let Ok(s) = pending.finish() else { continue };
        let fmt_bits = if s.format_bits != 0 { s.format_bits } else { format_bits };
        let fmt_name = crate::target::format_name(fmt_bits);
        tracing::info!(
            frame = number,
            pass = idx,
            addr = format_args!("{key:#x}"),
            width = s.width,
            height = s.height,
            format = %fmt_name,
            non_zero_px = s.non_zero_px,
            pct = format_args!("{:.2}%", s.non_zero_pct()),
            nan_px = s.nan_px,
            inf_px = s.inf_px,
            neg_px = s.neg_px,
            luma = format_args!("{:.4}..{:.4}", s.min_luma, s.max_luma),
            r = format_args!("{}..{}", s.min[0], s.max[0]),
            g = format_args!("{}..{}", s.min[1], s.max[1]),
            b = format_args!("{}..{}", s.min[2], s.max[2]),
            a = format_args!("{}..{}", s.min[3], s.max[3]),
            path = %dir.join(&fname).display(),
            "pass target summary: pass={idx} addr={key:#x} {}x{} fmt={fmt_name} non_zero_px={} ({:.2}%) nan={} inf={} neg={} luma=[{:.3}..{:.3}] R[{}..{}] G[{}..{}] B[{}..{}] A[{}..{}]",
            s.width,
            s.height,
            s.non_zero_px,
            s.non_zero_pct(),
            s.nan_px,
            s.inf_px,
            s.neg_px,
            s.min_luma,
            s.max_luma,
            s.min[0],
            s.max[0],
            s.min[1],
            s.max[1],
            s.min[2],
            s.max[2],
            s.min[3],
            s.max[3],
        );
        rows.push(PassMdRow { pass_idx: idx, addr: key, summary: s, format_name: fmt_name, shaders, later_passes, png_name: fname });
    }
    if !rows.is_empty() {
        let mut md = format_passes_md(number, &rows);
        if let Some((key, pct)) = present {
            md.push_str(&format!("\nPresented RGB {pct:.4}% on `{key:#x}` ([shown.png](shown.png))\n"));
        }
        let _ = std::fs::write(dir.join("passes.md"), md);
    }
}

/// Writes every offscreen pass target of the last frame (`frame_dump::last_pass_metas`, which
/// `VICTORY_PASS_TARGETS=1` records) as `pass-<idx>-<key>.png` into `dir`, and `passes.md`
/// there, on the dump worker; `done` runs after the files are written. Returns at once; a dump
/// the worker has no room for is skipped (returns false, so a timed dump can ask again).
pub(crate) fn dump_pass_targets_then(
    device: &Device,
    dir: &std::path::Path,
    number: u64,
    shown: Option<usize>,
    done: impl FnOnce() + Send + 'static,
) -> bool {
    let Some(claim) = dumper().try_claim() else {
        note_busy(number);
        return false;
    };
    if let Err(why) = admit_round(shown) {
        crate::dump_mem::note_skip(&why);
        return false;
    }
    // A timed dump otherwise excludes the one image the user actually saw.
    // Never substitute the last UI target when the presented image is gone.
    let present = shown.and_then(|key| {
        begin_png(device, &dir.join("shown.png"), Some(key), false).map_err(|why| {
            tracing::warn!(frame = number, %why, "presented target unavailable for dump");
        }).ok().map(|png| (key, png))
    });
    let items = begin_passes(device, dir, shown);
    let dir = dir.to_owned();
    claim.run(move || {
        let summary = present.and_then(|(key, png)| match png.finish_presented() {
            Ok(s) => Some((key, s.non_zero_pct())),
            Err(why) => {
                tracing::warn!(frame = number, %why, "presented image readback failed");
                None
            }
        });
        finish_with_present(items, &dir, number, summary);
        done();
    });
    true
}

/// Whether the PSS has room for the host buffers of this round (every target's readback is begun
/// at once, each freed as the worker reads it, so the round's peak is about their sum plus the
/// worker's decode of the largest one).
fn admit_round(shown: Option<usize>) -> Result<(), String> {
    let sizes: Vec<u64> = shown
        .into_iter()
        .chain(crate::frame_dump::last_pass_metas().into_iter().map(|m| m.target_key).filter(|k| shown != Some(*k)))
        .filter_map(crate::target::shown_async::dump_bytes)
        .collect();
    let need = sizes.iter().sum::<u64>() + sizes.iter().max().copied().unwrap_or(0) / 2;
    crate::dump_mem::admit(need)
}

/// [`dump_pass_targets_then`] with nothing to do afterwards.
pub(crate) fn dump_pass_targets(device: &Device, dir: &std::path::Path, number: u64, shown: Option<usize>) {
    let _ = dump_pass_targets_then(device, dir, number, shown, || {});
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The model of "present never waits on a dump": whatever the worker is stuck in, claiming it
    /// or handing it a job returns at once, and a second dump is skipped, not queued.
    #[test]
    fn a_stuck_dump_never_blocks_the_next_present() {
        let d = Dumper::spawn();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let started = Instant::now();
        let claim = d.try_claim().expect("idle worker");
        claim.run(move || {
            let _ = release_rx.recv(); // a readback that never returns
        });
        // The present path: try to claim again (many frames), never blocks, always declined.
        for _ in 0..1000 {
            assert!(d.try_claim().is_none());
        }
        assert!(started.elapsed() < Duration::from_millis(200), "the present path waited: {:?}", started.elapsed());
        release_tx.send(()).unwrap();
        // Once the dump finishes the worker takes the next one.
        let deadline = Instant::now() + Duration::from_secs(2);
        while d.try_claim().is_none() {
            assert!(Instant::now() < deadline, "the worker never became idle");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// With the title's submit lock held elsewhere for a long time, beginning a readback gives up
    /// within its budget instead of queueing behind it.
    #[test]
    fn the_submit_lock_is_waited_for_only_its_budget() {
        let _serial = crate::test_serial::lock();
        let (held_tx, held_rx) = mpsc::channel::<()>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let _g = crate::record::lock_submitting();
            held_tx.send(()).unwrap();
            let _ = go_rx.recv();
        });
        held_rx.recv().unwrap();
        let t = Instant::now();
        let got = crate::target::shown_async::with_submitting_bounded(Duration::from_millis(5), || 1);
        assert!(got.is_none());
        assert!(t.elapsed() < Duration::from_millis(500), "waited {:?}", t.elapsed());
        go_tx.send(()).unwrap();
        holder.join().unwrap();
        assert_eq!(crate::target::shown_async::with_submitting_bounded(Duration::from_millis(50), || 1), Some(1));
    }
}
