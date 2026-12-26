//! The writer: once a second the counters go to `VICTORY_COUNTERS` (a flat
//! JSON object of integers, renamed over the old file), and at 20/40/60/90 s
//! of the process's age the smaps PSS by class and the device-local budget are
//! sampled and kept in the file from then on.

use std::sync::Once;
use std::time::Duration;

use parking_lot::Mutex;

use super::{fields, memory, smaps};

static STARTED: Once = Once::new();
/// Fields of the samples taken so far.
static SAMPLES: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// Starts the writer thread the first time it is called, when
/// `VICTORY_COUNTERS` names a file.
pub(super) fn ensure() {
    STARTED.call_once(|| {
        let Some(path) = std::env::var_os("VICTORY_COUNTERS") else {
            return;
        };
        let path = std::path::PathBuf::from(path);
        let at = sample_times();
        let spawned = std::thread::Builder::new().name("counters".into()).spawn(move || run(&path, &at));
        if let Err(why) = spawned {
            tracing::warn!(%why, "the counters writer did not start");
        }
    });
}

/// `VICTORY_COUNTERS_AT=20,40,60,90`: seconds of process age to sample at.
fn sample_times() -> Vec<u64> {
    std::env::var("VICTORY_COUNTERS_AT")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![20, 40, 60, 90])
}

/// Seconds since the process started (`/proc/self/stat` start time against
/// `/proc/uptime`; `USER_HZ` is 100 on Linux).
fn process_age() -> Option<f64> {
    #[cfg(windows)]
    return super::winws::process_age();
    #[cfg(not(windows))]
    process_age_proc()
}

#[cfg(not(windows))]
fn process_age_proc() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let after = &stat[stat.rfind(')')? + 1..];
    let started: f64 = after.split_whitespace().nth(19)?.parse().ok()?;
    let up: f64 = std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()?;
    Some(up - started / 100.0)
}

fn run(path: &std::path::Path, at: &[u64]) {
    let mut pending: Vec<u64> = at.to_vec();
    pending.sort_unstable();
    pending.reverse();
    loop {
        std::thread::sleep(Duration::from_millis(1000));
        let age = process_age().unwrap_or(0.0);
        while pending.last().is_some_and(|&t| age >= t as f64) {
            let t = pending.pop().unwrap_or(0);
            sample(t, age);
        }
        write(path, age);
    }
}

fn write(path: &std::path::Path, age: f64) {
    let mut all = fields();
    all.push(("uptime_ms".into(), (age * 1000.0) as u64));
    all.extend(SAMPLES.lock().iter().cloned());
    let body: Vec<String> = all.iter().map(|(n, v)| format!("\"{n}\":{v}")).collect();
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, format!("{{{}}}", body.join(","))).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// One sample at nominal second `t`: PSS and RSS by class and backing, the
/// totals, and the device-local heap's usage.
fn sample(t: u64, age: f64) {
    let began = std::time::Instant::now();
    // Windows: a `VirtualQuery` + `QueryWorkingSetEx` walk shaped like smaps (`winws`).
    #[cfg(windows)]
    let vmas = super::winws::vmas();
    #[cfg(not(windows))]
    let vmas = {
        let Ok(text) = std::fs::read_to_string("/proc/self/smaps") else {
            return;
        };
        smaps::parse(&text)
    };
    let by = smaps::attribute(&vmas, memory::overlap);
    let mut out: Vec<(String, u64)> = Vec::new();
    out.push((format!("smaps.t{t}.age_ms"), (age * 1000.0) as u64));
    out.push((format!("smaps.t{t}.mappings"), vmas.len() as u64));
    out.push((format!("smaps.t{t}.rss_kb"), vmas.iter().map(|v| v.rss).sum()));
    out.push((format!("smaps.t{t}.pss_kb"), vmas.iter().map(|v| v.pss).sum()));
    out.push((format!("smaps.t{t}.arena_heaps"), smaps::arena_heaps(&vmas)));
    // Memory held by 2 MiB entries (the TLB reach of the title's data): all of it, and the XMem memfd views.
    out.push((format!("smaps.t{t}.huge_kb"), vmas.iter().map(|v| v.huge).sum()));
    out.push((
        format!("smaps.t{t}.memfd_xmem.huge_kb"),
        vmas.iter().filter(|v| smaps::backing(&v.path) == "memfd_xmem").map(|v| v.huge).sum(),
    ));
    // The same by class, for the title's 32-bit arena (descriptor heap, root tables, constants) and our own statics.
    #[cfg(target_os = "linux")]
    {
        let (a, b) = crate::huge_tables::bss();
        let spans = [("low4g", 0x1_0000, 1 << 32), ("statics", a as u64, b as u64)];
        out.extend(smaps::huge_by(&vmas, memory::overlap, &spans).into_iter().map(|(k, v)| (format!("smaps.t{t}.{k}"), v)));
    }
    if let Some((rss, commit)) = victory_core::arena::heap_numbers() {
        // On Linux mimalloc's "rss" is its commit counter again (`other.mimalloc.rss_kb` is the resident figure), and
        // that counter never falls on a purge: the most arena memory ever touched.
        if cfg!(windows) {
            out.push((format!("smaps.t{t}.mimalloc_rss_mib"), rss as u64));
        }
        out.push((format!("smaps.t{t}.mimalloc_commit_mib"), commit as u64));
    }
    for (bucket, (n, kb)) in smaps::other_anon_histogram(&vmas, memory::overlap) {
        out.push((format!("smaps.t{t}.other_anon_vma.{bucket}.n"), n));
        out.push((format!("smaps.t{t}.other_anon_vma.{bucket}.pss_kb"), kb));
    }
    out.extend(super::owners::fields(t, &smaps::other_anon_vmas(&vmas, memory::overlap), &fields()));
    for (key, (rss, pss)) in by {
        out.push((format!("smaps.t{t}.{key}.rss_kb"), rss));
        out.push((format!("smaps.t{t}.{key}.pss_kb"), pss));
    }
    for (key, kb) in smaps::swapped(&vmas, memory::overlap) {
        out.push((format!("smaps.t{t}.{key}.swap_kb"), kb));
    }
    for (name, v) in victory_vulkan::budget::fields() {
        out.push((format!("smaps.t{t}.{name}"), v));
    }
    out.extend(victory_vulkan::vram_ledger::fields().into_iter().map(|(name, v)| (format!("smaps.t{t}.{name}"), v)));
    out.push((format!("smaps.t{t}.took_ms"), began.elapsed().as_millis() as u64));
    SAMPLES.lock().extend(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sample_times_default_and_parse() {
        let _serial = crate::test_serial::lock();
        assert_eq!(sample_times(), vec![20, 40, 60, 90]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_process_has_an_age() {
        let _serial = crate::test_serial::lock();
        let age = process_age().expect("/proc is there on linux");
        assert!((0.0..3600.0).contains(&age), "{age}");
    }

    #[test]
    fn the_file_is_a_flat_object_of_integers() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!("victory-counters-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.json");
        write(&path, 1.5);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with('{') && text.ends_with('}') && text.contains("\"uptime_ms\":1500"), "{text}");
        assert!(!text.contains('['));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
