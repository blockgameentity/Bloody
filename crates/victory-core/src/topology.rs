//! O3: Hybrid CPU topology detection (P-cores vs E-cores) and background
//! worker pinning.
//!
//! Dynamically reads `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`
//! (and `cpu_capacity`) so hybrid CPUs (e.g. Intel 12th–14th gen P/E cores)
//! pin background workers (`dstorage`, `tex-make`, `async_make`) onto E-cores
//! without hardcoding core counts or CPU models.
//!
//! Default ON; `VICTORY_PIN_CORES=0` opts out. No-op on homogeneous CPUs.

use std::sync::OnceLock;

/// Detected logical CPU split.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    pub p_cores: Vec<usize>,
    pub e_cores: Vec<usize>,
}

/// Whether O3 background-worker pinning is enabled (default ON;
/// `VICTORY_PIN_CORES=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PIN_CORES").is_some_and(|v| v == "0"))
}

/// Classifies `(cpu_id, max_freq_or_capacity)` pairs into P-cores and E-cores.
/// A CPU is treated as hybrid when the minimum non-zero metric is `< 90%` of
/// the maximum; otherwise all CPUs are placed in `p_cores` and `e_cores` is
/// empty.
pub fn classify_cores(cpus: &[(usize, u64)]) -> Topology {
    let max_v = cpus.iter().map(|&(_, v)| v).max().unwrap_or(0);
    let min_v = cpus
        .iter()
        .filter(|&&(_, v)| v > 0)
        .map(|&(_, v)| v)
        .min()
        .unwrap_or(0);
    if max_v == 0 || min_v == 0 || min_v.saturating_mul(10) >= max_v.saturating_mul(9) {
        return Topology {
            p_cores: cpus.iter().map(|&(id, _)| id).collect(),
            e_cores: Vec::new(),
        };
    }
    let threshold = (max_v + min_v) / 2;
    let mut p_cores = Vec::new();
    let mut e_cores = Vec::new();
    for &(id, v) in cpus {
        if v >= threshold {
            p_cores.push(id);
        } else {
            e_cores.push(id);
        }
    }
    Topology { p_cores, e_cores }
}

/// Cached host CPU topology.
pub fn host() -> &'static Topology {
    static TOPO: OnceLock<Topology> = OnceLock::new();
    TOPO.get_or_init(detect_host)
}

#[cfg(target_os = "linux")]
fn detect_host() -> Topology {
    let mut entries: Vec<(usize, u64)> = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return Topology::default();
    };
    for e in dir.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str().and_then(|n| n.strip_prefix("cpu")) else {
            continue;
        };
        let Ok(id) = s.parse::<usize>() else {
            continue;
        };
        let base = e.path();
        let metric = std::fs::read_to_string(base.join("cpufreq/cpuinfo_max_freq"))
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok())
            .or_else(|| {
                std::fs::read_to_string(base.join("cpu_capacity"))
                    .ok()
                    .and_then(|t| t.trim().parse::<u64>().ok())
            })
            .unwrap_or(0);
        entries.push((id, metric));
    }
    entries.sort_unstable_by_key(|&(id, _)| id);
    classify_cores(&entries)
}

#[cfg(windows)]
fn detect_host() -> Topology {
    let sets: Vec<(usize, u8)> = crate::winhost::cpu_sets().iter().map(|c| (c.index, c.class)).collect();
    classify_efficiency(&sets)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn detect_host() -> Topology {
    Topology::default()
}

/// Windows' split: `(logical index, EfficiencyClass)` pairs; the highest class
/// is the P-cores, every lower one an E-core. One class everywhere = homogeneous
/// (all P, no E), like [`classify_cores`]. (A frequency metric cannot be reused:
/// classes 1 and 0 would put the E-cores at "0 = unknown".)
pub fn classify_efficiency(cpus: &[(usize, u8)]) -> Topology {
    let top = cpus.iter().map(|&(_, c)| c).max().unwrap_or(0);
    let (p, e): (Vec<_>, Vec<_>) = cpus.iter().partition(|&&(_, c)| c == top);
    Topology {
        p_cores: p.into_iter().map(|&(i, _)| i).collect(),
        e_cores: e.into_iter().map(|&(i, _)| i).collect(),
    }
}

/// Pins the calling background worker thread onto host E-cores (when present)
/// so I/O, decompression, and shader compilation do not preempt guest render
/// threads on P-cores.
pub fn pin_background_worker() {
    if !enabled() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let topo = host();
        if topo.e_cores.is_empty() {
            return;
        }
        // Build a raw 1024-bit Linux `cpu_set_t` (`[u64; 16]`) so `victory-core`
        // stays free of extra libc macro boilerplate.
        let mut mask = [0u64; 16];
        let mut any = false;
        for &cpu in &topo.e_cores {
            if cpu < 1024 {
                mask[cpu / 64] |= 1u64 << (cpu % 64);
                any = true;
            }
        }
        if !any {
            return;
        }
        unsafe extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        // SAFETY: `pid = 0` targets the calling thread; `mask` is 128 bytes.
        unsafe {
            sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
        }
    }
    // Windows: a soft CPU-set preference (the scheduler may still widen it), not
    // a hard mask.
    #[cfg(windows)]
    {
        let topo = host();
        if topo.e_cores.is_empty() {
            return;
        }
        crate::winhost::set_current_cpu_sets(&crate::winhost::ids_for(&topo.e_cores));
    }
}

/// Where pipeline-compile workers may run: `VICTORY_COMPILE_CORES=auto` (default,
/// `compile_boost`: E-cores while the title is busy, every core while it is
/// quiet), `e` (E-cores only, as [`pin_background_worker`]) or `shared` (any core, at nice
/// +10: the title's P-core threads keep what they use, compiles fill the idle
/// P-core time as well). Unknown values mean `auto`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompileCores {
    ECores,
    Shared,
    Auto,
}

pub fn parse_compile_cores(v: Option<&str>) -> CompileCores {
    match v.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("shared") || s.eq_ignore_ascii_case("all") => CompileCores::Shared,
        Some(s) if s.eq_ignore_ascii_case("e") => CompileCores::ECores,
        _ => CompileCores::Auto,
    }
}

/// Pins (or, when shared, de-prioritises) the calling pipeline-compile worker.
pub fn pin_compile_worker() {
    static MODE: OnceLock<CompileCores> = OnceLock::new();
    let mode = *MODE.get_or_init(|| parse_compile_cores(std::env::var("VICTORY_COMPILE_CORES").ok().as_deref()));
    match mode {
        CompileCores::ECores => pin_background_worker(),
        CompileCores::Auto => crate::compile_boost::register(),
        CompileCores::Shared => {
            #[cfg(target_os = "linux")]
            // SAFETY: `PRIO_PROCESS` with who = 0 is the calling thread on Linux.
            unsafe {
                libc::setpriority(libc::PRIO_PROCESS, 0, 10);
            }
            // Windows: BELOW_NORMAL is the nice +10 stand-in (Win32 has no finer step).
            #[cfg(windows)]
            crate::compile_boost::lower_current_thread();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_cores_parse() {
        assert_eq!(parse_compile_cores(None), CompileCores::Auto);
        assert_eq!(parse_compile_cores(Some("e")), CompileCores::ECores);
        assert_eq!(parse_compile_cores(Some("junk")), CompileCores::Auto);
        assert_eq!(parse_compile_cores(Some(" Shared ")), CompileCores::Shared);
        assert_eq!(parse_compile_cores(Some("all")), CompileCores::Shared);
    }

    #[test]
    fn efficiency_classes_split_p_from_e() {
        let hybrid: Vec<(usize, u8)> = (0..16).map(|i| (i, 1)).chain((16..28).map(|i| (i, 0))).collect();
        let t = classify_efficiency(&hybrid);
        assert_eq!((t.p_cores.len(), t.e_cores.len()), (16, 12));
        assert_eq!(t.e_cores[0], 16);
        let homo: Vec<(usize, u8)> = (0..8).map(|i| (i, 0)).collect();
        let t = classify_efficiency(&homo);
        assert_eq!((t.p_cores.len(), t.e_cores.len()), (8, 0));
        assert_eq!(classify_efficiency(&[]), Topology::default());
    }

    #[cfg(windows)]
    #[test]
    fn host_topology_matches_cpu_sets() {
        let t = host();
        assert_eq!(t.p_cores.len() + t.e_cores.len(), crate::winhost::cpu_sets().len());
        assert!(!t.p_cores.is_empty());
        pin_background_worker(); // must not panic, hybrid or not
        crate::winhost::set_current_cpu_sets(&[]);
    }

    #[test]
    fn classifies_hybrid_and_homogeneous_cpus() {
        // Hybrid 14700K-like: 16 P-threads @ 5.6 GHz, 12 E-cores @ 4.3 GHz
        let mut hybrid = Vec::new();
        for i in 0..16 {
            hybrid.push((i, 5_600_000));
        }
        for i in 16..28 {
            hybrid.push((i, 4_300_000));
        }
        let t = classify_cores(&hybrid);
        assert_eq!(t.p_cores.len(), 16);
        assert_eq!(t.e_cores.len(), 12);

        // Homogeneous CPU: all 16 threads @ 5.0 GHz
        let homo: Vec<(usize, u64)> = (0..16).map(|i| (i, 5_000_000)).collect();
        let t2 = classify_cores(&homo);
        assert_eq!(t2.p_cores.len(), 16);
        assert!(t2.e_cores.is_empty());
    }
}
