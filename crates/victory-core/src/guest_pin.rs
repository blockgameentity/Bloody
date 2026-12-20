//! Where the title's guest threads may run on a hybrid CPU (`VICTORY_GUEST_PIN`).
//!
//! Guest threads are pinned to the P cores (`tune::preferred_cpus`): on an i7-14700K that is 16
//! logical CPUs, two hyperthreads on each of 8 cores. The frame's critical path (the render thread,
//! the submit thread, the five Subrender job threads) runs on those, next to whatever else the machine
//! is doing; a thread whose hyperthread sibling is busy (our own heap-scan and promote threads, another
//! tenant's build) runs at roughly 60-70 % speed whatever its priority. Plain loads of one binary came
//! out at 10-12.5 fps or 5.5 fps with the same work per frame (w148..w152), and the run's report now
//! has `perf host` to say whether the machine was the difference. This switch is the experiment:
//!
//! * `VICTORY_GUEST_PIN=p` (default): all logical CPUs of the P cores, as before.
//! * `smt0`: one logical CPU per P core (the lowest of its siblings); the other hyperthreads stay free
//!   for our own non-guest threads and for other processes, so no two guest threads share a core.
//! * `off`: no pin at all (the scheduler may use the E cores too).

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
    /// All logical CPUs of the P cores.
    P,
    /// One logical CPU per P core.
    Smt0,
    /// No pin.
    Off,
}

fn parse(v: Option<&str>) -> Pin {
    match v.map(str::trim) {
        Some("smt0") => Pin::Smt0,
        Some("off" | "0") => Pin::Off,
        _ => Pin::P,
    }
}

pub fn mode() -> Pin {
    static M: OnceLock<Pin> = OnceLock::new();
    *M.get_or_init(|| parse(std::env::var("VICTORY_GUEST_PIN").ok().as_deref()))
}

/// Parses `thread_siblings_list` text (`"0,16"`, `"0-1"`).
pub fn parse_siblings(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        match part.trim().split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                    out.extend(a..=b);
                }
            }
            None => out.extend(part.trim().parse::<u32>()),
        }
    }
    out
}

/// The CPUs a guest thread may use under `pin`, from the P-core CPUs: `None` = do not pin.
/// `siblings_of(cpu)` gives the hyperthread siblings of a CPU (itself included); a CPU whose
/// siblings are unknown counts as its own core.
pub fn select(pin: Pin, p_cpus: &[u32], siblings_of: &dyn Fn(u32) -> Vec<u32>) -> Option<Vec<u32>> {
    match pin {
        Pin::Off => None,
        Pin::P => Some(p_cpus.to_vec()),
        Pin::Smt0 => {
            let picked: Vec<u32> = p_cpus
                .iter()
                .copied()
                .filter(|&c| siblings_of(c).into_iter().filter(|s| p_cpus.contains(s)).min().is_none_or(|lowest| lowest == c))
                .collect();
            Some(if picked.is_empty() { p_cpus.to_vec() } else { picked })
        }
    }
}

/// [`select`] against this machine's `/sys` topology.
pub fn cpus(p_cpus: &[u32]) -> Option<Vec<u32>> {
    select(mode(), p_cpus, &|c| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"))
            .map(|t| parse_siblings(&t))
            .unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 14700K shape: P cores are CPUs 0-15 as pairs (0,1) (2,3) ...; the E cores 16-27 are not listed.
    fn pairs(c: u32) -> Vec<u32> {
        vec![c & !1, c | 1]
    }

    #[test]
    fn the_switch_reads_three_values() {
        assert_eq!(parse(None), Pin::P);
        assert_eq!(parse(Some("p")), Pin::P);
        assert_eq!(parse(Some("smt0")), Pin::Smt0);
        assert_eq!(parse(Some("off")), Pin::Off);
        assert_eq!(parse(Some("0")), Pin::Off);
    }

    #[test]
    fn smt0_keeps_one_cpu_per_core() {
        let p: Vec<u32> = (0..16).collect();
        assert_eq!(select(Pin::Smt0, &p, &pairs), Some(vec![0, 2, 4, 6, 8, 10, 12, 14]));
        assert_eq!(select(Pin::P, &p, &pairs), Some(p.clone()));
        assert_eq!(select(Pin::Off, &p, &pairs), None);
    }

    #[test]
    fn unknown_siblings_and_odd_layouts_do_not_empty_the_mask() {
        let p = vec![0, 1, 2];
        assert_eq!(select(Pin::Smt0, &p, &|_| Vec::new()), Some(vec![0, 1, 2]));
        // Siblings (0,16): 16 is not a P cpu in the list, so 0 stands alone.
        assert_eq!(select(Pin::Smt0, &[0, 1], &|c| vec![c, c + 16]), Some(vec![0, 1]));
    }

    #[test]
    fn sibling_lists_parse() {
        assert_eq!(parse_siblings("0,16\n"), vec![0, 16]);
        assert_eq!(parse_siblings("0-1"), vec![0, 1]);
        assert!(parse_siblings("").is_empty());
    }
}
