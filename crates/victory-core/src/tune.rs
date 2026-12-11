//! Hardware-tailored tuning, and the gate that keeps it on the hardware it was
//! measured for.
//!
//! The rule this module enforces: a tuning that only helps one machine is
//! activated **only** after runtime detection proves this is that machine.
//! Everything else takes the portable path, so a different CPU or GPU gets the
//! same behaviour it had before this module existed.
//!
//! Two halves:
//!
//! * [`cpu`] — what this CPU is (`Known::RaptorLake`, or `Other`), whether it is
//!   hybrid (P-cores and E-cores in one socket), and which cores carry title
//!   threads. Detection is `cpuid` plus `/sys/devices/system/cpu`, never a
//!   build-time assumption.
//! * [`GpuTuning`] — what an adapter name implies. The Vulkan backend passes
//!   `VkPhysicalDeviceProperties::deviceName` in and gets back the hints it may
//!   use.
//!
//! Bookmarks are deliberate: `RUSTFLAGS` for `-C target-cpu` cannot be
//! conditional in `Cargo.toml`, so [`rustflags`] answers what this machine is
//! allowed to ask for and `cargo xtask tune` prints it. A machine that is not
//! recognised gets `None`, which is the portable build.

use std::fmt;

/// How many threads a core runs, for the P-core choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKind {
    /// A performance core: high clock, wide out-of-order window.
    Performance,
    /// An efficiency core: lower clock, smaller window. Migrating a title's
    /// thread onto one is a hitch, not a slowdown.
    Efficiency,
    /// The host did not say.
    Unknown,
}

/// A CPU this project has been measured on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Known {
    /// Intel Raptor Lake (13th/14th generation, hybrid).
    ///
    /// Model 0xB7 (`RAPTORLAKE`) and 0xBF (`RAPTORLAKE_S`) with hybrid info in
    /// CPUID leaf `0x1A`.
    RaptorLake,
    /// Anything else. Every hardware-tailored path stays off.
    Other,
}

impl Known {
    /// Whether this CPU's tuned paths may be used.
    pub fn is_tuned(self) -> bool {
        !matches!(self, Known::Other)
    }
}

impl fmt::Display for Known {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Known::RaptorLake => f.write_str("Raptor Lake"),
            Known::Other => f.write_str("unrecognised"),
        }
    }
}

/// Intel's vendor string, as `cpuid` leaf 0 reports it.
const GENUINE_INTEL: &[u8; 12] = b"GenuineIntel";

/// Classifies a CPU from the four numbers `cpuid` gives, so the decision is a
/// pure function and the tests do not need that exact hardware.
///
/// `family` and `model` are the *decoded* values (extended family folded into
/// family, extended model into model), which is what
/// [`decode_family_model`] answers.
pub fn classify(vendor: &[u8; 12], family: u32, model: u32, hybrid: bool) -> Known {
    // Only Intel's hybrid parts are in this table; an AMD or a non-hybrid Intel
    // takes the portable path even if a model number coincides.
    if vendor != GENUINE_INTEL || !hybrid {
        return Known::Other;
    }
    match (family, model) {
        // 6 is Intel's "P6 family" number that every Core-branded part reports.
        (6, 0xB7) | (6, 0xBF) => Known::RaptorLake,
        _ => Known::Other,
    }
}

/// Folds `cpuid` leaf 1's encoded family and model into the decoded pair.
///
/// Intel encodes family 6 in bits 8..12 and, when that is `0xF`, the real family
/// is the extended value in bits 20..28; the model is bits 4..8, extended by bits
/// 16..20 when the family is 6 or 15.
pub fn decode_family_model(eax: u32) -> (u32, u32) {
    let base_family = (eax >> 8) & 0xF;
    let base_model = (eax >> 4) & 0xF;
    let extended_family = (eax >> 20) & 0xFF;
    let extended_model = (eax >> 16) & 0xF;
    let family = if base_family == 0xF {
        base_family + extended_family
    } else {
        base_family
    };
    let model = if base_family == 0x6 || base_family == 0xF {
        base_model | (extended_model << 4)
    } else {
        base_model
    };
    (family, model)
}

/// What this CPU is, decided once.
pub fn known() -> Known {
    #[cfg(target_arch = "x86_64")]
    {
        // Leaf 0 and 1 exist on every part since the 486, and 0x1A is only
        // called when leaf 0 says it does. `__cpuid` is a safe function on this
        // toolchain, so there is no `unsafe` block to justify.
        let leaf0 = std::arch::x86_64::__cpuid(0);
        let max_leaf = leaf0.eax;
        let mut vendor = [0u8; 12];
        vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
        vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
        if max_leaf < 1 {
            return Known::Other;
        }
        let leaf1 = std::arch::x86_64::__cpuid(1);
        let (family, model) = decode_family_model(leaf1.eax);
        // Leaf 0x1A, "hybrid information": bits 31:24 are the core type
        // (0x40 = Core/P, 0x20 = Atom/E); non-zero means hybrid.
        let hybrid = if max_leaf >= 0x1A {
            (std::arch::x86_64::__cpuid(0x1A).eax >> 24) != 0
        } else {
            false
        };
        classify(&vendor, family, model, hybrid)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Known::Other
    }
}

/// This CPU, decided once per process.
pub fn cpu() -> Known {
    static KNOWN: std::sync::OnceLock<Known> = std::sync::OnceLock::new();
    *KNOWN.get_or_init(known)
}

/// One core's kernel-assigned id and kind, as the host describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Core {
    /// The kernel's CPU number, which is what an affinity mask names.
    pub cpu: u32,
    pub kind: CoreKind,
}

/// Parses a Linux sysfs CPU list like `"0-15"` or `"0-3,8,10-11"`.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                out.extend(start..=end);
            }
        } else if let Ok(n) = part.parse::<u32>() {
            out.push(n);
        }
    }
    out
}

/// The cores of this machine, when the host reports which are which.
///
/// Mainline Linux publishes Intel's hybrid split at `/sys/devices/cpu_core/cpus`
/// (P-cores) and `/sys/devices/cpu_atom/cpus` (E-cores). Some kernels also
/// expose `/sys/devices/system/cpu/cpuN/topology/core_type` (`1` = Core/P,
/// `2` = Atom/E). Neither exists on a non-hybrid part, and then this answers
/// `None` — keeping P-core pinning off every machine with only one kind of core.
#[cfg(target_os = "linux")]
pub fn cores() -> Option<Vec<Core>> {
    if let (Ok(p_text), Ok(e_text)) = (
        std::fs::read_to_string("/sys/devices/cpu_core/cpus"),
        std::fs::read_to_string("/sys/devices/cpu_atom/cpus"),
    ) {
        let p_cpus = parse_cpu_list(&p_text);
        let e_cpus = parse_cpu_list(&e_text);
        if !p_cpus.is_empty() && !e_cpus.is_empty() {
            let mut cores = Vec::with_capacity(p_cpus.len() + e_cpus.len());
            cores.extend(p_cpus.into_iter().map(|cpu| Core {
                cpu,
                kind: CoreKind::Performance,
            }));
            cores.extend(e_cpus.into_iter().map(|cpu| Core {
                cpu,
                kind: CoreKind::Efficiency,
            }));
            cores.sort_by_key(|core| core.cpu);
            return Some(cores);
        }
    }
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut cores = Vec::new();
    let mut saw_kind = false;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(number) = name
            .to_str()
            .and_then(|n| n.strip_prefix("cpu"))
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let kind = match std::fs::read_to_string(entry.path().join("topology/core_type")) {
            Ok(text) => match text.trim() {
                "1" => {
                    saw_kind = true;
                    CoreKind::Performance
                }
                "2" => {
                    saw_kind = true;
                    CoreKind::Efficiency
                }
                _ => CoreKind::Unknown,
            },
            Err(_) => CoreKind::Unknown,
        };
        cores.push(Core { cpu: number, kind });
    }
    cores.sort_by_key(|core| core.cpu);
    // No `core_type` anywhere means one kind of core: no preference to apply.
    saw_kind.then_some(cores)
}

/// Windows: `EfficiencyClass` from the CPU sets (highest = P-cores); `None` on a
/// part with one class, like the Linux path.
#[cfg(windows)]
pub fn cores() -> Option<Vec<Core>> {
    let sets = crate::winhost::cpu_sets();
    let top = sets.iter().map(|c| c.class).max()?;
    if sets.iter().all(|c| c.class == top) {
        return None;
    }
    Some(
        sets.iter()
            .map(|c| Core {
                cpu: c.index as u32,
                kind: if c.class == top { CoreKind::Performance } else { CoreKind::Efficiency },
            })
            .collect(),
    )
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn cores() -> Option<Vec<Core>> {
    None
}

/// The CPUs a title thread should be kept on, or `None` to leave the scheduler
/// alone.
///
/// This is the whole hardware tailoring of the CPU side: on a hybrid part whose
/// P-cores the host identifies, a title's threads are pinned to those, because a
/// migration onto an E-core mid-frame is a hitch the title cannot smooth over.
/// On every other machine the answer is `None` and nothing is pinned.
pub fn preferred_cpus() -> Option<Vec<u32>> {
    if !cpu().is_tuned() {
        return None;
    }
    let cores = cores()?;
    let performance: Vec<u32> = cores
        .iter()
        .filter(|core| core.kind == CoreKind::Performance)
        .map(|core| core.cpu)
        .collect();
    // All-E-core or all-unknown is not a preference worth enforcing.
    (performance.len() < cores.len()).then_some(performance)
}

/// What the GPU side may assume about an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuTuning {
    /// The adapter is a discrete NVIDIA part whose driver honours
    /// `VK_KHR_present_wait`, so presentation can wait on the image instead of
    /// guessing with a fence.
    pub present_wait: bool,
    /// The adapter has unified memory (integrated or CPU), so a "device-local"
    /// heap is host memory and does not need staging.
    pub unified_memory: bool,
}

impl Default for GpuTuning {
    fn default() -> Self {
        GpuTuning {
            present_wait: false,
            unified_memory: false,
        }
    }
}

/// The tuning an adapter name implies.
///
/// Matched on `deviceName` because that is what the driver reports, and because
/// an extension list says what is *available* rather than what has been measured
/// to help. Every branch except the Ada one is the portable default.
pub fn gpu(adapter: &str, discrete: bool, unified: bool) -> GpuTuning {
    let name = adapter.to_ascii_lowercase();
    // Ada (GeForce RTX 40xx, "AD" chip ids) and its data-centre siblings. Only
    // these are gated in: on other drivers `present_wait` is either absent or
    // has not been measured, and a present that blocks is worse than one that
    // does not.
    let ada = name.contains("rtx 40")
        || name.contains("rtx 50")
        || name.contains("l40")
        || name.contains("l4 ")
        || name.contains("ada");
    GpuTuning {
        present_wait: ada && discrete && name.contains("nvidia"),
        unified_memory: unified,
    }
}

/// The `-C target-cpu` this machine is allowed to ask for, or `None`.
///
/// Only a recognised part gets a tuned code path, and the value names that part
/// rather than `native`: a binary built with `native` on one machine and run on
/// another is the exact bug this gate exists to prevent.
pub fn target_cpu() -> Option<&'static str> {
    match cpu() {
        // LLVM's name for Raptor Lake (13th/14th gen). `alderlake` is the
        // fallback an older LLVM knows; both mean the same feature set here.
        Known::RaptorLake => Some("raptorlake"),
        Known::Other => None,
    }
}

/// The `RUSTFLAGS` this machine is allowed to use, or `None` for the portable
/// build.
pub fn rustflags() -> Option<String> {
    target_cpu().map(|cpu| format!("-C target-cpu={cpu}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raptor_lake_model_is_recognised_and_nothing_else_is() {
        assert_eq!(
            classify(GENUINE_INTEL, 6, 0xB7, true),
            Known::RaptorLake,
            "i7-14700K reports model 0xB7"
        );
        assert_eq!(classify(GENUINE_INTEL, 6, 0xBF, true), Known::RaptorLake);
        // A non-hybrid Intel part of the same family takes the portable path.
        assert_eq!(classify(GENUINE_INTEL, 6, 0xB7, false), Known::Other);
        // A different model on the same family.
        assert_eq!(classify(GENUINE_INTEL, 6, 0x97, true), Known::Other);
        // Another vendor with a colliding model number.
        assert_eq!(classify(b"AuthenticAMD", 6, 0xB7, true), Known::Other);
        assert!(!Known::Other.is_tuned());
        assert!(Known::RaptorLake.is_tuned());
    }

    #[test]
    fn family_and_model_are_decoded_the_way_intel_encodes_them() {
        // Family 6 (base only), model 0xB7: base model 7, extended model 0xB.
        let eax = (6 << 8) | (7 << 4) | (0xB << 16);
        assert_eq!(decode_family_model(eax), (6, 0xB7));
        // Family 15 with an extended family: 15 + 3 = 18.
        let eax = (0xF << 8) | (3 << 20) | (4 << 4);
        assert_eq!(decode_family_model(eax).0, 18);
        // Family 5 keeps its base model, with no extension folded in.
        let eax = (5 << 8) | (4 << 4) | (0xB << 16);
        assert_eq!(decode_family_model(eax), (5, 4));
    }

    #[test]
    fn an_unrecognised_machine_gets_no_tuned_flags() {
        // Whatever this test host is, the answer must agree with the gate: a
        // tuning is offered exactly when the CPU is one this project measured.
        assert_eq!(target_cpu().is_some(), cpu().is_tuned());
        assert_eq!(rustflags().is_some(), cpu().is_tuned());
        if let Some(flags) = rustflags() {
            assert!(flags.starts_with("-C target-cpu="), "{flags}");
            assert!(
                !flags.contains("native"),
                "a tuned build names the part: {flags}"
            );
        }
    }

    #[test]
    fn a_preference_is_offered_only_when_a_p_core_exists_beside_an_e_core() {
        // The gate is `cpu().is_tuned()`, so this host's answer is either
        // "none" or a strict subset of the machine's CPUs.
        let cores = cores();
        let preferred = preferred_cpus();
        if let Some(preferred) = preferred {
            let cores = cores.expect("a preference implies a topology");
            assert!(cores.len() > preferred.len(), "some cores are left out");
        } else {
            // Nothing to enforce: the scheduler keeps every CPU.
            assert!(preferred.is_none());
        }
    }

    #[test]
    fn gpu_tuning_is_off_for_every_adapter_but_the_measured_one() {
        let portable = GpuTuning::default();
        assert_eq!(
            gpu("llvmpipe (LLVM 18.1.8, 256 bits)", false, true),
            GpuTuning {
                present_wait: false,
                unified_memory: true
            }
        );
        assert_eq!(
            gpu("AMD Radeon RX 7900 XTX", true, false).present_wait,
            false
        );
        assert_eq!(
            gpu("Intel(R) UHD Graphics 770", false, true).present_wait,
            false
        );
        // A discrete NVIDIA Ada part opts in.
        assert!(gpu("NVIDIA GeForce RTX 4090", true, false).present_wait);
        // The same driver name without the chip family does not.
        assert!(
            !gpu("NVIDIA GeForce RTX 3090", true, false).present_wait,
            "Ampere is not measured"
        );
        // A 4090 name on an integrated adapter (a spoofed string) does not.
        assert!(!gpu("NVIDIA GeForce RTX 4090", false, false).present_wait);
        assert_ne!(portable.unified_memory, true);
    }
}
